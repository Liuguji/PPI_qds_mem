"""Detailed full-state accuracy and alternating warm timing for lowmem.

This is separate from the peak-memory experiment: correctness returns full CPU
operators, whereas timing returns observables only. It never compares those
different output modes as performance results.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torchdiffeq import odeint

from flow_imb_memory_study.pipeline import flow_imb_memory_pipeline
from flow_imb_memory_study.rhs_kernels import backward_optimized
from flow_imb_memory_study.ode_lowmem import register_lowmem_dopri5
from flow_imb_memory_study.torch_flow import _ex_helper_torch, _no_helper_torch
from rhs_memory_experiment import load_original, original_kernels, inputs, DEFAULT_ORIGINAL


def error_stats(actual, reference, atol=3e-5, rtol=5e-5):
    a, b = np.asarray(actual).reshape(-1), np.asarray(reference).reshape(-1)
    peak = scaled = norm_diff = norm_ref = 0.
    for start in range(0, len(a), 1_000_000):
        aa, bb = a[start:start+1_000_000], b[start:start+1_000_000]
        diff = np.abs(aa-bb).astype(np.float64)
        ref_abs = np.abs(bb).astype(np.float64)
        peak = max(peak, float(diff.max(initial=0)))
        scaled = max(scaled, float((diff/(atol+rtol*ref_abs)).max(initial=0)))
        norm_diff += float(np.sum(diff*diff))
        norm_ref += float(np.sum(ref_abs*ref_abs))
    assert scaled <= 1., dict(max_abs=peak, scaled=scaled)
    return dict(max_abs=peak, max_scaled_error=scaled,
                relative_l2=(norm_diff/max(norm_ref, 1e-300))**.5,
                atol=atol, rtol=rtol)


def compare_outputs(actual, reference):
    result = {key:error_stats(actual[key],reference[key]) for key in ('H0_diag','Hint','Density','Imbalance')}
    result['operators'] = {}
    for name in reference['operators']:
        a, b = actual['operators'][name], reference['operators'][name]
        row = error_stats(a, b)
        if np.iscomplexobj(b):
            row['real'] = error_stats(a.real,b.real)
            row['imag'] = error_stats(a.imag,b.imag)
        result['operators'][name] = row
    return result


def pipeline_kwargs(n, physical_t, lmax, points, return_operators):
    return dict(n=n, hamiltonian=dict(dim=1,dis_type='linear',d=1.,J=.2,delta=.1),
        dl_list=np.linspace(0,lmax,points), cutoff=0., gpu_ids='0',t_val=physical_t,
        ckpt_step=2,checkpoint_compression='dense',adaptive_scheduling=False,
        return_operators=return_operators,diagnostics=False,
        check_operator_finite=True,rtol=1e-6,atol=1e-6)


def accuracy(args, original):
    output = dict(passed=False, full_pipeline=[], independent_scipy=[], dense_ode=[])
    # Compare every returned coefficient, including complex imaginary parts.
    for n, lmax, points in ((12,.1,11),(30,.1,11)):
        for physical_t in (.3,1.,10.):
            kwargs = pipeline_kwargs(n,physical_t,lmax,points,True)
            reference = original.flow_imb_memory_pipeline(**kwargs)
            actual = flow_imb_memory_pipeline(**kwargs,rhs_backend='optimized',ode_backend='lowmem')
            assert actual['reverse_operator_components']==4
            record = dict(n=n,t=physical_t,lmax=lmax,points=points,
                errors=compare_outputs(actual,reference),
                reference_nfe=reference['nfe'],actual_nfe=actual['nfe'])
            output['full_pipeline'].append(record)
            print('PASS full coefficients',n,physical_t,flush=True)
            del actual,reference
            gc.collect()
    # Existing reference has independent NumPy contractions and float64 DOP853.
    from gpu_smoke import make_hamiltonian, scipy_reference
    ham = make_hamiltonian()
    grid = np.linspace(0,.3,8)
    for physical_t in (.3,1.,10.):
        reference = scipy_reference(ham,grid,physical_t)
        kwargs = dict(n=4,hamiltonian=ham,dl_list=grid,cutoff=1e-12,gpu_ids='0',t_val=physical_t,
            ckpt_step=3,checkpoint_compression='dense',adaptive_scheduling=False,
            return_operators=True,check_operator_finite=True,rtol=2e-7,atol=2e-8)
        actual = flow_imb_memory_pipeline(**kwargs,rhs_backend='optimized',ode_backend='lowmem')
        errors = {key:error_stats(actual[key],reference[key]) for key in ('H0_diag','Hint')}
        errors.update({key:error_stats(actual['operators'][key],reference[key])
                       for key in ('forward2','forward4','backward2','backward4')})
        output['independent_scipy'].append(dict(t=physical_t,errors=errors))
        print('PASS independent SciPy',physical_t,flush=True)
    # Realistic large dense six-component states, including nonzero O2i.
    method = register_lowmem_dopri5()
    with torch.no_grad():
        for n,batch in ((30,30),(49,8)):
            state = inputs(torch,n,batch,.3,False,torch.float32)
            state = (*state[:4],torch.randn_like(state[4])*.01,state[5])
            ex,no = _ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')
            old_back = original_kernels(original,n)[1]
            times = torch.tensor([0.,.002],device='cuda',dtype=torch.float64)
            options = dict(norm=lambda x:torch.maximum(x[0].square().mean().sqrt(),x[1].square().mean().sqrt()),
                           first_step=.001,step_t=times[1:])
            counts = [0,0]
            def old_rhs(t,values):
                counts[0] += 1
                return old_back(values,ex,no)
            def new_rhs(t,values):
                counts[1] += 1
                return backward_optimized(values,ex,no)
            reference = odeint(old_rhs,state,times,method='dopri5',rtol=1e-6,atol=1e-8,options=options)
            actual = odeint(new_rhs,state,times,method=method,rtol=1e-6,atol=1e-8,options=options)
            labels = ('H2','H4','O2_real','O4_real','O2_imag','O4_imag')
            errors = {label:error_stats(a[-1].cpu().numpy(),b[-1].cpu().numpy())
                      for label,a,b in zip(labels,actual,reference)}
            output['dense_ode'].append(dict(n=n,batch=batch,errors=errors,
                                           reference_nfe=counts[0],actual_nfe=counts[1]))
            print('PASS dense six-component ODE',n,batch,flush=True)
            del actual,reference,state
    output['passed'] = True
    return output


def timing(args, original):
    results = []
    for physical_t in args.physical_times:
        kwargs = pipeline_kwargs(30,physical_t,.05,6,False)
        # Match the original timing configuration's checks; accuracy is a
        # separate trial and never retains operators during timing.
        kwargs['check_operator_finite'] = False
        rows = {'original':[],'lowmem':[]}
        def run(variant,record):
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_allocated = torch.cuda.memory_allocated()
            started = time.perf_counter()
            cpu_started = time.process_time()
            if variant=='original':
                result = original.flow_imb_memory_pipeline(**kwargs)
            else:
                result = flow_imb_memory_pipeline(**kwargs,rhs_backend='optimized',ode_backend='lowmem')
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            if record:
                rows[variant].append(dict(wall_s=elapsed,nfe=result['nfe'],
                    density=result['Density'].tolist(),imbalance=result['Imbalance'],
                    peak_bytes=result['peak_memory_bytes'],timing=result['timing'],
                    peak_stats_reset=True,start_allocated_bytes=start_allocated,
                    process_cpu_s=time.process_time()-cpu_started,load_average=os.getloadavg()))
            del result
        run('original',False)
        run('lowmem',False)
        for trial in range(args.repeats):
            order = ('original','lowmem') if trial%2==0 else ('lowmem','original')
            for variant in order:
                run(variant,True)
        for a,b in zip(rows['lowmem'],rows['original']):
            error_stats(a['density'],b['density'])
        med_old = statistics.median(r['wall_s'] for r in rows['original'])
        med_new = statistics.median(r['wall_s'] for r in rows['lowmem'])
        results.append(dict(n=30,t=physical_t,lmax=.05,points=6,repeats=args.repeats,
            rows=rows,original_median_s=med_old,lowmem_median_s=med_new,
            time_change_pct=100*(med_new/med_old-1),
            paired_time_changes_pct=[100*(b['wall_s']/a['wall_s']-1)
                for a,b in zip(rows['original'],rows['lowmem'])]))
        print('TIMING',physical_t,med_old,med_new,flush=True)
    return dict(passed=True,cases=results)


def independent_reference(args, original):
    """Check whether larger H2 differences are error or endpoint roundoff."""
    from scipy.integrate import solve_ivp
    from types import SimpleNamespace
    from gpu_smoke import scipy_reference
    from flow_imb_memory_study.operators import _init_flow_imb_memory_gpu_state
    result = dict(passed=False, cases=[])
    for n in (12,30):
        kwargs = pipeline_kwargs(n,1.,.1,11,n==12)
        initial = _init_flow_imb_memory_gpu_state(n,kwargs['hamiltonian'],kwargs['dl_list'],
                                                  11,0.,1.,torch.device('cuda:0'))
        h2 = initial['H2'].cpu().numpy().astype(np.float64)
        h4 = initial['H4'].cpu().numpy().astype(np.float64)
        ham = SimpleNamespace(H2_spinless=h2,H4_spinless=h4,dis_type='linear')
        kwargs['hamiltonian'] = ham
        old = original.flow_imb_memory_pipeline(**kwargs)
        new = flow_imb_memory_pipeline(**kwargs,rhs_backend='optimized',ode_backend='lowmem')
        if n==12:
            ref = scipy_reference(ham,kwargs['dl_list'],1.)
            rows = {}
            for variant,actual in (('original',old),('lowmem',new)):
                metrics = {key:error_stats(actual[key],ref[key]) for key in ('H0_diag','Hint')}
                metrics.update({key:error_stats(actual['operators'][key],ref[key])
                                for key in ('forward2','forward4','backward2','backward4')})
                rows[variant] = metrics
            result['cases'].append(dict(n=n,reference='SciPy float64 full H/O',errors=rows))
        else:
            ex,no = np.zeros((n,)*4),np.ones((n,)*4)
            for i in range(n):
                for j in range(n):
                    ex[i,i,j,j] = ex[i,j,j,i] = 1.
                no[i,:,i,:] = 0.
                no[:,i,:,i] = 0.
            def c42(a,b):
                return (np.einsum('abcd,df->abcf',a,b,optimize=True)
                    -np.einsum('abcd,ec->abed',a,b,optimize=True)
                    +np.einsum('abcd,bf->afcd',a,b,optimize=True)
                    -np.einsum('abcd,ea->ebcd',a,b,optimize=True))*no
            def rhs(t,y):
                a,b = y[:n*n].reshape(n,n),y[n*n:].reshape((n,)*4)
                ad,bd = np.diag(np.diag(a)),b*ex
                av,bv = a-ad,b-bd
                e2,e4 = ad@av-av@ad,c42(bd,av)-c42(bv,ad)
                return np.concatenate(((e2@a-a@e2).reshape(-1),
                                       (c42(e4,a)-c42(b,e2)).reshape(-1)))
            sol = solve_ivp(rhs,(0.,.1),np.concatenate((h2.reshape(-1),h4.reshape(-1))),
                            method='DOP853',rtol=1e-10,atol=1e-12)
            assert sol.success
            ref = dict(H0_diag=sol.y[:n*n,-1].reshape(n,n),Hint=sol.y[n*n:,-1].reshape((n,)*4))
            rows = {variant:{key:error_stats(actual[key],ref[key]) for key in ref}
                    for variant,actual in (('original',old),('lowmem',new))}
            result['cases'].append(dict(n=n,reference='SciPy float64 H-only',nfe=sol.nfev,errors=rows))
        print('PASS independent larger reference',n,flush=True)
    result['passed'] = True
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--original',type=Path,default=DEFAULT_ORIGINAL)
    parser.add_argument('--mode',choices=('accuracy','timing','reference'),required=True)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--physical-times',type=float,nargs='+',default=[.3,1.,10.])
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    original = load_original(args.original)
    action = {'accuracy':accuracy,'timing':timing,'reference':independent_reference}[args.mode]
    result = action(args,original)
    sources = list((ROOT/'flow_imb_memory_study').glob('*.py'))+[Path(__file__)]
    result['source_sha256'] = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources if not p.name.startswith('._')}
    args.output.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

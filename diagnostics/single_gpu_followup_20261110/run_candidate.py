"""Isolated correctness, interval A/B and full-run worker for new candidates."""
from __future__ import annotations
import argparse, contextlib, gc, hashlib, importlib, json, os, runpy, statistics, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT))
sys.path.insert(0, str(HERE))

def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj, indent=2, default=str)); tmp.replace(path)

@contextlib.contextmanager
def activate(names):
    with contextlib.ExitStack() as stack:
        stats = {}
        parts = names.split('+') if names != 'baseline' else []
        solver = [p for p in parts if p in ('c1','c2','c3')]
        if solver:
            stats['solver'] = stack.enter_context(importlib.import_module('solver_candidates').activate('+'.join(solver)))
        if 'head' in parts:
            stats['head'] = stack.enter_context(importlib.import_module('head_candidate').activate())
        if 'tail' in parts:
            stats['tail'] = stack.enter_context(importlib.import_module('tail_candidate').activate())
        yield stats


def make_state(torch, n, b, direction, seed):
    g = torch.Generator(device='cuda').manual_seed(seed)
    h = torch.randn(n,n,generator=g,device='cuda')*.01
    h = (h+h.T)/2+torch.diag(torch.linspace(-1,1,n,device='cuda'))
    shapes=[(n,)*4,(b,n,n),(b,)+(n,)*4]
    if direction=='backward': shapes += [(b,n,n),(b,)+(n,)*4]
    values=(h,*(torch.randn(s,generator=g,device='cuda')*.001 for s in shapes))
    # Represent a continuous production endpoint: C3 must detect these views.
    flat=torch.cat([v.reshape(-1) for v in values])
    result=[]; offset=0
    for v in values:
        result.append(flat[offset:offset+v.numel()].view_as(v));offset+=v.numel()
    return tuple(result)


def trace_rhs(kernel, ex, no):
    class RHS:
        supports_out=True
        def __init__(self): self.nfe=0;self.trace=[]
        def __call__(self,t,y,out=None): self.nfe+=1;return kernel(y,ex,no,out=out)
        def callback_accept_step(self,t,y,dt):self.trace.append(('accept',float(t),float(dt)))
        def callback_reject_step(self,t,y,dt):self.trace.append(('reject',float(t),float(dt)))
    return RHS()


def solve(torch,L,K,state,direction,ex,no,*,delta=.001,first_step=.001,f0=None):
    rhs=trace_rhs(K.get_kernels('axis_tail_k',direct_out=True)[direction=='backward'],ex,no)
    t=torch.tensor([0.,delta],dtype=torch.float64,device='cuda')
    opts=dict(step_t=t[1:],norm=L.hamiltonian_norm)
    if first_step is not None:opts['first_step']=first_step
    endpoint,md=L.solve_endpoint(rhs,state,t,rtol=1e-6,atol=1e-6,options=opts,
        hamiltonian_only=True,return_metadata=True,initial_f0=f0,
        return_f1=direction=='forward',autonomous=direction=='forward')
    return endpoint,md,rhs


def cpu_bits(torch, values):return [v.detach().cpu().contiguous().view(torch.int32).clone() for v in values]


def validate(args,torch,L,K,helpers):
    rows=[]
    # New code only; stress cancellation/signs through seeded actual RHS inputs.
    for n,b,seeds in ((8,3,(11,23,934)),(36,17,(934,)),(49,49,(934,))):
        for seed in seeds:
            for direction in ('forward','backward'):
                state=make_state(torch,n,b,direction,seed)
                ex,no=helpers(n)
                before=cpu_bits(torch,state)
                outputs=[];stats={}
                for name in ('baseline',args.candidate):
                    with activate(name) as current:
                        endpoint,md,rhs=solve(torch,L,K,state,direction,ex,no)
                        torch.cuda.synchronize()
                        outputs.append(dict(bits=cpu_bits(torch,endpoint),trace=rhs.trace,nfe=rhs.nfe))
                        stats=dict(current)
                    del endpoint,md,rhs;gc.collect();torch.cuda.empty_cache()
                a,bv=outputs
                equal=all(torch.equal(x,y) for x,y in zip(a['bits'],bv['bits']))
                unchanged=all(torch.equal(x,y) for x,y in zip(before,cpu_bits(torch,state)))
                row=dict(n=n,batch=b,seed=seed,direction=direction,bitwise=equal,
                    unchanged=unchanged,nfe=[a['nfe'],bv['nfe']],trace_equal=a['trace']==bv['trace'],stats=stats)
                rows.append(row);dump(args.output,dict(status='validating',rows=rows))
                assert equal and unchanged and row['trace_equal'] and a['nfe']==bv['nfe'],row
                del state,ex,no,before,outputs,a,bv;gc.collect();torch.cuda.empty_cache()
    # Multi-interval rejection chain: force an oversized initial step, assert it rejected.
    for direction in ('forward','backward'):
        state=make_state(torch,8,3,direction,934);ex,no=helpers(8);results=[]
        for name in ('baseline',args.candidate):
            current=state;f0=None;first=.5;traces=[]
            with activate(name):
                for _ in range(3):
                    current,md,rhs=solve(torch,L,K,current,direction,ex,no,delta=.5,first_step=first,f0=f0)
                    traces.append((rhs.nfe,rhs.trace));first=md['last_dt'];f0=md.get('accepted_f1') if direction=='forward' else None
                results.append((cpu_bits(torch,current),traces))
            del current,md,rhs,f0;gc.collect();torch.cuda.empty_cache()
        rejected=any(entry[0]=='reject' for _,trace in results[0][1] for entry in trace)
        assert rejected,'oversized-step validation did not exercise rejection'
        assert results[0][1]==results[1][1]
        assert all(torch.equal(x,y) for x,y in zip(results[0][0],results[1][0]))
        rows.append(dict(kind='rejection_chain',direction=direction,bitwise=True,rejected=True))
        del state,ex,no,results;gc.collect();torch.cuda.empty_cache()
    # Actual pipeline entry, including operator outputs, finite checks and H anchors.
    import numpy as np
    from flow_imb_optimized import flow_imb_memory_pipeline
    pipes=[]
    for name in ('baseline',args.candidate):
        with activate(name):
            pipes.append(flow_imb_memory_pipeline(n=4,hamiltonian=dict(dim=2,dis_type='linear',d=1.,J=1.,delta=.1,seed=42),
                dl_list=np.linspace(0,.008,9),cutoff=0.,t_val=.3,ckpt_step=4,gpu_ids='0',rtol=1e-6,atol=1e-6,
                checkpoint_compression='dense',prefetch=False,adaptive_scheduling=False,check_operator_finite=True,
                diagnostics=True,return_operators=True))
    for key in ('H0_diag','Hint','Density','Imbalance'):
        assert np.array_equal(pipes[0][key],pipes[1][key]),key
    for key in pipes[0]['operators']:
        assert np.array_equal(pipes[0]['operators'][key],pipes[1]['operators'][key]),key
    for key in ('nfe','derivative_cache_hits','steps_evolved'):assert pipes[0][key]==pipes[1][key],key
    dump(args.output,dict(status='passed',candidate=args.candidate,rows=rows,pipeline_bitwise=True))


def benchmark(args,torch,L,K,helpers):
    rows=[];timing={}
    for n,b in ((49,49),(49,17),(36,17),(30,8)):
        for direction in ('forward','backward'):
            state=make_state(torch,n,b,direction,934);ex,no=helpers(n)
            f0=None
            if direction=='forward':
                values=K.get_kernels('axis_tail_k')[0](state,ex,no)
                f0=torch.cat([v.reshape(-1) for v in values]);del values
            samples={name:[] for name in ('baseline',args.candidate)};peaks={};stats={};nfe={}
            for pair in range(15): # first three pairs warmup, then twelve paired samples
                order=['baseline',args.candidate] if pair%2==0 else [args.candidate,'baseline']
                for name in order:
                    with activate(name) as current:
                        torch.cuda.reset_peak_memory_stats();start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        wall=time.perf_counter();start.record()
                        endpoint,md,rhs=solve(torch,L,K,state,direction,ex,no,f0=f0)
                        end.record();end.synchronize();elapsed=time.perf_counter()-wall
                        if pair>=3:samples[name].append(dict(gpu_s=start.elapsed_time(end)/1000,wall_s=elapsed))
                        peaks[name]=max(peaks.get(name,0),torch.cuda.max_memory_allocated())
                        stats[name]=dict(current);nfe[name]=rhs.nfe
                    del endpoint,md,rhs
            ratios=[1-y['wall_s']/x['wall_s'] for x,y in zip(samples['baseline'],samples[args.candidate])]
            median=statistics.median(ratios);mad=statistics.median(abs(x-median) for x in ratios)
            row=dict(n=n,batch=b,direction=direction,samples=samples,median_reduction=median,mad=mad,peaks=peaks,nfe=nfe,stats=stats)
            assert nfe['baseline']==nfe[args.candidate],row
            rows.append(row);dump(args.output,dict(status='benchmarking',rows=rows))
            if n==49 and b==49:timing[direction]=dict(reduction=median,mad=mad)
            del state,ex,no,f0;gc.collect();torch.cuda.empty_cache()
    weighted=.31*timing['forward']['reduction']+.69*timing['backward']['reduction']
    dump(args.output,dict(status='passed',candidate=args.candidate,rows=rows,weighted_reduction=weighted,
        provisional_promote=weighted>=.01 and all(t['reduction']>3*t['mad'] for t in timing.values())))


def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--mode',choices=('validate','benchmark','full'),required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    import torch
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    from flow_imb_optimized import ode_lowmem as L,rhs_kernels as K
    from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch
    def helpers(n):return _ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')
    try:
        with torch.no_grad():
            if args.mode=='validate':validate(args,torch,L,K,helpers)
            elif args.mode=='benchmark':benchmark(args,torch,L,K,helpers)
            else:
                with activate(args.candidate):
                    sys.argv=[str(ROOT/'diagnostics/n_sweep_20261107/run_n_sweep.py'),'--worker','--n','49','--case-dir',str(args.output)]
                    runpy.run_path(sys.argv[0],run_name='__main__')
    except Exception:
        dump(args.output if args.mode!='full' else args.output/'experiment_failure.json',dict(status='failed',candidate=args.candidate,traceback=traceback.format_exc()))
        raise
if __name__=='__main__':main()

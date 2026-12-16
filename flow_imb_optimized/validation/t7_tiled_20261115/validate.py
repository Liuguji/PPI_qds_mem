"""Numerical, ownership and paired timings through the production t7 dispatch."""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

p=argparse.ArgumentParser()
p.add_argument('--source',required=True)
p.add_argument('--output',required=True)
args=p.parse_args()
sys.path.insert(0,args.source)
import torch
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized import ode_lowmem
from flow_imb_optimized.kernels import triton_tail as tail
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False


@contextmanager
def mode(legacy):
    old=os.environ.get('QDS_T7_LEGACY')
    os.environ['QDS_T7_LEGACY']='1' if legacy else '0'
    try: yield
    finally:
        if old is None: os.environ.pop('QDS_T7_LEGACY',None)
        else: os.environ['QDS_T7_LEGACY']=old


def inputs(n,b,seed=934,strong=False):
    torch.manual_seed(seed)
    h2=torch.randn(n,n,device='cuda')*(.2 if strong else .01)
    h2=(h2+h2.T)/2+torch.diag(torch.linspace(-1,1,n,device='cuda'))
    h4=torch.randn((n,)*4,device='cuda')*(.01 if strong else .001)
    state=(h2,h4,torch.randn(b,n,n,device='cuda')*.01,
           torch.randn((b,)+(n,)*4,device='cuda')*.001,
           torch.randn(b,n,n,device='cuda')*.001,
           torch.randn((b,)+(n,)*4,device='cuda')*.0001)
    return state,_ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')


def compare(a,b):
    if isinstance(a,torch.Tensor): a,b=(a,),(b,)
    result=[]
    for x,y in zip(a,b):
        xf,yf=x.reshape(-1),y.reshape(-1)
        error=diff_sq=ref_sq=0.
        equal=True
        # The two full six-component endpoints already consume several GiB.
        # Bound comparison temporaries instead of allocating a full isclose mask.
        for start in range(0,xf.numel(),1<<20):
            xx,yy=xf[start:start+(1<<20)],yf[start:start+(1<<20)]
            assert bool(torch.isfinite(xx).all() and torch.isfinite(yy).all())
            delta=xx.double()-yy.double()
            error=max(error,delta.abs().max().item())
            diff_sq+=delta.square().sum().item()
            ref_sq+=yy.double().square().sum().item()
            equal=equal and torch.equal(xx,yy)
            torch.testing.assert_close(xx,yy,atol=2e-7,rtol=3e-5)
        rel=(diff_sq/ref_sq)**.5 if ref_sq else 0.
        result.append(dict(max_abs=error,relative_l2=rel,bitwise_equal=equal))
    return result


def paired(fn,reps):
    for _ in range(2):
        for legacy in (True,False):
            with mode(legacy): fn()
    torch.cuda.synchronize()
    rows=[]
    for i in range(reps):
        row={}
        for legacy in ((True,False) if i%2==0 else (False,True)):
            with mode(legacy):
                torch.cuda.reset_peak_memory_stats()
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record(); value=fn(); end.record(); end.synchronize()
                row['legacy' if legacy else 'optimized']=dict(
                    ms=begin.elapsed_time(end),allocated_peak=torch.cuda.max_memory_allocated())
                del value
        rows.append(row)
    med={name:statistics.median(row[name]['ms'] for row in rows) for name in ('legacy','optimized')}
    return dict(samples=rows,median_ms=med,speedup=med['legacy']/med['optimized'])


def run_leaf_checks():
    checks=[]
    for n,b in [(33,2),(36,2),(49,2),(65,1),(80,1)]:
        for seed in (934,1701):
            state,ex,no=inputs(n,b,seed)
            w=torch.randn(n,n,device='cuda')*.01
            base=state[3].clone()
            for mask in (True,False):
                outputs=[]
                for legacy in (True,False):
                    out=base.clone()
                    with mode(legacy):
                        assert tail._use_tiled_t7(out)==(not legacy)
                        if legacy:
                            tail._launch_raw(state[3],w,out,no,fix_o=n*n,fix_out=n*n,
                                o_p_stride=n**3,out_row_stride=n**3,alpha=1.,apply_mask=mask,
                                block_cd=64,num_warps=4)
                        else: tail._launch_t7_tiled(state[3],w,out,no,mask)
                    outputs.append(out)
                ref=base+torch.einsum('spbcd,ap->sabcd',state[3],w)
                if mask: ref*=no.reshape(1,n,n,n,n)
                checks.append(dict(n=n,batch=b,seed=seed,mask=mask,
                    versus_legacy=compare(outputs[1],outputs[0]),versus_einsum=compare(outputs[1],ref)))
            del state,ex,no,w,base,out,outputs,ref
            gc.collect();torch.cuda.empty_cache()
    return checks


def run_large():
    state,ex,no=inputs(49,49)
    eta2,eta4,_,_=kernels.h_optimized(state[0],state[1],ex,no)
    out=torch.empty_like(state[3])
    def operator():return kernels.operator_axis_tail_k(eta2,eta4,state[2],state[3],no,out=out)
    values=[]
    for legacy in (True,False):
        with mode(legacy): values.append(tuple(v.clone() for v in operator()))
    operator_compare=compare(values[1],values[0]); del values
    operator_time=paired(operator,12)
    del out,eta2,eta4,operator
    gc.collect();torch.cuda.empty_cache()
    dest=tuple(torch.empty_like(v) for v in state)
    def rhs():return kernels.backward_axis_tail_k(state,ex,no,out=dest)
    values=[]
    for legacy in (True,False):
        with mode(legacy): values.append(tuple(v.clone() for v in rhs()))
    rhs_compare=compare(values[1],values[0]); del values
    rhs_time=paired(rhs,12)
    return dict(operator_comparison=operator_compare,operator_timing=operator_time,
                rhs_comparison=rhs_compare,rhs_timing=rhs_time)


class RHS:
    supports_out=True
    def __init__(self,state,ex,no):
        self.ex,self.no=ex,no
        self.reset()
    def reset(self):
        self.nfe=self.accepted=self.rejected=0
    def __call__(self,t,state,out=None):
        self.nfe+=1
        return kernels.backward_axis_tail_k(state,self.ex,self.no,out=out)
    def callback_accept_step(self,t,y,dt): self.accepted+=1
    def callback_reject_step(self,t,y,dt): self.rejected+=1
    def counts(self):return dict(nfe=self.nfe,accepted=self.accepted,rejected=self.rejected)


def run_endpoint(n,b,delta,step,reps,strong=False):
    state,ex,no=inputs(n,b,strong=strong)
    rhs=RHS(state,ex,no)
    times=torch.tensor([0.,delta],dtype=torch.float64,device='cuda')
    config=OptimizationOptions()
    def solve():
        rhs.reset()
        return ode_lowmem.solve_endpoint(rhs,state,times,rtol=1e-6,atol=1e-8,
            options={'first_step':step,'max_step':step,'step_t':times[1:],
                     'norm':ode_lowmem.hamiltonian_norm},
            hamiltonian_only=True,optimizations=config)
    values=[];counts=[]
    for legacy in (True,False):
        with mode(legacy): values.append(tuple(v.clone() for v in solve()))
        counts.append(rhs.counts())
    assert counts[0]==counts[1],counts
    if strong: assert counts[0]['rejected']>0,counts
    comparison=compare(values[1],values[0]);del values
    timing=paired(solve,reps) if reps else None
    return dict(n=n,batch=b,delta=delta,first_step=step,counts=counts,
                comparison=comparison,timing=timing)


result=dict(gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
            source_sha256=hashlib.sha256((Path(args.source)/'flow_imb_optimized/kernels/triton_tail.py').read_bytes()).hexdigest())
result['leaf_checks']=run_leaf_checks()
Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
print('Leaf checks passed',len(result['leaf_checks']),flush=True)
result['production_shape']=run_large()
Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
print('Production shape passed',result['production_shape']['rhs_timing']['median_ms'],flush=True)
gc.collect();torch.cuda.empty_cache()
result['endpoint']=run_endpoint(49,8,.002,.001,4)
Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
print('Endpoint passed',result['endpoint']['counts'],flush=True)
gc.collect();torch.cuda.empty_cache()
result['rejection_case']=run_endpoint(33,1,.2,.2,0,strong=True)
print('Rejection case passed',result['rejection_case']['counts'],flush=True)
result['status']='passed'
Path(args.output).write_text(json.dumps(result,indent=2)+'\n')

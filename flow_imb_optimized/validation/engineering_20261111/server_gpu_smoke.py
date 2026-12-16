"""Explicit GPU integration checks for the engineering package, not a benchmark."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
sys.path.insert(0,str(args.root))
from flow_imb_optimized import OptimizationOptions,flow_imb_memory_pipeline
from flow_imb_optimized import ode_lowmem as L,rhs_kernels as K
from flow_imb_optimized.torch_flow import _ex_helper_torch,_no_helper_torch

def main():
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 report=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,intervals=[])
 n,b=49,17
 for backward in (False,True):
  g=torch.Generator(device='cuda').manual_seed(934)
  h=torch.randn(n,n,generator=g,device='cuda')*.01
  h=(h+h.T)/2+torch.diag(torch.linspace(-1,1,n,device='cuda'))
  shapes=[(n,)*4,(b,n,n),(b,)+(n,)*4]
  if backward:shapes += [(b,n,n),(b,)+(n,)*4]
  state=(h,*(torch.randn(s,generator=g,device='cuda')*.001 for s in shapes))
  ex,no=_ex_helper_torch(n,'cuda'),_no_helper_torch(n,'cuda')
  kernel=K.get_kernels('axis_tail_k')[int(backward)]
  outputs=[];calls=[]
  for enabled in (False,True):
   history=[]
   def rhs(t,y,out=None):
    history.append(out is not None)
    return kernel(y,ex,no,out=out)
   rhs.supports_out=True
   t=torch.tensor([0.,.001],device='cuda',dtype=torch.float64)
   endpoint=L.solve_endpoint(rhs,state,t,rtol=1e-6,atol=1e-6,
    options=dict(step_t=t[1:],first_step=.001,norm=L.hamiltonian_norm),
    hamiltonian_only=True,optimizations=OptimizationOptions(rhs_out=enabled))
   torch.cuda.synchronize();outputs.append(endpoint);calls.append(history)
  equal=all(torch.equal(x.contiguous().view(torch.int32),y.contiguous().view(torch.int32)) for x,y in zip(*outputs))
  assert equal and len(calls[0])==len(calls[1])
  assert not any(calls[0]) and all(calls[1]),calls
  report['intervals'].append(dict(direction='backward' if backward else 'forward',n=n,batch=b,all_components_bitwise=True,nfe=len(calls[1]),initial_and_stage_out=True))
  del state,h,outputs,endpoint,ex,no;torch.cuda.empty_cache()
 pipes=[]
 for enabled in (False,True):
  pipes.append(flow_imb_memory_pipeline(n=4,hamiltonian=dict(dim=2,dis_type='linear',d=1.,J=1.,delta=.1,seed=42),
   dl_list=np.linspace(0,.008,9),cutoff=0.,t_val=.3,ckpt_step=4,gpu_ids='0',rtol=1e-6,atol=1e-6,
   checkpoint_compression='dense',prefetch=False,adaptive_scheduling=False,check_operator_finite=True,
   diagnostics=True,return_operators=True,optimizations=OptimizationOptions(rhs_out=enabled)))
 for key in ('H0_diag','Hint','Density','Imbalance'):
  assert np.array_equal(pipes[0][key],pipes[1][key]),key
 for key in pipes[0]['operators']:assert np.array_equal(pipes[0]['operators'][key],pipes[1]['operators'][key]),key
 for key in ('nfe','derivative_cache_hits','steps_evolved'):assert pipes[0][key]==pipes[1][key],key
 report.update(status='passed',pipeline=dict(n=4,all_reported_arrays_equal=True,all_operator_components_equal=True,nfe=pipes[1]['nfe'],cache_hits=pipes[1]['derivative_cache_hits']))
 args.output.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':
 with torch.no_grad():main()

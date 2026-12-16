"""Finite candidate screen; keeps precision and output ownership fixed."""
import argparse
import json
from pathlib import Path
import statistics
import sys

p=argparse.ArgumentParser()
p.add_argument('--source',required=True)
p.add_argument('--batch',type=int,default=8)
p.add_argument('--output',required=True)
args=p.parse_args()
sys.path.insert(0,args.source)
import torch
from flow_imb_optimized.kernels.triton_tail import _launch_raw
from flow_imb_optimized.torch_flow import _no_helper_torch
import candidates

torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.manual_seed(934)
n,b=49,args.batch
o4=torch.randn((b,n,n,n,n),device='cuda')*.001
w=torch.randn((n,n),device='cuda')*.001
base=torch.randn_like(o4)*.001
out=base.clone()
no=_no_helper_torch(n,'cuda')
reference=(base+torch.einsum('spbcd,ap->sabcd',o4,w))*no.reshape(1,n,n,n,n)

def legacy():
    _launch_raw(o4,w,out,no,fix_o=n*n,fix_out=n*n,o_p_stride=n**3,
                out_row_stride=n**3,alpha=1.,apply_mask=True,block_cd=64,num_warps=4)

def measure(fn):
    out.copy_(base)
    compiled=fn()
    error=(out-reference).abs().max().item()
    rel=((out-reference).norm()/reference.norm()).item()
    if error>3e-7 or rel>3e-5: raise RuntimeError(f'{error=}, {rel=}')
    for _ in range(2):
        out.copy_(base); fn()
    samples=[]
    for _ in range(7):
        out.copy_(base)
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(); fn(); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end))
    result=dict(median_ms=statistics.median(samples),samples_ms=samples,max_abs=error,relative_l2=rel)
    if compiled is not None:
        result['compiled']=dict(registers=compiled.n_regs,spills=compiled.n_spills,
                                shared=compiled.metadata.shared,
                                ptx_local_mentions=compiled.asm['ptx'].count('.local'))
    return result

results=[]
for name,fn in [('legacy',legacy),('blas',lambda:candidates.blas(o4,w,out,no))]:
    result=dict(kind=name,**measure(fn)); results.append(result); print(json.dumps(result),flush=True)
for kind,configs in [
 ('tiled',[(16,64,16,4),(16,128,16,4),(16,64,32,4),(16,128,32,4),(32,64,16,4),(32,128,16,4)]),
 ('streamed',[(4,128,0,4),(8,128,0,4),(4,256,0,4),(8,64,0,4),(4,128,0,2),(8,128,0,2)])]:
    for config in configs:
        try:
            result=dict(kind=kind,config=config,**measure(lambda:candidates.launch(kind,o4,w,out,no,config)))
        except Exception as exc:
            result=dict(kind=kind,config=config,error=str(exc))
        results.append(result); print(json.dumps(result),flush=True)
Path(args.output).write_text(json.dumps(dict(n=n,batch=b,torch_version=torch.__version__,
    gpu=torch.cuda.get_device_name(),results=results),indent=2)+'\n')

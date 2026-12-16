import sys,ctypes,subprocess,tempfile,statistics,json
from pathlib import Path
import torch
torch.backends.cuda.matmul.allow_tf32=False
torch.manual_seed(3104)
torch.set_num_threads(1)
sys.path.insert(0,str(Path('base').resolve()))
from flow_imb_optimized import rhs_kernels as rhs
def build():
    with tempfile.TemporaryDirectory() as path:
        lib=path+'/head.so'
        subprocess.run(['nvcc','-O3','-std=c++17','-arch=sm_80','-Xcompiler=-fPIC','--shared','head.cu','-o',lib],check=True)
        fn=ctypes.CDLL(lib).head
    fn.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*6
    fn.restype=ctypes.c_int
    return fn
fn=build()
def run(idx,a,b,d):
    n=49
    t2=torch.einsum('sbf,abcd->safcd',b,a)
    assert t2.permute(0,2,1,3,4).is_contiguous()
    t3=torch.mm(b.view(-1,n),a.view(n,-1)) if idx%2 else None
    assert fn(idx,b.size(0)*n*n,a.data_ptr(),b.data_ptr(),t2.data_ptr(),t3.data_ptr() if t3 is not None else None,d.data_ptr(),torch.cuda.current_stream().cuda_stream)==0
    if t3 is None:
        dest=d.view(-1,n**3)
        torch.addmm(dest,b.view(-1,n),a.view(n,-1),beta=1,alpha=-1,out=dest)
@torch.no_grad()
def shape(batch,offset):
    n=49
    def rand(count,shift):
        return torch.randn(count+shift,device='cuda')[shift:]
    a=rand(n**4,offset).view((n,)*4)
    b=rand(batch*n*n,offset).view(batch,n,n)
    d=rand(batch*n**4,batch*n*n+offset).view(batch,n,n,n,n)
    ref=torch.empty_like(d)
    def refop(dst): rhs.head_terms(a,b,batch,n,out=dst)
    refop(ref)
    stats={'legacy':[]}
    fns={'legacy':refop}
    for i in range(6):
        run(i,a,b,d)
        if torch.equal(d.view(torch.int32),ref.view(torch.int32)):
            stats[str(i)]=[]
            fns[str(i)]=lambda d,i=i:run(i,a,b,d)
        else: print('mismatch',i,(d-ref).abs().max().item(),(d!=ref).sum().item(),flush=True)
    events=[]
    for fn1 in fns.values():
        for _ in range(4):fn1(d)
    for rep in range(8):
        for name in list(stats)[::(1 if rep%2 else -1)]:
            start,end=[torch.cuda.Event(enable_timing=True) for i in (1,2)]
            start.record()
            for j in range(5): fns[name](d)
            end.record()
            events.append((name,start,end))
    torch.cuda.synchronize()
    for k,s,e in events:stats[k].append(s.elapsed_time(e)/5)
    print(batch,offset,{k:round(statistics.median(v),4) for k,v in stats.items()},flush=True)
    return dict(batch=batch,offset=offset,costs=stats)
results=[shape(b,offset) for b in (13,12,11) for offset in (0,1)]
print(rhs.head_middle.used_shapes())
Path('head_screen.json').write_text(json.dumps(results,indent=2))

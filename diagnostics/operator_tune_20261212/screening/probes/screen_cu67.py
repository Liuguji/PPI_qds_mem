"""Compare native T6/T7 to original IEEE Triton kernel; only time bitwise matches."""
import argparse, json, statistics, sys
from pathlib import Path
import torch

import ctypes, os, tempfile, subprocess


def build():
    nvcc=os.getenv('NVCC','nvcc')
    arch='%d%d'%torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'cu67.so'
        subprocess.run([nvcc,'-O3','-std=c++17',f'-arch=sm_{arch}','-Xcompiler=-fPIC',
                        '--shared',str(Path(__file__).with_name('cu67.cu')),'-o',str(lib)],check=True)
        f=ctypes.CDLL(str(lib)).run
    f.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*4
    f.restype=ctypes.c_int
    return f


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--output',type=Path,default=Path('screen_cu67.json'))
    p.add_argument('--shapes',nargs='+',default=['49:13'])
    p.add_argument('--modes',nargs='+',type=int,default=[])
    p.add_argument('--repeat',type=int,default=5)
    p.add_argument('--aligned',action='store_true',help='Remove simulated O2 prefix.')
    p.add_argument('--sweep',action='store_true')
    args=p.parse_args()
    sys.path.insert(0,str(args.source.resolve()))
    from flow_imb_optimized.kernels import triton_tail as tt
    torch.set_num_threads(1)
    torch.manual_seed(1212)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cuda'
    from flow_imb_optimized.torch_flow import _no_helper_torch
    out=[]
    run=build()
    def shape(n,b,t7):
        assert n==49
        start=0 if args.aligned else b*n*n
        def x(): return torch.randn(b*n**4+start,device=device)[start:].view(b,n,n,n,n)
        o4,seed,ref,test=x(),x(),x(),x()
        eta=torch.randn(n,n,device=device)
        no=_no_helper_torch(n, device)
        def legacy(dst):
            fix,row=(n*n,n**3) if t7 else (n**3,n*n)
            tt._launch_raw(o4,eta if t7 else eta.T.contiguous(),dst,no,fix_o=fix,fix_out=fix,o_p_stride=row,
                           out_row_stride=row,alpha=1.0 if t7 else -1.0,apply_mask=t7,
                           block_cd=64,num_warps=4)
        def native(dst,mode):
            err=run(mode,int(t7),b,o4.data_ptr(),eta.data_ptr(),dst.data_ptr(),torch.cuda.current_stream().cuda_stream)
            if err: raise RuntimeError(f'cuda launch error {err}')
        ref.copy_(seed)
        legacy(ref)
        candidates={'legacy':legacy}
        term=7 if t7 else 6
        records={'legacy':dict(shape=[n,b],term=term,cfg='legacy',exact=True)}
        configs={'cu'+str(i):lambda dst,i=i:native(dst,i) for i in (args.modes or range(8 if args.sweep else 4))}
        if t7 and hasattr(tt,'_t7_launch'):
            configs['flat']=lambda dst:tt._t7_launch(o4,eta,dst,no,16,4,1,1,0)
        for mode,fn in configs.items():
            test.copy_(seed)
            fn(test)
            same=torch.equal(test.view(torch.int32),ref.view(torch.int32))
            md=dict(shape=[n,b],term=term,cfg=mode,exact=same)
            if not same:
                md.update(max_abs=float((test-ref).abs().max()), count=int((test.view(torch.int32)!=ref.view(torch.int32)).sum()))
                print('mismatch',md,flush=True)
            records[mode]=md
            if same:
                candidates[mode]=fn
        samples={kind:[] for kind in candidates}
        for fn in candidates.values():
            for _ in range(3): fn(test)
        torch.cuda.synchronize()
        pairs=[]
        for i in range(args.repeat):
            for name in list(candidates)[::(1 if i%2==0 else -1)]:
                a,z=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(3): candidates[name](test)
                z.record()
                pairs.append((name,a,z))
        torch.cuda.synchronize()
        for name,a,z in pairs: samples[name].append(a.elapsed_time(z)/3.)
        for kind,ms in samples.items():
            records[kind].update(median_ms=statistics.median(ms),samples=ms)
        print(n,b,'T'+str(term),[(k,round(statistics.median(ms),4)) for k,ms in samples.items()],flush=True)
        out.extend(records.values())
        args.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                                          aligned=args.aligned,records=out),indent=2)+'\n')
    for spec in args.shapes:
        for t7 in (False, True): shape(*map(int,spec.split(':')),t7)
if __name__=='__main__':
    with torch.no_grad(): main()

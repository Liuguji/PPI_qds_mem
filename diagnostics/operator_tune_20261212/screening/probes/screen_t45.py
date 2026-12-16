"""Run n=49 O4/eta2 t5 and t4+t5 in isolation with real flat RK offsets."""
import argparse, json, statistics
from pathlib import Path
import torch
import t45


@torch.no_grad()
def shape(args,n,b,save):
    def rand4():
        off = 0 if args.aligned else b*n*n
        return torch.randn(off+b*n**4,device='cuda')[off:].view(-1,n,n)
    x,seed,ref,test = [rand4() for _ in range(4)]
    w = torch.randn(n,n,device='cuda')
    def t4(dst,weight):
        mat = dst.view(-1,n)
        torch.addmm(mat,x.view(-1,n),weight,beta=1,alpha=-1,out=mat)
    def t5(dst,weight):
        torch.baddbmm(dst,weight.expand(x.shape[0],-1,-1),x,beta=1,alpha=1,out=dst)
    def legacy(dst):
        if pair:
            t4(dst,w)
        t5(dst,w)
    def blasT(dst):
        # Include the transpose, and reuse eta2.T in case t4 and t5 both win.
        weight = w.T.contiguous().T
        if pair:
            t4(dst,weight)
        t5(dst,weight)
    configs = [(64,64,4),(64,64,8)]
    if args.sweep:
        configs.extend([(32,64,4),(64,32,4),(32,32,2),(32,32,1)])
    for term in args.terms:
        pair = term == 't45'
        ref.copy_(seed)
        legacy(ref)
        fns = {'legacy':legacy,'blasT':blasT}
        if args.backend in ('triton','all'):
            for cfg in configs:
                fns['triton_'+'_'.join(map(str,cfg))] = lambda d,cfg=cfg:t45.launch(x,w,d,pair,*cfg)
        if args.backend in ('cuda','all'):
            import cu45
            fns.update(cu45.candidates(x,w,pair,args.sweep))
        valid,records = {},{}
        for name,fn in fns.items():
            rec = records[name] = dict(shape=[n,b],term=term,cfg=name,offset=test.storage_offset())
            try:
                test.copy_(seed)
                kernel = fn(test)
                rec.update(exact=torch.equal(ref.view(torch.int32),test.view(torch.int32)))
                if kernel is not None:
                    rec.update(regs=kernel.n_regs,spills=kernel.n_spills)
                if rec['exact']:
                    valid[name]=fn
                else:
                    rec.update(count=int((test.view(torch.int32)!=ref.view(torch.int32)).sum()),
                               max_abs=float((test-ref).abs().max()))
                    print('mismatch',rec,flush=True)
            except Exception as exc:
                rec['error']=str(exc)
                print('failed',rec,flush=True)
        for fn in valid.values():
            for _ in range(3):
                fn(test)
        torch.cuda.synchronize()
        events=[]
        samples={name:[] for name in valid}
        for i in range(args.repeat):
            for name in list(valid)[::(1 if i%2==0 else -1)]:
                a,z = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(args.inner):
                    valid[name](test)
                z.record()
                events.append((name,a,z))
        torch.cuda.synchronize()
        for name,a,z in events:
            samples[name].append(a.elapsed_time(z)/args.inner)
        for name,ms in samples.items():
            records[name].update(median_ms=statistics.median(ms),samples=ms)
        print(n,b,term,[(name,round(statistics.median(ms),4)) for name,ms in samples.items()],flush=True)
        save(list(records.values()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('screen_t45.json'))
    p.add_argument('--shapes',nargs='+',default=['49:13','49:12','49:11'])
    p.add_argument('--terms',nargs='+',choices=['t5','t45'],default=['t5','t45'])
    p.add_argument('--backend',choices=['triton','cuda','all','blas'],default='triton')
    p.add_argument('--repeat',type=int,default=8)
    p.add_argument('--inner',type=int,default=3)
    p.add_argument('--sweep',action='store_true')
    p.add_argument('--aligned',action='store_true')
    args=p.parse_args()
    torch.manual_seed(1212)
    torch.backends.cuda.matmul.allow_tf32=False
    out=[]
    def save(rows):
        out.extend(rows)
        args.output.write_text(json.dumps(dict(device=torch.cuda.get_device_name(),
            torch=str(torch.__version__), records=out),indent=2)+'\n')
    for spec in args.shapes:
        shape(args,*map(int,spec.split(':')),save)


if __name__=='__main__':
    main()

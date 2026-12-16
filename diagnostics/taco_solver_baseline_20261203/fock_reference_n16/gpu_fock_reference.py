"""CUDA-only numerical reference; host computes only fermion indices/signs."""
from itertools import combinations
import torch


def initial_model(n,delta=.1):
    device=torch.device('cuda:0')
    side=round(n**.5)
    assert side*side==n
    sites=torch.arange(n,device=device)
    h2=torch.diag(sites.to(torch.float32))
    h4=torch.zeros((n,)*4,device=device,dtype=torch.float32)
    for stride in (1,side):
        src=sites[:n-stride]
        if stride==1:src=src[src%side!=side-1]
        dst=src+stride
        h2[src,dst]=h2[dst,src]=1.
        h4[src,src,dst,dst]+=delta*.5
        h4[dst,dst,src,src]+=delta*.5
    return h2,h4


def pair_interaction(h4):
    n=h4.shape[0]
    pairs=list(combinations(range(n),2))
    p=torch.tensor(pairs,device=h4.device,dtype=torch.long)
    a,c=p[:,0,None],p[:,1,None]
    b,d=p[None,:,0],p[None,:,1]
    return pairs,h4[a,b,c,d]-h4[c,b,a,d]-h4[a,d,c,b]+h4[c,d,a,b]


def two_particle_matrix(h2,h4):
    h2,h4=h2.double(),h4.double()
    pairs,v=pair_interaction(h4)
    p=torch.tensor(pairs,device=h2.device,dtype=torch.long)
    a,c=p[:,0,None],p[:,1,None]
    b,d=p[None,:,0],p[None,:,1]
    return v+h2[a,b]*(c==d)-h2[a,d]*(c==b)-h2[c,b]*(a==d)+h2[c,d]*(a==b)


def apply_indices(state,operations):
    sign=1
    for site,create in operations:
        if ((state>>site)&1)==create:return None,0
        if (state&((1<<site)-1)).bit_count()%2:sign=-sign
        state^=1<<site
    return state,sign


def sector_matrix(h2,h4,particles):
    n=len(h2);device=h2.device
    assert device.type=='cuda' and h4.device.type=='cuda'
    basis=[sum(1<<i for i in occ) for occ in combinations(range(n),particles)]
    lookup={s:i for i,s in enumerate(basis)}
    pairs,v=pair_interaction(h4.double())
    r=[];c=[];a_idx=[];b_idx=[];signs=[]
    r4=[];c4=[];p_idx=[];q_idx=[];signs4=[]
    for column,state in enumerate(basis):
        for b in range(n):
            if not(state>>b)&1:continue
            for a in range(n):
                dest,sign=apply_indices(state,[(b,False),(a,True)])
                if sign:r.append(lookup[dest]);c.append(column);a_idx.append(a);b_idx.append(b);signs.append(sign)
        for q,(b,d) in enumerate(pairs):
            if not((state>>b)&1 and (state>>d)&1):continue
            for p,(a,cc) in enumerate(pairs):
                dest,sign=apply_indices(state,[(b,False),(d,False),(cc,True),(a,True)])
                if sign:r4.append(lookup[dest]);c4.append(column);p_idx.append(p);q_idx.append(q);signs4.append(sign)
    index=lambda values:torch.tensor(values,device=device,dtype=torch.long)
    matrix=torch.zeros((len(basis),)*2,device=device,dtype=torch.float64)
    matrix.index_put_((index(r),index(c)),h2.double()[index(a_idx),index(b_idx)]*index(signs),accumulate=True)
    matrix.index_put_((index(r4),index(c4)),v[index(p_idx),index(q_idx)]*index(signs4),accumulate=True)
    return basis,matrix


def exact_dynamics(h2,h4,times):
    n=len(h2);device=h2.device
    assert device.type=='cuda'
    basis,matrix=sector_matrix(h2,h4,(n+1)//2)
    values,vectors=torch.linalg.eigh(matrix)
    initial=sum(1<<i for i in range(0,n,2));location=basis.index(initial)
    amplitudes=vectors.T[:,location]
    ts=torch.as_tensor(times,device=device,dtype=torch.float64)
    psi=(vectors.to(torch.complex128)@(amplitudes[:,None]*torch.exp(-1j*values[:,None]*ts[None,:]))).T
    occupation=torch.tensor([[(s>>i)&1 for i in range(n)] for s in basis],device=device,dtype=torch.float64)
    density=psi.abs().square()@occupation
    weights=2/n*(-1.)**torch.arange(n,device=device,dtype=torch.float64)
    imbalance=density@weights
    return dict(density=density.cpu().numpy(),imbalance=imbalance.cpu().numpy(),
        eigenvalues=values.cpu().numpy(),norm_error=float((psi.abs().square().sum(dim=1)-1).abs().max()),
        particle_sum_error=float((density.sum(dim=1)-(n+1)//2).abs().max()),dimension=len(basis),
        hamiltonian_hermiticity=float((matrix-matrix.T).abs().max()))


def verify_mapping():
    checks={}
    for n in (4,9):
        h2,h4=initial_model(n,0.)
        times=torch.arange(11,device='cuda:0',dtype=torch.float64)
        many=exact_dynamics(h2,h4,times)
        e,v=torch.linalg.eigh(h2.double())
        values=[]
        for t in times:
            u=(v.to(torch.complex128)*torch.exp(-1j*e*t))@v.T.to(torch.complex128)
            values.append(u[:,::2].abs().square().sum(dim=1))
        expected=torch.stack(values)
        actual=torch.tensor(many['density'],device='cuda:0')
        error=float((actual-expected).abs().max())
        assert error<1e-12
        checks[f'cuda_free_ED_vs_single_particle_n{n}']=error
    h2,h4=initial_model(4)
    _,slow=sector_matrix(h2,h4,2)
    fast=two_particle_matrix(h2,h4)
    checks['cuda_two_particle_pair_lift_vs_bit_indices']=float((slow-fast).abs().max())
    assert checks['cuda_two_particle_pair_lift_vs_bit_indices']<1e-12
    return checks

"""Experimental n mod 16 == 1 t4,t5 contractions. Call only for contiguous FP32."""
import torch
import triton
import triton.language as tl


@triton.jit
def _product(A,B,base_a,base_b,r,c,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    acc = tl.zeros((BM,BN),tl.float32)
    for k0 in tl.static_range(0,N-1,16):
        k = k0 + tl.arange(0,16)
        left = tl.load(A+base_a+r[:,None]*N+k[None,:],r[:,None]<N,0.)
        right = tl.load(B+base_b+k[:,None]*N+c[None,:],c[None,:]<N,0.)
        acc = tl.dot(left,right,acc,input_precision='ieee')
    x = tl.load(A+base_a+r*N+N-1,r<N,0.)
    y = tl.load(B+base_b+(N-1)*N+c,c<N,0.)
    return tl.fma(tl.broadcast_to(x[:,None],(BM,BN)),
                  tl.broadcast_to(y[None,:],(BM,BN)),acc)


@triton.jit
def _t45(X,W,D,N:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,PAIR:tl.constexpr):
    base = tl.program_id(0) * N*N
    r = tl.program_id(1)*BM + tl.arange(0,BM)
    c = tl.program_id(2)*BN + tl.arange(0,BN)
    p = D + base + r[:,None]*N + c[None,:]
    valid = (r[:,None]<N)&(c[None,:]<N)
    val = tl.load(p,valid,0.)
    if PAIR:
        val = val - _product(X,W,base,0,r,c,N,BM,BN)
    val = val + _product(W,X,0,base,r,c,N,BM,BN)
    tl.store(p,val,valid)


def launch(x,w,d,pair=False,bm=64,bn=64,warps=4):
    n = w.shape[0]
    assert n%16==1 and x.numel()<2**31
    grid = (x.numel()//(n*n),triton.cdiv(n,bm),triton.cdiv(n,bn))
    return _t45[grid](x,w,d,n,bm,bn,pair,num_warps=warps,num_stages=1)

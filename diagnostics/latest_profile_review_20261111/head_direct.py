"""Experimental t1/t2 contraction directly into the accumulator; no fallback."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _head_direct(E, O, D, N: tl.constexpr, B: tl.constexpr,
                 KIND: tl.constexpr, PAD: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    fixed = tl.program_id(1).to(tl.int64)
    a, other = fixed // N, fixed % N
    s, j = m // N, m % N
    p = tl.arange(0, PAD).to(tl.int64)
    d = tl.program_id(2).to(tl.int64) * BN + tl.arange(0, BN)
    if KIND == 1:
        left_off = s[:, None]*N*N + j[:, None]*N + p[None, :]
        right_off = a*N*N*N + other*N*N + p[:, None]*N + d[None, :]
        out_off = s[:, None]*N**4 + a*N**3 + other*N*N + j[:, None]*N + d[None, :]
    else:
        left_off = s[:, None]*N*N + p[None, :]*N + j[:, None]
        right_off = a*N**3 + p[:, None]*N*N + other*N + d[None, :]
        out_off = s[:, None]*N**4 + a*N**3 + j[:, None]*N*N + other*N + d[None, :]
    left = tl.load(O+left_off, (m[:, None]<B*N)&(p[None, :]<N), 0)
    right = tl.load(E+right_off, (p[:, None]<N)&(d[None, :]<N), 0)
    acc = tl.dot(left, right, input_precision='ieee')
    mask = (m[:, None]<B*N)&(d[None, :]<N)
    old = tl.load(D+out_off, mask, 0)
    if KIND == 1:
        value = libdevice.sub_rn(old, acc)
    else:
        value = libdevice.add_rn(old, acc)
    tl.store(D+out_off, value, mask)


def apply(eta4, o2, dst, kind, bm=64, bn=64, warps=4):
    b, n = o2.shape[:2]
    assert dst.is_contiguous() and eta4.is_contiguous() and o2.is_contiguous()
    return _head_direct[(triton.cdiv(b*n, bm), n*n, triton.cdiv(n,bn))](
        eta4, o2, dst, n, b, kind, triton.next_power_of_2(n),
        bm, bn, num_warps=warps, enable_fp_fusion=False)

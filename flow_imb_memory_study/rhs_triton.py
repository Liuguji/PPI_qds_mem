"""Experimental FP32 contraction fusion, optimized for temporary memory.

Each program owns disjoint output elements, accumulates the eight contractions
in registers, and stores once. Strides are explicit, including tuple ODE views.
This avoids GEMM temporaries but can be slower than tiled vendor GEMM kernels.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _four_body(E2, E4, O2, O4, MASK, OUT, TOTAL: tl.constexpr, N: tl.constexpr,
               S20: tl.constexpr, S21: tl.constexpr, S22: tl.constexpr,
               S40: tl.constexpr, S41: tl.constexpr, S42: tl.constexpr,
               S43: tl.constexpr, S44: tl.constexpr,
               E20: tl.constexpr, E21: tl.constexpr,
               E40: tl.constexpr, E41: tl.constexpr,
               E42: tl.constexpr, E43: tl.constexpr,
               IMAG: tl.constexpr, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = x < TOTAL
    d = x % N
    c = x // N % N
    b = x // (N*N) % N
    a = x // (N*N*N) % N
    s = x // (N*N*N*N)
    t0 = tl.full((BLOCK,), 0, tl.float32)
    t1 = tl.full((BLOCK,), 0, tl.float32)
    t2 = tl.full((BLOCK,), 0, tl.float32)
    t3 = tl.full((BLOCK,), 0, tl.float32)
    t4 = tl.full((BLOCK,), 0, tl.float32)
    t5 = tl.full((BLOCK,), 0, tl.float32)
    t6 = tl.full((BLOCK,), 0, tl.float32)
    t7 = tl.full((BLOCK,), 0, tl.float32)
    for p in range(N):
        if not IMAG:
            t0 += tl.load(E4+a*E40+b*E41+c*E42+p*E43, valid, 0) * tl.load(O2+s*S20+p*S21+d*S22, valid, 0)
            t1 += tl.load(E4+a*E40+b*E41+p*E42+d*E43, valid, 0) * tl.load(O2+s*S20+c*S21+p*S22, valid, 0)
            t2 += tl.load(E4+a*E40+p*E41+c*E42+d*E43, valid, 0) * tl.load(O2+s*S20+p*S21+b*S22, valid, 0)
            t3 += tl.load(E4+p*E40+b*E41+c*E42+d*E43, valid, 0) * tl.load(O2+s*S20+a*S21+p*S22, valid, 0)
        t4 += tl.load(O4+s*S40+a*S41+b*S42+c*S43+p*S44, valid, 0) * tl.load(E2+p*E20+d*E21, valid, 0)
        t5 += tl.load(O4+s*S40+a*S41+b*S42+p*S43+d*S44, valid, 0) * tl.load(E2+c*E20+p*E21, valid, 0)
        t6 += tl.load(O4+s*S40+a*S41+p*S42+c*S43+d*S44, valid, 0) * tl.load(E2+p*E20+b*E21, valid, 0)
        t7 += tl.load(O4+s*S40+p*S41+b*S42+c*S43+d*S44, valid, 0) * tl.load(E2+a*E20+p*E21, valid, 0)
    value = t0 - t1 + t2 - t3 - t4 + t5 - t6 + t7
    factor = tl.load(MASK + x % (N*N*N*N), valid, 0)
    tl.store(OUT + x, value * factor, valid)


def _contract(eta2, eta4, o2, o4, no, imaginary=False):
    if o4.dtype != torch.float32 or o4.device.type != 'cuda':
        raise ValueError("fused RHS requires CUDA float32 tensors")
    n = eta2.shape[0]
    output = torch.empty(o4.shape, device=o4.device, dtype=o4.dtype)
    # The imaginary branch does not dereference E4/O2; use valid placeholders.
    strides2 = o2.stride() if o2 is not None else (0, 0, 0)
    strides4 = eta4.stride() if eta4 is not None else (0, 0, 0, 0)
    _four_body[(triton.cdiv(o4.numel(), 128),)](
        eta2, eta4 if eta4 is not None else o4,
        o2 if o2 is not None else o4, o4, no, output,
        o4.numel(), n, *strides2, *o4.stride(), *eta2.stride(), *strides4,
        imaginary, 128, num_warps=4, enable_fp_fusion=False)
    return output


def operator_fused(eta2, eta4, o2, o4, no):
    d2 = eta2 @ o2 - o2 @ eta2
    return d2, _contract(eta2, eta4, o2, o4, no)


def backward_fused(state, ex, no):
    from .rhs_kernels import h_optimized
    eta2, eta4, dh2, dh4 = h_optimized(*state[:2], ex, no, reverse=True)
    dr = operator_fused(eta2, eta4, *state[2:4], no)
    di = operator_fused(eta2, eta4, *state[4:6], no)
    return dh2, dh4, *dr, *di


def forward_fused(state, ex, no):
    from .rhs_kernels import h_optimized
    eta2, eta4, dh2, dh4 = h_optimized(*state[:2], ex, no)
    return dh2, dh4, *operator_fused(eta2, eta4, *state[2:], no)

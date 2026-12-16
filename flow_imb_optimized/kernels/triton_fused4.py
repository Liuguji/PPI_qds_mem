"""Fused Triton head for the four eta4/O2 and O4/eta2 GEMM terms at n=64."""
import os

import torch

from .perm_accum import perm_add

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only hosts
    triton = None
    tl = None


_DISABLE_ENV = 'QDS_DISABLE_FUSED4'
_WARPS_ENV = 'QDS_FUSED4_WARPS'
_t2_disabled = set()


if triton is not None:
    @triton.jit
    def _fused4_kernel(E4, O2, M4, E2, OUT, N: tl.constexpr, PAD: tl.constexpr):
        a = tl.program_id(0)
        b = tl.program_id(1)
        s = tl.program_id(2)
        r = tl.arange(0, PAD)
        c = tl.arange(0, PAD)
        ok = (r < N)[:, None] & (c < N)[None, :]
        e4 = tl.load(E4 + a * N**3 + b * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
        o2 = tl.load(O2 + s * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
        m4 = tl.load(M4 + (s * N * N + a * N + b) * N * N + r[:, None] * N + c[None, :], mask=ok, other=0.0)
        e2 = tl.load(E2 + r[:, None] * N + c[None, :], mask=ok, other=0.0)
        acc = tl.dot(e4, o2, input_precision='ieee')
        acc -= tl.dot(o2, e4, input_precision='ieee')
        acc -= tl.dot(m4, e2, input_precision='ieee')
        acc += tl.dot(e2, m4, input_precision='ieee')
        base = OUT + (s * N * N + a * N + b) * N * N
        tl.store(base + r[:, None] * N + c[None, :], acc, mask=ok)

    @triton.jit
    def _add_t2_kernel(E4, O2T, OUT, N: tl.constexpr, BLOCK_CD: tl.constexpr,
                        BLOCK_K: tl.constexpr):
        # O2T stores (s, f, b). Each block writes one (s, a, :, cd) tile.
        cd = tl.program_id(0) * BLOCK_CD + tl.arange(0, BLOCK_CD)
        a = tl.program_id(1)
        s = tl.program_id(2)
        f = tl.arange(0, N)
        product = tl.zeros((N, BLOCK_CD), tl.float32)
        for start in tl.static_range(0, N, BLOCK_K):
            b = start + tl.arange(0, BLOCK_K)
            left = tl.load(O2T + s*N*N + f[:, None]*N + b[None, :])
            right = tl.load(E4 + a*N**3 + b[:, None]*N*N + cd[None, :])
            product = tl.dot(left, right, product, input_precision='ieee')
        dest = OUT + (s*N + a)*N**3 + f[:, None]*N*N + cd[None, :]
        tl.store(dest, tl.load(dest) + product)
else:  # pragma: no cover
    _fused4_kernel = None


def _warps():
    try:
        value = int(os.environ.get(_WARPS_ENV, '4'))
    except ValueError:
        return 4
    return value if value > 0 else 4


def available_for(eta2, eta4, o2, o4):
    """The fused kernel wins only when n is exactly the dot tile size."""
    if (triton is None or os.environ.get(_DISABLE_ENV)
            or not torch.cuda.is_available()):
        return False
    n = eta2.shape[0]
    if n != 64 or eta4.shape != (n, n, n, n):
        return False
    if o4.dim() != 5 or o4.shape[1:] != (n, n, n, n) or o2.shape != (o4.shape[0], n, n):
        return False
    for value in (eta2, eta4, o2, o4):
        if value.device.type != 'cuda' or value.dtype != torch.float32:
            return False
        if not value.is_contiguous():
            return False
    return True


def fused4_head(eta2, eta4, o2, o4, *, out=None):
    """Accumulate t0-t1-t4+t5, then +t2-t3 in the original fused4 order."""
    batch, n = o4.shape[:2]
    if out is None:
        out = torch.empty_like(o4)

    def first_four():
        _fused4_kernel[(n, n, batch)](eta4, o2, o4, eta2, out, n, n,
                                      num_warps=_warps())

    first_four()
    # Only fused4's native 64x64 tile needs no padding. Keep the existing
    # reduction order, including when a new t2 launch cannot be compiled.
    direct = False
    if (n == 64 and out.numel() < 2**31 and out.device not in _t2_disabled
            and not torch.backends.cuda.matmul.allow_tf32
            and not torch.is_autocast_enabled() and not torch.is_grad_enabled()):
        try:
            weights = o2.transpose(1, 2).contiguous()
            _add_t2_kernel[(n, n, batch)](
                eta4, weights, out, n, n, 32, num_warps=4, num_stages=1)
            direct = True
        except Exception:
            _t2_disabled.add(out.device)
            # Restore the first four terms before applying the old t2.
            first_four()
    if not direct:
        tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
        if not perm_add(out, tmp):
            out.add_(tmp)
    dest = out.view(batch * n, n**3)
    torch.addmm(dest, o2.reshape(batch * n, n), eta4.reshape(n, n**3),
                beta=1, alpha=-1, out=dest)
    return out

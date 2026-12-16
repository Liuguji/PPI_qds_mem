"""Fuse the axis rotation of the ``t2`` einsum temporary into its accumulate.

``einsum('abcd,sbf->safcd', eta4, o2)`` returns a *view* whose innermost axis is
``f`` (axis 2) while the owned accumulator ``d4`` keeps ``d`` innermost (axis 4).
A plain ``d4 += tmp`` therefore walks the temporary with a ``batch*n`` stride
inside PyTorch's generic element-wise loop: at n=49, b=49 a single (d, f) plane
is 49 contiguous floats followed by a 2401-element jump, so the pass moves
3.39 GB at ~61% of peak DRAM.

The kernel below rotates the (d, f) plane in registers, so the source rows and
the destination rows are both coalesced (measured 2.8 ms versus 3.6 ms for
``add_`` in the real operator at n=49, b=49).

Correctness is exact: the kernel only permutes addresses and each output
element is still ``dst + src`` for the same operand pair, so the result is
bit-identical to ``dst.add_(src)``.  Set ``QDS_PERM_ACCUM=0`` to fall back to
the PyTorch path; a rejected layout also falls back, and a failed launch is
remembered for the process.
"""
import os
from functools import lru_cache

import torch

try:  # Triton ships with the CUDA wheels; keep the CPU path importable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on CPU-only hosts
    triton = None
    tl = None


DEFAULT_BLOCK_D = 64          # covers the d axis in one tile for n <= 64
DEFAULT_BLOCK_F = 32          # tiles the f axis; 32 was fastest at n=49
DEFAULT_WARPS = 8

_BLOCK_F_ENV = 'QDS_PERM_BLOCK_F'
_WARPS_ENV = 'QDS_PERM_WARPS'
_DISABLE_ENV = 'QDS_PERM_ACCUM'


def enabled():
    return os.environ.get(_DISABLE_ENV, '1') != '0'


def _block_f():
    return int(os.environ.get(_BLOCK_F_ENV, DEFAULT_BLOCK_F))


def _warps():
    return int(os.environ.get(_WARPS_ENV, DEFAULT_WARPS))


_FAILED = False


if triton is not None:
    @triton.jit
    def _perm_add_kernel(T, DST, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         NT: tl.constexpr,
                         TS: tl.constexpr, TA: tl.constexpr, TC: tl.constexpr,
                         TD: tl.constexpr, TF: tl.constexpr,
                         DS: tl.constexpr, DA: tl.constexpr, DC: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid % NT
        rest = pid // NT
        c = rest % N
        sa = rest // N
        a = sa % N
        s = sa // N
        d = tl.arange(0, BM)                  # axis 4 of the temporary
        f = tile * BN + tl.arange(0, BN)      # axis 2 of the temporary
        toff = s * TS + a * TA + c * TC
        doff = s * DS + a * DA + c * DC
        tm = (d[:, None] < N) & (f[None, :] < N)
        t = tl.load(T + toff + d[:, None] * TD + f[None, :] * TF, mask=tm, other=0.0)
        dm = (f[:, None] < N) & (d[None, :] < N)
        cur = tl.load(DST + doff + f[:, None] * (N * N) + d[None, :], mask=dm, other=0.0)
        tl.store(DST + doff + f[:, None] * (N * N) + d[None, :],
                 cur + tl.trans(t), mask=dm)


@lru_cache(maxsize=1)
def _available():
    return bool(triton is not None and torch.cuda.is_available())


def available_for(dst, src):
    """True when ``perm_add`` can handle this pair on this host."""
    return _shape(dst, src) is not None


def expected_stride(n, batch):
    """Stride einsum returns for ``'abcd,sbf->safcd'`` (axes s, a, f, c, d).

    einsum lays the result out as (a, c, d, s, f), so the strides carry
    ``batch`` and the powers of ``n``; for ``batch == n`` they collapse to
    ``(n, n**4, 1, n**3, n**2)``.
    """
    return (n, batch * n ** 3, 1, batch * n ** 2, batch * n)


def _shape(dst, src):
    if _FAILED or not enabled() or not _available():
        return None
    if dst is src or dst.dim() != 5 or dst.shape != src.shape:
        return None
    if dst.dtype != torch.float32 or src.dtype != torch.float32:
        return None
    if dst.device.type != 'cuda' or src.device != dst.device:
        return None
    if not dst.is_contiguous():
        return None
    batch = dst.shape[0]
    n = dst.shape[1]
    if batch == 0 or dst.shape[2:] != (n, n, n):
        return None
    if not 2 <= n <= DEFAULT_BLOCK_D:
        return None
    if tuple(src.stride()) != expected_stride(n, batch):
        return None
    return batch, n


def perm_add(dst, src):
    """``dst += src`` with the einsum axis rotation fused into the accumulate.

    Returns ``True`` when the fused kernel handled the update and ``False``
    when the caller must fall back to ``dst.add_(src)``.  A ``False`` return
    never leaves the destination partially written.
    """
    shape = _shape(dst, src)
    if shape is None:
        return False
    batch, n = shape
    bn = _block_f()
    nt = (n + bn - 1) // bn
    grid = (nt * batch * n * n,)
    ts, ta, tf, tc, td = src.stride()
    try:
        _perm_add_kernel[grid](
            src, dst, n, DEFAULT_BLOCK_D, bn, nt,
            ts, ta, tc, td, tf, n ** 4, n ** 3, n,
            num_warps=_warps())
    except Exception:  # compile/config failures happen before any write
        global _FAILED
        _FAILED = True
        return False
    return True

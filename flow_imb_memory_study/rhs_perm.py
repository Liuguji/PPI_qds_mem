"""Fuse the axis rotation of a permuted einsum temporary into its accumulate.

``torch.einsum('abcd,sbf->safcd', eta4, o2)`` returns a *view* whose innermost
axis is ``f`` (axis 2, stride 1) while the owned accumulator ``d4`` wants ``d``
innermost (axis 4).  ``d4 += tmp`` therefore degenerates into a strided read
inside PyTorch's generic element-wise loop: at n=49 a single 49x49 plane is
walked with a 2401-element jump, so the pass moves 3.39 GB at ~61% of peak DRAM.

The tiled kernel below rotates the (d, f) plane in registers, so both the
source and the destination are coalesced (measured 77% of peak, 2.8 ms versus
3.6 ms for ``add_`` at n=49, b=49).

Correctness is exact: the kernel only permutes addresses, and each output
element is still ``dst + src`` for the same operand pair, so results are
bit-identical to ``dst.add_(src)``.  Set ``PPI_PERM_ACCUM=0`` to fall back to
the PyTorch path (keeps published A/B numbers reproducible).
"""
import os
from functools import lru_cache

import torch

_BLOCK_D = 64          # covers the d axis in one tile for n <= 64
_BLOCK_F = 32          # tiles the f axis; 32 was fastest at n=49
_NUM_WARPS = 8

PERM_ACCUM_ENABLED = os.environ.get("PPI_PERM_ACCUM", "1") != "0"

try:  # triton is optional: CPU installs and non-CUDA hosts must keep working
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:  # pragma: no cover - import guard only
    triton = None
    tl = None
    _HAS_TRITON = False

_FAILED = False


if _HAS_TRITON:
    @triton.jit
    def _perm_add_kernel(T, Dst, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         NT: tl.constexpr,
                         TS: tl.constexpr, TA: tl.constexpr, TC: tl.constexpr,
                         TD: tl.constexpr, TF: tl.constexpr,
                         DS: tl.constexpr, DA: tl.constexpr, DC: tl.constexpr):
        pid = tl.program_id(0)
        blk = pid % NT
        rest = pid // NT
        c = rest % N
        sa = rest // N
        a = sa % N
        s = sa // N
        i = tl.arange(0, BM)                     # d: axis 4 of the temporary
        j = blk * BN + tl.arange(0, BN)          # f: axis 2 of the temporary
        toff = s * TS + a * TA + c * TC
        doff = s * DS + a * DA + c * DC
        tm = (i[:, None] < N) & (j[None, :] < N)
        t = tl.load(T + toff + i[:, None] * TD + j[None, :] * TF, mask=tm, other=0.0)
        dm = (j[:, None] < N) & (i[None, :] < N)
        d = tl.load(Dst + doff + j[:, None] * (N * N) + i[None, :], mask=dm, other=0.0)
        tl.store(Dst + doff + j[:, None] * (N * N) + i[None, :], d + tl.trans(t), mask=dm)


@lru_cache(maxsize=1)
def _available():
    return bool(_HAS_TRITON and torch.cuda.is_available())


def expected_stride(n, batch):
    """Stride einsum returns for ``'abcd,sbf->safcd'`` (axes s, a, f, c, d).

    The batch axis is innermost-but-one: einsum lays the result out as
    (a, c, d, s, f), so the strides carry ``batch`` and the n powers.
    """
    return (n, batch * n ** 3, 1, batch * n ** 2, batch * n)


def _check(dst, src):
    if not PERM_ACCUM_ENABLED or _FAILED or not _available():
        return None
    if dst is src or dst.dim() != 5 or dst.shape != src.shape:
        return None
    if dst.dtype != torch.float32 or src.dtype != torch.float32:
        return None
    if dst.device.type != "cuda" or src.device != dst.device:
        return None
    if not dst.is_contiguous():
        return None
    batch = dst.shape[0]
    n = dst.shape[1]
    if batch == 0 or dst.shape[2:] != (n, n, n):
        return None
    if not 2 <= n <= _BLOCK_D:
        return None
    if tuple(src.stride()) != expected_stride(n, batch):
        return None
    return batch, n


def perm_add_(src, dst):
    """``dst += src`` with the einsum axis rotation fused into the accumulate.

    Returns ``True`` when the fused kernel handled the update, ``False`` when
    the caller must fall back to ``dst.add_(src)``.  A ``False`` return never
    leaves the destination partially written.
    """
    shape = _check(dst, src)
    if shape is None:
        return False
    batch, n = shape
    NT = (n + _BLOCK_F - 1) // _BLOCK_F
    grid = (NT * batch * n * n,)
    ts, ta, tf, tc, td = src.stride()
    try:
        _perm_add_kernel[grid](
            src, dst, n, _BLOCK_D, _BLOCK_F, NT,
            ts, ta, tc, td, tf, n ** 4, n ** 3, n,
            num_warps=_NUM_WARPS)
    except Exception:  # compile/config failures happen before any write
        global _FAILED
        _FAILED = True
        return False
    return True

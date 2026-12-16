"""Fuse the two middle head accumulations into one pass over ``d4``.

``head_terms`` applies four ``eta4 x o2`` mode products.  Two of them, t1 and
t2, are middle-index contractions whose einsum results are full ``n**4``
temporaries, and each is accumulated with its own read-modify-write of ``d4``::

    d4 -= einsum('abcd,sec->sabed', eta4, o2)      # 3 state-sized passes
    d4 += einsum('abcd,sbf->safcd', eta4, o2)      # 3 state-sized passes

The second one already fuses its axis rotation (see ``perm_accum``).  This
kernel also takes the t1 temporary as a second source, so one pass performs
``d4 = (d4 - t1) + rot(t2)``: four passes instead of six, at n=49, b=49 that is
2.1 GiB less traffic per operator and about 2 ms of a 32 ms operator.

Arithmetic order is preserved: the kernel evaluates ``cur - sub`` first and adds
the rotated temporary second, exactly the sequence the two separate passes used,
so the result is bit-identical.  ``QDS_HEAD_ACCUM=0`` forces the old two-pass
path, a rejected layout falls back, and a failed launch is remembered for the
process.  The two temporaries must coexist, which raises the peak by one
``n**4`` buffer; callers that cannot afford it should disable the switch.
"""
import os

import torch

try:  # Triton ships with the CUDA wheels; keep the CPU path importable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on CPU-only hosts
    triton = None
    tl = None


DEFAULT_BLOCK_D = 64          # covers the d axis in one tile for n <= 64
DEFAULT_BLOCK_F = 32          # tiles the f axis; 32 was fastest for perm_add
DEFAULT_WARPS = 8

_BLOCK_F_ENV = 'QDS_HEAD_BLOCK_F'
_WARPS_ENV = 'QDS_HEAD_WARPS'
_DISABLE_ENV = 'QDS_HEAD_ACCUM'

_FAILED = False


def enabled():
    return os.environ.get(_DISABLE_ENV, '1') != '0'


def disable(reason=''):
    global _FAILED
    _FAILED = True


if triton is not None:
    @triton.jit
    def _head_accum_kernel(T2, T1, DST, N: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr, NT: tl.constexpr,
                           T2S: tl.constexpr, T2A: tl.constexpr, T2F: tl.constexpr,
                           T2C: tl.constexpr, T2D: tl.constexpr,
                           S1S: tl.constexpr, S1A: tl.constexpr, S1F: tl.constexpr,
                           S1E: tl.constexpr, S1D: tl.constexpr,
                           DS: tl.constexpr, DA: tl.constexpr, DC: tl.constexpr):
        pid = tl.program_id(0)
        tile = pid % NT
        rest = pid // NT
        c = rest % N
        sa = rest // N
        a = sa % N
        s = sa // N
        d = tl.arange(0, BM)                  # axis 4 of both temporaries
        f = tile * BN + tl.arange(0, BN)      # axis 2 of the t2 temporary
        t2off = s * T2S + a * T2A + c * T2C
        # sub's axes are (s, a, b, e, d) and einsum leaves ``e`` innermost, so
        # the loop index (d4's c) walks sub's stride-1 axis and the two tile
        # axes carry the large strides.
        s1off = s * S1S + a * S1A + c * S1F
        doff = s * DS + a * DA + c * DC
        tm = (d[:, None] < N) & (f[None, :] < N)
        t2 = tl.load(T2 + t2off + d[:, None] * T2D + f[None, :] * T2F,
                     mask=tm, other=0.0)
        dm = (f[:, None] < N) & (d[None, :] < N)
        cur = tl.load(DST + doff + f[:, None] * (N * N) + d[None, :], mask=dm,
                      other=0.0)
        # einsum keeps this temporary's ``e`` axis innermost, so it is read as a
        # (d, f) tile like t2 and rotated in registers, not walked strided.
        sub = tl.load(T1 + s1off + d[:, None] * S1D + f[None, :] * S1E, mask=tm,
                      other=0.0)  # f walks sub's b axis, d walks its d axis
        tl.store(DST + doff + f[:, None] * (N * N) + d[None, :],
                 (cur - tl.trans(sub)) + tl.trans(t2), mask=dm)
else:  # pragma: no cover - exercised on CPU-only hosts
    _head_accum_kernel = None


def expected_stride(n, batch):
    """Stride einsum returns for ``'abcd,sbf->safcd'`` (axes s, a, f, c, d)."""
    return (n, batch * n ** 3, 1, batch * n ** 2, batch * n)


def sub_stride(n, batch):
    """Stride einsum returns for ``'abcd,sec->sabed'`` (axes s, a, b, e, d).

    einsum keeps ``e`` innermost here, not ``d``: measured
    ``(n, batch*n**3, batch*n**2, 1, batch*n)`` at n=49, b=49.
    """
    return (n, batch * n ** 3, batch * n ** 2, 1, batch * n)


def _available():
    return bool(triton is not None and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] >= 7)


def _shape(dst, sub, src):
    if _FAILED or not enabled() or not _available():
        return None
    if dst is src or dst is sub or sub is src:
        return None
    if dst.dim() != 5 or dst.shape != src.shape or dst.shape != sub.shape:
        return None
    for value in (dst, sub, src):
        if value.dtype != torch.float32 or value.device.type != 'cuda':
            return None
        if value.device != dst.device:
            return None
    if not dst.is_contiguous():
        return None
    batch, n = dst.shape[0], dst.shape[1]
    if batch == 0 or dst.shape[2:] != (n, n, n):
        return None
    if not 2 <= n <= DEFAULT_BLOCK_D:
        return None
    if tuple(src.stride()) != expected_stride(n, batch):
        return None
    # The kernel reads the t1 temporary as a (d, e) tile, so the e axis must
    # be the innermost one; anything else would walk it with a large stride.
    if sub.stride()[3] != 1:
        return None
    return batch, n


def head_accum(dst, sub, src):
    """``dst = (dst - sub) + src`` with src's axis rotation fused in.

    Returns ``True`` when the kernel ran, ``False`` when the caller must use
    the two separate passes.  A ``False`` return never leaves ``dst`` partially
    written: every rejection happens before the launch, and a launch failure is
    treated as permanent for the process.
    """
    shape = _shape(dst, sub, src)
    if shape is None:
        return False
    batch, n = shape
    try:
        bn = int(os.environ.get(_BLOCK_F_ENV, DEFAULT_BLOCK_F))
    except ValueError:
        bn = DEFAULT_BLOCK_F
    try:
        warps = int(os.environ.get(_WARPS_ENV, DEFAULT_WARPS))
    except ValueError:
        warps = DEFAULT_WARPS
    bn = max(1, bn)
    nt = (n + bn - 1) // bn
    grid = (nt * batch * n * n,)
    ts, ta, tf, tc, td = src.stride()
    ss, sa, sb, se, sd = sub.stride()
    # loop index (d4's c) -> sub's e axis (sb in the kernel arg list names the
    # axis it walks for the tile's f, which is sub's b).
    try:
        _head_accum_kernel[grid](
            src, sub, dst, n, DEFAULT_BLOCK_D, bn, nt,
            ts, ta, tf, tc, td, ss, sa, se, sb, sd,
            n ** 4, n ** 3, n, num_warps=warps)
    except Exception:  # compile/config failures happen before any write
        disable()
        return False
    return True

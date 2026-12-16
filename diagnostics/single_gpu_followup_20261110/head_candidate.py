"""H1: combine the two head accumulations without changing their arithmetic.

This is an opt-in diagnostic prototype, not a production backend.  Both
einsums and the first/last head BLAS calls are retained.  Only the two updates
to d4 are replaced with one layout-aware pass computing ``(d4 - t1) + t2``.
The explicit round-to-nearest operations prevent reassociation into
``d4 + (t2 - t1)``.  Two temporary contractions coexist, so the experiment
must measure its peak memory as well as its execution time.

Public API::

    with activate() as stats:
        ...  # existing RHS / solver calls use the candidate head
    assert stats['fused_calls'] > 0  # do not time an unnoticed fallback

``fused_accumulate_(dst, t1, t2)`` is also exposed for component parity and
timing.  Unsupported layouts return False before writing anything.  Kernel
errors propagate; a potentially partial destination is never silently used.
No installed library or production source file is modified.
"""
from contextlib import contextmanager

import torch

from flow_imb_optimized import rhs_kernels as K

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    triton = None
    tl = None
    libdevice = None


BLOCK_D = 64
BLOCK_B = 32
NUM_WARPS = 8
_REFERENCE_HEAD = K.head_terms


if triton is not None:
    @triton.jit
    def _head_accumulate_kernel(
            DST, T1, T2, N: tl.constexpr, NT: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr,
            S1: tl.constexpr, A1: tl.constexpr, B1: tl.constexpr,
            C1: tl.constexpr, D1: tl.constexpr,
            S2: tl.constexpr, A2: tl.constexpr, B2: tl.constexpr,
            C2: tl.constexpr, D2: tl.constexpr):
        # Output axes are (s,a,b,c,d).  t2 is read as (d,b) and transposed
        # in registers, following the established perm_add addressing.
        pid = tl.program_id(0).to(tl.int64)
        tile = pid % NT
        rest = pid // NT
        c = rest % N
        sa = rest // N
        a = sa % N
        s = sa // N
        d = tl.arange(0, BM).to(tl.int64)
        b = tile * BN + tl.arange(0, BN).to(tl.int64)
        output_mask = (b[:, None] < N) & (d[None, :] < N)
        output_offsets = (s * N * N * N * N + a * N * N * N
                          + b[:, None] * N * N + c * N + d[None, :])
        current = tl.load(DST + output_offsets, mask=output_mask, other=0.0)
        t1_offsets = (s * S1 + a * A1 + b[:, None] * B1
                      + c * C1 + d[None, :] * D1)
        first = tl.load(T1 + t1_offsets, mask=output_mask, other=0.0)
        t2_offsets = (s * S2 + a * A2 + b[None, :] * B2
                      + c * C2 + d[:, None] * D2)
        t2_mask = (d[:, None] < N) & (b[None, :] < N)
        second = tl.trans(tl.load(T2 + t2_offsets, mask=t2_mask, other=0.0))
        # Two FP32 rounded instructions, in precisely the reference order.
        after_subtraction = libdevice.sub_rn(current, first)
        result = libdevice.add_rn(after_subtraction, second)
        tl.store(DST + output_offsets, result, mask=output_mask)
else:
    _head_accumulate_kernel = None


def _accumulate_shape(dst, t1, t2):
    if triton is None or _head_accumulate_kernel is None:
        return None
    values = (dst, t1, t2)
    if any(value.device.type != 'cuda' or value.dtype != torch.float32
           or value.dim() != 5 for value in values):
        return None
    if not dst.is_contiguous() or any(value.device != dst.device for value in values):
        return None
    if any(value.shape != dst.shape for value in values):
        return None
    batch, n = dst.shape[:2]
    if batch < 1 or not 2 <= n <= BLOCK_D or dst.shape[2:] != (n, n, n):
        return None
    if any(stride < 0 for value in (t1, t2) for stride in value.stride()):
        return None
    # Inputs may be strided views of their einsum backing arrays, but must
    # remain disjoint from the destination that is updated in place.
    if any(torch._C._overlaps(dst, value) for value in (t1, t2)):
        return None
    return batch, n


def fused_accumulate_(dst, t1, t2):
    """Compute exactly ``dst.sub_(t1); dst.add_(t2)`` in one GPU pass.

    Return True on a supported launch, False on an unsupported layout.  A
    launch/compile failure raises and must fail the experiment, not be counted
    as a successful fallback.  The caller synchronizes for async failures.
    """
    shape = _accumulate_shape(dst, t1, t2)
    if shape is None:
        return False
    batch, n = shape
    nt = triton.cdiv(n, BLOCK_B)
    grid = (nt * batch * n * n,)
    _head_accumulate_kernel[grid](
        dst, t1, t2, n, nt, BLOCK_D, BLOCK_B,
        *t1.stride(), *t2.stride(), num_warps=NUM_WARPS,
        enable_fp_fusion=False)
    return True


def _can_attempt(eta4, o2, batch, n, out):
    if triton is None or torch.is_grad_enabled():
        return False
    if not 2 <= n <= BLOCK_D or batch <= 0:
        return False
    if eta4.shape != (n, n, n, n) or o2.shape != (batch, n, n):
        return False
    if any(value.device.type != 'cuda' or value.dtype != torch.float32
           or not value.is_contiguous() for value in (eta4, o2)):
        return False
    if eta4.device != o2.device:
        return False
    if out is not None:
        if (out.shape != (batch, n, n, n, n) or out.dtype != torch.float32
                or out.device != o2.device or not out.is_contiguous()):
            return False
        if any(torch._C._overlaps(out, value) for value in (eta4, o2)):
            return False
    return True


def head_terms(eta4, o2, batch, n, *, out=None, stats=None):
    """Opt-in head replacement with unchanged BLAS/einsum arithmetic."""
    if stats is not None:
        stats['calls'] += 1
    if not _can_attempt(eta4, o2, batch, n, out):
        if stats is not None:
            stats['fallback_calls'] += 1
        return _REFERENCE_HEAD(eta4, o2, batch, n, out=out)
    n3 = n ** 3
    d4 = out if out is not None else torch.empty(
        (batch, n, n, n, n), device=o2.device, dtype=o2.dtype)
    dest = d4.view(batch, n3, n)
    torch.baddbmm(dest, eta4.reshape(n3, n).expand(batch, -1, -1), o2,
                  beta=0, alpha=1, out=dest)
    t1 = torch.einsum('abcd,sec->sabed', eta4, o2)
    t2 = torch.einsum('abcd,sbf->safcd', eta4, o2)
    try:
        launched = fused_accumulate_(d4, t1, t2)
    except Exception:
        if stats is not None:
            stats['launch_errors'] += 1
        raise
    if not launched:
        # Shape rejection is guaranteed to precede writes.  Rebuild using
        # the reference rather than continue with an unverified mixed path.
        if stats is not None:
            stats['fallback_calls'] += 1
        del t1, t2
        return _REFERENCE_HEAD(eta4, o2, batch, n, out=out)
    if stats is not None:
        stats['fused_calls'] += 1
    del t1, t2
    dest = d4.view(batch * n, n3)
    torch.addmm(dest, o2.reshape(batch * n, n), eta4.reshape(n, n3),
                beta=1, alpha=-1, out=dest)
    return d4


@contextmanager
def activate():
    """Temporarily install H1 in this process; yield observable call counts."""
    previous = K.head_terms
    stats = dict(calls=0, fused_calls=0, fallback_calls=0, launch_errors=0)

    def replacement(eta4, o2, batch, n, *, out=None):
        return head_terms(eta4, o2, batch, n, out=out, stats=stats)

    K.head_terms = replacement
    try:
        yield stats
    finally:
        K.head_terms = previous

"""Fused elementwise stage of the eta construction (kernel step K1).

``build_eta_optimized`` currently performs several separate ``n**4`` passes
before the four-term contraction::

    hint0 = h4 * ex
    vint  = h4 - hint0
    vint *= (gap[a, b] + gap[c, d])   # materialises an n**4 broadcast first
    vint *= no
    eta4 += vint

This module fuses the first four into one pass that writes ``hint0`` and
``vint`` and never materialises the ``n**4`` gap broadcast.  For canonical
masks a second kernel evaluates only the four nonzero index patterns of
the diagonal commutator.

Correctness contract
--------------------
* Inputs are read-only.
* Both outputs own their storage.
* The elementwise pass matches ``build_eta_optimized`` bit for bit.
* The optional sparse update consumes its own VINT buffer. For finite
  inputs its structurally zero entries may differ in the sign of zero.

The Triton kernel is optional.  When CUDA, Triton or contiguity is
unavailable, :func:`eta_hint_vint` falls back to the identical PyTorch
expression, so importing this module never requires Triton.
"""
import os

import torch

try:  # Triton ships with the CUDA wheels; keep the CPU path importable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on CPU-only hosts
    triton = None
    tl = None


# 1024 elements per program is a pure elementwise workload; wider blocks do not
# help because there is no reuse and register pressure grows with the block.
DEFAULT_BLOCK = 1024
_DISABLE_ENV = 'QDS_DISABLE_TRITON'
_BLOCK_ENV = 'QDS_ETA_BLOCK'


if triton is not None:
    @triton.jit
    def _eta_hint_vint_kernel(H4, EX, NO, ENERGY, HINT0, VINT,
                              TOTAL, N: tl.constexpr, BLOCK: tl.constexpr,
                              I64: tl.constexpr):
        pid = tl.program_id(0)
        if I64:
            offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
            total = TOTAL.to(tl.int64)
        else:
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            total = TOTAL
        mask = offs < total
        # Decode the flat index exactly like the n**4 row-major layout used by
        # the reference expression (a, b, c, d) -> a*n**3 + b*n**2 + c*n + d.
        d = offs % N
        c = (offs // N) % N
        b = (offs // (N * N)) % N
        a = offs // (N * N * N)
        h = tl.load(H4 + offs, mask=mask, other=0.0)
        e = tl.load(EX + offs, mask=mask, other=0.0)
        m = tl.load(NO + offs, mask=mask, other=0.0)
        # ENERGY is the contiguous diagonal of H2, so these are cached scalar
        # gathers; the n**4 broadcast operand is never materialised.
        ea = tl.load(ENERGY + a, mask=mask, other=0.0)
        eb = tl.load(ENERGY + b, mask=mask, other=0.0)
        ec = tl.load(ENERGY + c, mask=mask, other=0.0)
        ed = tl.load(ENERGY + d, mask=mask, other=0.0)
        hint = h * e
        gap = (ea - eb) + (ec - ed)
        vint = ((h - hint) * gap) * m
        tl.store(HINT0 + offs, hint, mask=mask)
        tl.store(VINT + offs, vint, mask=mask)

    @triton.jit
    def _add_diag_pair(HINT, VINT, left, right, dst, v, valid):
        # Round each product independently, just like the four dense GEMMs.
        p = tl.load(HINT + left, valid, 0.) * v
        q = tl.load(HINT + right, valid, 0.) * v
        cross = tl.load(VINT + dst, valid, 0.)
        tl.store(VINT + dst, (p - q) + cross, valid)

    @triton.jit
    def _diag_action(HINT, V2, VINT, N: tl.constexpr, BLOCK: tl.constexpr):
        # With canonical masks only (i,i,j,k), (j,k,i,i), (j,i,i,k)
        # and (i,k,j,i) can be nonzero. Require three distinct indices:
        # repeated ones are masked or multiply the zero diagonal of V2.
        t = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        i = t // (N*N)
        j = t // N % N
        k = t % N
        valid = (t < N**3) & (i != j) & (i != k) & (j != k)
        v = tl.load(V2 + j*N + k, valid, 0.)
        density_i = i * (N**3 + N**2)
        density_j = j * (N**3 + N**2)
        density_k = k * (N**3 + N**2)
        exchange_i = i * (N**3 + 1)
        exchange_j = j * (N**3 + 1)
        exchange_k = k * (N**3 + 1)
        _add_diag_pair(HINT, VINT, density_i + j*(N+1), density_i + k*(N+1),
                       density_i + j*N + k, v, valid)
        _add_diag_pair(HINT, VINT, density_j + i*(N+1), density_k + i*(N+1),
                       j*N**3 + k*N**2 + i*(N+1), v, valid)
        _add_diag_pair(HINT, VINT, exchange_j + i*(N**2+N), exchange_k + i*(N**2+N),
                       j*N**3 + i*(N**2+N) + k, v, valid)
        _add_diag_pair(HINT, VINT, exchange_i + j*(N**2+N), exchange_i + k*(N**2+N),
                       exchange_i + k*N**2 + j*N, v, valid)
else:  # pragma: no cover - exercised on CPU-only hosts
    _eta_hint_vint_kernel = None


_DISABLED = False


def _capability_ok():
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return False
    return major >= 7


def triton_available():
    """True when the Triton kernel can actually be launched on this host."""
    return (triton is not None and not _DISABLED
            and not os.environ.get(_DISABLE_ENV)
            and torch.cuda.is_available() and _capability_ok())


def _block_size():
    try:
        value = int(os.environ.get(_BLOCK_ENV, DEFAULT_BLOCK))
    except ValueError:
        return DEFAULT_BLOCK
    return value if value > 0 else DEFAULT_BLOCK


def _reference(h4, energy, ex, no):
    """Bit-identical PyTorch expression used when the kernel cannot run."""
    n = energy.numel()
    gap2 = energy[:, None] - energy[None, :]
    hint0 = h4 * ex
    vint = h4 - hint0
    vint.mul_(gap2.reshape(n, n, 1, 1) + gap2.reshape(1, 1, n, n))
    vint.mul_(no.reshape(h4.shape))
    return hint0, vint


def _launch(h4, energy, ex, no, block):
    total = h4.numel()
    hint0 = torch.empty_like(h4)
    vint = torch.empty_like(h4)
    grid = (triton.cdiv(total, block),)
    _eta_hint_vint_kernel[grid](
        h4, ex, no, energy, hint0, vint,
        total, h4.shape[0], block, total >= 2 ** 31,
        num_warps=4,
    )
    return hint0, vint


def _can_fuse(h4, energy, ex, no):
    if not triton_available():
        return False
    if h4.device.type != 'cuda' or h4.dtype != torch.float32:
        return False
    if not h4.is_contiguous() or not energy.is_contiguous():
        return False
    if ex.device != h4.device or no.device != h4.device:
        return False
    if ex.dtype != h4.dtype or no.dtype != h4.dtype:
        return False
    if ex.numel() != h4.numel() or no.numel() != h4.numel():
        return False
    if not ex.is_contiguous() or not no.is_contiguous():
        return False
    if energy.ndim != 1 or energy.numel() != h4.shape[0]:
        return False
    return True


def eta_hint_vint(h4, energy, ex, no):
    """Return ``(hint0, vint_scaled)`` for the eta assembly.

    ``energy`` is the contiguous diagonal of ``H2``.  ``ex`` and ``no`` are the
    flat boolean masks reshaped to ``h4.shape``.  The fused path never mutates
    an input and returns two freshly allocated tensors.
    """
    ex = ex.reshape(h4.shape) if ex.shape != h4.shape else ex
    no = no.reshape(h4.shape) if no.shape != h4.shape else no
    energy = energy.contiguous()
    if _can_fuse(h4, energy, ex, no):
        try:
            return _launch(h4, energy, ex, no, _block_size())
        except Exception:
            global _DISABLED
            _DISABLED = True
    return _reference(h4, energy, ex, no)


class DiagonalLaunchError(RuntimeError):
    """The VINT buffer must be regenerated before using the dense path."""


_failed_diag_launches = set()


def try_diag_action(hint, v2, vint, ex, no):
    """Add the diagonal commutator only for unmodified solver-generated masks."""
    n = hint.shape[0]
    if (not hint.is_cuda or hint.dtype != torch.float32 or n**4 >= 2**31
            or (hint.device, n) in _failed_diag_launches
            or not triton_available() or torch.backends.cuda.matmul.allow_tf32
            or torch.is_autocast_enabled() or torch.is_grad_enabled()
            or not hint.is_contiguous() or not v2.is_contiguous() or not vint.is_contiguous()
            or v2.dtype != hint.dtype or v2.device != hint.device or hint.shape != (n,) * 4
            or vint.device != hint.device or vint.dtype != hint.dtype or vint.shape != hint.shape
            or v2.shape != (n, n) or ex.is_inference() or no.is_inference()
            or getattr(ex, '_qds_ex', None) != (n, ex._version)
            or getattr(no, '_qds_no', None) != (n, no._version)):
        return False
    try:
        with torch.cuda.device(hint.device):
            _diag_action[(triton.cdiv(n**3, 256),)](
                hint, v2, vint, n, 256, enable_fp_fusion=False)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as exc:
        # The caller rebuilds VINT once on failure. Avoid JIT retries on every RHS.
        _failed_diag_launches.add((hint.device, n))
        raise DiagonalLaunchError("Triton diagonal action unavailable") from exc
    return True

"""Fuse the Runge-Kutta stage reduction into one streaming pass.

``ode_lowmem._weighted`` builds each Runge-Kutta stage as

    yi = y0 + sum_r w_r * k_r

with two passes: ``torch.matmul`` writes a full state-sized temporary and
``add_(y0)`` reads it back to add the base.  At n=49, batch=49 one state column
is 2.127 GiB, so the six stages move 45 columns (96 GiB) for arithmetic that
needs 33.

The kernel below walks the ``(stages, state)`` buffer once per stage and stores
``base + sum_r w_r k_r`` directly, which is the 33-column floor.  Measured on
A100 at n=49, b=49: 53.3 ms against 113.5 ms for ``matmul`` + ``add_``
(1415 versus 906 GB/s).

Correctness is exact.  cuBLAS gemv accumulates the contraction in increasing
``r`` with an FMA chain and ``add_(y0)`` follows it; the kernel performs that
same sequence for every element, so the result is bit-identical to the PyTorch
path wherever cuBLAS uses its streaming gemv.  That holds for every row count
1..6 from 65536 elements upward, and is verified end to end at n=30/b=8,
n=36/b=17 and n=49/b=49 in both flow directions.  Tiny buffers (below
``MIN_ELEMENTS``) use a different cuBLAS kernel with a different reduction
order, so they keep the PyTorch path; at that size the reduction is launch
bound and the fused version would not help anyway.
``QDS_STAGE_SUM=0`` forces the old path, a rejected layout also falls back, and
a failed launch is remembered for the rest of the process.
"""
import os

import torch

try:  # Triton ships with the CUDA wheels; keep the CPU path importable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on CPU-only hosts
    triton = None
    tl = None


DEFAULT_BLOCK = 1024
DEFAULT_WARPS = 4
# Only the step itself is fused: six generated stages plus the inherited f0.
# The seven-row dense-output interpolation stays on the PyTorch path.
MAX_ROWS = 6
# Below this many elements cuBLAS picks a different gemv kernel whose reduction
# order no longer matches the kernel's, and a reduction this small is launch
# bound anyway.  Production states are 1e7-6e8 elements per column.
MIN_ELEMENTS = 1 << 20

_BLOCK_ENV = 'QDS_STAGE_SUM_BLOCK'
_WARPS_ENV = 'QDS_STAGE_SUM_WARPS'
_DISABLE_ENV = 'QDS_STAGE_SUM'

_FAILED = False


def enabled():
    return os.environ.get(_DISABLE_ENV, '1') != '0'


def disable(reason=''):
    """Permanently fall back for this process after a launch failure."""
    global _FAILED
    _FAILED = True


def _env_int(name, default):
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


if triton is not None:
    @triton.jit
    def _stage_sum_kernel(K, BASE, OUT, W, ROWS: tl.constexpr,
                          NVEC: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < NVEC
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.static_range(ROWS):
            w = tl.load(W + r)
            # Row offsets reach 8 * 5.7e8 at production size, past int32.
            row = tl.full((), r, tl.int64) * NVEC
            acc = acc + w * tl.load(K + row + offs, mask=mask, other=0.0)
        base = tl.load(BASE + offs, mask=mask, other=0.0)
        tl.store(OUT + offs, base + acc, mask=mask)
else:  # pragma: no cover - exercised on CPU-only hosts
    _stage_sum_kernel = None


def _capability_ok():
    """Triton 3.x targets Volta (sm_70) and newer; older cards must fall back."""
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return False
    return major >= 7


def available_for(k, weights, base):
    """True when the fused reduction can run for exactly this layout."""
    if _FAILED or not enabled() or triton is None or _stage_sum_kernel is None:
        return False
    if not torch.cuda.is_available() or not _capability_ok():
        return False
    if base is None or k.device.type != 'cuda' or k.dtype != torch.float32:
        return False
    for value in (base, weights):
        if value.device != k.device or value.dtype != torch.float32:
            return False
        if not value.is_contiguous():
            return False
    if not k.is_contiguous() or k.dim() != 2 or base.dim() != 1:
        return False
    rows = k.shape[0]
    if not 1 <= rows <= MAX_ROWS:
        return False
    if weights.dim() != 1 or weights.numel() != rows:
        return False
    return k.shape[1] == base.numel() and base.numel() >= MIN_ELEMENTS


def stage_sum(k, weights, base):
    """Return ``base + sum_r weights[r] * k[r]``, or ``None`` when unavailable.

    The result owns fresh storage, exactly like the ``matmul`` result the caller
    would otherwise allocate, so callers keep the existing ownership contract.
    A rejected layout and a failed launch both return ``None``; a failure also
    disables the kernel for the process, because a partially written buffer must
    never be reused.
    """
    if not available_for(k, weights, base):
        return None
    rows, nvec = k.shape
    block = _env_int(_BLOCK_ENV, DEFAULT_BLOCK)
    warps = _env_int(_WARPS_ENV, DEFAULT_WARPS)
    out = torch.empty_like(base)
    grid = (triton.cdiv(nvec, block),)
    try:
        _stage_sum_kernel[grid](k, base, out, weights, ROWS=rows, NVEC=nvec,
                                BLOCK=block, num_warps=warps)
    except Exception as exc:  # unsupported arch, driver, or Triton regression
        disable(f'{type(exc).__name__}: {exc}')
        return None
    return out

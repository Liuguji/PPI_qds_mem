"""Fused Triton kernel for the two 'outer' tail contractions (t6, t7).

``operator_axis_tail`` applies four ``O4 x eta2`` mode products.  Two of them
contract an index that is *outside* the (c, d) plane the output lives in::

    t6: out[s,a,b,c,d] -= sum_p eta2[p,b] * o4[s,a,p,c,d]
    t7: out[s,a,b,c,d] += sum_p eta2[a,p] * o4[s,p,b,c,d]

Both are the same GEMM once one index is fixed: with ``M = n`` rows (the output
mode) and ``N = n*n`` columns (the flattened ``(c, d)`` plane),::

    out[i, :] += alpha * sum_p W[i, p] * o4[p, :]

t6 fixes ``a`` and uses ``W = eta2.T``; t7 fixes ``b`` and uses ``W = eta2``.
A single kernel therefore serves both by varying strides and the weight matrix.

Batching the contractions this way is what the existing ``baddbmm`` cannot do:
it splits ``(c, d)`` into batches of tiny ``n x n`` products, while the kernel
keeps ``(c, d)`` as one long N axis and uses ``tl.dot`` over the shared
``p`` contraction.  The antisymmetry mask is applied in the t7 epilogue so the
separate ``d4 * no`` pass disappears.
"""
import os

import torch

from .eta_widths import KERNEL_WIDTHS

try:  # Triton ships with the CUDA wheels; keep the CPU path importable.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised on CPU-only hosts
    triton = None
    tl = None


DEFAULT_BLOCK_CD = 64
_CD_ENV = 'QDS_TAIL_BLOCK_CD'
_WARPS_ENV = 'QDS_TAIL_WARPS'
_DISABLE_ENV = 'QDS_DISABLE_TRITON'


if triton is not None:
    @triton.jit
    def _mode_contract_kernel(O4, W, OUT, NO,
                              S_STRIDE: tl.constexpr,
                              FIX_O_STRIDE: tl.constexpr,
                              FIX_OUT_STRIDE: tl.constexpr,
                              O_P_STRIDE: tl.constexpr,
                              OUT_ROW_STRIDE: tl.constexpr,
                              NO_FIX_STRIDE: tl.constexpr,
                              NO_ROW_STRIDE: tl.constexpr,
                              CD: tl.constexpr, N: tl.constexpr,
                              PAD: tl.constexpr, BLOCK_CD: tl.constexpr,
                              ALPHA: tl.constexpr, APPLY_MASK: tl.constexpr):
        tile = tl.program_id(0)
        fixed = tl.program_id(1)
        s = tl.program_id(2)
        cd = tile * BLOCK_CD + tl.arange(0, BLOCK_CD)
        cd_ok = cd < CD
        rows = tl.arange(0, PAD)
        cols = tl.arange(0, PAD)
        row_ok = rows < N
        col_ok = cols < N
        # W is only n x n (9.6 KiB at n=49) and stays in L2 across all tiles.
        w = tl.load(W + rows[:, None] * N + cols[None, :],
                    mask=row_ok[:, None] & col_ok[None, :], other=0.0)
        o = tl.load(O4 + s * S_STRIDE + fixed * FIX_O_STRIDE
                    + rows[:, None] * O_P_STRIDE + cd[None, :],
                    mask=row_ok[:, None] & cd_ok[None, :], other=0.0)
        acc = tl.dot(w, o, input_precision='ieee') * ALPHA
        tile_mask = row_ok[:, None] & cd_ok[None, :]
        out_ptr = (OUT + s * S_STRIDE + fixed * FIX_OUT_STRIDE
                   + rows[:, None] * OUT_ROW_STRIDE + cd[None, :])
        value = tl.load(out_ptr, mask=tile_mask, other=0.0) + acc
        if APPLY_MASK:
            mask = tl.load(NO + fixed * NO_FIX_STRIDE
                           + rows[:, None] * NO_ROW_STRIDE + cd[None, :],
                           mask=tile_mask, other=0.0)
            value = value * mask
        tl.store(out_ptr, value, mask=tile_mask)

    @triton.jit
    def _grouped_t7_kernel(O4, W, OUT, NO,
                           N: tl.constexpr, WIDTH: tl.constexpr,
                           TILE: tl.constexpr, BK: tl.constexpr,
                           GROUP: tl.constexpr, BATCH: tl.constexpr):
        # Flatten (b,c,d). Run GROUP consecutive tiles per s before cycling
        # through the other operators, which use the same dense NO tile.
        p = tl.program_id(0)
        s = (p // GROUP) % BATCH
        tile = (p // (GROUP * BATCH)) * GROUP + p % GROUP
        col = tile * TILE + tl.arange(0, TILE)
        row = tl.arange(0, TILE)
        base = s * (N * WIDTH)
        acc = tl.zeros((TILE, TILE), tl.float32)
        for start in tl.static_range(0, N - N % BK, BK):
            k = start + tl.arange(0, BK)
            w = tl.load(W + row[:, None] * N + k[None, :],
                        row[:, None] < N, 0.)
            o = tl.load(O4 + base + k[:, None] * WIDTH + col[None, :],
                        col[None, :] < WIDTH, 0.)
            acc = tl.dot(w, o, acc, input_precision="ieee")
        # At n=49 finish p=48 with a single outer product in the same K order.
        if N % BK == 1:
            wlast = tl.load(W + row * N + (N - 1), row < N, 0.)
            olast = tl.load(O4 + base + (N - 1) * WIDTH + col, col < WIDTH, 0.)
            acc = tl.fma(tl.broadcast_to(wlast[:, None], (TILE, TILE)),
                         tl.broadcast_to(olast[None, :], (TILE, TILE)), acc)
        offsets = row[:, None] * WIDTH + col[None, :]
        ptr = OUT + base + offsets
        valid = (row[:, None] < N) & (col[None, :] < WIDTH)
        result = tl.load(ptr, valid, 0.) + acc
        result *= tl.load(NO + offsets, valid, 0.)
        tl.store(ptr, result, valid)
else:  # pragma: no cover - exercised on CPU-only hosts
    _mode_contract_kernel = None


def _env_int(name, default):
    try:
        value = int(os.environ.get(name, default))
    except ValueError:
        return default
    return value if value > 0 else default


_DISABLED = False


def _capability_ok():
    """Triton 3.x targets Volta (sm_70) and newer; older cards must fall back."""
    try:
        major, _ = torch.cuda.get_device_capability()
    except Exception:
        return False
    return major >= 7


def triton_available():
    return (triton is not None and not _DISABLED
            and not os.environ.get(_DISABLE_ENV)
            and torch.cuda.is_available() and _capability_ok())


def disable(reason=''):
    """Permanently fall back for this process after a launch failure."""
    global _DISABLED
    _DISABLED = True


def available_for(o4, eta2, no):
    """True when the kernel can run on this device, independent of ``out``."""
    if not triton_available():
        return False
    if o4.device.type != 'cuda' or o4.dtype != torch.float32:
        return False
    if not o4.is_contiguous():
        return False
    for value in (eta2, no):
        if value.device != o4.device or value.dtype != o4.dtype:
            return False
        if not value.is_contiguous():
            return False
    n = eta2.shape[0]
    if eta2.shape != (n, n):
        return False
    if o4.dim() != 5 or o4.shape[1:] != (n, n, n, n):
        return False
    return True


def can_fuse(o4, eta2, out, no):
    if not available_for(o4, eta2, no):
        return False
    if o4.device.type != 'cuda' or o4.dtype != torch.float32:
        return False
    for value in (o4, eta2, out, no):
        if value.device != o4.device or value.dtype != o4.dtype:
            return False
    if not out.is_contiguous() or out.shape != o4.shape:
        return False
    return True


def _pad(n):
    pad = 16
    while pad < n:
        pad *= 2
    return pad


def _launch_raw(o4, weight, out, no, *, fix_o, fix_out, o_p_stride,
                out_row_stride, alpha, apply_mask, block_cd, num_warps):
    n = weight.shape[0]
    batch = o4.shape[0]
    cd = n * n
    grid = (triton.cdiv(cd, block_cd), n, batch)
    _mode_contract_kernel[grid](
        o4, weight, out, no,
        n ** 4, fix_o, fix_out, o_p_stride, out_row_stride, n * n, n ** 3,
        cd, n, _pad(n), block_cd, alpha, apply_mask,
        num_warps=num_warps,
    )


def _launch(o4, weight, out, no, **kwargs):
    """Launch, disabling the kernel for the rest of the process on failure."""
    try:
        _launch_raw(o4, weight, out, no, **kwargs)
    except Exception as exc:  # unsupported arch, driver, or Triton regression
        disable(f'{type(exc).__name__}: {exc}')
        raise


def _reference(o4, eta2, out, no, apply_mask):
    """Same arithmetic as the kernel, expressed with the repo's einsum style."""
    out -= torch.einsum('sapcd,pb->sabcd', o4, eta2)
    out += torch.einsum('spbcd,ap->sabcd', o4, eta2)
    if apply_mask:
        out.mul_(no.reshape(1, *out.shape[1:]))
    return out


def mode_contracts(o4, eta2, out, no, apply_mask=True):
    """Apply t6 and t7 to ``out`` (= d4) in place, optionally masking at the end.

    ``out`` must own its storage and already contain the t4/t5 contributions.
    Inputs ``o4``, ``eta2`` and ``no`` are read-only.
    """
    if not can_fuse(o4, eta2, out, no):
        return _reference(o4, eta2, out, no, apply_mask)
    # A launch failure can leave ``out`` partially written, so the exception is
    # propagated: the caller must rebuild d4 from scratch rather than reuse it.
    return _mode_contracts_launch(o4, eta2, out, no, apply_mask)


_failed_grouped_t7 = set()


def _use_grouped_t7(o4, no, apply_mask, block_cd, num_warps):
    batch, n = o4.shape[:2]
    return (((n == 49 and batch in KERNEL_WIDTHS) or (n == 64 and batch == 16))
            and apply_mask and no.numel() == n**4
            and block_cd == 64 and num_warps == 4
            and not torch.backends.cuda.matmul.allow_tf32
            and not torch.is_autocast_enabled()
            and (o4.device, n) not in _failed_grouped_t7)


def _grouped_t7(o4, eta2, out, no):
    batch, n = o4.shape[:2]
    width = n ** 3
    tile, group = 64, 8
    bk = 16 if n == 49 else 64
    grid = (triton.cdiv(width, tile * group) * group * batch,)
    try:
        _grouped_t7_kernel[grid](o4, eta2, out, no, n, width, tile, bk,
                                 group, batch, num_warps=4)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        # The caller rebuilds all terms after a possible partial write.
        # Future calls retain the original t6/t7 kernels on this device.
        _failed_grouped_t7.add((o4.device, n))
        raise


def _mode_contracts_launch(o4, eta2, out, no, apply_mask):
    weight_t = eta2.t().contiguous()
    n = eta2.shape[0]
    block_cd = _env_int(_CD_ENV, DEFAULT_BLOCK_CD)
    num_warps = _env_int(_WARPS_ENV, 4)  # 4 warps wins on A100 at block 64
    # t6: fixed a (n**3), rows are b of out[s,a,b,c,d] (n**2); the contracted
    # p is the third o4 axis of o4[s,a,p,c,d], so it also steps by n**2.
    _launch(o4, weight_t, out, no, fix_o=n ** 3, fix_out=n ** 3,
            o_p_stride=n * n, out_row_stride=n * n, alpha=-1.0,
            apply_mask=False, block_cd=block_cd, num_warps=num_warps)
    # t7: fixed b (n**2), rows are a of out[s,a,b,c,d] (n**3); the contracted
    # p is the second o4 axis of o4[s,p,b,c,d], stepping by n**3.
    if _use_grouped_t7(o4, no, apply_mask, block_cd, num_warps):
        _grouped_t7(o4, eta2, out, no)
        return out
    _launch(o4, eta2, out, no, fix_o=n * n, fix_out=n * n,
            o_p_stride=n ** 3, out_row_stride=n ** 3, alpha=1.0,
            apply_mask=apply_mask, block_cd=block_cd, num_warps=num_warps)
    return out

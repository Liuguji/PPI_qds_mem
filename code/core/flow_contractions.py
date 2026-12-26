"""Inference-only contractions for batched operators and Runge–Kutta stages."""

import warnings

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@torch.no_grad()
def operator_rhs(eta2, eta4, o2, o4, no, *, out):
    """Evaluate the commutators into a caller-owned, contiguous O4 derivative.

    Inputs and the destination must be disjoint. The destination can be a
    slice of the current RK stage, so this function owns no persistent scratch.
    """
    batch, n = o4.shape[:2]
    if (out.shape != o4.shape or out.dtype != o4.dtype or
            out.device != o4.device or not out.is_contiguous()):
        raise ValueError("out must be contiguous and match o4")
    if out.data_ptr() == o4.data_ptr():
        raise ValueError("out must not overwrite o4")
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    n2, n3 = n * n, n ** 3

    # [eta4, O2]. beta=0 initializes even a recycled stage containing NaNs.
    eta4 = eta4.contiguous()
    out.view(batch, n3, n).baddbmm_(
        eta4.view(n3, n).expand(batch, -1, -1), o2, beta=0)
    # For the two middle axes, broadcasting O2 over the flattened batch
    # would replicate it. Use zero-stride expansion within each operator.
    ab_cd, a_bcd = eta4.view(n2, n, n), eta4.view(n, n, n2)
    for s in range(batch):
        out[s].view(n2, n, n).baddbmm_(
            o2[s].expand(n2, -1, -1), ab_cd, alpha=-1)
        out[s].view(n, n, n2).baddbmm_(
            o2[s].T.expand(n, -1, -1), a_bcd)
    out.view(batch * n, n3).addmm_(
        o2.reshape(batch * n, n), eta4.view(n, n3), alpha=-1)

    # [eta2, O4]. Each view preserves the canonical [s,a,b,c,d] order.
    out.view(-1, n).addmm_(o4.reshape(-1, n), eta2, alpha=-1)
    for leading, width, left, sign in (
            (batch * n2, n, eta2, 1),
            (batch * n, n2, eta2.T, -1),
            (batch, n3, eta2, 1)):
        out.view(leading, n, width).baddbmm_(
            left.expand(leading, -1, -1), o4.reshape(leading, n, width),
            alpha=sign)
    return d2, out.mul_(no.reshape(1, n, n, n, n))


if triton is not None:
    @triton.jit
    def _stage_sum_kernel(K, W, BASE, OUT, N, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = idx < N
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for r in tl.static_range(ROWS):
            # Later rows of a full operator group can start beyond INT32_MAX.
            offset = tl.full((), r, tl.int64) * N
            value = tl.load(K + offset + idx, mask=valid, other=0.)
            acc += tl.load(W + r) * value
        base = tl.load(BASE + idx, mask=valid, other=0.)
        tl.store(OUT + idx, base + acc, mask=valid)


_stage_kernel_failed = False


@torch.no_grad()
def weighted_stage(k, weights, base=None):
    """Return a fresh vector weights @ k, optionally adding the step origin."""
    global _stage_kernel_failed
    rows, size = k.shape
    if weights.shape != (rows,) or (base is not None and base.shape != (size,)):
        raise ValueError("expected k[stages, elements], weights[stages], base[elements]")
    if (triton is not None and not _stage_kernel_failed and k.is_cuda
            and base is not None and 1 <= rows <= 7 and size >= 2 ** 20
            and all(x.dtype == torch.float32 and x.device == k.device
                    and x.is_contiguous() for x in (k, weights, base))
            and torch.cuda.get_device_capability(k.device)[0] >= 7):
        out = torch.empty_like(base)
        block = 1024
        try:
            with torch.cuda.device(k.device):
                _stage_sum_kernel[(triton.cdiv(size, block),)](
                    k, weights, base, out, size, rows, block, num_warps=4)
            return out
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            del out
            _stage_kernel_failed = True
            warnings.warn(f"Fused stage kernel unavailable, using matmul ({exc})",
                          RuntimeWarning, stacklevel=2)
    result = torch.matmul(weights, k)
    if base is not None:
        result.add_(base)
    return result

"""One independent FP32 Dormand–Prince trial per Hamiltonian in a CUDA batch."""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU


@triton.jit
def _stage(K, base, out, coefficients, dt, B: tl.constexpr, SIZE: tl.constexpr,
           STAGES: tl.constexpr, ADD_BASE: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.program_id(1)
    elem = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = elem < SIZE
    idx = lane * SIZE + elem
    step = tl.load(dt + lane).to(tl.float32)
    total = tl.full((BLOCK,), 0, tl.float32)
    for stage in tl.static_range(STAGES):
        weight = step * tl.load(coefficients + stage)
        value = tl.load(K + stage * B * SIZE + idx, valid, other=0.)
        total += weight * value
    if ADD_BASE:
        total += tl.load(base + idx, valid, other=0.)
    tl.store(out + idx, total, valid)


@lru_cache(maxsize=8)
def weights(device):
    tableau = _DORMAND_PRINCE_SHAMPINE_TABLEAU
    return tuple(w.to(device=device, dtype=torch.float32) for w in (*tableau.beta, tableau.c_error))


def _combine(stages, base, coeff, dt, add_base):
    batch, size = base.shape[0], base[0].numel()
    out = torch.empty_like(base)
    _stage[(triton.cdiv(size, 512), batch)](stages, base, out, coeff, dt, batch, size,
                                            coeff.numel(), add_base, 512, num_warps=4)
    return out


def _con42(a, b, mask):
    value = torch.einsum('zabcd,zdf->zabcf', a, b)
    value.sub_(torch.einsum('zabcd,zec->zabed', a, b))
    value.add_(torch.einsum('zabcd,zbf->zafcd', a, b))
    value.sub_(torch.einsum('zabcd,zea->zebcd', a, b))
    return value.mul_(mask)


def rhs(h2, h4, ex, no):
    n = h2.shape[-1]
    ex, no = ex.view((n,)*4), no.view((n,)*4)
    energy = h2.diagonal(dim1=-2, dim2=-1)
    gap = energy.unsqueeze(2) - energy.unsqueeze(1)
    eta2 = gap * h2
    v2 = h2.clone()
    v2.diagonal(dim1=-2, dim2=-1).zero_()
    hint = h4 * ex
    vint = h4 - hint
    vint.mul_(gap[:, :, :, None, None] + gap[:, None, None, :, :]).mul_(no)
    eta4 = _con42(hint, v2, no).add_(vint)
    return (torch.bmm(eta2, h2) - torch.bmm(h2, eta2),
            _con42(eta4, h2, no).sub_(_con42(h4, eta2, no)))


def trial(h2, h4, dt, ex, no, rtol=1e-6, atol=1e-6):
    """Propose one trial for each lane; caller decides acceptance and fallback."""
    if not (h2.is_contiguous() and h4.is_contiguous() and dt.is_contiguous()
            and h2.dtype == h4.dtype == torch.float32 and h2.shape[0] == h4.shape[0] == dt.numel()):
        raise ValueError('Expected contiguous stacked FP32 H states and one dt per lane')
    coeffs = weights(h2.device)
    k2, k4 = [v.new_empty((7, *v.shape)) for v in (h2, h4)]
    state2, state4 = h2, h4
    for step in range(7):
        d2, d4 = rhs(state2, state4, ex, no)
        k2[step].copy_(d2)
        k4[step].copy_(d4)
        if step < 6:
            state2 = _combine(k2, h2, coeffs[step], dt, True)
            state4 = _combine(k4, h4, coeffs[step], dt, True)
    ratios = []
    for k, start, end in ((k2, h2, state2), (k4, h4, state4)):
        error = _combine(k, start, coeffs[-1], dt, False)
        scale = torch.maximum(start.abs(), end.abs()).mul_(rtol).add_(atol)
        ratios.append(error.div_(scale).square_().flatten(1).mean(dim=1).sqrt_())
    return state2, state4, torch.maximum(*ratios)

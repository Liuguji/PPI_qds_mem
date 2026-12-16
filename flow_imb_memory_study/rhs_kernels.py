"""Pure tensor RHS kernels; inputs are read-only and outputs own their storage.

Reference arithmetic is retained for reproducible A/B measurements. Every
reverse backend retains and evolves all six real/imaginary state components.
"""
from functools import lru_cache

import torch

from .rhs_perm import perm_add_
from .torch_flow import _build_eta_torch, _con22_torch, _con42_torch, _con24_torch


def operator_reference(eta2, eta4, o2, o4, no):
    n = eta2.shape[0]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
    d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
    d4 += torch.einsum('abcd,sbf->safcd', eta4, o2)
    d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
    d4 -= torch.einsum('sabcd,df->sabcf', o4, eta2)
    d4 += torch.einsum('sabcd,ec->sabed', o4, eta2)
    d4 -= torch.einsum('sabcd,bf->safcd', o4, eta2)
    d4 += torch.einsum('sabcd,ea->sebcd', o4, eta2)
    return d2, d4 * no.reshape(1, n, n, n, n)


def h_reference(h2, h4, ex, no):
    eta2, eta4 = _build_eta_torch(h2, h4, ex, no)
    dh2 = _con22_torch(eta2, h2)
    dh4 = _con42_torch(eta4, h2, no) + _con24_torch(eta2, h4, no)
    return eta2, eta4, dh2, dh4


def forward_reference(state, ex, no):
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_reference(h2, h4, ex, no)
    return dh2, dh4, *operator_reference(eta2, eta4, o2, o4, no)


def backward_reference(state, ex, no):
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_reference(h2, h4, ex, no)
    dr = operator_reference(eta2, eta4, o2r, o4r, no)
    di = operator_reference(eta2, eta4, o2i, o4i, no)
    return tuple(-v for v in (dh2, dh4, *dr, *di))


def operator_optimized(eta2, eta4, o2, o4, no):
    n = eta2.shape[0]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
    d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
    d4 += torch.einsum('abcd,sbf->safcd', eta4, o2)
    d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
    d4 -= torch.einsum('sabcd,df->sabcf', o4, eta2)
    d4 += torch.einsum('sabcd,ec->sabed', o4, eta2)
    d4 -= torch.einsum('sabcd,bf->safcd', o4, eta2)
    d4 += torch.einsum('sabcd,ea->sebcd', o4, eta2)
    return d2, d4.mul_(no.reshape(1, n, n, n, n))


def operator_axis_tail(eta2, eta4, o2, o4, no):
    """Inference fast path: accumulate O4/eta2 actions in canonical layout.

    Keep the first four contractions and their signs. Each remaining matrix
    multiplication writes directly into the owned accumulator; no shared RHS
    output survives across calls. Arbitrary O4 views retain the original path.
    """
    if not o4.is_contiguous() or o4.shape[0] == 0:
        return operator_optimized(eta2, eta4, o2, o4, no)
    batch, n = o4.shape[:2]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    d4 = torch.einsum('abcd,sdf->sabcf', eta4, o2).contiguous()
    d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
    # einsum hands back the t2 temporary with f innermost and d outermost, so
    # ``d4 += tmp`` would read it with a 2401-element stride.  rhs_perm fuses
    # the axis rotation into the accumulate; it returns False off CUDA/non-f32.
    tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
    if not perm_add_(tmp, d4):
        d4.add_(tmp)
    d4 -= torch.einsum('abcd,sea->sebcd', eta4, o2)
    dest = d4.reshape(-1, n)
    torch.addmm(dest, o4.reshape(-1, n), eta2,
                beta=1, alpha=-1, out=dest)
    for leading, width, left, sign in (
            (batch*n*n, n, eta2, 1),
            (batch*n, n*n, eta2.T, -1),
            (batch, n**3, eta2, 1)):
        dest = d4.reshape(leading, n, width)
        torch.baddbmm(dest, left.expand(leading, -1, -1),
                      o4.reshape(leading, n, width),
                      beta=1, alpha=sign, out=dest)
    return d2, d4.mul_(no.reshape(1, n, n, n, n))


def con42_owned(a, b, no):
    """Mask the owned accumulator without flattening a strided result."""
    con = torch.einsum('abcd,df->abcf', a, b)
    con -= torch.einsum('abcd,ec->abed', a, b)
    con += torch.einsum('abcd,bf->afcd', a, b)
    con -= torch.einsum('abcd,ea->ebcd', a, b)
    return con.mul_(no.reshape(a.shape))


def build_eta_optimized(h2, h4, ex, no):
    n = h2.shape[0]
    energy = h2.diagonal()
    gap2 = energy[:, None] - energy[None, :]
    eta2 = gap2 * h2
    v2 = h2.clone()
    v2.fill_diagonal_(0)
    hint0 = h4 * ex.reshape(h4.shape)
    vint = h4 - hint0
    eta4 = con42_owned(hint0, v2, no)
    # [diag(H2), V4]_{abcd} = (Ea-Eb+Ec-Ed) V4_{abcd}.
    vint.mul_(gap2.reshape(n, n, 1, 1) + gap2.reshape(1, 1, n, n))
    vint.mul_(no.reshape(h4.shape))
    return eta2, eta4.add_(vint)


def h_optimized(h2, h4, ex, no, reverse=False):
    eta2, eta4 = build_eta_optimized(h2, h4, ex, no)
    if reverse:
        # Only fresh eta is mutated; H and the solver's state remain read-only.
        eta2.neg_()
        eta4.neg_()
    dh2 = _con22_torch(eta2, h2)
    dh4 = con42_owned(eta4, h2, no)
    dh4.sub_(con42_owned(h4, eta2, no))
    return eta2, eta4, dh2, dh4


def forward_optimized(state, ex, no):
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no)
    return dh2, dh4, *operator_optimized(eta2, eta4, o2, o4, no)


def backward_optimized(state, ex, no):
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no, reverse=True)
    dr = operator_optimized(eta2, eta4, o2r, o4r, no)
    di = operator_optimized(eta2, eta4, o2i, o4i, no)
    return dh2, dh4, *dr, *di


def forward_axis_tail(state, ex, no):
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no)
    return dh2, dh4, *operator_axis_tail(eta2, eta4, o2, o4, no)


def backward_axis_tail(state, ex, no):
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no, reverse=True)
    dr = operator_axis_tail(eta2, eta4, o2r, o4r, no)
    di = operator_axis_tail(eta2, eta4, o2i, o4i, no)
    return dh2, dh4, *dr, *di


@lru_cache(maxsize=5)
def get_kernels(backend):
    if backend == 'reference':
        return forward_reference, backward_reference, h_reference
    if backend == 'optimized':
        return forward_optimized, backward_optimized, h_optimized
    if backend == 'axis_tail':
        return forward_axis_tail, backward_axis_tail, h_optimized
    if backend == 'compiled':
        # ODE stages retain prior outputs. Start without CUDA graph pool reuse.
        return tuple(torch.compile(fn, fullgraph=True,
                     options={'triton.cudagraphs': False})
                     for fn in (forward_optimized, backward_optimized, h_optimized))
    if backend == 'fused':
        from .rhs_triton import forward_fused, backward_fused
        return forward_fused, backward_fused, h_optimized
    raise ValueError("rhs_backend must be 'reference', 'optimized', 'axis_tail', 'compiled' or 'fused'")

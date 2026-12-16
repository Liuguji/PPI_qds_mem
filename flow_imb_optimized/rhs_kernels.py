"""Pure tensor RHS kernels; inputs are read-only and outputs own their storage.

Reference arithmetic is retained for reproducible A/B measurements. Every
reverse backend retains and evolves all six real/imaginary state components.
"""
from functools import lru_cache, partial

import torch

from .kernels import head_middle
from .kernels.perm_accum import perm_add
from .kernels.triton_fused4 import available_for as fused4_available, fused4_head
from .optimization import RHS_BACKENDS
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


def head_terms(eta4, o2, batch, n, *, out=None):
    """The four ``eta4 x o2`` mode products that open the operator RHS.

    ``torch.einsum`` has no ``out=`` argument, so the plain ``d4 -=
    einsum(...)`` form materialises a full ``batch*n**4`` temporary for every
    term and then reads it back: about 4.2 GiB of traffic per accumulation at
    n=49, b=49.  The first and last terms can instead be written as a GEMM that
    accumulates straight into ``d4``:

        t0: d4[s,(a,b,c),f] += sum_d eta4[(a,b,c),d] * o2[s,d,f]
        t3: d4[(s,e),(b,c,d)] -= sum_a o2[(s,e),a] * eta4[a,(b,c,d)]

    Both are ordinary BLAS calls over the same flattening the einsum uses, so
    the result is bitwise identical.  t1/t2 contract a middle index and would
    need a Python loop of ``n`` batched GEMMs, which costs more than it saves
    at every shape measured, so they keep the einsum form; t2's accumulate is
    additionally fused with the axis rotation the einsum returns (see
    ``kernels/perm_accum.py``), which removes the strided read and stays
    bitwise identical. Set QDS_N49_FUSED_HEAD=1 to use the alternate t0/t1/t2
    GEMM layouts and single Triton accumulation on supported n=49 shards.
    """
    n3 = n * n * n
    d4 = out if out is not None else torch.empty(
        (batch, n, n, n, n), device=o2.device, dtype=o2.dtype)
    # The fused head includes t0. Failed launches can leave partial
    # writes, so the beta=0 GEMM initializes dst again before the fallback.
    fused = (head_middle.available_for(d4, eta4, o2)
             and head_middle.try_accumulate(d4, eta4, o2))
    if not fused:
        dest = d4.view(batch, n3, n)
        left = eta4.reshape(n3, n).expand(batch, -1, -1)
        torch.baddbmm(dest, left, o2, beta=0, alpha=1, out=dest)
        del left
        d4 -= torch.einsum('abcd,sec->sabed', eta4, o2)
        tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
        if not perm_add(d4, tmp):
            d4.add_(tmp)
    dest = d4.view(batch * n, n3)
    torch.addmm(dest, o2.reshape(batch * n, n), eta4.reshape(n, n3),
                beta=1, alpha=-1, out=dest)
    return d4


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
    d4 = head_terms(eta4, o2, batch, n)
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


def operator_axis_first(eta2, eta4, o2, o4, no):
    """Prototype: write all four eta4 x O2 terms with direct BLAS output.

    Term 2/3 are looped over the batch index to avoid materializing a full
    repeated O2 operand. This is a performance candidate, not a default path.
    """
    if not o4.is_contiguous() or o4.shape[0] == 0:
        return operator_optimized(eta2, eta4, o2, o4, no)
    batch, n = o4.shape[:2]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    d4 = torch.empty_like(o4)
    eta4_flat = eta4.reshape(n**3, n)
    # + eta4[a,b,c,d] o2[s,d,f]
    dest = d4.view(batch, n**3, n)
    torch.baddbmm(dest, eta4_flat.expand(batch, -1, -1), o2,
                  beta=0, alpha=1, out=dest)
    # The per-s loops keep the repeated O2 operand at n*n*N, not b*n*n*N.
    for s in range(batch):
        # - eta4[a,b,c,d] o2[s,e,c]
        dest_ab = d4[s].view(n*n, n, n)
        torch.baddbmm(dest_ab, o2[s].expand(n*n, -1, -1),
                      eta4.view(n*n, n, n), beta=1, alpha=-1, out=dest_ab)
        # + eta4[a,b,c,d] o2[s,b,f]
        dest_a = d4[s].view(n, n, n*n)
        torch.baddbmm(dest_a, o2[s].transpose(0, 1).expand(n, -1, -1),
                      eta4.view(n, n, n*n), beta=1, alpha=1, out=dest_a)
        # - eta4[a,b,c,d] o2[s,e,a]
        dest_e = d4[s].view(n, n**3)
        torch.addmm(dest_e, o2[s], eta4.view(n, n**3),
                    beta=1, alpha=-1, out=dest_e)
    # The O4 x eta2 tail is identical to operator_axis_tail; the first-four
    # replacement must not drop these four terms.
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


def forward_axis_first(state, ex, no, out=None):
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no)
    d2, d4 = operator_axis_first(eta2, eta4, o2, o4, no)
    if out is None:
        return dh2, dh4, d2, d4
    if len(out) != 4:
        raise ValueError('forward RHS out must have four component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    out[2].copy_(d2)
    out[3].copy_(d4)
    return out


def backward_axis_first(state, ex, no, out=None):
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no, reverse=True)
    if out is None:
        dr = operator_axis_first(eta2, eta4, o2r, o4r, no)
        di = operator_axis_first(eta2, eta4, o2i, o4i, no)
        return dh2, dh4, *dr, *di
    if len(out) != 6:
        raise ValueError('backward RHS out must have six component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    dr = operator_axis_first(eta2, eta4, o2r, o4r, no)
    out[2].copy_(dr[0])
    out[3].copy_(dr[1])
    del dr
    di = operator_axis_first(eta2, eta4, o2i, o4i, no)
    out[4].copy_(di[0])
    out[5].copy_(di[1])
    return out


forward_axis_first.supports_out = True
backward_axis_first.supports_out = True


def operator_axis_tail_k(eta2, eta4, o2, o4, no, *, out=None):
    """``operator_axis_tail`` with t6/t7 and the mask folded into Triton.

    At n=64 the four t0/t1/t4/t5 terms use the fused Triton head, where the
    former 49-to-64 padding waste disappears.  Other sizes keep t4/t5 on
    vendor BLAS because they are tall GEMMs that already reach 11-15 TFLOPS.
    t6/t7 remain the contractions that ``baddbmm`` splits into batches of tiny
    n x n products; the tail kernel keeps (c, d) as one long N axis and applies
    the antisymmetry mask in the t7 epilogue, so the separate ``d4 * no`` pass
    disappears.
    """
    from .kernels.triton_tail import available_for, mode_contracts

    if out is not None:
        if (out.shape != o4.shape or out.dtype != o4.dtype or out.device != o4.device
                or not out.is_contiguous()):
            raise ValueError('invalid contiguous O4 output destination')
        if any(torch._C._overlaps(out, value) for value in (eta2, eta4, o2, o4, no)):
            raise ValueError('O4 output must not overlap an input')
    if not o4.is_contiguous() or o4.shape[0] == 0:
        d2, d4 = operator_optimized(eta2, eta4, o2, o4, no)
        if out is not None:
            out.copy_(d4)
            d4 = out
        return d2, d4
    if out is None and not available_for(o4, eta2, no):
        # Without Triton the einsum fallback is slower than the BLAS tail, so
        # use the plain axis_tail path instead of a slow reference expression.
        return operator_axis_tail(eta2, eta4, o2, o4, no)
    batch, n = o4.shape[:2]
    d2 = torch.matmul(eta2, o2) - torch.matmul(o2, eta2)
    tail_available = available_for(o4, eta2, no)
    fused = False
    if tail_available and fused4_available(eta2, eta4, o2, o4):
        try:
            d4 = fused4_head(eta2, eta4, o2, o4, out=out)
            fused = True
        except Exception:
            fused = False
    if not fused:
        d4 = head_terms(eta4, o2, batch, n, out=out)
        # t4 then t5, exactly as in operator_axis_tail.
        dest = d4.reshape(-1, n)
        torch.addmm(dest, o4.reshape(-1, n), eta2, beta=1, alpha=-1, out=dest)
        dest = d4.reshape(batch * n * n, n, n)
        torch.baddbmm(dest, eta2.expand(batch * n * n, -1, -1),
                      o4.reshape(batch * n * n, n, n),
                      beta=1, alpha=1, out=dest)
    if not tail_available:
        for leading, width, left, sign in (
                (batch*n, n*n, eta2.T, -1), (batch, n**3, eta2, 1)):
            dest = d4.reshape(leading, n, width)
            torch.baddbmm(dest, left.expand(leading, -1, -1),
                          o4.reshape(leading, n, width), beta=1, alpha=sign, out=dest)
        return d2, d4.mul_(no.reshape(1, n, n, n, n))
    # t6, t7 and the mask.  A failed launch may have left d4 half written, so
    # recompute the whole operator through the pure-BLAS path.
    try:
        mode_contracts(o4, eta2, d4, no, apply_mask=True)
    except Exception:
        # Pure BLAS restarts from a fresh head after a possibly partial write.
        d2, fresh = operator_axis_tail(eta2, eta4, o2, o4, no)
        if out is not None:
            out.copy_(fresh)
            fresh = out
        return d2, fresh
    return d2, d4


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


def build_eta_fused(h2, h4, ex, no):
    """Same eta as :func:`build_eta_optimized` with the n**4 elementwise pass fused.

    ``hint0`` and the diagonal--offdiagonal cross term are produced by a single
    kernel instead of four separate ``n**4`` sweeps, and the ``n**4``
    ``gap[a, b] + gap[c, d]`` broadcast operand is never materialised.  The
    diagonal commutator can now use a sparse update for canonical masks.
    """
    from .kernels import eta_hint_vint
    from .kernels.triton_eta import DiagonalLaunchError, try_diag_action

    n = h2.shape[0]
    energy = h2.diagonal()
    gap2 = energy[:, None] - energy[None, :]
    eta2 = gap2 * h2
    v2 = h2.clone()
    v2.fill_diagonal_(0)
    hint0, vint = eta_hint_vint(h4, energy, ex, no)
    try:
        if try_diag_action(hint0, v2, vint, ex, no):
            return eta2, vint
    except DiagonalLaunchError:
        # A failed launch may have modified vint before raising.
        hint0, vint = eta_hint_vint(h4, energy, ex, no)
    eta4 = con42_owned(hint0, v2, no)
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


def _con42_axis(a, b, no):
    """Accumulate the four mode products directly into a private contiguous tensor."""
    n = a.shape[0]
    result = torch.mm(a.view(n**3, n), b).view_as(a)
    # Broadcast only the small left factor. The tensor keeps its original
    # layout for both middle contractions (over c and b, respectively).
    for count, width, left, sign in (
            (n*n, n, b, -1), (n, n*n, b.T, 1)):
        dest = result.view(count, n, width)
        torch.baddbmm(dest, left.expand(count, -1, -1), a.view(count, n, width),
                      beta=1, alpha=sign, out=dest)
    dest = result.view(n, n**3)
    torch.addmm(dest, b, a.view(n, n**3), beta=1, alpha=-1, out=dest)
    return result.mul_(no.reshape_as(a))


def h_optimized_fused(h2, h4, ex, no, reverse=False):
    """``h_optimized`` with the fused eta assembly."""
    eta2, eta4 = build_eta_fused(h2, h4, ex, no)
    if reverse:
        # Only freshly generated eta is mutated; H and the solver state stay read-only.
        eta2.neg_()
        eta4.neg_()
    dh2 = _con22_torch(eta2, h2)
    # For large contiguous H states the two middle products can be
    # batched directly on their axes, without transposing the n**4 input.
    contract = con42_owned
    if (h4.is_cuda and torch.version.hip is None and h2.shape[0] >= 49 and h2.dtype == h4.dtype == torch.float32
            and not torch.is_grad_enabled() and not torch.is_autocast_enabled()
            and not torch.backends.cuda.matmul.allow_tf32
            and all(x.is_contiguous() and not x.is_neg() for x in (h4, h2, eta4, eta2))):
        contract = _con42_axis
    dh4 = contract(eta4, h2, no)
    dh4.sub_(contract(h4, eta2, no))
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


def forward_axis_tail(state, ex, no, out=None):
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no)
    d2, d4 = operator_axis_tail(eta2, eta4, o2, o4, no)
    if out is None:
        return dh2, dh4, d2, d4
    if len(out) != 4:
        raise ValueError('forward RHS out must have four component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    out[2].copy_(d2)
    out[3].copy_(d4)
    return out


def backward_axis_tail(state, ex, no, out=None):
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized(h2, h4, ex, no, reverse=True)
    if out is None:
        dr = operator_axis_tail(eta2, eta4, o2r, o4r, no)
        di = operator_axis_tail(eta2, eta4, o2i, o4i, no)
        return dh2, dh4, *dr, *di
    if len(out) != 6:
        raise ValueError('backward RHS out must have six component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    dr = operator_axis_tail(eta2, eta4, o2r, o4r, no)
    out[2].copy_(dr[0])
    out[3].copy_(dr[1])
    del dr
    di = operator_axis_tail(eta2, eta4, o2i, o4i, no)
    out[4].copy_(di[0])
    out[5].copy_(di[1])
    return out


forward_axis_tail.supports_out = True
backward_axis_tail.supports_out = True


def forward_axis_tail_eta(state, ex, no, out=None):
    """``axis_tail`` operator path with the fused eta assembly."""
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized_fused(h2, h4, ex, no)
    d2, d4 = operator_axis_tail(eta2, eta4, o2, o4, no)
    if out is None:
        return dh2, dh4, d2, d4
    if len(out) != 4:
        raise ValueError('forward RHS out must have four component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    out[2].copy_(d2)
    out[3].copy_(d4)
    return out


def backward_axis_tail_eta(state, ex, no, out=None):
    """``axis_tail`` operator path with the fused eta assembly."""
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized_fused(h2, h4, ex, no, reverse=True)
    if out is None:
        dr = operator_axis_tail(eta2, eta4, o2r, o4r, no)
        di = operator_axis_tail(eta2, eta4, o2i, o4i, no)
        return dh2, dh4, *dr, *di
    if len(out) != 6:
        raise ValueError('backward RHS out must have six component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    dr = operator_axis_tail(eta2, eta4, o2r, o4r, no)
    out[2].copy_(dr[0])
    out[3].copy_(dr[1])
    del dr
    di = operator_axis_tail(eta2, eta4, o2i, o4i, no)
    out[4].copy_(di[0])
    out[5].copy_(di[1])
    return out


forward_axis_tail_eta.supports_out = True
backward_axis_tail_eta.supports_out = True


def forward_axis_tail_k(state, ex, no, out=None, *, direct_out=True):
    """``axis_tail`` operator path with the fused t6/t7 Triton kernel."""
    h2, h4, o2, o4 = state
    eta2, eta4, dh2, dh4 = h_optimized_fused(h2, h4, ex, no)
    if out is not None and len(out) != 4:
        raise ValueError('forward RHS out must have four component views')
    d2, d4 = operator_axis_tail_k(eta2, eta4, o2, o4, no,
                                out=out[3] if out is not None and direct_out else None)
    if out is None:
        return dh2, dh4, d2, d4
    if len(out) != 4:
        raise ValueError('forward RHS out must have four component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    out[2].copy_(d2)
    out[3].copy_(d4)
    return out


def backward_axis_tail_k(state, ex, no, out=None, *, direct_out=True):
    """``axis_tail`` operator path with the fused t6/t7 Triton kernel."""
    h2, h4, o2r, o4r, o2i, o4i = state
    eta2, eta4, dh2, dh4 = h_optimized_fused(h2, h4, ex, no, reverse=True)
    if out is None:
        dr = operator_axis_tail_k(eta2, eta4, o2r, o4r, no)
        di = operator_axis_tail_k(eta2, eta4, o2i, o4i, no)
        return dh2, dh4, *dr, *di
    if len(out) != 6:
        raise ValueError('backward RHS out must have six component views')
    out[0].copy_(dh2)
    out[1].copy_(dh4)
    dr = operator_axis_tail_k(eta2, eta4, o2r, o4r, no,
                             out=out[3] if direct_out else None)
    out[2].copy_(dr[0])
    out[3].copy_(dr[1])
    del dr
    di = operator_axis_tail_k(eta2, eta4, o2i, o4i, no,
                             out=out[5] if direct_out else None)
    out[4].copy_(di[0])
    out[5].copy_(di[1])
    return out


forward_axis_tail_k.supports_out = True
backward_axis_tail_k.supports_out = True


@lru_cache(maxsize=len(RHS_BACKENDS))
def get_kernels(backend, direct_out=True):
    if backend == 'reference':
        return forward_reference, backward_reference, h_reference
    if backend == 'optimized':
        return forward_optimized, backward_optimized, h_optimized
    if backend == 'axis_tail':
        return forward_axis_tail, backward_axis_tail, h_optimized
    if backend == 'axis_first':
        return forward_axis_first, backward_axis_first, h_optimized
    if backend == 'axis_tail_k':
        if not direct_out:
            functions = tuple(partial(fn, direct_out=False)
                              for fn in (forward_axis_tail_k, backward_axis_tail_k))
            for fn in functions:
                fn.supports_out = True
            return *functions, h_optimized_fused
        return forward_axis_tail_k, backward_axis_tail_k, h_optimized_fused
    if backend == 'axis_tail_eta':
        return forward_axis_tail_eta, backward_axis_tail_eta, h_optimized_fused
    if backend == 'compiled':
        # ODE stages retain prior outputs. Start without CUDA graph pool reuse.
        return tuple(torch.compile(fn, fullgraph=True,
                     options={'triton.cudagraphs': False})
                     for fn in (forward_optimized, backward_optimized, h_optimized))
    raise ValueError(f'rhs_backend must be one of {RHS_BACKENDS}; got {backend!r}')

"""Optional fused assembly of three eta4 x O2 products at n=49."""
import os

import torch

from .eta_widths import KERNEL_WIDTHS

try:
    import triton
    import triton.language as tl
except Exception:  # Optional on CPU hosts or installations without a usable Triton.
    triton = tl = None


_used = set()
_failed = set()


def enabled():
    return os.environ.get('QDS_N49_FUSED_HEAD') == '1'


def used_shapes():
    """Successful (CUDA device index, batch width) pairs in this process."""
    return sorted(_used)


def reset_used_shapes():
    """Begin a fresh dispatch observation; retain the failed-shape fallback."""
    _used.clear()


def failed_shapes():
    """(CUDA device index, batch width) pairs disabled after a failed attempt."""
    return sorted(_failed)


def available_for(dst, eta4, o2):
    if not enabled() or triton is None or not dst.is_cuda or torch.version.hip is not None:
        return False
    return (dst.ndim == 5 and dst.shape[0] in KERNEL_WIDTHS and dst.shape[1:] == (49,) * 4
            and eta4.shape == dst.shape[1:] and o2.shape == (dst.shape[0], 49, 49)
            and dst.device == eta4.device == o2.device
            and dst.dtype == eta4.dtype == o2.dtype == torch.float32
            and dst.is_contiguous() and eta4.is_contiguous() and o2.is_contiguous()
            and not torch.backends.cuda.matmul.allow_tf32
            and (dst.device.index, dst.shape[0]) not in _failed)


if triton is not None:
    @triton.jit
    def _accumulate_middle(out, t0, t1, t2, count: tl.constexpr, n: tl.constexpr,
                           s0: tl.constexpr, a0: tl.constexpr, b0: tl.constexpr,
                           c0: tl.constexpr, d0: tl.constexpr,
                           s1: tl.constexpr, a1: tl.constexpr, b1: tl.constexpr,
                           c1: tl.constexpr, d1: tl.constexpr,
                           s2: tl.constexpr, a2: tl.constexpr, b2: tl.constexpr,
                           c2: tl.constexpr, d2: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0) * block + tl.arange(0, block)
        valid = i < count
        d, c = i % n, i // n % n
        b, a, s = i // (n*n) % n, i // (n**3) % n, i // (n**4)
        j0 = s*s0 + a*a0 + b*b0 + c*c0 + d*d0
        j1 = s*s1 + a*a1 + b*b1 + c*c1 + d*d1
        j2 = s*s2 + a*a2 + b*b2 + c*c2 + d*d2
        value = (tl.load(t0+j0, valid, 0.) - tl.load(t1+j1, valid, 0.)) + tl.load(t2+j2, valid, 0.)
        tl.store(out+i, value, valid)


def try_accumulate(dst, eta4, o2):
    """Write t0-t1+t2 after available_for. On failure the caller must reset dst."""
    key = (dst.device.index, dst.shape[0])
    try:
        from . import native_head
        if native_head.try_head(dst, eta4, o2):
            _used.add(key)
            return True
        # Reversing the operands changes the BLAS output strides. Read both
        # layouts directly, in the same operation order as two eager updates.
        # One tall GEMM in place of the batch of narrow products. Consume
        # the (a,b,c,s,d) result directly, without a transpose/copy.
        t0 = torch.einsum('abcd,sdf->sabcf', eta4, o2)
        t1 = torch.einsum('sec,abcd->sabed', o2, eta4)
        t2 = torch.einsum('sbf,abcd->safcd', o2, eta4)
        with torch.cuda.device(dst.device):
            _accumulate_middle[(triton.cdiv(dst.numel(), 512),)](
                dst, t0, t1, t2, dst.numel(), eta4.shape[0], *t0.stride(), *t1.stride(), *t2.stride(), 512)
    except Exception:
        _failed.add(key)
        return False
    _used.add(key)
    return True

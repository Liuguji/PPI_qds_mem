"""Parity and dispatch checks for the fused t2 axis-rotation accumulate.

``head_terms`` keeps t1/t2 as einsum, and ``einsum('abcd,sbf->safcd')`` returns
a view whose innermost axis is ``f`` while ``d4`` keeps ``d`` innermost.  The
kernel in ``kernels.perm_accum.py`` rotates the (d, f) plane in registers so
both sides are coalesced.  These tests pin the fallback contract, the layout
validation and the bit-exactness of the fused path.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.kernels import perm_accum
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

CUDA = torch.cuda.is_available()


def _inputs(n, batch, dtype=torch.float32, device='cpu', seed=7):
    generator = torch.Generator(device='cpu').manual_seed(seed + n * 31 + batch)
    h2 = torch.randn(n, n, generator=generator, dtype=dtype).mul_(0.05)
    h2.diagonal().copy_(torch.linspace(-1.0, 1.0, n, dtype=dtype))
    h4 = torch.randn((n,) * 4, generator=generator, dtype=dtype).mul_(0.01)
    o2 = torch.randn(batch, n, n, generator=generator, dtype=dtype).mul_(0.02)
    o4 = torch.randn((batch,) + (n,) * 4, generator=generator, dtype=dtype).mul_(0.01)
    ex = _ex_helper_torch(n, 'cpu').to(dtype)
    no = _no_helper_torch(n, 'cpu').to(dtype)
    return (h2.to(device), h4.to(device), o2.to(device), o4.to(device),
            ex.to(device), no.to(device))


class PermAccumContractTests(unittest.TestCase):
    @torch.no_grad()
    def test_cpu_tensor_falls_back_without_writing(self):
        _h2, _h4, o2, _o4, _ex, _no = _inputs(3, 2)
        eta4 = torch.randn((3,) * 4)
        tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
        dst = torch.zeros((2,) + (3,) * 4)
        self.assertFalse(perm_accum.perm_add(dst, tmp))
        self.assertEqual(float(dst.abs().sum()), 0.0)

    def test_layout_contract_rejects_other_views(self):
        n, batch = 4, 2
        eta4 = torch.randn((n,) * 4)
        o2 = torch.randn(batch, n, n)
        contiguous = torch.einsum('abcd,sbf->safcd', eta4, o2).contiguous()
        self.assertNotEqual(tuple(contiguous.stride()),
                            perm_accum.expected_stride(n, batch))
        self.assertFalse(perm_accum.available_for(
            torch.zeros((batch,) + (n,) * 4), contiguous))
        self.assertEqual(perm_accum.expected_stride(n, batch),
                         (n, batch * n ** 3, 1, batch * n ** 2, batch * n))

    @torch.no_grad()
    def test_head_terms_matches_einsum_expression(self):
        for n, batch in ((2, 2), (3, 2), (8, 3)):
            h2, h4, o2, o4, ex, no = _inputs(n, batch)
            eta2, eta4, _dh2, _dh4 = kernels.h_optimized(h2, h4, ex, no)
            reference = torch.einsum('abcd,sdf->sabcf', eta4, o2)
            reference -= torch.einsum('abcd,sec->sabed', eta4, o2)
            reference += torch.einsum('abcd,sbf->safcd', eta4, o2)
            reference -= torch.einsum('abcd,sea->sebcd', eta4, o2)
            actual = kernels.head_terms(eta4, o2, batch, n)
            torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
            self.assertTrue(actual.is_contiguous())


@unittest.skipUnless(CUDA and perm_accum._available(), 'needs CUDA and Triton')
class PermAccumCudaTests(unittest.TestCase):
    @torch.no_grad()
    def test_kernel_is_bitwise_equal_to_add(self):
        for n, batch in ((49, 3), (49, 17)):
            _h2, _h4, o2, _o4, _ex, _no = _inputs(n, batch, device='cuda')
            eta4 = torch.randn((n,) * 4, device='cuda')
            tmp = torch.einsum('abcd,sbf->safcd', eta4, o2)
            self.assertEqual(tuple(tmp.stride()),
                             perm_accum.expected_stride(n, batch))
            dst = torch.zeros((batch,) + (n,) * 4, device='cuda')
            self.assertTrue(perm_accum.perm_add(dst, tmp))
            self.assertTrue(torch.equal(dst, tmp))

    @torch.no_grad()
    def test_axis_tail_k_is_bit_identical_with_kernel(self):
        n, batch = 49, 3
        h2, h4, o2, o4, ex, no = _inputs(n, batch, device='cuda')
        eta2, eta4, _dh2, _dh4 = kernels.h_optimized(h2, h4, ex, no)
        used = []
        fallback = kernels.perm_add

        def spy(dst, src):
            handled = fallback(dst, src)
            used.append(handled)
            return handled

        with patch.object(kernels, 'perm_add', spy):
            fused = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        with patch.object(perm_accum, '_FAILED', True):
            plain = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        self.assertTrue(any(used), 'kernel should handle the t2 accumulate')
        for a, b in zip(fused, plain):
            self.assertTrue(torch.equal(a, b))


if __name__ == '__main__':
    unittest.main()

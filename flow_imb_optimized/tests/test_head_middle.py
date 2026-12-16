"""Gates and safe recovery for the optional n=49 middle head terms."""
import os
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from flow_imb_optimized import rhs_kernels
from flow_imb_optimized.kernels import head_middle
from flow_imb_optimized.tests._eta_widths import KERNEL_WIDTHS, require_cuda_memory


class HeadMiddleTests(unittest.TestCase):
    def test_dispatch_contract_and_hot_switch(self):
        def tensor(shape, **kwargs):
            defaults = dict(shape=shape, ndim=len(shape), device=torch.device('cuda:1'),
                            is_cuda=True, dtype=torch.float32)
            result = Mock(**dict(defaults, **kwargs))
            result.is_contiguous.return_value = True
            return result

        with patch.dict(os.environ, {'QDS_N49_FUSED_HEAD': '0'}), \
                patch.object(head_middle, 'triton', object()), \
                patch.object(torch.backends.cuda, 'matmul', SimpleNamespace(allow_tf32=False)), \
                patch.object(torch.version, 'hip', None), \
                patch.object(head_middle, '_failed', set()):
            shape = (49,) * 4
            eta4 = tensor(shape)
            for width in range(9, 100):
                out = tensor((width, *shape))
                o2 = tensor((width, 49, 49))
                os.environ['QDS_N49_FUSED_HEAD'] = '0'
                self.assertFalse(head_middle.available_for(out, eta4, o2))
                os.environ['QDS_N49_FUSED_HEAD'] = '1'
                self.assertEqual(head_middle.available_for(out, eta4, o2), width in KERNEL_WIDTHS)
            out, o2 = tensor((11, *shape)), tensor((11, 49, 49))
            for value in (out, eta4, o2):
                value.is_contiguous.return_value = False
                self.assertFalse(head_middle.available_for(out, eta4, o2))
                value.is_contiguous.return_value = True
            self.assertFalse(head_middle.available_for(out, eta4, tensor(o2.shape, dtype=torch.float64)))
            self.assertFalse(head_middle.available_for(out, tensor(shape, device=torch.device('cuda:0')), o2))
            self.assertFalse(head_middle.available_for(out, tensor((48,) * 4), o2))
            head_middle._failed.add((1, 11))
            self.assertFalse(head_middle.available_for(out, eta4, o2))

    def test_failure_after_partial_write_restores_original_head(self):
        n, batch = 4, 3
        rng = torch.Generator().manual_seed(27)
        eta4 = torch.randn((n,) * 4, generator=rng)
        o2 = torch.randn(batch, n, n, generator=rng)
        expected = rhs_kernels.head_terms(eta4, o2, batch, n)
        out = torch.empty_like(expected)

        def fail_after_write(dst, *_args):
            dst[0].fill_(float('nan'))
            raise RuntimeError('injected mid-launch failure')

        launch = {(1,): fail_after_write}
        with patch.object(head_middle, 'available_for', return_value=True), \
                patch.object(head_middle, 'triton', SimpleNamespace(cdiv=lambda *_: 1)), \
                patch.object(torch.cuda, 'device', return_value=nullcontext()), \
                patch.object(head_middle, '_accumulate_middle', launch, create=True), \
                patch.object(head_middle, '_failed', set()):
            self.assertIs(rhs_kernels.head_terms(eta4, o2, batch, n, out=out), out)
            self.assertEqual(head_middle.failed_shapes(), [(None, batch)])
        self.assertTrue(torch.equal(out, expected))

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None and head_middle.triton is not None,
                         'requires CUDA and Triton')
    def test_cuda_head_matches_original_at_all_supported_widths(self):
        n = 49
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        with patch.dict(os.environ), \
                patch.object(head_middle, '_used', set()), patch.object(head_middle, '_failed', set()):
            eta4 = torch.randint(-2, 3, (n,) * 4, device='cuda', dtype=torch.float32)
            for width in KERNEL_WIDTHS:
                with self.subTest(width=width):
                    require_cuda_memory(n, width, slabs=5)  # dst, reference and three products
                    o2 = torch.randint(-2, 3, (width, n, n), device='cuda', dtype=torch.float32)
                    os.environ['QDS_N49_FUSED_HEAD'] = '0'
                    expected = rhs_kernels.head_terms(eta4, o2, width, n)
                    os.environ['QDS_N49_FUSED_HEAD'] = '1'
                    actual = torch.empty_like(expected)
                    self.assertIs(rhs_kernels.head_terms(eta4, o2, width, n, out=actual), actual)
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertIn((actual.device.index, width), head_middle.used_shapes())
                    del actual, expected
            self.assertEqual(head_middle.failed_shapes(), [])

    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None and head_middle.triton is not None,
                         'requires CUDA and Triton')
    @torch.no_grad()
    def test_three_products_match_prior_float_head(self):
        n = 49
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        gen = torch.Generator(device='cuda').manual_seed(431)
        with patch.dict(os.environ, {'QDS_N49_FUSED_HEAD': '1'}), \
                patch.object(head_middle, '_used', set()), patch.object(head_middle, '_failed', set()):
            eta = torch.randn((n,) * 4, generator=gen, device='cuda', dtype=torch.float32)
            for width in KERNEL_WIDTHS:
                with self.subTest(width=width):
                    require_cuda_memory(n, width, slabs=5)  # dst, reference and three products
                    op = torch.randn((width, n, n), generator=gen, device='cuda', dtype=torch.float32)
                    expected = eta.new_empty((width, n, n, n, n))
                    t0 = expected.view(width, n**3, n)
                    torch.baddbmm(t0, eta.view(n**3, n).expand(width, -1, -1), op, beta=0, out=t0)
                    expected.sub_(torch.einsum('sec,abcd->sabed', op, eta))
                    expected.add_(torch.einsum('sbf,abcd->safcd', op, eta))
                    target = expected.view(width*n, n**3)
                    torch.addmm(target, op.view(width*n,n), eta.view(n,n**3),
                                beta=1, alpha=-1, out=target)
                    actual = rhs_kernels.head_terms(eta, op, width, n)
                    self.assertIn((actual.device.index, width), head_middle.used_shapes())
                    self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
                    del target, t0, expected, actual

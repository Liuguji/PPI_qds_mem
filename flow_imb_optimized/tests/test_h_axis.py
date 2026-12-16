"""Parity, dispatch and input ownership for the fused H derivative."""
import unittest
from unittest.mock import patch

import torch

from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


def _inputs(n, device, offset=0, dtype=torch.float32):
    rng = torch.Generator(device=device).manual_seed(91273 + 5*n + offset)
    h2 = torch.randn(n, n, dtype=dtype, device=device, generator=rng)
    storage = torch.randn(n**4 + offset, dtype=dtype, device=device, generator=rng)
    h4 = storage[offset:].view((n,)*4)
    return h2, h4, _ex_helper_torch(n, device), _no_helper_torch(n, device)


class HAxisTests(unittest.TestCase):
    @torch.no_grad()
    def test_mode_order_and_mask(self):
        # BLAS implementations need not round identically on CPU. Check the
        # formula with independent, nonsymmetric inputs and a non-binary mask.
        for n in (3, 8, 13):
            with self.subTest(n=n):
                b, a, _, _ = _inputs(n, 'cpu', offset=1, dtype=torch.float64)
                mask = torch.linspace(-1., 1., a.numel(), dtype=a.dtype)
                for m in (mask, mask.view_as(a)):
                    expected = kernels.con42_owned(a, b, m)
                    actual = kernels._con42_axis(a, b, m)
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                    self.assertTrue(actual.is_contiguous())

    @torch.no_grad()
    def test_cpu_keeps_einsum(self):
        with patch.object(kernels, '_con42_axis', side_effect=AssertionError('CPU dispatch')):
            kernels.h_optimized_fused(*_inputs(32, 'cpu'))

    def test_recompute_backend(self):
        for direct_out in (True, False):
            self.assertIs(kernels.get_kernels('axis_tail_k', direct_out)[2],
                          kernels.h_optimized_fused)


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None, 'Needs CUDA')
class HAxisCudaTests(unittest.TestCase):
    def setUp(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False

    @torch.no_grad()
    def test_stage_rhs_bitwise_both_directions(self):
        from flow_imb_optimized.stage_eta import _StageEtaRHS
        for n in (49, 64):
            # Fresh allocations, H4 after H2 in a flat state, and an unaligned view.
            for offset in sorted({0, n*n, 1}):
                h2, h4, ex, no = inputs = _inputs(n, 'cuda', offset)
                originals = tuple(x.clone() for x in inputs)
                for reverse in (False, True):
                    with self.subTest(n=n, offset=offset, reverse=reverse):
                        with patch.object(kernels, '_con42_axis', kernels.con42_owned):
                            expected = kernels.h_optimized_fused(*inputs, reverse=reverse)
                        rhs = _StageEtaRHS((ex, no), None, 1, reverse=reverse)
                        out = (torch.empty_like(h2), torch.empty_like(h4))
                        with patch.object(kernels, '_con42_axis', wraps=kernels._con42_axis) as axis:
                            self.assertIs(rhs(None, (h2, h4), out=out), out)
                            self.assertEqual(axis.call_count, 2)
                        actual = (*rhs.etas[0], *out)
                        for got, want in zip(actual, expected):
                            self.assertTrue(torch.equal(got.view(torch.int32), want.view(torch.int32)))
                        for x, original in zip(inputs, originals):
                            self.assertTrue(torch.equal(x.view(torch.int32), original.view(torch.int32)))

    @torch.no_grad()
    def test_layout_size_and_precision_guards(self):
        h2, h4, ex, no = inputs = _inputs(49, 'cuda')
        with patch.object(kernels, '_con42_axis', side_effect=AssertionError('unsafe dispatch')):
            kernels.h_optimized_fused(*_inputs(16, 'cuda'))
            kernels.h_optimized_fused(h2.T, h4, ex, no)
            kernels.h_optimized_fused(h2, h4.transpose(0, 1), ex, no)
            kernels.h_optimized_fused(*(v.double() for v in inputs))
            with torch.enable_grad():
                kernels.h_optimized_fused(*inputs)
            with torch.autocast('cuda'):
                kernels.h_optimized_fused(*inputs)
            torch.backends.cuda.matmul.allow_tf32 = True
            kernels.h_optimized_fused(*inputs)


if __name__ == '__main__':
    unittest.main()

"""Float parity and partial-write recovery for the direct t2 contraction."""
import unittest
from unittest.mock import Mock, patch

import torch

from flow_imb_optimized.kernels import triton_fused4 as fused


class DirectT2Tests(unittest.TestCase):
    def setUp(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False

    @torch.no_grad()
    def test_failed_launch_rebuilds_first_four_once(self):
        n, b = 64, 16
        eta2 = torch.empty((n, n), device='meta', dtype=torch.float32)
        eta4 = eta2.new_empty((n,) * 4)
        op2 = eta2.new_empty((b, n, n))
        op4 = eta2.new_empty((b, n, n, n, n))
        out = torch.empty_like(op4)
        initial = Mock()
        failed = Mock(side_effect=RuntimeError('injected'))
        grid = (n, n, b)
        with patch.object(fused, '_fused4_kernel', {grid: initial}), \
                patch.object(fused, '_add_t2_kernel', {grid: failed}, create=True), \
                patch.object(fused, '_t2_disabled', set()):
            for calls in (2, 3):
                result = fused.fused4_head(eta2, eta4, op2, op4, out=out)
                self.assertIs(result, out)
                self.assertEqual(initial.call_count, calls)
                self.assertEqual(failed.call_count, 1)
                self.assertIn(out.device, fused._t2_disabled)

    @unittest.skipUnless(torch.cuda.is_available() and fused.triton is not None, 'requires CUDA and Triton')
    @torch.no_grad()
    def test_direct_update_matches_old_fused4(self):
        n, b = 64, 2
        gen = torch.Generator(device='cuda').manual_seed(1947)

        def rand(*shape):
            return torch.randn(shape, device='cuda', dtype=torch.float32, generator=gen)

        args = (rand(n,n), rand(n,n,n,n), rand(b,n,n), rand(b,n,n,n,n))
        with patch.object(fused, '_t2_disabled', {args[0].device}):
            expected = fused.fused4_head(*args)
        with patch.object(fused, '_t2_disabled', set()):
            actual = fused.fused4_head(*args)
            self.assertFalse(fused._t2_disabled)
        self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

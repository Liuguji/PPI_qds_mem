"""Dispatch and bitwise tests for the dense-mask grouped T7 kernel."""
import unittest
from unittest.mock import patch

import torch

from flow_imb_optimized.kernels import triton_tail as tt
from flow_imb_optimized.tests._eta_widths import KERNEL_WIDTHS, require_cuda_memory


T7_SHAPES = tuple((49, b) for b in KERNEL_WIDTHS) + ((64, 16),)


class GroupedT7Tests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32',
                        torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False

    def test_dispatch_preserves_custom_masks_and_overrides(self):
        with patch.object(tt, '_failed_grouped_t7', set()):
            for n, b in T7_SHAPES:
                x = torch.empty((b,) + (n,)*4, device='meta')
                no = torch.empty(n**4, device='meta')
                self.assertTrue(tt._use_grouped_t7(x, no, True, 64, 4))
                self.assertFalse(tt._use_grouped_t7(x, no, False, 64, 4))
                self.assertFalse(tt._use_grouped_t7(x, no, True, 32, 4))
                self.assertFalse(tt._use_grouped_t7(x, no, True, 64, 8))
                self.assertFalse(tt._use_grouped_t7(x[:1], no, True, 64, 4))
            tt._failed_grouped_t7.add((x.device, n))
            self.assertFalse(tt._use_grouped_t7(x, no, True, 64, 4))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.no_grad()
    def test_exact_with_arbitrary_dense_mask(self):
        if not tt.triton_available():
            self.skipTest('requires Triton')
        gen = torch.Generator(device='cuda').manual_seed(1213)
        for n, b in T7_SHAPES:
            with self.subTest(n=n, batch=b):
                require_cuda_memory(n, b, slabs=3)  # input, reference and output

                def rand(size):
                    return torch.randn(size, generator=gen, device='cuda', dtype=torch.float32)

                def slab():
                    return rand(b*n**4 + b*n*n)[b*n*n:].view(b, n, n, n, n)

                x, ref, got = slab(), slab(), slab()
                got.copy_(ref)
                eta = rand(2*n*n)[n*n:].view(n, n)
                no = rand(n**4)
                no[::17] = 0.
                tt._launch_raw(x, eta, ref, no, fix_o=n*n, fix_out=n*n,
                               o_p_stride=n**3, out_row_stride=n**3, alpha=1.,
                               apply_mask=True, block_cd=64, num_warps=4)
                tt._grouped_t7(x, eta, got, no)
                self.assertTrue(torch.equal(ref.view(torch.int32), got.view(torch.int32)))
                del x, ref, got, eta, no

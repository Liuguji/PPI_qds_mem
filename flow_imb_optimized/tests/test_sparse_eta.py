"""Independent mask checks and dispatch tests for [Hint0, V2]."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.kernels import triton_eta
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


def _inputs(n, device):
    gen = torch.Generator().manual_seed(913 + n)
    # Non-symmetric input distinguishes the four differently oriented planes.
    h2 = torch.randn(n, n, generator=gen, dtype=torch.float32) * 0.1
    h4 = torch.randn((n,) * 4, generator=gen, dtype=torch.float32) * 0.01
    # Construct directly on the target device to exercise solver mask provenance.
    return (h2.to(device), h4.to(device),
            _ex_helper_torch(n, device), _no_helper_torch(n, device))


class MaskAndActionTests(unittest.TestCase):
    def test_mask_definitions(self):
        devices = ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',)
        for device in devices:
            for n in (1, 2, 3, 8, 17):
                with self.subTest(n=n, device=device):
                    axis = torch.arange(n, device=device)
                    a, b, c, d = torch.meshgrid(axis, axis, axis, axis, indexing='ij')
                    ex = ((a == b) & (c == d)) | ((a == d) & (b == c))
                    no = (a != c) & (b != d)
                    for fn, expected in ((_ex_helper_torch, ex), (_no_helper_torch, no)):
                        mask = fn(n, device)
                        self.assertTrue(mask.is_contiguous())
                        torch.testing.assert_close(mask, expected.float().flatten(), atol=0, rtol=0)

    def test_four_disjoint_planes_match_dense_contraction(self):
        for n in (1, 2, 3, 7, 16):
            with self.subTest(n=n):
                h2, h4, ex, no = _inputs(n, 'cpu')
                v = h2.clone().fill_diagonal_(0)
                hint = h4 * ex.view_as(h4)
                expected = kernels.con42_owned(hint, v, no)
                actual = torch.zeros_like(expected)
                axis = torch.arange(n)
                i, j, k = torch.meshgrid(axis, axis, axis, indexing='ij')
                valid = (i != j) & (i != k) & (j != k)
                i, j, k = i[valid], j[valid], k[valid]
                w = v[j, k]
                actual[i, i, j, k] = hint[i, i, j, j] * w - hint[i, i, k, k] * w
                actual[j, k, i, i] = hint[j, j, i, i] * w - hint[k, k, i, i] * w
                actual[j, i, i, k] = hint[j, i, i, j] * w - hint[k, i, i, k] * w
                actual[i, k, j, i] = hint[i, j, j, i] * w - hint[i, k, k, i] * w
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                self.assertFalse(triton_eta.try_diag_action(hint, v, actual, ex, no))


class SparseEtaCudaTests(unittest.TestCase):
    def setUp(self):
        if not triton_eta.triton_available():
            self.skipTest('Requires CUDA with Triton enabled')
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False

    @torch.no_grad()
    def test_dispatch_and_exact_values(self):
        for n in (2, 3, 7, 16, 49):
            with self.subTest(n=n):
                inputs = _inputs(n, 'cuda')
                originals = tuple(x.clone() for x in inputs)
                expected = kernels.build_eta_optimized(*inputs)
                # An unnoticed fallback could otherwise make parity vacuous.
                with patch.object(kernels, 'con42_owned', side_effect=AssertionError('dense path')):
                    actual = kernels.build_eta_fused(*inputs)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(inputs, originals, atol=0, rtol=0)

    @torch.no_grad()
    def test_untrusted_masks_fall_back_without_writing(self):
        for which in ('ex', 'no'):
            for change in ('clone', 'mutate', 'view'):
                with self.subTest(which=which, change=change):
                    h2, h4, ex, no = _inputs(7, 'cuda')
                    mask = ex if which == 'ex' else no
                    if change == 'clone':
                        mask = mask.clone()
                    elif change == 'view':
                        mask = mask.view_as(h4)
                    else:
                        # Mutating a view must invalidate the original mask, too.
                        mask.view_as(h4)[0, 0, 1, 2] = 1 if which == 'ex' else 0
                    if which == 'ex':
                        ex = mask
                    else:
                        no = mask
                    hint, vint = triton_eta.eta_hint_vint(h4, h2.diagonal(), ex, no)
                    before = vint.clone()
                    v2 = h2.clone().fill_diagonal_(0)
                    self.assertFalse(triton_eta.try_diag_action(hint, v2, vint, ex, no))
                    torch.testing.assert_close(vint, before, atol=0, rtol=0)
                    expected = kernels.build_eta_optimized(h2, h4, ex, no)
                    actual = kernels.build_eta_fused(h2, h4, ex, no)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_precision_and_grad_guards(self):
        h2, h4, ex, no = _inputs(7, 'cuda')
        hint, vint = triton_eta.eta_hint_vint(h4, h2.diagonal(), ex, no)
        args = (hint, h2.clone().fill_diagonal_(0), vint, ex, no)
        with torch.enable_grad():
            self.assertFalse(triton_eta.try_diag_action(*args))
        with torch.autocast('cuda'):
            self.assertFalse(triton_eta.try_diag_action(*args))
        torch.backends.cuda.matmul.allow_tf32 = True
        self.assertFalse(triton_eta.try_diag_action(*args))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

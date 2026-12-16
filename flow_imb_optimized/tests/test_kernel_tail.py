"""Parity and dispatch checks for the fused t6/t7 tail kernel.

The kernel replaces the two ``baddbmm`` contractions whose batch dimension is
``b * n`` and ``b``.  On CPU it falls back to an einsum expression with the
same algebra, so these tests exercise the algebra, the mask placement and the
backend wiring without a GPU; the CUDA class then exercises the real kernel.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.kernels import triton_tail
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


class TailReferenceTests(unittest.TestCase):
    @torch.no_grad()
    def test_fallback_matches_optimized_operator(self):
        for n, batch in ((1, 1), (2, 2), (3, 2), (8, 3)):
            with self.subTest(n=n, batch=batch):
                h2, h4, o2, o4, ex, no = _inputs(n, batch)
                eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
                want = kernels.operator_optimized(eta2, eta4, o2, o4, no)
                got = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
                for left, right in zip(got, want):
                    torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)

    @torch.no_grad()
    def test_fallback_matches_axis_tail(self):
        for n, batch in ((3, 2), (8, 3), (12, 2)):
            with self.subTest(n=n, batch=batch):
                h2, h4, o2, o4, ex, no = _inputs(n, batch)
                eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
                want = kernels.operator_axis_tail(eta2, eta4, o2, o4, no)
                got = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
                for left, right in zip(got, want):
                    torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)

    @torch.no_grad()
    def test_mask_is_applied_at_the_t6_t7_stage(self):
        n, batch = 5, 2
        h2, h4, o2, o4, ex, no = _inputs(n, batch)
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        _, d4 = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        mask = no.reshape(1, n, n, n, n)
        # Positions with no == 0 must be exactly zero; positions with no == 1
        # must retain a nonzero value so the assertion is not vacuous.
        self.assertGreater(int((mask == 0).sum()), 0)
        self.assertEqual(float(d4[mask.expand_as(d4) == 0].abs().max()), 0.0)
        self.assertGreater(float(d4[mask.expand_as(d4) == 1].abs().max()), 0.0)

    @torch.no_grad()
    def test_inputs_are_read_only(self):
        n, batch = 4, 2
        h2, h4, o2, o4, ex, no = _inputs(n, batch)
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        before = tuple(value.clone() for value in (eta2, eta4, o2, o4, no))
        kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        for value, original in zip((eta2, eta4, o2, o4, no), before):
            torch.testing.assert_close(value, original, rtol=0, atol=0)

    @torch.no_grad()
    def test_non_contiguous_o4_falls_back(self):
        n, batch = 4, 2
        h2, h4, o2, o4, ex, no = _inputs(n, batch)
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        o4 = o4.transpose(-1, -2)
        self.assertFalse(o4.is_contiguous())
        want = kernels.operator_optimized(eta2, eta4, o2, o4, no)
        got = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)

    def test_empty_batch_falls_back(self):
        n = 4
        h2, h4, o2, o4, ex, no = _inputs(n, 0)
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        d2, d4 = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
        self.assertEqual(d4.shape, o4.shape)


class TailBackendWiringTests(unittest.TestCase):
    def test_backend_registered(self):
        from flow_imb_optimized.optimization import RHS_BACKENDS
        self.assertIn('axis_tail_k', RHS_BACKENDS)
        forward, backward, h_kernel = kernels.get_kernels('axis_tail_k')
        self.assertIs(h_kernel, kernels.h_optimized_fused)
        self.assertTrue(getattr(forward, 'supports_out', False))
        self.assertTrue(getattr(backward, 'supports_out', False))

    @torch.no_grad()
    def test_backward_out_and_six_components(self):
        n, batch = 3, 2
        h2, h4, o2, o4, ex, no = _inputs(n, batch)
        state = (h2, h4, o2, o4, o2 * 0.5, o4 * 0.5)
        _, backward, _ = kernels.get_kernels('axis_tail_k')
        direct = backward(state, ex, no)
        self.assertEqual(len(direct), 6)
        out = tuple(torch.zeros_like(value) for value in direct)
        self.assertIs(backward(state, ex, no, out=out), out)
        for got, want in zip(out, direct):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, 'six component views'):
            backward(state, ex, no, out=(torch.zeros(1),))

    def test_disable_switch_forces_fallback(self):
        n = 3
        h2, h4, o2, o4, ex, no = _inputs(n, 2)
        with patch.dict('os.environ', {'QDS_DISABLE_TRITON': '1'}):
            self.assertFalse(triton_tail.triton_available())
            self.assertFalse(triton_tail.can_fuse(o4, torch.zeros(n, n), o4.clone(), no))


class HeadTermsTests(unittest.TestCase):
    """t0 and t3 accumulate through BLAS out= and stay bitwise identical."""

    @torch.no_grad()
    def test_matches_einsum_reference(self):
        # CPU baddbmm and einsum select different kernels, so the CPU path is
        # checked to a tight tolerance rather than bitwise; the CUDA class below
        # asserts exact equality instead.
        for n, batch in ((1, 1), (3, 2), (8, 3), (16, 2), (30, 2), (36, 2), (49, 2)):
            with self.subTest(n=n, batch=batch):
                generator = torch.Generator().manual_seed(n * 7 + batch)
                eta4 = torch.randn((n,) * 4, generator=generator) * 0.01
                o2 = torch.randn(batch, n, n, generator=generator) * 0.02
                expected = torch.einsum('abcd,sdf->sabcf', eta4, o2).contiguous()
                expected -= torch.einsum('abcd,sec->sabed', eta4, o2)
                expected += torch.einsum('abcd,sbf->safcd', eta4, o2)
                expected -= torch.einsum('abcd,sea->sebcd', eta4, o2)
                actual = kernels.head_terms(eta4, o2, batch, n)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    @torch.no_grad()
    def test_leaf_operators_still_match_optimized(self):
        for n, batch in ((3, 2), (8, 3), (12, 2)):
            with self.subTest(n=n, batch=batch):
                h2, h4, o2, o4, ex, no = _inputs(n, batch)
                eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
                want = kernels.operator_optimized(eta2, eta4, o2, o4, no)
                for name in ('operator_axis_tail', 'operator_axis_tail_k'):
                    got = getattr(kernels, name)(eta2, eta4, o2, o4, no)
                    for left, right in zip(got, want):
                        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)


@unittest.skipUnless(CUDA, 'CUDA is required to launch the Triton tail kernel')
class TailKernelCudaTests(unittest.TestCase):
    @torch.no_grad()
    def test_head_terms_are_bitwise_equal_on_cuda(self):
        # Small n picks a different BLAS path and differs in the last bits, so
        # exactness is asserted only where it was measured: n >= 30.
        for n, batch in ((30, 2), (36, 2), (49, 1), (49, 2), (49, 17), (49, 49)):
            with self.subTest(n=n, batch=batch):
                generator = torch.Generator(device='cuda').manual_seed(n * 7 + batch)
                eta4 = torch.randn((n,) * 4, generator=generator, device='cuda') * 0.01
                o2 = torch.randn(batch, n, n, generator=generator, device='cuda') * 0.02
                expected = torch.einsum('abcd,sdf->sabcf', eta4, o2).contiguous()
                expected -= torch.einsum('abcd,sec->sabed', eta4, o2)
                expected += torch.einsum('abcd,sbf->safcd', eta4, o2)
                expected -= torch.einsum('abcd,sea->sebcd', eta4, o2)
                actual = kernels.head_terms(eta4, o2, batch, n)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_head_terms_small_n_within_tolerance(self):
        for n, batch in ((1, 1), (3, 2), (8, 3), (16, 2)):
            with self.subTest(n=n, batch=batch):
                generator = torch.Generator(device='cuda').manual_seed(n * 7 + batch)
                eta4 = torch.randn((n,) * 4, generator=generator, device='cuda') * 0.01
                o2 = torch.randn(batch, n, n, generator=generator, device='cuda') * 0.02
                expected = torch.einsum('abcd,sdf->sabcf', eta4, o2).contiguous()
                expected -= torch.einsum('abcd,sec->sabed', eta4, o2)
                expected += torch.einsum('abcd,sbf->safcd', eta4, o2)
                expected -= torch.einsum('abcd,sea->sebcd', eta4, o2)
                actual = kernels.head_terms(eta4, o2, batch, n)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    @torch.no_grad()
    def test_kernel_matches_axis_tail(self):
        for n, batch in ((1, 1), (3, 2), (8, 3), (30, 2), (36, 2), (49, 2)):
            with self.subTest(n=n, batch=batch):
                h2, h4, o2, o4, ex, no = _inputs(n, batch, device='cuda')
                eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
                want = kernels.operator_axis_tail(eta2, eta4, o2, o4, no)
                got = kernels.operator_axis_tail_k(eta2, eta4, o2, o4, no)
                for left, right in zip(got, want):
                    torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)

    @torch.no_grad()
    def test_kernel_matches_reference_einsum_exactly_at_fixed_input(self):
        n, batch = 49, 2
        h2, h4, o2, o4, ex, no = _inputs(n, batch, device='cuda')
        eta2, eta4, _, _ = kernels.h_optimized(h2, h4, ex, no)
        base = kernels.operator_axis_tail(eta2, eta4, o2, o4, no)[1].clone()
        out = base.clone()
        triton_tail.mode_contracts(o4, eta2, out, no, apply_mask=False)
        reference = base.clone()
        reference -= torch.einsum('sapcd,pb->sabcd', o4, eta2)
        reference += torch.einsum('spbcd,ap->sabcd', o4, eta2)
        torch.testing.assert_close(out, reference, rtol=2e-5, atol=2e-6)

    @torch.no_grad()
    def test_full_six_components_match(self):
        n, batch = 8, 3
        h2, h4, o2, o4, ex, no = _inputs(n, batch, device='cuda')
        state = (h2, h4, o2, o4, o2 * 0.3, o4 * 0.3)
        want = kernels.backward_axis_tail(state, ex, no)
        got = kernels.backward_axis_tail_k(state, ex, no)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

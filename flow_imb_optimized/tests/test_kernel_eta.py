"""Parity, ownership and dispatch checks for the fused eta kernel (K1).

The Triton kernel decodes one flat ``n**4`` offset into ``(a, b, c, d)`` and
recomputes ``E_a - E_b + E_c - E_d`` from the H2 diagonal instead of
materialising the ``n**4`` broadcast operand.  The value of this file is that
the index arithmetic is checked on CPU by a literal emulation of that decode,
so a mis-ordered index is caught even on machines without a GPU.
"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import rhs_kernels as kernels
from flow_imb_optimized.kernels import triton_eta
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

CUDA = torch.cuda.is_available()


def _inputs(n, dtype=torch.float32, seed=20261106, device='cpu'):
    generator = torch.Generator(device='cpu').manual_seed(seed + n)
    h2 = torch.randn(n, n, generator=generator, dtype=dtype).mul_(0.05)
    # A non-uniform diagonal is essential: a constant diagonal would hide a
    # mis-decoded (a, b, c, d) because every gap would be zero.
    h2.diagonal().copy_(torch.linspace(-1.0, 1.0, n, dtype=dtype))
    h4 = torch.randn((n,) * 4, generator=generator, dtype=dtype).mul_(0.01)
    ex = _ex_helper_torch(n, 'cpu').to(dtype)
    no = _no_helper_torch(n, 'cpu').to(dtype)
    return h2.to(device), h4.to(device), ex.to(device), no.to(device)


def _emulate_kernel_decode(h4, energy, ex, no):
    """Literal CPU transcription of the Triton index arithmetic.

    Uses 0-dim float32 tensors so the rounding matches device float32 rather
    than Python's float64.
    """
    n = int(energy.numel())
    total = h4.numel()
    flat_h = h4.reshape(-1)
    flat_ex = ex.reshape(-1)
    flat_no = no.reshape(-1)
    hint = torch.empty_like(flat_h)
    vint = torch.empty_like(flat_h)
    for offs in range(total):
        d = offs % n
        c = (offs // n) % n
        b = (offs // (n * n)) % n
        a = offs // (n * n * n)
        h = flat_h[offs]
        e = flat_ex[offs]
        m = flat_no[offs]
        ea, eb, ec, ed = energy[a], energy[b], energy[c], energy[d]
        hh = h * e
        gap = (ea - eb) + (ec - ed)
        hint[offs] = hh
        vint[offs] = ((h - hh) * gap) * m
    return hint.reshape(h4.shape), vint.reshape(h4.shape)


class KernelIndexMathTests(unittest.TestCase):
    """The decode must match the broadcasting reference exactly."""

    @torch.no_grad()
    def test_flat_index_decode_matches_broadcast_reference(self):
        for n in (1, 2, 3, 4):
            with self.subTest(n=n):
                h2, h4, ex, no = _inputs(n)
                energy = h2.diagonal().contiguous()
                expected = triton_eta._reference(
                    h4, energy, ex.reshape(h4.shape), no.reshape(h4.shape))
                actual = _emulate_kernel_decode(h4, energy, ex, no)
                for got, want, name in zip(actual, expected, ('hint0', 'vint')):
                    try:
                        torch.testing.assert_close(got, want, rtol=0, atol=0)
                    except AssertionError as error:  # pragma: no cover - failure path
                        raise AssertionError(f'{name} mismatch at n={n}: {error}')

    @torch.no_grad()
    def test_axis_order_is_not_symmetric(self):
        """A wrong (c, d) decode would still pass a diagonal-only fixture."""
        n = 3
        h2, h4, ex, no = _inputs(n)
        energy = h2.diagonal().contiguous()
        _, vint = _emulate_kernel_decode(h4, energy, ex, no)
        wrong = torch.zeros_like(h4)
        flat_h, flat_ex, flat_no = h4.reshape(-1), ex.reshape(-1), no.reshape(-1)
        flat_wrong = wrong.reshape(-1)
        for offs in range(h4.numel()):
            d = offs % n
            c = (offs // n) % n
            b = (offs // (n * n)) % n
            a = offs // (n * n * n)
            # Swap the roles of c and d: (Ea - Eb) + (Ed - Ec).
            gap_wrong = (energy[a] - energy[b]) + (energy[d] - energy[c])
            h = flat_h[offs]
            flat_wrong[offs] = ((h - h * flat_ex[offs]) * gap_wrong) * flat_no[offs]
        self.assertFalse(bool(torch.equal(vint.reshape(-1), flat_wrong)))

    @torch.no_grad()
    def test_result_depends_on_every_diagonal_entry(self):
        """Every diagonal entry must reach the result, so no index is dropped."""
        n = 4
        h2, h4, ex, no = _inputs(n)
        energy = h2.diagonal().contiguous()
        shaped_ex, shaped_no = ex.reshape(h4.shape), no.reshape(h4.shape)
        baseline = triton_eta._reference(h4, energy, shaped_ex, shaped_no)[1]
        for index in range(n):
            perturbed = energy.clone()
            perturbed[index] += 0.75
            changed = triton_eta._reference(h4, perturbed, shaped_ex, shaped_no)[1]
            self.assertFalse(bool(torch.equal(baseline, changed)),
                             f'diagonal entry {index} did not affect the result')


class EtaFusedParityTests(unittest.TestCase):
    @torch.no_grad()
    def test_build_eta_fused_matches_optimized(self):
        for n in (1, 2, 3, 8, 12):
            with self.subTest(n=n):
                h2, h4, ex, no = _inputs(n)
                want = kernels.build_eta_optimized(h2, h4, ex, no)
                got = kernels.build_eta_fused(h2, h4, ex, no)
                for left, right in zip(got, want):
                    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)

    @torch.no_grad()
    def test_h_optimized_fused_matches_both_directions(self):
        for n, reverse in ((1, False), (3, False), (3, True), (8, True)):
            with self.subTest(n=n, reverse=reverse):
                h2, h4, ex, no = _inputs(n)
                want = kernels.h_optimized(h2, h4, ex, no, reverse=reverse)
                got = kernels.h_optimized_fused(h2, h4, ex, no, reverse=reverse)
                for left, right in zip(got, want):
                    torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)

    @torch.no_grad()
    def test_accepts_flat_and_shaped_masks(self):
        n = 4
        h2, h4, ex, no = _inputs(n)
        flat = kernels.build_eta_fused(h2, h4, ex, no)
        shaped = kernels.build_eta_fused(h2, h4, ex.reshape(h4.shape), no.reshape(h4.shape))
        for left, right in zip(flat, shaped):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    @torch.no_grad()
    def test_non_contiguous_input_falls_back_and_matches(self):
        n = 4
        h2, h4, _, no = _inputs(n)
        ex = _ex_helper_torch(n, 'cpu').reshape(h4.shape)
        # A transposed H4 is a legal ODE view and must not be handed to the kernel.
        h4 = h4.transpose(-1, -2)
        self.assertFalse(h4.is_contiguous())
        want = kernels.build_eta_optimized(h2, h4, ex, no)
        got = kernels.build_eta_fused(h2, h4, ex, no)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    @torch.no_grad()
    def test_inputs_unchanged_and_outputs_own_storage(self):
        n = 4
        h2, h4, ex, no = _inputs(n)
        inputs = (h2, h4, ex, no)
        before = tuple(value.clone() for value in inputs)
        hint0, vint = triton_eta.eta_hint_vint(h4, h2.diagonal(), ex, no)
        for value, original in zip(inputs, before):
            torch.testing.assert_close(value, original, rtol=0, atol=0)
        self.assertFalse(hint0.data_ptr() == h4.data_ptr())
        self.assertFalse(vint.data_ptr() == h4.data_ptr())
        # A second call must not overwrite the first result.
        retained = (hint0.clone(), vint.clone())
        triton_eta.eta_hint_vint(h4, h2.diagonal(), ex, no)
        for value, original in zip((hint0, vint), retained):
            torch.testing.assert_close(value, original, rtol=0, atol=0)


class EtaBackendWiringTests(unittest.TestCase):
    def test_backend_is_registered_and_resolved(self):
        from flow_imb_optimized.optimization import RHS_BACKENDS
        self.assertIn('axis_tail_eta', RHS_BACKENDS)
        forward, backward, h_kernel = kernels.get_kernels('axis_tail_eta')
        self.assertIs(h_kernel, kernels.h_optimized_fused)
        self.assertTrue(getattr(forward, 'supports_out', False))
        self.assertTrue(getattr(backward, 'supports_out', False))
        config = OptimizationOptions()
        self.assertEqual(config.resolve_backends('axis_tail_eta'), ('axis_tail_eta', 'lowmem'))
        self.assertTrue(config.effective('axis_tail_eta', 'lowmem', 'hamiltonian')['axis_tail'])

    @torch.no_grad()
    def test_backward_out_buffers_and_six_components(self):
        n, batch = 3, 2
        state = tuple(torch.randn(shape, dtype=torch.float32) * 0.01 for shape in
                      ((n, n), (n,) * 4, (batch, n, n), (batch,) + (n,) * 4,
                       (batch, n, n), (batch,) + (n,) * 4))
        ex, no = _ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu')
        forward, backward, _ = kernels.get_kernels('axis_tail_eta')
        direct = backward(state, ex, no)
        self.assertEqual(len(direct), 6)
        out = tuple(torch.zeros_like(value) for value in direct)
        returned = backward(state, ex, no, out=out)
        self.assertIs(returned, out)
        self.assertEqual(len(returned), 6)
        for got, want, buffer in zip(returned, direct, out):
            self.assertIs(got, buffer)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        forward_out = tuple(torch.zeros_like(value) for value in direct[:4])
        self.assertIs(forward(state[:4], ex, no, out=forward_out), forward_out)

    def test_out_length_is_validated(self):
        n = 3
        state = tuple(torch.zeros(shape) for shape in
                      ((n, n), (n,) * 4, (2, n, n), (2,) + (n,) * 4))
        ex, no = _ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu')
        _, backward, _ = kernels.get_kernels('axis_tail_eta')
        with self.assertRaisesRegex(ValueError, 'four component views'):
            kernels.forward_axis_tail_eta(state, ex, no, out=(torch.zeros(1),))
        back_state = state + (torch.zeros(2, n, n), torch.zeros((2,) + (n,) * 4))
        with self.assertRaisesRegex(ValueError, 'six component views'):
            backward(back_state, ex, no, out=(torch.zeros(1),))

    def test_disable_switch_forces_fallback(self):
        n = 3
        h2, h4, ex, no = _inputs(n)
        with patch.dict(os.environ, {'QDS_DISABLE_TRITON': '1'}):
            self.assertFalse(triton_eta.triton_available())
            self.assertFalse(triton_eta._can_fuse(
                h4, h2.diagonal().contiguous(), ex.reshape(h4.shape), no.reshape(h4.shape)))


@unittest.skipUnless(CUDA, 'CUDA is required to launch the Triton kernel')
class EtaKernelCudaTests(unittest.TestCase):
    @torch.no_grad()
    def test_kernel_is_bitwise_equal_to_reference_on_cuda(self):
        for n in (1, 3, 8, 36, 49):
            with self.subTest(n=n):
                h2, h4, ex, no = _inputs(n, device='cuda')
                energy = h2.diagonal().contiguous()
                want = triton_eta._reference(
                    h4, energy, ex.reshape(h4.shape), no.reshape(h4.shape))
                hint0, vint = triton_eta.eta_hint_vint(h4, energy, ex, no)
                for got, expected in zip((hint0, vint), want):
                    torch.testing.assert_close(got, expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_build_eta_fused_matches_on_cuda(self):
        n = 8
        h2, h4, ex, no = _inputs(n, device='cuda')
        want = kernels.build_eta_optimized(h2, h4, ex, no)
        got = kernels.build_eta_fused(h2, h4, ex, no)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    @torch.no_grad()
    def test_all_six_components_match_axis_tail(self):
        n, batch = 8, 3
        h2, h4, ex, no = _inputs(n, device='cuda')
        generator = torch.Generator(device='cuda').manual_seed(7)
        state = (h2, h4,
                 torch.randn(batch, n, n, generator=generator, device='cuda').mul_(0.01),
                 torch.randn((batch,) + (n,) * 4, generator=generator, device='cuda').mul_(0.001),
                 torch.randn(batch, n, n, generator=generator, device='cuda').mul_(0.01),
                 torch.randn((batch,) + (n,) * 4, generator=generator, device='cuda').mul_(0.001))
        want = kernels.backward_axis_tail(state, ex, no)
        got = kernels.backward_axis_tail_eta(state, ex, no)
        for left, right in zip(got, want):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-7)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

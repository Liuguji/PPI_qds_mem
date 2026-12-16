"""Contract and parity checks for the fused Runge-Kutta stage reduction.

``_rk_step`` builds every stage as ``y0 + sum_r w_r k_r`` with two passes: a
``matmul`` that materialises a full state-sized temporary and an ``add_`` that
reads it back.  ``kernels.stage_sum`` replaces both with one streaming kernel.
These tests pin the fallback contract, the layout validation, the switch
plumbing and the bit-exactness of the fused path against the PyTorch path.
"""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import OptimizationOptions as Options
from flow_imb_optimized import ode_lowmem as lowmem
from flow_imb_optimized.kernels import stage_reduce as stage_sum

CUDA = torch.cuda.is_available()


def _weighted_reference(k, weights, base):
    value = torch.matmul(weights, k)
    value.add_(base)
    return value


class StageSumContractTests(unittest.TestCase):
    def setUp(self):
        self._failed = stage_sum._FAILED

    def tearDown(self):
        stage_sum._FAILED = self._failed

    @torch.no_grad()
    def test_cpu_falls_back_and_matches_bitwise(self):
        generator = torch.Generator().manual_seed(11)
        for dtype in (torch.float32, torch.float64):
            for rows, nvec in ((1, 7), (3, 20), (6, 64)):
                k = torch.randn(rows, nvec, generator=generator, dtype=dtype)
                weights = torch.randn(rows, generator=generator, dtype=dtype)
                base = torch.randn(nvec, generator=generator, dtype=dtype)
                self.assertIsNone(stage_sum.stage_sum(k, weights, base))
                fused = lowmem._weighted(k, weights, base, stage_major=True, fused=True)
                plain = lowmem._weighted(k, weights, base, stage_major=True, fused=False)
                self.assertTrue(torch.equal(fused, plain))
                self.assertTrue(torch.equal(fused, _weighted_reference(k, weights, base)))

    def test_layout_contract_rejects_other_views(self):
        k = torch.zeros(6, 32)
        weights = torch.zeros(6)
        base = torch.zeros(32)
        self.assertFalse(stage_sum.available_for(k, weights, None))
        self.assertFalse(stage_sum.available_for(torch.zeros(6, 32, dtype=torch.float64),
                                                 weights.double(), base.double()))
        # A strided view is not a contiguous (rows, n) buffer.
        wide = torch.zeros(6, 64)[:, ::2]
        self.assertFalse(stage_sum.available_for(wide, weights, base))
        rows = stage_sum.MAX_ROWS + 1
        self.assertFalse(stage_sum.available_for(torch.zeros(rows, 32),
                                                 torch.zeros(rows), base))
        self.assertFalse(stage_sum.available_for(torch.zeros(6, 32), torch.zeros(5), base))
        self.assertFalse(stage_sum.available_for(torch.zeros(6, 32), weights, torch.zeros(16)))

    def test_environment_switch_disables_kernel(self):
        with patch.dict('os.environ', {'QDS_STAGE_SUM': '0'}):
            self.assertFalse(stage_sum.enabled())
            self.assertFalse(stage_sum.available_for(
                torch.zeros(6, 32), torch.zeros(6), torch.zeros(32)))

    def test_effective_clears_switch_outside_stage_major_lowmem(self):
        self.assertTrue(Options().effective('axis_tail_k', 'lowmem', 'hamiltonian')
                        ['stage_sum_fused'])
        for kwargs in ({'rk_gemv': False}, {'stage_major_k': False},
                       {'stage_sum_fused': False}):
            config = Options(**kwargs)
            self.assertFalse(config.effective('axis_tail_k', 'lowmem', 'hamiltonian')
                             ['stage_sum_fused'], kwargs)
        self.assertFalse(Options().effective('axis_tail_k', 'standard', 'hamiltonian')
                         ['stage_sum_fused'])

    def test_failed_launch_is_remembered_and_falls_back(self):
        with patch.object(stage_sum, '_capability_ok', return_value=True), \
                patch.object(stage_sum.torch.cuda, 'is_available', return_value=True):
            k = torch.zeros(6, 32)
            weights = torch.zeros(6)
            base = torch.zeros(32)
            self.assertFalse(stage_sum.available_for(k, weights, base))


@unittest.skipUnless(CUDA, 'CUDA kernel parity requires a GPU')
class StageSumParityTests(unittest.TestCase):
    def setUp(self):
        self._failed = stage_sum._FAILED
        self.device = torch.device('cuda')

    def tearDown(self):
        stage_sum._FAILED = self._failed
        torch.cuda.empty_cache()

    @torch.no_grad()
    def test_small_states_keep_the_pytorch_path(self):
        generator = torch.Generator(device=self.device).manual_seed(3)
        nvec = stage_sum.MIN_ELEMENTS // 2
        k = torch.randn(6, nvec, generator=generator, device=self.device,
                        dtype=torch.float32)
        base = torch.randn(nvec, generator=generator, device=self.device,
                           dtype=torch.float32)
        weights = torch.randn(6, generator=generator, device=self.device,
                              dtype=torch.float32)
        # cuBLAS uses a different gemv kernel down here, so the fused path must
        # step aside rather than risk a last-bit difference.
        self.assertFalse(stage_sum.available_for(k, weights, base))
        self.assertIsNone(stage_sum.stage_sum(k, weights, base))

    @torch.no_grad()
    def test_every_row_count_matches_pytorch_bitwise(self):
        generator = torch.Generator(device=self.device).manual_seed(5)
        for n, batch in ((30, 8), (36, 17)):
            nvec = (n * n + n ** 4 + batch * n * n + batch * n ** 4) * 2
            self.assertGreaterEqual(nvec, stage_sum.MIN_ELEMENTS)
            k = torch.randn(6, nvec, generator=generator, device=self.device,
                            dtype=torch.float32)
            base = torch.randn(nvec, generator=generator, device=self.device,
                               dtype=torch.float32)
            for rows in range(1, stage_sum.MAX_ROWS + 1):
                weights = torch.randn(rows, generator=generator, device=self.device,
                                      dtype=torch.float32)
                fused = stage_sum.stage_sum(k[:rows], weights, base)
                self.assertIsNotNone(fused)
                reference = _weighted_reference(k[:rows], weights, base)
                self.assertTrue(torch.equal(fused, reference), (n, batch, rows))

    @torch.no_grad()
    def test_rk_step_is_bitwise_identical_with_switch_on(self):
        # The solver moves the tableau to the state's device in _before_integrate;
        # this direct _rk_step call has to do the same.
        from torchdiffeq._impl.dopri5 import _DORMAND_PRINCE_SHAMPINE_TABLEAU as cpu_tableau
        # rk_common casts the tableau to the state dtype and device (line 199-202).
        tableau = cpu_tableau._replace(
            alpha=cpu_tableau.alpha.to(device=self.device, dtype=torch.float32),
            beta=[b.to(device=self.device, dtype=torch.float32) for b in cpu_tableau.beta],
            c_sol=cpu_tableau.c_sol.to(device=self.device, dtype=torch.float32),
            c_error=cpu_tableau.c_error.to(device=self.device, dtype=torch.float32))
        generator = torch.Generator(device=self.device).manual_seed(23)
        for shape in ((2_000_000,), (4000, 600)):
            state = torch.randn(*shape, generator=generator, device=self.device,
                                dtype=torch.float32)
            derivative = torch.randn(*shape, generator=generator, device=self.device,
                                     dtype=torch.float32)
            outputs = []
            for enabled in (False, True):
                config = Options(stage_sum_fused=enabled, rhs_out=False, h_only_error=False)
                outputs.append(lowmem._rk_step(
                    lambda t, y, **kwargs: -y, state, derivative,
                    torch.tensor(0., device=self.device), torch.tensor(0.01, device=self.device),
                    torch.tensor(0.01, device=self.device), tableau, config))
            for actual, expected in zip(outputs[0][:3], outputs[1][:3]):
                self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(outputs[0][3], outputs[1][3]))

    @torch.no_grad()
    def test_production_shape_matches_when_requested(self):
        import os
        if os.environ.get('QDS_STAGE_SUM_BIG') != '1':
            self.skipTest('set QDS_STAGE_SUM_BIG=1 to run the n=49, b=49 parity case')
        n, batch = 49, 49
        generator = torch.Generator(device=self.device).manual_seed(934)
        nvec = (n * n + n ** 4 + batch * n * n + batch * n ** 4) * 2
        k = torch.randn(6, nvec, generator=generator, device=self.device, dtype=torch.float32)
        base = torch.randn(nvec, generator=generator, device=self.device, dtype=torch.float32)
        for rows in range(1, stage_sum.MAX_ROWS + 1):
            weights = torch.randn(rows, generator=generator, device=self.device,
                                  dtype=torch.float32)
            fused = stage_sum.stage_sum(k[:rows], weights, base)
            self.assertIsNotNone(fused)
            self.assertTrue(torch.equal(fused, _weighted_reference(k[:rows], weights, base)), rows)


if __name__ == '__main__':
    unittest.main()

"""CPU checks for the serial baseline's step-anchored joint H/operator flow."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from smoke_test import flow, make_hamiltonian, np, scipy_reference, torch


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.ham = make_hamiltonian()
        self.grid = np.array([0.0, 0.07, 0.19, 0.3])
        self.common = dict(
            n=4, hamiltonian=self.ham, dl_list=self.grid, qmax=len(self.grid),
            cutoff=1e-12, device='cpu', rtol=2e-7, atol=2e-8,
            diagnostics=True, return_operators=True, return_trajectory=True,
        )

    def test_independent_joint_reference_and_complex_reverse(self):
        ref = scipy_reference(self.ham, self.grid, 0.3)
        for solver in ('dopri5', 'rk4'):
            with self.subTest(solver=solver):
                out = flow.flow_imb_baseline_dynamic(**self.common, t_val=0.3, solver=solver)
                for key in ('forward2', 'forward4', 'backward2', 'backward4'):
                    np.testing.assert_allclose(out['operators'][key], ref[key],
                                               atol=3e-5, rtol=5e-5)
                np.testing.assert_allclose(out['H0_diag'], ref['H0_diag'], atol=3e-5, rtol=5e-5)
                np.testing.assert_allclose(out['Hint_diag'], ref['Hint'], atol=3e-5, rtol=5e-5)
                self.assertGreater(np.abs(out['operators']['backward4'].imag).max(), 1e-6)

    def test_full_operator_roundtrip(self):
        out = flow.flow_imb_baseline_dynamic(**self.common, t_val=0.0)
        self.assertLess(out['diagnostics']['operator_roundtrip_max_abs'], 3e-5)
        self.assertAlmostEqual(out['Imbalance'], 1.0, delta=3e-5)
        self.assertEqual(out['trajectory_interpolation'], 'none')
        self.assertEqual(out['diagnostics']['hamiltonian_reintegrations_during_operator_flow'],
                         2 * self.common['n'] * (len(self.grid) - 1))

    def test_saved_endpoints_reanchor_every_interval(self):
        original = flow.torch_odeint
        starts = []

        def perturb_joint_h_endpoint(rhs, state, times, **kwargs):
            if len(state) > 2:
                starts.append((len(state), state[0].clone(), state[1].clone()))
            solution = original(rhs, state, times, **kwargs)
            if len(state) > 2:
                # A local H error must not leak into the next interval or the
                # saved CPU trajectory; only the operator endpoint continues.
                solution = tuple(value.clone() for value in solution)
                solution[0][-1].add_(0.25)
                solution[1][-1].add_(0.5)
            return solution

        expected = flow.flow_imb_baseline_dynamic(**self.common, t_val=0.3)
        with patch.object(flow, 'torch_odeint', side_effect=perturb_joint_h_endpoint):
            actual = flow.flow_imb_baseline_dynamic(**self.common, t_val=0.3)
        for key in ('H2', 'H4'):
            np.testing.assert_array_equal(actual['trajectory'][key], expected['trajectory'][key])
        for key in expected['operators']:
            np.testing.assert_array_equal(actual['operators'][key], expected['operators'][key])
        steps = len(self.grid) - 1
        anchors = ([(4, k) for k in range(steps)]
                   + [(6, k + 1) for k in range(steps - 1, -1, -1)]) * self.common['n']
        self.assertEqual(len(starts), len(anchors))
        for (width, h2, h4), (expected_width, k) in zip(starts, anchors):
            self.assertEqual(width, expected_width)
            np.testing.assert_array_equal(h2.numpy(), expected['trajectory']['H2'][k])
            np.testing.assert_array_equal(h4.numpy(), expected['trajectory']['H4'][k])

    def test_fixed_mode_and_h2_only_stop(self):
        fixed = flow.flow_imb_baseline_dynamic(**self.common, operator_h_mode='fixed')
        self.assertEqual(fixed['diagnostics']['hamiltonian_reintegrations_during_operator_flow'], 0)
        self.assertLess(fixed['diagnostics']['operator_roundtrip_max_abs'], 3e-5)
        # H4 is deliberately off-diagonal. H2 alone still decides when to stop.
        h4 = np.zeros((4,) * 4)
        h4[0, 1, 2, 3] = 0.1
        diagonal_h2 = SimpleNamespace(H2_spinless=np.diag(np.arange(4)), H4_spinless=h4)
        for mode in ('dynamic', 'fixed'):
            with self.subTest(mode=mode):
                out = flow.flow_imb_baseline_dynamic(
                    **{**self.common, 'hamiltonian': diagonal_h2}, operator_h_mode=mode)
                self.assertTrue(out['converged'])
                self.assertEqual(out['steps_evolved'], 0)
                self.assertGreater(out['H4_offdiag_max'], self.common['cutoff'])
                self.assertEqual(out['diagnostics']['operator_roundtrip_max_abs'], 0.0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

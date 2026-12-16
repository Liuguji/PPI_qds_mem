"""Small numerical checks for the original CPU baseline.

These tests perform real CPU integrations. They are intended for the scheduled
preflight, not for import-time validation or an unscheduled capacity probe.
Use ``--metrics-json PATH`` to retain measured gate errors, including failures.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("USE_JIT_FLOW", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from core.cpu_baseline import _runtime, run_original_cpu
from core.dynamics_exact import dyn_exact


_GATE_METRICS = []
_METRICS_PATH = None


def record_gate_metrics(record):
    """Write each finished gate before assertions, so failed errors are retained."""
    _GATE_METRICS.append(record)
    if _METRICS_PATH is not None:
        _METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _METRICS_PATH.write_text(
            json.dumps({"gates": _GATE_METRICS}, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def two_site_model():
    return SimpleNamespace(
        H2_spinless=np.array([[0.0, 0.3], [0.3, 1.0]], dtype=np.float32),
        H4_spinless=np.zeros((2,) * 4, dtype=np.float32),
    )


class OriginalCpuNumerics(unittest.TestCase):
    def test_random_runner_matches_seeded_project_and_preserves_global_rng(self):
        import core.init as project_init
        from models.models import hamiltonian
        from run_cpu_baseline import DEFAULT_CONFIG, build_model

        config = {**json.loads(DEFAULT_CONFIG.read_text()), "dis_type": "random"}
        original_state = np.random.get_state()
        self.addCleanup(np.random.set_state, original_state)
        for L in (1, 2, 3):
            with self.subTest(L=L):
                n = L ** 2
                state_before = np.random.get_state()
                actual = build_model(config, L)
                state_after = np.random.get_state()
                self.assertEqual(state_before[0], state_after[0])
                np.testing.assert_array_equal(state_before[1], state_after[1])
                self.assertEqual(state_before[2:], state_after[2:])
                if L == 1:
                    expected2 = np.diag(np.random.RandomState(config["seed"]).uniform(
                        -config["d"], config["d"], n).astype(np.float32))
                    expected4 = np.zeros((n,) * 4, dtype=np.float32)
                else:
                    with patch.dict(os.environ, {"PYFLOW_SEED": str(config["seed"])}), \
                            patch.object(project_init, "_PYFLOW_SEED_CALL_ID", 0):
                        project = hamiltonian("spinless fermion", "random", intr=True)
                        project.build(n, 2, float(config["d"]), float(config["J"]),
                                      x=0.0, delta=float(config["delta"]))
                    expected2 = np.asarray(project.H2_spinless, dtype=np.float32)
                    expected4 = np.asarray(project.H4_spinless, dtype=np.float32)
                repeated = build_model(config, L)
                same2 = np.array_equal(actual.H2_spinless, expected2)
                same4 = np.array_equal(actual.H4_spinless, expected4)
                repeatable = np.array_equal(actual.H2_spinless, repeated.H2_spinless)
                record_gate_metrics(dict(
                    gate="random_runner_model_matches_seeded_project", L=L, n=n,
                    seed=config["seed"], dis_type="random",
                    h2_float32_exact=bool(same2), h4_float32_exact=bool(same4),
                    repeatable=bool(repeatable), passed=bool(same2 and same4 and repeatable)))
                np.testing.assert_array_equal(actual.H2_spinless, expected2)
                np.testing.assert_array_equal(actual.H4_spinless, expected4)
                np.testing.assert_array_equal(actual.H2_spinless, repeated.H2_spinless)
    def test_runner_model_matches_project_float32_open_boundary_model(self):
        from models.models import hamiltonian
        from run_cpu_baseline import DEFAULT_CONFIG, build_model

        config = json.loads(DEFAULT_CONFIG.read_text())
        for L in (1, 2, 3):
            with self.subTest(L=L):
                n = L ** 2
                actual = build_model(config, L)
                self.assertEqual(actual.H2_spinless.shape, (n, n))
                self.assertEqual(actual.H4_spinless.shape, (n,) * 4)
                self.assertEqual(actual.H2_spinless.dtype, np.float32)
                self.assertEqual(actual.H4_spinless.dtype, np.float32)
                if L == 1:
                    # The original diagflat construction has no edges at L=1.
                    expected2 = np.zeros((1, 1), dtype=np.float32)
                    expected4 = np.zeros((1,) * 4, dtype=np.float32)
                    reference = "manual_single_site_zero_hamiltonian"
                else:
                    project = hamiltonian("spinless fermion", config["dis_type"], intr=True)
                    project.build(n, config["dim"], float(config["d"]),
                                  float(config["J"]), x=0.0, delta=float(config["delta"]))
                    expected2 = np.asarray(project.H2_spinless, dtype=np.float32)
                    expected4 = np.asarray(project.H4_spinless, dtype=np.float32)
                    reference = "models.hamiltonian_cast_float32"
                coordinates = np.array([divmod(site, L) for site in range(n)])
                distance = np.abs(coordinates[:, None, :] - coordinates[None, :, :]).sum(axis=2)
                neighbors = distance == 1
                expected_hopping = neighbors.astype(np.float32) * np.float32(config["J"])
                hopping = actual.H2_spinless.copy()
                np.fill_diagonal(hopping, 0)
                expected_interaction = np.zeros((n,) * 4, dtype=np.float32)
                i, j = np.nonzero(neighbors)
                expected_interaction[i, i, j, j] = np.float32(config["delta"] / 2)
                same2 = bool(np.array_equal(actual.H2_spinless, expected2))
                same4 = bool(np.array_equal(actual.H4_spinless, expected4))
                open_boundary = bool(np.array_equal(hopping, expected_hopping))
                delta_half = bool(np.array_equal(actual.H4_spinless, expected_interaction))
                record_gate_metrics(dict(
                    gate="runner_model_matches_project", L=L, n=n, reference=reference,
                    h2_float32_exact=same2, h4_float32_exact=same4,
                    h2_max_abs_error=float(np.max(np.abs(actual.H2_spinless - expected2))),
                    h4_max_abs_error=float(np.max(np.abs(actual.H4_spinless - expected4))),
                    open_boundary=open_boundary, interaction_delta_half=delta_half,
                    directed_neighbor_count=int(neighbors.sum()),
                    expected_directed_neighbor_count=4 * L * (L - 1),
                    passed=same2 and same4 and open_boundary and delta_half,
                ))
                np.testing.assert_array_equal(actual.H2_spinless, expected2)
                np.testing.assert_array_equal(actual.H4_spinless, expected4)
                np.testing.assert_array_equal(hopping, expected_hopping)
                np.testing.assert_array_equal(actual.H4_spinless, expected_interaction)
                self.assertEqual(int(neighbors.sum()), 4 * L * (L - 1))

    def _check_interacting_2d_roundtrip(self, L):
        """Cover actual 2D interacting Hamiltonians without a long flow grid."""
        from models.models import hamiltonian

        n = L ** 2
        ham = hamiltonian("spinless fermion", "linear", intr=True)
        ham.build(n, 2, 1.0, 1.0, x=0.0, delta=0.1)
        self.assertGreater(np.abs(ham.H4_spinless).max(), 0.0)
        grid = [0.0, 0.01, 0.03]
        out = run_original_cpu(
            n, ham, grid, 0.0, t_val=0.0, return_operators=True,
            h_rtol=1e-6, h_atol=1e-6, o_rtol=1e-6, o_atol=1e-6,
        )
        operators = out["operators"]
        finite = all(np.isfinite(operators[key]).all() for key in (
            "forward2", "forward4", "backward2", "backward4"))
        finite = bool(finite and all(
            np.isfinite(out["arrays"][key]).all() for key in ("H0_diag", "Hint_diag")))
        expected2 = np.zeros((n, n, n), dtype=np.float32)
        expected2[np.arange(n), np.arange(n), np.arange(n)] = 1.0
        expected_density = (np.arange(n) % 2 == 0).astype(np.float32)
        # Keep 2/n normalization: odd n has I(0) = (n+1)/n.
        expected_imbalance = float(2.0 * expected_density.sum() / n)
        if finite:
            error2 = float(np.max(np.abs(operators["backward2"] - expected2)))
            error4 = float(np.max(np.abs(operators["backward4"])))
            density_error = float(np.max(np.abs(
                np.asarray(out["density"]) - expected_density)))
            imbalance_error = abs(out["imbalance"] - expected_imbalance)
        else:
            error2 = error4 = density_error = imbalance_error = None
        tolerance2 = tolerance4 = 1e-4
        record_gate_metrics(dict(
            gate="interacting_2d_t0_roundtrip", L=L, n=n, dim=2,
            dis_type="linear", dis=1.0, J=1.0, delta=0.1, t_val=0.0,
            grid=grid, all_sites_computed=out["all_sites_computed"],
            sites=out["sites"], finite=finite, quadratic_max_abs_error=error2,
            quartic_max_abs_error=error4, density_max_abs_error=density_error,
            imbalance=out["imbalance"], expected_imbalance=expected_imbalance,
            imbalance_abs_error=imbalance_error, quadratic_tolerance=tolerance2,
            quartic_tolerance=tolerance4, ode_calls=out["ode_calls"],
            steps_evolved=out["steps_evolved"], elapsed_s=out["timing"]["total_s"],
            passed=bool(finite and error2 <= tolerance2 and error4 <= tolerance4
                        and density_error <= 1e-4 and imbalance_error <= 1e-4
                        and out["all_sites_computed"]),
        ))
        self.assertTrue(finite, "nonfinite interacting 2D operator or Hamiltonian")
        self.assertTrue(out["all_sites_computed"])
        self.assertEqual(out["sites"], list(range(n)))
        self.assertEqual(out["steps_evolved"], 2)
        self.assertEqual(out["ode_calls"], dict(
            hamiltonian=2, operator_forward=2 * n, operator_backward=2 * n))
        self.assertLessEqual(error2, tolerance2)
        self.assertLessEqual(error4, tolerance4)
        self.assertLessEqual(density_error, 1e-4)
        self.assertLessEqual(imbalance_error, 1e-4)

    def test_interacting_2d_l2_t_zero_roundtrip(self):
        self._check_interacting_2d_roundtrip(2)

    def test_interacting_2d_l3_t_zero_roundtrip(self):
        self._check_interacting_2d_roundtrip(3)

    def test_dyn_exact_zero_energy_difference_has_finite_source_limit(self):
        """The two quartic source branches must use the nonzero i*t limit."""
        n, physical_time = 2, 1.25
        h2 = np.diag([2.0, 2.0]).astype(np.complex64)
        h4 = np.zeros((n,) * 4, dtype=np.complex64)
        h4[0, 0, 0, 0] = 0.3
        h4[1, 1, 0, 0] = -0.1
        o2 = np.zeros((n, n), dtype=np.complex64)
        o2[0, 1] = 0.7 + 0.2j
        o4 = np.zeros((n,) * 4, dtype=np.complex64)
        y = np.concatenate((h2.ravel(), h4.ravel()))
        num = np.concatenate((o2.ravel(), o4.ravel()))
        evolved = dyn_exact(n, num, y, np.array([0.0, physical_time]))[-1]
        evolved4 = evolved[n * n:].reshape((n,) * 4)
        # -i * DeltaHint * O2 * (i*t) / 2 = DeltaHint * O2 * t / 2.
        expected = (h4[0, 0, 0, 0] - h4[1, 1, 0, 0]) * o2[0, 1] * physical_time / 2
        finite = bool(np.isfinite(evolved).all())
        branch_errors = [
            float(abs(evolved4[0, 1, 0, 0] - expected)) if finite else None,
            float(abs(evolved4[0, 0, 0, 1] - expected)) if finite else None,
        ]
        record_gate_metrics(dict(
            gate="dyn_exact_zero_energy_difference", finite=finite,
            t_val=physical_time, source_branch_abs_errors=branch_errors,
            tolerance=1e-7,
            passed=bool(finite and max(branch_errors) <= 1e-7),
        ))
        self.assertTrue(finite)
        self.assertGreater(abs(expected), 0.1)
        np.testing.assert_allclose(evolved[:n * n].reshape(n, n), o2, atol=1e-7)
        for error in branch_errors:
            self.assertLessEqual(error, 1e-7)

    def test_single_site_has_no_ode_calls_and_original_normalization(self):
        ham = SimpleNamespace(
            H2_spinless=np.array([[3.0]], dtype=np.float32),
            H4_spinless=np.zeros((1,) * 4, dtype=np.float32),
        )
        out = run_original_cpu(1, ham, [0.0, 1e-3, 1000.0], 1e-3, t_val=10)
        self.assertTrue(out["completed"])
        self.assertTrue(out["converged"])
        self.assertEqual(out["steps_evolved"], 0)
        self.assertEqual(out["ode_calls"], dict(
            hamiltonian=0, operator_forward=0, operator_backward=0))
        self.assertEqual(out["density"], [1.0])
        self.assertEqual(out["imbalance"], 2.0)
        self.assertEqual(out["H4_offdiag_max"], 0.0)
        self.assertEqual(out["trajectory"]["allocated_bytes"], 3 * 2 * 4)

    def test_t_zero_operator_roundtrip_and_real_coverage(self):
        events = []
        out = run_original_cpu(
            2, two_site_model(), [0.0, 0.04, 0.11, 0.2], 0.0,
            t_val=0.0, return_operators=True, progress_callback=events.append)
        np.testing.assert_allclose(out["density"], [1.0, 0.0], atol=2e-5)
        self.assertAlmostEqual(out["imbalance"], 1.0, delta=3e-5)
        for site, op in enumerate(out["operators"]["backward2"]):
            expected = np.zeros((2, 2))
            expected[site, site] = 1
            np.testing.assert_allclose(op, expected, atol=2e-5)
        self.assertEqual(out["ode_calls"], dict(
            hamiltonian=3, operator_forward=6, operator_backward=6))
        self.assertFalse(out["converged"])
        self.assertEqual(out["stop_reason"], "flow_grid_exhausted")
        self.assertEqual(out["operators"]["backward2"].dtype, np.complex64)
        self.assertEqual([e["site"] for e in events
                          if e["phase"] == "site" and e["event"] == "complete"], [0, 1])

    def test_nonzero_time_matches_independent_fixed_generator_solution(self):
        """For one interval, matrix exponentials solve the fixed-H O flow."""
        ham = two_site_model()
        interval = 0.2
        physical_time = 1.7
        out = run_original_cpu(
            2, ham, [0.0, interval], 0.0, t_val=physical_time,
            h_rtol=1e-7, h_atol=1e-7, o_rtol=1e-7, o_atol=1e-7,
            return_operators=True)
        initial_h = ham.H2_spinless.astype(np.float64)

        def h_rhs(_time, flat):
            h = flat.reshape(2, 2)
            diagonal = np.diag(np.diag(h))
            eta = diagonal @ h - h @ diagonal
            return (eta @ h - h @ eta).ravel()

        reference_h = solve_ivp(
            h_rhs, [0.0, interval], initial_h.ravel(), method="DOP853",
            rtol=1e-12, atol=1e-13).y[:, -1].reshape(2, 2)
        diagonal = np.diag(np.diag(initial_h))
        eta = diagonal @ initial_h - initial_h @ diagonal
        unitary = expm(interval * eta)
        inverse = expm(-interval * eta)
        energy = np.diag(reference_h)
        factor = np.cos((energy[:, None] - energy[None, :]) * physical_time)
        expected_density = []
        for site in range(2):
            op = np.zeros((2, 2))
            op[site, site] = 1
            forward = unitary @ op @ inverse
            backward = inverse @ (forward * factor) @ unitary
            np.testing.assert_allclose(
                out["operators"]["forward2"][site], forward, atol=3e-6)
            np.testing.assert_allclose(
                out["operators"]["backward2"][site], backward, atol=3e-6)
            expected_density.append(backward[0, 0])
        np.testing.assert_allclose(out["arrays"]["H0_diag"], reference_h, atol=3e-6)
        np.testing.assert_allclose(out["density"], expected_density, atol=3e-6)
        self.assertGreater(abs(out["imbalance"] - 1.0), 1e-4)

    def test_partial_sites_are_explicit_and_have_no_global_imbalance(self):
        out = run_original_cpu(
            2, two_site_model(), [0.0, 0.05, 0.1], 0.0,
            t_val=0.4, sites=[1])
        self.assertFalse(out["completed"])
        self.assertFalse(out["all_sites_computed"])
        self.assertEqual(out["status"], "partial_sites_completed")
        self.assertIsNone(out["imbalance"])
        self.assertIsNone(out["density"][0])
        self.assertIsNotNone(out["density"][1])
        self.assertEqual(out["sites"], [1])
        self.assertEqual(out["ode_calls"], dict(
            hamiltonian=2, operator_forward=2, operator_backward=2))
        self.assertTrue(out["estimate"]["is_estimate"])
        expected = (out["timing"]["hamiltonian_s"]
                    + 2 * out["timing"]["sites"][0]["total_s"])
        self.assertAlmostEqual(out["estimate"]["full_total_s"], expected)

    def test_einsum_default_comp_preserves_complex_operator_rhs(self):
        flow, _jax, jnp, _odeint, _dyn_exact = _runtime()
        h = two_site_model()
        anchor = [jnp.asarray(h.H2_spinless), jnp.asarray(h.H4_spinless)]
        real_op = [jnp.array([[1.0, 0.2], [0.2, 0.0]], dtype=jnp.float32),
                   jnp.zeros((2,) * 4, dtype=jnp.float32)]
        imaginary_op = [1j * value for value in real_op]
        for rhs in (flow.liom_ode_int_fwd, flow.liom_ode_int_bck):
            real_derivative = rhs(real_op, 0.0, anchor)
            imaginary_derivative = rhs(imaginary_op, 0.0, anchor)
            for real, imaginary in zip(real_derivative, imaginary_derivative):
                np.testing.assert_allclose(
                    np.asarray(imaginary), 1j * np.asarray(real), atol=1e-7)
        self.assertGreater(np.abs(np.asarray(imaginary_derivative[0]).imag).max(), 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--metrics-json", type=Path)
    options, remaining = parser.parse_known_args()
    _METRICS_PATH = options.metrics_json
    suite = unittest.main(argv=[sys.argv[0], *remaining], exit=False)
    report = dict(
        gates=_GATE_METRICS, tests_run=suite.result.testsRun,
        failures=len(suite.result.failures), errors=len(suite.result.errors),
        successful=suite.result.wasSuccessful(),
    )
    if _METRICS_PATH is not None:
        _METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        _METRICS_PATH.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("CPU_BASELINE_GATE_METRICS=" + json.dumps(report, allow_nan=False), flush=True)
    raise SystemExit(0 if suite.result.wasSuccessful() else 1)

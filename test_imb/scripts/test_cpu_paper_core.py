#!/usr/bin/env python3
"""Fast CPU history/stopping tests; no JAX or large integrations are loaded.

NumPy is the only scientific dependency. The injected exact, reversible toy
solver isolates trajectory indexing, stopping, error handling and anchoring
from JAX's adaptive solver. Real RHS checks remain in the CPU numerical gate.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
if np is not None:
    from core import cpu_baseline as cpu


if np is not None:
    class Array(np.ndarray):
        def block_until_ready(self):
            return self

        @property
        def at(self):
            return IndexUpdate(self)


    class IndexUpdate:
        def __init__(self, array):
            self.array = array

        def __getitem__(self, key):
            self.key = key
            return self

        def set(self, value):
            result = self.array.copy()
            result[self.key] = value
            return result


    def array(value, dtype=None):
        return np.asarray(value, dtype=dtype).view(Array)


    class ToyRuntime:
        """Exact exponential H and left-anchored reversible operator updates."""

        def __init__(self, bad_kind=None):
            self.flow = SimpleNamespace(int_ode="H", liom_ode_int_fwd="forward",
                                        liom_ode_int_bck="backward")
            self.jax = SimpleNamespace(
                devices=lambda platform: ["toy_cpu"],
                config=SimpleNamespace(jax_enable_x64=False),
                default_device=lambda device: nullcontext(),
                tree_util=SimpleNamespace(tree_map=lambda f, state: [f(x) for x in state]),
            )
            self.jnp = SimpleNamespace(
                asarray=array, float32=np.float32, complex64=np.complex64,
                zeros=lambda shape, dtype: np.zeros(shape, dtype=dtype).view(Array),
            )
            self.calls = []
            self.bad_kind = bad_kind

        def odeint(self, kind, state, times, *args, **kwargs):
            duration = float(times[1] - times[0])
            original = [np.asarray(x) for x in state]
            self.calls.append((kind, tuple(times),
                               tuple(np.asarray(x).copy() for x in args[0]) if args else None))
            if kind == "H":
                final = [x * np.exp(-duration) for x in original]
            else:
                sign = 1 if kind == "forward" else -1
                final = [x + sign * duration * np.asarray(a)
                         for x, a in zip(original, args[0])]
            final = [x.astype(old.dtype) for x, old in zip(final, original)]
            if kind == self.bad_kind:
                final[1].flat[0] = np.nan
            return [array(np.stack((old, new))) for old, new in zip(original, final)]

        def dyn_exact(self, n, operator, hamiltonian, times):
            return np.stack([operator.copy() for _ in times])

        def tuple(self):
            return self.flow, self.jax, self.jnp, self.odeint, self.dyn_exact


@unittest.skipIf(np is None, "NumPy is required; JAX is not required")
class CpuPaperCoreTests(unittest.TestCase):
    def setUp(self):
        self.ham = SimpleNamespace(
            H2_spinless=np.array([[0, 1], [1, 0]], dtype=np.float32),
            H4_spinless=np.zeros((2,) * 4, dtype=np.float32),
        )

    def run_flow(self, grid, *, runtime=None, **options):
        runtime = runtime or ToyRuntime()
        events = []
        with patch.object(cpu, "_runtime", return_value=runtime.tuple()):
            result = cpu.run_original_cpu(
                2, self.ham, grid, options.pop("cutoff", .2),
                progress_callback=events.append, return_operators=True, **options)
        return result, runtime, events

    def test_unbounded_passes_original_endpoint_and_keeps_all_anchors(self):
        result, runtime, events = self.run_flow(
            [0, .2], until_converged=True, extension_step=.2,
            trajectory_block_points=2)
        self.assertTrue(result["converged"])
        self.assertEqual(result["stop_reason"], "h2_cutoff")
        self.assertEqual(result["steps_evolved"], 9)
        self.assertAlmostEqual(result["flow_time_reached"], 1.8)
        self.assertGreater(result["trajectory"]["allocated_points"], 2)
        self.assertIsNone(result["numerical"]["total_steps_cap"])
        self.assertIsNone(result["numerical"]["flow_time_cap"])
        self.assertTrue(any(e.get("H4_offdiag_max") == 0 for e in events))
        steps = result["steps_evolved"]
        forward = [call for call in runtime.calls if call[0] == "forward"]
        backward = [call for call in runtime.calls if call[0] == "backward"]
        self.assertEqual(len(forward), 2 * steps)
        self.assertEqual(len(backward), 2 * steps)
        for left, right in zip(forward[:steps], reversed(backward[:steps])):
            np.testing.assert_array_equal(left[2][0], right[2][0])
        expected = np.zeros((2, 2, 2), dtype=np.complex64)
        expected[0, 0, 0] = expected[1, 1, 1] = 1
        np.testing.assert_allclose(result["operators"]["backward2"], expected, atol=3e-7)

    def test_extended_and_explicit_same_grid_have_identical_scientific_outputs(self):
        extended, _, _ = self.run_flow([0, .2], until_converged=True,
                                       extension_step=.2, trajectory_block_points=3)
        explicit, _, _ = self.run_flow(extended["arrays"]["dl_list"])
        for key in ("H0_diag", "Hint_diag", "dl_list"):
            np.testing.assert_array_equal(extended["arrays"][key], explicit["arrays"][key])
        for key in ("forward2", "forward4", "backward2", "backward4"):
            np.testing.assert_array_equal(extended["operators"][key], explicit["operators"][key])
        self.assertEqual(extended["density"], explicit["density"])
        self.assertEqual(extended["ode_calls"], explicit["ode_calls"])

    def test_default_mode_still_exhausts_fixed_grid(self):
        result, _, _ = self.run_flow([0, .2])
        self.assertFalse(result["converged"])
        self.assertEqual(result["stop_reason"], "flow_grid_exhausted")
        self.assertEqual(result["steps_evolved"], 1)
        self.assertEqual(result["trajectory"]["allocated_points"], 2)

    def test_fixed_endpoint_runs_even_if_initial_state_already_meets_cutoff(self):
        original, _, _ = self.run_flow([0, .2, .4], cutoff=2)
        fixed, _, _ = self.run_flow([0, .2, .4], cutoff=2, stop_at_cutoff=False)
        self.assertEqual(original["steps_evolved"], 0)
        self.assertEqual(fixed["steps_evolved"], 2)
        self.assertEqual(fixed["stop_reason"], "fixed_endpoint")
        self.assertAlmostEqual(fixed["flow_time_reached"], .4)

    def test_memory_limit_rejects_extension_before_next_solve(self):
        runtime = ToyRuntime()
        with self.assertRaisesRegex(MemoryError, "trajectory memory limit"):
            self.run_flow([0, .2], runtime=runtime, until_converged=True,
                          extension_step=.2, trajectory_memory_limit_bytes=160,
                          trajectory_block_points=2)
        self.assertEqual([call[0] for call in runtime.calls], ["H"])

    def test_initial_memory_limit_is_checked_before_solve(self):
        runtime = ToyRuntime()
        with self.assertRaises(MemoryError):
            self.run_flow([0, .2], runtime=runtime, trajectory_memory_limit_bytes=159)
        self.assertEqual(runtime.calls, [])

    def test_history_extension_does_not_copy_old_tensor_blocks(self):
        history = cpu._HostTrajectory(2, 2, 2)
        history.put(0, self.ham.H2_spinless, self.ham.H4_spinless)
        original = history.blocks[0]
        history.ensure(6)
        self.assertIs(history.blocks[0][0], original[0])
        self.assertIs(history.blocks[0][1], original[1])
        np.testing.assert_array_equal(history.get(0)[0], self.ham.H2_spinless)
        self.assertEqual(history.allocated_points, 8)

    def test_nonfinite_h4_stops_before_operator_work(self):
        runtime = ToyRuntime(bad_kind="H")
        with self.assertRaisesRegex(FloatingPointError, "hamiltonian, component 1"):
            self.run_flow([0, .2, .4], runtime=runtime)
        self.assertEqual([call[0] for call in runtime.calls], ["H"])

    def test_nonfinite_operator_stops_at_first_bad_endpoint(self):
        runtime = ToyRuntime(bad_kind="forward")
        with self.assertRaisesRegex(FloatingPointError, "operator_forward, component 1"):
            self.run_flow([0, .2, .4], runtime=runtime)
        kinds = [call[0] for call in runtime.calls]
        self.assertEqual(kinds.count("forward"), 1)
        self.assertNotIn("backward", kinds)

    def test_float32_time_resolution_failure_does_not_loop(self):
        runtime = ToyRuntime()
        with self.assertRaisesRegex(FloatingPointError, "time resolution exhausted"):
            self.run_flow([2**24, 2**24 + .1], runtime=runtime)
        self.assertEqual(runtime.calls, [])

    def test_nonfinite_density_is_rejected_before_site_completion(self):
        events = []
        runtime = ToyRuntime()
        with patch.object(cpu, "_runtime", return_value=runtime.tuple()), \
                patch.object(cpu, "_density", return_value=float("inf")), \
                self.assertRaisesRegex(FloatingPointError, "nonfinite CPU density at site 0"):
            cpu.run_original_cpu(2, self.ham, [0.], .2,
                                 progress_callback=events.append)
        self.assertFalse(any(e["phase"] == "site" and e["event"] == "complete"
                             for e in events))

    def test_nonfinite_imbalance_is_rejected_even_with_finite_densities(self):
        # Finite individual Python floats can still overflow their signed sum.
        with patch.object(cpu, "_density", side_effect=[1e308, -1e308]), \
                self.assertRaisesRegex(FloatingPointError, "nonfinite CPU imbalance"):
            self.run_flow([0.])

    def test_invalid_unbounded_configuration_is_rejected(self):
        invalid = [dict(until_converged=True, stop_at_cutoff=False),
                   dict(extension_step=0), dict(extension_step=float("inf")),
                   dict(trajectory_block_points=0), dict(trajectory_block_points=True),
                   dict(trajectory_memory_limit_bytes=-1), dict(until_converged=1)]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.run_flow([0, .2], **options)


if __name__ == "__main__":
    unittest.main()

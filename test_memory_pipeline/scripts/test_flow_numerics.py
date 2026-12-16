"""CPU numerical regressions for flow norms and optional RHS diagnostics.

Load the helper directly: these checks do not import the CUDA pipeline, JAX,
the model builder, or any experiment state. Run with a PyTorch environment;
the two integration checks additionally require torchdiffeq.
"""
from __future__ import annotations

import importlib.util
import ast
import math
from pathlib import Path
import unittest

import torch

try:
    from torchdiffeq import odeint
except ImportError:
    odeint = None


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "flow_numerics_under_test", ROOT / "code/core/flow_numerics.py")
numerics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(numerics)


class FlowNormTests(unittest.TestCase):
    def test_finite_float32_values_do_not_overflow_when_squared(self):
        values = torch.tensor([1e20, -2e20, 3e20, -4e20], dtype=torch.float32)
        self.assertFalse(bool(torch.isfinite(values.square().mean().sqrt())))
        reference = values.double().square().mean().sqrt()
        actual = numerics.scaled_rms(values)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.device, values.device)
        self.assertTrue(bool(torch.isfinite(actual)))
        torch.testing.assert_close(actual.double(), reference, rtol=5e-7, atol=0)

    def test_near_float32_limit_stays_finite(self):
        largest = torch.finfo(torch.float32).max
        values = torch.tensor([largest, -largest], dtype=torch.float32)
        self.assertTrue(bool(torch.isfinite(numerics.scaled_rms(values))))
        self.assertEqual(numerics.scaled_rms(values).item(), largest)

    def test_zero_and_empty_batches_have_zero_norm(self):
        for shape in ((3, 4), (0, 2, 2), (0, 2, 2, 2, 2)):
            with self.subTest(shape=shape):
                result = numerics.scaled_rms(torch.zeros(shape, dtype=torch.float32))
                self.assertEqual(result.shape, torch.Size([]))
                self.assertEqual(result.item(), 0)

    def test_small_float32_values_are_not_lost_by_squaring(self):
        values = torch.tensor([1e-30, -1e-30], dtype=torch.float32)
        self.assertEqual(values.square().mean().sqrt().item(), 0)
        reference = values.double().square().mean().sqrt()
        result = numerics.scaled_rms(values)
        self.assertGreater(result.item(), 0)
        torch.testing.assert_close(result.double(), reference, rtol=5e-7, atol=0)

    def test_smallest_positive_subnormal_is_preserved(self):
        smallest = torch.nextafter(torch.tensor(0., dtype=torch.float32),
                                   torch.tensor(1., dtype=torch.float32))
        values = smallest.repeat(3)
        self.assertGreater(smallest.item(), 0)
        self.assertEqual(numerics.scaled_rms(values).item(), smallest.item())

    def test_norm_has_the_expected_scale_for_complex_values(self):
        values = torch.tensor([3 + 4j, 0 + 0j], dtype=torch.complex64)
        self.assertAlmostEqual(numerics.scaled_rms(values).item(),
                               5 / math.sqrt(2), places=6)

    def test_nonfinite_values_remain_nonfinite(self):
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=bad):
                values = torch.tensor([1., bad], dtype=torch.float32)
                original = values.clone()
                self.assertFalse(bool(torch.isfinite(numerics.scaled_rms(values))))
                torch.testing.assert_close(values, original, equal_nan=True)

    def test_joint_norm_ignores_empty_operator_batches(self):
        state = (torch.tensor([3., -3.]), torch.tensor([4., -4.]),
                 torch.empty(0, 2, 2), torch.empty(0, 2, 2, 2, 2))
        for hamiltonian_only in (True, False):
            with self.subTest(hamiltonian_only=hamiltonian_only):
                self.assertEqual(numerics.flow_state_norm(
                    state, hamiltonian_only=hamiltonian_only).item(), 4.)

    def test_joint_norm_controls_operator_error_separately(self):
        state = (torch.tensor([3.]), torch.tensor([4.]),
                 torch.tensor([12., -12.]), torch.tensor([5.]))
        self.assertEqual(numerics.flow_state_norm(
            state, hamiltonian_only=True).item(), 4.)
        self.assertEqual(numerics.flow_state_norm(
            state, hamiltonian_only=False).item(), 12.)

    def test_nonfinite_participating_component_is_not_masked(self):
        for bad_index in (0, 1, 2, 3):
            state = [torch.ones(2) for _ in range(4)]
            state[bad_index][0] = float("nan")
            with self.subTest(component=bad_index):
                self.assertFalse(bool(torch.isfinite(numerics.flow_state_norm(
                    tuple(state), hamiltonian_only=False))))
                if bad_index < 2:
                    self.assertFalse(bool(torch.isfinite(numerics.flow_state_norm(
                        tuple(state), hamiltonian_only=True))))


class CheckedRhsTests(unittest.TestCase):
    COMPONENTS = {
        2: ("H2", "H4"),
        4: ("H2", "H4", "O2", "O4"),
        6: ("H2", "H4", "O2_real", "O4_real", "O2_imag", "O4_imag"),
    }

    def test_nonfinite_input_is_named_before_rhs_runs(self):
        for count, names in self.COMPONENTS.items():
            for index, name in enumerate(names):
                with self.subTest(components=count, component=name):
                    calls = []
                    state = tuple(torch.ones(2) for _ in range(count))
                    state[index][0] = float("nan")

                    def rhs(t, values):
                        calls.append(t)
                        return tuple(torch.zeros_like(value) for value in values)

                    checked = numerics.checked_flow_rhs(
                        rhs, stage="backward_joint", interval=.5)
                    with self.assertRaises(numerics.NonFiniteFlowError) as caught:
                        checked(torch.tensor(.25), state)
                    message = str(caught.exception)
                    self.assertIn("Nonfinite state " + name + ":", message)
                    self.assertIn("stage=backward_joint", message)
                    self.assertIn("local_time=0.25", message)
                    self.assertIn("interval=0.5", message)
                    self.assertEqual(calls, [])
                    self.assertTrue(bool(torch.isnan(state[index][0])))

    def test_nonfinite_derivative_is_named_for_each_state_layout(self):
        for count, names in self.COMPONENTS.items():
            for index, name in enumerate(names):
                with self.subTest(components=count, component=name):
                    state = tuple(torch.ones(2) for _ in range(count))
                    derivatives = tuple(torch.zeros(2) for _ in range(count))
                    derivatives[index][1] = float("inf")
                    checked = numerics.checked_flow_rhs(
                        lambda t, values: derivatives,
                        stage="recompute_h" if count == 2 else "forward_joint",
                        interval=.125)
                    with self.assertRaises(numerics.NonFiniteFlowError) as caught:
                        checked(torch.tensor(0.), state)
                    self.assertIn("Nonfinite derivative " + name + ":",
                                  str(caught.exception))
                    self.assertTrue(all(bool(torch.isfinite(value).all())
                                        for value in state))
                    self.assertTrue(bool(torch.isinf(derivatives[index][1])))

    def test_valid_rhs_result_is_returned_without_clipping_or_copying(self):
        for count in self.COMPONENTS:
            with self.subTest(components=count):
                state = tuple(torch.tensor([1e20, -1e20]) for _ in range(count))
                derivatives = tuple(-value for value in state)
                checked = numerics.checked_flow_rhs(
                    lambda t, values: derivatives, stage="backward_joint", interval=1.)
                self.assertIs(checked(torch.tensor(.5), state), derivatives)


@unittest.skipIf(odeint is None, "torchdiffeq is needed for integration checks")
class FlowIntegratorTests(unittest.TestCase):
    def test_native_pipeline_solve_wires_joint_norm_and_rhs_checks(self):
        # Compile the actual nested solver, avoiding unrelated CUDA/JAX
        # imports. This exercises the production call boundary on CPU.
        source = ROOT / 'code/core/diag_routines/spinless_fermion copy.py'
        tree = ast.parse(source.read_text())
        implementation = next(node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == 'flow_imb_memory_pipeline'
            and any(arg.arg == 'hamiltonian' for arg in node.args.args))
        helpers = [node for node in implementation.body
            if isinstance(node, ast.FunctionDef)
            and node.name in ('_hamiltonian_norm', '_joint_norm', '_solve')]
        namespace = dict(torch=torch, torch_odeint=odeint,
            flow_state_norm=numerics.flow_state_norm,
            checked_flow_rhs=numerics.checked_flow_rhs,
            solves={'forward_joint': 0}, solver='dopri5', substeps=32,
            rtol=1e-6, atol=1e-6, ode_error_control='joint',
            check_rhs_finite=True, check_operator_finite=True,
            _FlowOperatorNonFiniteError=RuntimeError)
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(source), 'exec'),
             namespace)
        initial = (torch.ones(2, 2), torch.full((2, 2, 2, 2), .25),
                   torch.empty(0, 2, 2), torch.empty(0, 2, 2, 2, 2))
        result = namespace['_solve'](
            lambda t, state: tuple(-value for value in state),
            initial, 1., 'forward_joint')
        torch.testing.assert_close(result[0], initial[0] * math.exp(-1),
                                   rtol=2e-5, atol=2e-6)
        self.assertEqual(result[2].numel(), 0)
        self.assertEqual(namespace['solves']['forward_joint'], 1)
        invalid = tuple(torch.ones(1) for _ in range(4))
        with self.assertRaisesRegex(numerics.NonFiniteFlowError,
                                    'Nonfinite derivative O2:'):
            namespace['_solve'](
                lambda t, state: (-state[0], -state[1],
                    torch.full_like(state[2], float('nan')), -state[3]),
                invalid, 1., 'forward_joint')

    def test_large_finite_constant_rhs_survives_initial_step_selection(self):
        times = torch.tensor([0., 1.], dtype=torch.float64)
        initial = (torch.zeros(1, dtype=torch.float32),
                   torch.zeros(1, dtype=torch.float32))

        def naive_norm(state):
            return torch.stack([value.square().mean().sqrt()
                                for value in state[:2]]).amax()

        for rate in (1., 1e20):
            with self.subTest(rate=rate):
                def rhs(t, state):
                    return tuple(torch.full_like(value, rate) for value in state)

                # With zero y0, the first error-scaled derivative is 1e26
                # for the large case. Its float32 square overflows in the
                # original RMS norm, despite the exact solution staying finite.
                if rate == 1e20:
                    with self.assertRaisesRegex(AssertionError, "underflow in dt"):
                        odeint(rhs, initial, times, method="dopri5",
                               rtol=1e-6, atol=1e-6, options={"norm": naive_norm})
                result = odeint(
                    numerics.checked_flow_rhs(rhs, stage="forward_joint", interval=1.),
                    initial, times, method="dopri5", rtol=1e-6, atol=1e-6,
                    options={"norm": lambda state: numerics.flow_state_norm(
                        state, hamiltonian_only=True)})
                for component in result:
                    self.assertTrue(bool(torch.isfinite(component).all()))
                    torch.testing.assert_close(component[-1],
                                               torch.full_like(component[-1], rate),
                                               rtol=5e-6, atol=1e-6)

    def test_dopri5_joint_control_supports_empty_operator_batches(self):
        initial = (torch.ones(2, 2), torch.full((2, 2, 2, 2), .25),
                   torch.empty(0, 2, 2), torch.empty(0, 2, 2, 2, 2))

        def rhs(t, state):
            return tuple(-(index + 1) * value for index, value in enumerate(state))

        result = odeint(
            numerics.checked_flow_rhs(rhs, stage="forward_joint", interval=1.),
            initial, torch.tensor([0., 1.], dtype=torch.float64), method="dopri5",
            rtol=1e-6, atol=1e-7,
            options={"norm": lambda state: numerics.flow_state_norm(
                state, hamiltonian_only=False)})
        for index in (0, 1):
            expected = initial[index] * math.exp(-(index + 1))
            torch.testing.assert_close(result[index][-1], expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(tuple(result[2].shape), (2, 0, 2, 2))
        self.assertEqual(tuple(result[3].shape), (2, 0, 2, 2, 2, 2))

    def test_nonfinite_operator_rhs_is_caught_with_h_only_error_control(self):
        initial = tuple(torch.ones(1) for _ in range(4))

        def rhs(t, state):
            return (-state[0], -state[1], torch.full_like(state[2], float("nan")),
                    -state[3])

        with self.assertRaises(numerics.NonFiniteFlowError) as caught:
            odeint(
                numerics.checked_flow_rhs(rhs, stage="backward_joint", interval=1.),
                initial, torch.tensor([0., 1.], dtype=torch.float64), method="dopri5",
                rtol=1e-6, atol=1e-7,
                options={"norm": lambda state: numerics.flow_state_norm(
                    state, hamiltonian_only=True)})
        self.assertIn("Nonfinite derivative O2:", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

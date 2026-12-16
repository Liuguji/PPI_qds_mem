"""CPU numerical and ownership regressions; no CUDA or original core imports.

Run directly with a PyTorch + torchdiffeq 0.2.5 environment. Small chunks force
the large-state path without allocating production-size operator tensors.
"""
import ast
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torchdiffeq import odeint
from torchdiffeq._impl.misc import _compute_error_ratio as upstream_ratio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_memory_study import ode_lowmem as lowmem


class ErrorWorkspaceTests(unittest.TestCase):
    @torch.no_grad()
    def test_exact_scaled_vector_and_input_ownership(self):
        generator = torch.Generator().manual_seed(731)
        for dtype in (torch.float32, torch.float64):
            # Strided states and unequal chunk/tail lengths are intentional.
            state = [torch.randn(202, generator=generator, dtype=dtype)[::2]
                     for _ in range(3)]
            before = [v.clone() for v in state]
            for tensor_tolerance in (False, True):
                for tolerance_dtype in (torch.float32, torch.float64):
                    rtol = torch.tensor(1e-6, dtype=tolerance_dtype)
                    atol = torch.tensor(1e-8, dtype=tolerance_dtype)
                    if tensor_tolerance:
                        rtol = rtol.expand(101).clone()
                        atol = atol.expand(101).clone()
                        atol[17:35] *= 2
                    tolerances_before = (rtol.clone(), atol.clone())
                    vectors = []
                    def norm(value):
                        vectors.append(value.clone())
                        return value[:23].square().mean().sqrt()
                    expected = upstream_ratio(state[0], rtol, atol, *state[1:], norm)
                    with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                        actual = lowmem._compute_error_ratio(state[0], rtol, atol, *state[1:], norm)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(vectors[0], vectors[1], rtol=0, atol=0)
                    for a, b in zip((*state, rtol, atol), (*before, *tolerances_before)):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.no_grad()
    def test_general_tensor_and_nonfinite_semantics(self):
        # General broadcasting retains the upstream tensor-state path.
        y0 = torch.arange(60, dtype=torch.float64).reshape(3, 20).T
        for atol in (1e-8, torch.full((3,), 1e-8)):
            with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                expected = upstream_ratio(y0 + 1, 1e-6, atol, y0, -y0, torch.linalg.vector_norm)
                actual = lowmem._compute_error_ratio(y0 + 1, 1e-6, atol, y0, -y0,
                                                     torch.linalg.vector_norm)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for bad in (float('inf'), float('nan')):
            error = torch.zeros(51)
            error[35] = bad
            with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                actual = lowmem._compute_error_ratio(error, 1e-6, 1e-8,
                    torch.zeros_like(error), torch.ones_like(error), torch.linalg.vector_norm)
            self.assertFalse(bool(torch.isfinite(actual)))

    @torch.no_grad()
    def test_large_default_chunk_path(self):
        size = lowmem._ERROR_CHUNK_ELEMENTS + 3
        error, y0, y1 = (torch.linspace(-.1, .2, size) for _ in range(3))
        actual = lowmem._compute_error_ratio(error, 1e-6, 1e-8, y0, y1,
                                             torch.linalg.vector_norm)
        expected = upstream_ratio(error, 1e-6, 1e-8, y0, y1, torch.linalg.vector_norm)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class OdeRegressionTests(unittest.TestCase):
    @torch.no_grad()
    def test_flow_against_independent_float64_reference(self):
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from gpu_smoke import make_hamiltonian, scipy_reference
        from flow_imb_memory_study.rhs_kernels import forward_optimized, backward_optimized
        from flow_imb_memory_study.operators import _time_evolve_memory_batch_real
        from flow_imb_memory_study.torch_flow import _ex_helper_torch, _no_helper_torch
        grid = np.linspace(0, .3, 8)
        ham = make_hamiltonian()
        method = lowmem.register_lowmem_dopri5()
        ex, no = _ex_helper_torch(4, 'cpu'), _no_helper_torch(4, 'cpu')
        for dtype in (torch.float32, torch.float64):
            for physical_time in (0., .3, 10.):
                h2, h4 = (torch.tensor(value, dtype=dtype)
                          for value in (ham.H2_spinless, ham.H4_spinless))
                o2, o4 = torch.zeros((4,)*3, dtype=dtype), torch.zeros((4,)*5, dtype=dtype)
                o2[torch.arange(4), torch.arange(4), torch.arange(4)] = 1
                anchors = [(h2, h4)]
                def solve(kernel, state, delta):
                    times = torch.tensor([0., delta], dtype=torch.float64)
                    output = odeint(lambda t, values: kernel(values, ex, no), state,
                        times, rtol=2e-7, atol=2e-8, method=method,
                        options={'step_t': times[1:]})
                    return tuple(value[-1].clone() for value in output)
                with patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
                    for delta in np.diff(grid):
                        h2, h4, o2, o4 = solve(forward_optimized, (h2, h4, o2, o4), delta)
                        anchors.append((h2, h4))
                    forward = (o2.clone(), o4.clone())
                    operators = _time_evolve_memory_batch_real(o2, o4, h2, h4, physical_time)
                    for i in range(len(grid)-2, -1, -1):
                        operators = solve(backward_optimized, (*anchors[i+1], *operators),
                                          grid[i+1]-grid[i])[2:]
                expected = scipy_reference(ham, grid, physical_time)
                actual = dict(H0_diag=h2, Hint=h4, forward2=forward[0], forward4=forward[1],
                              backward2=torch.complex(operators[0], operators[2]),
                              backward4=torch.complex(operators[1], operators[3]))
                for name, value in actual.items():
                    np.testing.assert_allclose(value.numpy(), expected[name], atol=3e-5, rtol=5e-5)

    @torch.no_grad()
    def test_adaptive_steps_dense_reverse_and_endpoint(self):
        method = lowmem.register_lowmem_dopri5()
        registry = importlib.import_module('torchdiffeq._impl.odeint').SOLVERS
        solver = registry[method]
        # Baseline is today's lowmem solver before chunked error scaling.
        original_step = solver._adaptive_step
        old_step = types.FunctionType(original_step.__code__,
            dict(original_step.__globals__, _compute_error_ratio=upstream_ratio),
            original_step.__name__, original_step.__defaults__, original_step.__closure__)
        baseline = type('BeforeChunking', (solver,), {'_adaptive_step': old_step})
        class Decay(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.steps, self.accepted, self.rejected = [], [], []
            def forward(self, t, state):
                return tuple(-20 * v for v in state)
            def callback_step(self, t, state, dt):
                self.steps.append((float(t), float(dt)))
            def callback_accept_step(self, t, state, dt):
                self.accepted.append((float(t), float(dt)))
            def callback_reject_step(self, t, state, dt):
                self.rejected.append((float(t), float(dt)))
        with patch.dict(registry, {'workspace_baseline': baseline}), \
             patch.object(lowmem, '_ERROR_CHUNK_ELEMENTS', 17):
            for dtype in (torch.float32, torch.float64):
                for reverse in (False, True):
                    for endpoint in (False, True):
                        times = torch.tensor([0., .4] if endpoint else [0., .037, .11, .4],
                                             dtype=torch.float64)
                        if reverse:
                            times = -times
                        initial = tuple(torch.full(shape, .5, dtype=dtype)
                                        for shape in ((2, 2), (2, 2, 2, 2), (2, 2, 2),
                                                      (2, 2, 2, 2, 2), (0, 2, 2),
                                                      (2, 2, 2, 2, 2)))
                        runs = []
                        for name in ('workspace_baseline', method):
                            rhs = Decay()
                            options = {'first_step': .4}
                            if endpoint:
                                options['step_t'] = times[1:]
                            def norm(flat_parts):
                                return max(v.square().mean().sqrt() for v in flat_parts if v.numel())
                            options['norm'] = norm
                            output = odeint(rhs, initial, times, method=name, options=options,
                                            rtol=1e-7, atol=1e-9)
                            runs.append((output, rhs))
                        for actual, expected, start in zip(runs[1][0], runs[0][0], initial):
                            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                            analytic = (-20 * times).exp().to(dtype).reshape(
                                (-1,) + (1,) * start.ndim) * start
                            torch.testing.assert_close(actual, analytic, rtol=3e-6, atol=3e-7)
                        for name in ('steps', 'accepted', 'rejected'):
                            self.assertEqual(getattr(runs[0][1], name), getattr(runs[1][1], name))
                        self.assertGreater(len(runs[1][1].rejected), 0)


class ReplayWorkspaceTests(unittest.TestCase):
    def replay_body(self, path):
        # Execute the actual producer's tensor-only block on CPU, without
        # importing the original module's JAX/CUDA dependencies or threads.
        tree = ast.parse(path.read_text())
        producer = next(n for n in ast.walk(tree)
                        if isinstance(n, ast.FunctionDef) and n.name == '_producer')
        for parent in ast.walk(producer):
            body = getattr(parent, 'body', [])
            for i, node in enumerate(body):
                if (isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == 'segment_h' for t in node.targets)):
                    stop = next(j for j in range(i + 1, len(body))
                        if isinstance(body[j], ast.Delete)
                        and {t.id for t in body[j].targets if isinstance(t, ast.Name)} == {'h2', 'h4'})
                    return compile(ast.fix_missing_locations(ast.Module(body[i:stop+1], [])),
                                   str(path), 'exec')
        self.fail('replay allocation block not found')

    @torch.no_grad()
    def test_replay_anchors_values_and_solve_schedule(self):
        for name in ('flow_imb_memory_study/pipeline.py',
                     'code/core/diag_routines/spinless_fermion copy.py'):
            code = self.replay_body(ROOT / name)
            for first in (False, True):
                for intervals in (1, 4):
                    h2, h4 = torch.ones(2, 2), torch.full((2,)*4, 2.)
                    final = (torch.full_like(h2, 99.), torch.full_like(h4, 101.))
                    calls = []
                    def solve(rhs, state, delta, stage):
                        self.assertEqual(stage, 'recompute_h')
                        calls.append(delta)
                        return tuple(v + delta for v in state)
                    env = dict(h2=h2, h4=h4, plan=dict(start=2, end=2+intervals,
                        first=first, points=intervals+int(first)),
                        replay_grid=[0., 1., 2., 3., 4., 5., 6.], _solve=solve,
                        _recompute_rhs=None, H2=final[0], H4=final[1],
                        reverse_devices=['cpu'], device_h='cpu', stream_h=None,
                        _copy_device_tensor=lambda value, *args: value,
                        forward_owner_device='cpu', transfer_stats={})
                    exec(code, env)
                    self.assertEqual(calls, [1.] * (intervals - 1))
                    for initial, trajectory, final_value in zip((h2, h4), env['segment_h'], final):
                        self.assertTrue(trajectory.is_contiguous())
                        for i in range(intervals):
                            torch.testing.assert_close(trajectory[i], initial+i, rtol=0, atol=0)
                        if first:
                            torch.testing.assert_close(trajectory[-1], final_value, rtol=0, atol=0)
                        self.assertNotEqual(trajectory.untyped_storage().data_ptr(),
                                            initial.untyped_storage().data_ptr())
                        self.assertNotEqual(trajectory.untyped_storage().data_ptr(),
                                            final_value.untyped_storage().data_ptr())
                    torch.testing.assert_close(h2, torch.ones_like(h2), rtol=0, atol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

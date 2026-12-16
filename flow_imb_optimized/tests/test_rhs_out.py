"""Regression tests for the direct-to-k RHS output path."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torchdiffeq._impl.misc import Perturb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from flow_imb_optimized import OptimizationOptions as Options
from flow_imb_optimized import ode_lowmem as lowmem


class RHSOutTests(unittest.TestCase):
    @torch.no_grad()
    def test_tuple_adapter_writes_components_without_torch_cat(self):
        shapes = ((2,), (3,), (4,))
        flat = torch.cat([torch.arange(size, dtype=torch.float64)
                          for size in (2, 3, 4)])
        out = torch.empty_like(flat)
        base = lambda t, state: tuple(-value for value in state)
        adapter = lowmem._TupleRHSOut(base, shapes)

        with patch.object(torch, 'cat', side_effect=AssertionError('cat used')):
            returned = adapter(torch.tensor(0., dtype=torch.float64), flat,
                               out=out, perturb=Perturb.NONE)

        expected = -flat
        self.assertIs(returned, out)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    @torch.no_grad()
    def test_out_aware_rhs_avoids_component_copy_fallback(self):
        shapes = ((2,), (3,))
        flat = torch.cat([torch.arange(size, dtype=torch.float64)
                          for size in (2, 3)])
        out = torch.empty_like(flat)
        calls = []

        def rhs(t, state, out=None):
            calls.append(out is not None)
            if out is None:
                return tuple(-value for value in state)
            for value, destination in zip(state, out):
                destination.copy_(-value)
            return out
        rhs.supports_out = True

        adapter = lowmem._TupleRHSOut(rhs, shapes)
        returned = adapter(torch.tensor(0., dtype=torch.float64), flat,
                           out=out, perturb=Perturb.NONE)
        self.assertEqual(calls, [True])
        self.assertIs(returned, out)
        torch.testing.assert_close(out, -flat, atol=0, rtol=0)

    @torch.no_grad()
    def test_solve_endpoint_uses_out_adapter_and_matches_normal_path(self):
        state = tuple(torch.linspace(.1, 1., size, dtype=torch.float64)
                      for size in (4, 16, 8, 32, 8, 32))
        times = torch.tensor([0., .05], dtype=torch.float64)
        options = {'step_t': times[1:], 'first_step': .05}
        out_calls = []

        def rhs(t, value, out=None):
            if out is None:
                return tuple(-part for part in value)
            out_calls.append(True)
            for part, destination in zip(value, out):
                destination.copy_(-part)
            return out
        rhs.supports_out = True

        normal = lowmem.solve_endpoint(
            rhs, state, times, options=options, optimizations=Options(rhs_out=False))

        class Probe(lowmem._TupleRHSOut):
            calls = 0
            def __call__(self, *args, **kwargs):
                type(self).calls += 1
                return super().__call__(*args, **kwargs)

        with patch.object(lowmem, '_TupleRHSOut', Probe):
            direct = lowmem.solve_endpoint(
                rhs, state, times, options=options, optimizations=Options(rhs_out=True))

        self.assertGreater(Probe.calls, 0)
        self.assertTrue(out_calls)
        for actual, expected in zip(direct, normal):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)

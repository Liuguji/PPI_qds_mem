"""Exercise the production forward worker on two CUDA devices with fused RK."""
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import unittest

import torch

from flow_imb_optimized.kernels.stage_reduce import stage_sum


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.device_count() >= 2,
                     'requires two visible CUDA devices')
class ForwardDeviceContextTests(unittest.TestCase):
    def test_forward_workers_launch_fused_stage_on_their_state_device(self):
        source = Path(__file__).resolve().parents[1] / 'pipeline.py'
        worker = next(node for node in ast.walk(ast.parse(source.read_text()))
                      if isinstance(node, ast.FunctionDef) and node.name == '_solve_forward')
        barrier = threading.Barrier(2)

        def solve(rhs, state, delta, counter):
            self.assertEqual(torch.cuda.current_device(), state[0].device.index)
            barrier.wait(timeout=30)
            with torch.no_grad():
                # Exceed the fused reduction threshold. Wrong current-device
                # launches can race these writes even though tensors have devices.
                base = state[0]
                k = torch.full((2, base.numel()), 2., device=base.device)
                weights = torch.tensor([.25, .5], device=base.device)
                actual = stage_sum(k, weights, base)
                self.assertIsNotNone(actual, 'fused kernel must run in this GPU regression')
                torch.testing.assert_close(actual, base + 1.5, rtol=0, atol=0)
                return actual

        scope = dict(torch=torch, _solve=solve, forward_rhs=(None, None), delta=.001)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[worker], type_ignores=[])),
                     str(source), 'exec'), scope)
        # Reverse the rank/device order and start both threads on default device 0.
        states = [(torch.full((1 << 20,), float(device), device=f'cuda:{device}'),)
                  for device in (1, 0)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(scope['_solve_forward'], enumerate(states)))
        self.assertEqual([rank for rank, _ in results], [0, 1])
        self.assertEqual([value.device.index for _, value in results], [1, 0])


if __name__ == '__main__':
    unittest.main()

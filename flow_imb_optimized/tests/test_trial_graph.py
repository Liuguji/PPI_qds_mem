"""An adaptive rejection must not overwrite an accepted state or cached FSAL."""
import unittest

import torch

from flow_imb_optimized.ode_lowmem import hamiltonian_norm, solve_endpoint
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.trial_graph import capture_joint_trial


class Decay:
    supports_out = True

    def __init__(self, graph=None):
        self._joint_graph = graph
        self.calls = 0
        self.trials = 0
        self.rejected = 0

    def __call__(self, t, state, out=None):
        self.calls += 1
        return decay_kernel(state, None, None, out=out)

    def replay_trial(self, y, f, dt):
        self.trials += 1
        self.calls += self._joint_graph.evaluations
        return self._joint_graph.replay(y, f, dt)

    def callback_reject_step(self, t, y, dt):
        self.rejected += 1


def decay_kernel(state, ex, no, out=None):
    if out is None:
        return tuple(-8 * value for value in state)
    for value, target in zip(state, out):
        torch.mul(value, -8, out=target)
    return out


class TrialGraphTests(unittest.TestCase):
    def test_large_shard_does_not_allocate_a_graph(self):
        self.assertIsNone(capture_joint_trial(decay_kernel, (), 49, 12, False, OptimizationOptions()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for graph replay")
    @torch.no_grad()
    def test_rejection_and_endpoint_lifetime(self):
        d = torch.device("cuda:0")
        n, batch = 4, 2
        opts = OptimizationOptions()
        masks = (torch.empty(1, device=d),) * 2
        for reverse in (False, True):
            g = capture_joint_trial(decay_kernel, masks, n, batch, reverse, opts)
            self.assertIsNotNone(g)
            sizes = [(n, n), (n,) * 4] + [(batch, n, n), (batch,) + (n,) * 4] * (2 if reverse else 1)
            state = tuple(torch.full(s, .3 + i / 10, device=d) for i, s in enumerate(sizes))
            eager, captured = Decay(), Decay(g)
            states = [state, state]
            derivatives = [None, None]
            previous = None
            for delta in (.6, .15):
                times = torch.tensor([0., delta], dtype=torch.float64, device=d)
                for i, rhs in enumerate((eager, captured)):
                    states[i], meta = solve_endpoint(rhs, states[i], times,
                        options={'step_t': times[1:], 'first_step': delta, 'norm': hamiltonian_norm},
                        hamiltonian_only=True, optimizations=opts, rtol=1e-6, atol=1e-7,
                        return_metadata=True, return_f1=True, autonomous=True, initial_f0=derivatives[i])
                    derivatives[i] = meta['accepted_f1']
                if previous:
                    for actual, saved in previous:
                        torch.testing.assert_close(actual, saved, atol=0, rtol=0)
                for a, b in zip((*states[0], derivatives[0]), (*states[1], derivatives[1])):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                previous = [(v, v.clone()) for v in (*states[1], derivatives[1])]
            self.assertGreater(captured.trials, 0)
            self.assertGreater(eager.rejected, 0)
            self.assertEqual(eager.rejected, captured.rejected)
            self.assertEqual(eager.calls, captured.calls)

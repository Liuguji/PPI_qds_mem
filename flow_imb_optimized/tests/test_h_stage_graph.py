"""H stage graphs never own a solver's accept/reject decision or checkpoint."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from flow_imb_optimized import h_stage_graph as graphs, stage_eta
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


class HStageGraphTests(unittest.TestCase):
    def setUp(self):
        graphs.reset_stats()
        self.addCleanup(graphs.reset_stats)

    def test_phase_and_solve_isolation(self):
        for value, expected in (('', ()), ('forward', ('forward',)), ('reverse', ('reverse',)),
                                ('both', ('forward', 'reverse')), ('all', ('forward', 'reverse'))):
            with self.subTest(value=value), patch.dict(os.environ, QDS_ETA_H_GRAPH=value):
                for phase in ('forward', 'reverse'):
                    first = graphs.for_phase(phase)
                    if phase in expected:
                        self.assertIsNotNone(first)
                        self.assertIsNot(first, graphs.for_phase(phase))
                    else:
                        self.assertIsNone(first)
        record = graphs.stats()
        record['forward']['replays'] += 1
        self.assertEqual(graphs.stats()['forward']['replays'], 0)

    def test_unavailable_capture_keeps_packet_and_does_not_retry(self):
        device = torch.device('cpu')
        masks = (torch.zeros(1), torch.ones(1))
        rhs = stage_eta._StageEtaRHS(masks, None, 1, reverse=False, initial_eta=masks)
        rhs.in_trial = True
        flat = SimpleNamespace(device=device, is_cuda=True, nbytes=100)
        args = (rhs, flat, None, None, None, None, OptimizationOptions(), None,
                (torch.Size((49, 49)), torch.Size((49,)*4)))
        graph = graphs.HStageGraph('forward')
        with patch('torch.cuda.is_current_stream_capturing', return_value=False), \
                patch('torch.cuda.current_stream', return_value=SimpleNamespace(cuda_stream=43)), \
                patch('torch.cuda.mem_get_info', return_value=(2**33, 2**34)), \
                patch.object(graph, '_capture', side_effect=RuntimeError('capture unsupported')) as attempt:
            for _ in range(3):
                self.assertIsNone(graph.trial(*args))
            with self.assertWarns(RuntimeWarning):
                self.assertIsNone(graph.trial(*args))
            self.assertIsNone(graph.trial(*args))
            self.assertEqual(attempt.call_count, 1)
        self.assertEqual(rhs.nfe, 0)
        self.assertEqual(rhs.etas, [masks])
        self.assertEqual(graphs.stats()['forward']['fallbacks'], 1)

    @torch.no_grad()
    @unittest.skipUnless(torch.cuda.is_available() and torch.version.hip is None, 'CUDA required')
    def test_real_packets_fsal_and_rejected_trial(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        device = torch.device('cuda', torch.cuda.current_device())
        n = 49
        rng = torch.Generator(device=device).manual_seed(122)
        masks = _ex_helper_torch(n, device), _no_helper_torch(n, device)
        h = (torch.randn(n, n, generator=rng, device=device) * .05,
             torch.randn((n,)*4, generator=rng, device=device) * .0001)
        opts = OptimizationOptions()

        def run(reverse, graph, delta, scale, reject):
            # Scale the current state so consecutive calls cannot reuse old inputs.
            state = tuple(x * scale for x in h)
            history = None
            if not reverse:
                state, history, _ = stage_eta.produce_forward_eta_interval(
                    state, masks, .0001, None, rtol=1e-6, atol=1e-6, optimizations=opts,
                    emit=lambda *a: None)
            packets = []
            def emit(payload, flags, final):
                packets.append((payload, flags, final))

            original = stage_eta.ode._hamiltonian_error_ratio
            def check(*args):
                nonlocal reject
                ratio = original(*args)
                if reject:
                    reject = False
                    return torch.full_like(ratio, 2.)
                return ratio

            with patch.object(stage_eta.ode, '_hamiltonian_error_ratio', check):
                settings = dict(rtol=1e-6, atol=1e-6, optimizations=opts, emit=emit,
                                _h_graph=graph, max_attempts=3)
                if reverse:
                    dt, nfe = stage_eta.produce_eta_interval(state, masks, delta, 1., **settings)
                    result = (dt,)
                else:
                    endpoint, hist, nfe = stage_eta.produce_forward_eta_interval(
                        state, masks, delta, history._replace(last_dt=1.), **settings)
                    result = (*endpoint, hist.last_dt, hist.f1, *hist.eta)
            return result, nfe, packets

        for phase in ('forward', 'reverse'):
            graph = graphs.HStageGraph(phase)
            previous = None
            for index in range(6):
                reject = index == 4
                args = (.0001*(1 + .1*index), 1 + .07*index, reject)
                expected = run(phase=='reverse', None, *args)
                actual = run(phase=='reverse', graph, *args)
                self.assertEqual(actual[1], expected[1])
                self.assertEqual(actual[2][0][1][0], not reject)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if previous is not None:
                    for value, saved in previous:
                        self.assertTrue(torch.equal(value, saved))
                previous = [(x, x.clone()) for x in (*actual[0], *actual[2][0][0])]
                del expected, actual
            self.assertEqual(graphs.stats()[phase], dict(captures=1, replays=3, fallbacks=0))


if __name__ == '__main__':
    unittest.main()

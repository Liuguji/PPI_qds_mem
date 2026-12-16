"""Compare continuous two-component O replay to the production forward RK solver."""
import threading
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from unittest.mock import patch

import torch

from flow_imb_optimized import forward_eta, ode_lowmem as ode, rhs_kernels as kernels
from flow_imb_optimized.forward_eta import ForwardEtaBroadcast
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.stage_eta import produce_forward_eta_interval, replay_forward_eta_packet
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


@contextmanager
def _cpu_streams():
    class Stream:
        def __init__(self, *args, **kwargs):
            pass
        def wait_stream(self, stream):
            pass
        def wait_event(self, event):
            pass
        def record_event(self):
            return self
        def synchronize(self):
            pass

    with ExitStack() as env:
        env.enter_context(patch.object(torch.cuda, 'current_stream', side_effect=Stream))
        env.enter_context(patch.object(torch.cuda, 'Stream', Stream))
        env.enter_context(patch.object(torch.cuda, 'stream', return_value=nullcontext()))
        env.enter_context(patch.object(torch.cuda, 'device', return_value=nullcontext()))
        env.enter_context(patch.object(torch.Tensor, 'record_stream', lambda *args: None))
        yield


def _two_cpu_ranks():
    n = 4
    device = torch.device('cpu')
    masks = [(_ex_helper_torch(n, device), _no_helper_torch(n, device))]*2
    gen = torch.Generator().manual_seed(427)
    h = [torch.randn(s, generator=gen)*.2 for s in ((n,n), (n,)*4)]
    states = [[*h, torch.randn(b,n,n, generator=gen)*.1,
               torch.randn((b,)+(n,)*4, generator=gen)*.1] for b in (1,3)]
    executor = ForwardEtaBroadcast([device]*2, 1, masks, states, optimizations=OptimizationOptions(),
                                   rtol=1e-6, atol=1e-6, check_finite=True)
    return executor, states


class _ForwardJoint:
    supports_out = True

    def __init__(self, masks):
        self.masks = masks
        self.calls = 0
        self.decisions = []

    def __call__(self, t, state, out=None):
        self.calls += 1
        return kernels.forward_axis_tail_k(state, *self.masks, out=out)

    def callback_accept_step(self, t, state, dt):
        self.decisions.append(True)

    def callback_reject_step(self, t, state, dt):
        self.decisions.append(False)


class ForwardEtaTests(unittest.TestCase):
    def test_finite_guard_handles_each_component_and_empty_views(self):
        empty = torch.empty(0)
        self.assertTrue(forward_eta._operators_finite((empty, empty)))
        for component in (0, 1):
            for other in (empty, torch.zeros(5)):
                for value, expected in [(torch.finfo(torch.float32).max, True), (float('nan'), False),
                                        (float('inf'), False), (-float('inf'), False)]:
                    with self.subTest(component=component, empty_other=not other.numel(), value=value):
                        view = torch.zeros(10)[::2]
                        view[-1] = value
                        operators = [other, other]
                        operators[component] = view
                        self.assertEqual(forward_eta._operators_finite(operators), expected)

    def test_nonzero_owner_streams_real_shards_and_final_h_handoff(self):
        n, owner = 4, 1
        with _cpu_streams():
            for steps in (0, 5):
                executor, states = _two_cpu_ranks()
                h = list(states[owner][:2])
                initial_o = [s[2].clone() for s in states]
                with executor:
                    for i in range(steps):
                        executor.advance(.0001)
                        if i == 2:
                            executor.wait_for_operators()
                        self.assertIs(states[0][0], h[0])  # no per-interval H broadcast
                if not steps:
                    self.assertIs(states[owner][0], h[0])
                    self.assertEqual(executor.metrics['final_h_d2d_bytes'],0)
                    continue
                self.assertEqual(executor.metrics['h_rhs_nfe'], 2+6*steps)
                self.assertEqual(executor.metrics['o_rhs_nfe_by_rank'], [1+6*steps]*2)
                self.assertEqual(executor.metrics['derivative_cache_hits'], steps-1)
                self.assertEqual(executor.metrics['accepted_trials'], steps)
                self.assertEqual(executor.metrics['rejected_trials'],0)
                self.assertEqual(executor.metrics['packets'], steps)
                self.assertEqual(executor.metrics['final_h_d2d_bytes'], (n**2+n**4)*4)
                self.assertEqual(executor.metrics['d2d_bytes'], ((1+6*steps)*(n**2+n**4)+21*steps)*4)
                self.assertEqual([len(s[2]) for s in states], [1,3])
                for rank in range(2):
                    self.assertFalse(torch.equal(initial_o[rank],states[rank][2]))
                    for actual, expected in zip(states[rank][:2], states[owner][:2]):
                        self.assertTrue(torch.equal(actual,expected))
                self.assertIsNone(executor.states)

    def test_workspace_matches_owned_replay_across_rejected_and_accepted_packets(self):
        from flow_imb_optimized.stage_eta import ForwardReplayWorkspace

        executor, states = _two_cpu_ranks()
        reference = tuple(states[1][2:])
        current = tuple(x.clone() for x in reference)
        no = executor.masks[1][1]
        n = reference[0].shape[-1]
        rng = torch.Generator().manual_seed(17)
        workspace = ForwardReplayWorkspace()
        reference_fsal = fsal = None
        for flags in ((False,), (False, True), (True, False), (True,)):
            count = 6 * len(flags) + int(fsal is None)
            payload = (torch.randn(count, n, n, generator=rng) * .1,
                       torch.randn((count,) + (n,)*4, generator=rng) * .1,
                       torch.randn(21 * len(flags), generator=rng) * .001)
            reference, expected_calls, reference_fsal = replay_forward_eta_packet(
                reference, payload, flags, no, optimizations=executor.options, initial_f0=reference_fsal)
            current, calls, fsal = replay_forward_eta_packet(
                current, payload, flags, no, optimizations=executor.options, initial_f0=fsal,
                _workspace=workspace)
            with self.subTest(flags=flags):
                self.assertEqual(calls, expected_calls)
                for actual, expected in zip((*current, fsal), (*reference, reference_fsal)):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_next_h_starts_before_prior_operator_finite_check_completes(self):
        o_started = threading.Event()
        next_h = threading.Event()

        def produce(h, masks, delta, history, **kwargs):
            if history is not None:
                next_h.set()
            return produce_forward_eta_interval(h, masks, delta, history, **kwargs)

        def replay(*args, **kwargs):
            if kwargs['initial_f0'] is None:
                o_started.set()
                self.assertTrue(next_h.wait(3), 'First O blocked the next H interval')
            return replay_forward_eta_packet(*args, **kwargs)

        with _cpu_streams(), patch.object(forward_eta, 'produce_forward_eta_interval', produce), \
                patch.object(forward_eta, 'replay_forward_eta_packet', replay):
            executor, _ = _two_cpu_ranks()
            with executor:
                executor.advance(.0001)
                self.assertTrue(o_started.wait(3))
                executor.advance(.0001)
                executor.wait_for_operators()
                self.assertFalse(executor.pending)
            self.assertEqual(executor.metrics['peak_pending_packets'], 2)
            self.assertEqual(executor.metrics['o_rhs_nfe_by_rank'], [13,13])

    def test_earlier_nonfinite_o_is_reported_at_each_boundary(self):
        from flow_imb_optimized.pipeline import _FlowOperatorNonFiniteError

        with _cpu_streams():
            for boundary in ('wait', 'exit', 'later_h_error', 'later_observer_error'):
                with self.subTest(boundary=boundary):
                    executor, states = _two_cpu_ranks()
                    states[0][2][0,0,0] = float('nan')
                    passed_first_h = False
                    with self.assertRaises(_FlowOperatorNonFiniteError):
                        with executor:
                            executor.advance(.0001)
                            passed_first_h = True
                            if boundary == 'wait':
                                executor.wait_for_operators()
                            elif boundary == 'later_h_error':
                                with patch.object(forward_eta, 'produce_forward_eta_interval',
                                                  side_effect=ValueError('later H failure')):
                                    executor.advance(.0001)
                            elif boundary == 'later_observer_error':
                                raise ValueError('later offdiag failure')
                    self.assertTrue(passed_first_h)
                    self.assertFalse(executor.pending)

    @torch.no_grad()
    def test_continuous_h_and_sharded_real_o_with_fsal_and_rejection(self):
        n = 4
        masks = (_ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu'))
        config = OptimizationOptions()
        rng = torch.Generator().manual_seed(934)
        init_h = tuple(torch.randn(s, generator=rng) * .4 for s in [(n,n), (n,)*4])
        init_o = [tuple(torch.randn(s, generator=rng) * .1 for s in
                        [(width,n,n), (width,)+(n,)*4]) for width in (1,3)]
        for limit in (1, 3):
            h, operators = init_h, list(init_o)
            reference = [(*h, *o) for o in operators]
            joint_fsal = [None, None]
            o_fsal = [None, None]
            history = previous_dt = None
            for span, delta in enumerate((.001, .2, .002)):
                times = torch.tensor([0., delta], dtype=torch.float64)
                settings = dict(norm=ode.hamiltonian_norm, step_t=times[1:])
                if span == 1:
                    # Force the same aggressive proposal in both controllers.
                    previous_dt = torch.tensor(delta, dtype=torch.float64)
                    history = history._replace(last_dt=previous_dt)
                if previous_dt is not None:
                    settings['first_step'] = previous_dt
                for rank, state in enumerate(reference):
                    joint = _ForwardJoint(masks)
                    reference[rank], meta = ode.solve_endpoint(
                        joint, tuple(state), times, rtol=1e-7, atol=1e-7, options=settings,
                        optimizations=config, hamiltonian_only=True, return_metadata=True,
                        initial_f0=joint_fsal[rank], return_f1=True, autonomous=True)
                    joint_fsal[rank] = meta['accepted_f1']
                previous_dt = meta['last_dt']
                decisions, finals = [], []
                local_nfe = [0, 0]

                def emit(payload, flags, final):
                    self.assertLessEqual(len(flags), limit)
                    self.assertEqual(payload[0].shape[0], 6*len(flags) + int(o_fsal[0] is None))
                    decisions.extend(flags)
                    finals.append(final)
                    for rank in range(2):
                        operators[rank], calls, o_fsal[rank] = replay_forward_eta_packet(
                            operators[rank], payload, flags, masks[1], optimizations=config,
                            initial_f0=o_fsal[rank])
                        local_nfe[rank] += calls

                h, history, nfe = produce_forward_eta_interval(h, masks, delta, history,
                    rtol=1e-7, atol=1e-7, optimizations=config, emit=emit, max_attempts=limit)
                self.assertEqual(joint.calls, nfe)
                self.assertEqual(local_nfe, [nfe-int(span==0)]*2)
                self.assertEqual(decisions, joint.decisions)
                self.assertEqual(finals, [False]*(len(finals)-1) + [True])
                if span == 1:
                    self.assertIn(False, decisions)
                    self.assertIn(True, decisions)
                torch.testing.assert_close(history.last_dt, previous_dt, rtol=0, atol=0)
                for rank in range(2):
                    for actual, target in zip(h, reference[rank][:2]):
                        torch.testing.assert_close(actual, target, rtol=0, atol=0)
                    for actual, target in zip(operators[rank], reference[rank][2:]):
                        torch.testing.assert_close(actual, target, rtol=1e-6, atol=1e-6)
                    h_count = sum(x.numel() for x in h)
                    torch.testing.assert_close(history.f1, joint_fsal[rank][:h_count], rtol=0, atol=0)
                    torch.testing.assert_close(o_fsal[rank], joint_fsal[rank][h_count:], rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()

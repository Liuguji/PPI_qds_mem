"""Instance-local DOPRI5 callbacks, bounded eta packets and inverse operator parity."""
import unittest
from unittest.mock import patch

import torch

from flow_imb_optimized import ode_lowmem as ode, rhs_kernels as kernels, stage_eta
from flow_imb_optimized.optimization import OptimizationOptions
from flow_imb_optimized.stage_eta import produce_eta_interval, replay_eta_packet
from flow_imb_optimized.tests._eta_widths import SHARD_WIDTHS
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch


class JointRHS:
    supports_out = True

    def __init__(self, masks):
        self.masks = masks
        self.flags = []
        self.calls = 0

    def __call__(self, t, state, out=None):
        self.calls += 1
        return kernels.backward_axis_tail_k(state, *self.masks, out=out)

    def callback_accept_step(self, t, state, dt):
        self.flags.append(True)

    def callback_reject_step(self, t, state, dt):
        self.flags.append(False)


class StageEtaTests(unittest.TestCase):
    def test_controller_shape_gate_supports_square_h_across_sizes(self):
        from types import SimpleNamespace

        def descriptor(shape, dtype=torch.float32, index=0):
            return SimpleNamespace(shape=torch.Size(shape), ndim=len(shape), dtype=dtype,
                                   is_cuda=True, device=torch.device('cuda', index))

        opts = OptimizationOptions()
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        for n in (1, 4, 25, 36, 49, 64, 81):
            h = (descriptor((n, n)), descriptor((n,) * 4))
            self.assertTrue(stage_eta._use_fast_forward_controller(h, opts))
        h2, h4 = h
        for pair in ((h2,), (descriptor((0, 0)), descriptor((0,) * 4)),
                     (descriptor((81, 80)), h4), (descriptor((81,)), h4),
                     (h2, descriptor((81, 81, 81, 80))),
                     (h2, descriptor(h4.shape, dtype=torch.float64)),
                     (h2, descriptor(h4.shape, index=1))):
            self.assertFalse(stage_eta._use_fast_forward_controller(pair, opts))
        self.assertFalse(stage_eta._use_fast_forward_controller(h, opts.with_overrides(rhs_out=False)))
        matmul.allow_tf32 = True
        self.assertFalse(stage_eta._use_fast_forward_controller(h, opts))

    @torch.no_grad()
    def test_reanchored_intervals_match_joint_solver(self):
        generator = torch.Generator().manual_seed(934)
        n, batch = 4, 2
        masks = (_ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu'))
        h = tuple(torch.randn(shape, generator=generator) * .4 for shape in ((n,n), (n,)*4))
        initial = tuple(torch.randn(shape, generator=generator) * .1 for shape in
                        ((batch,n,n), (batch,)+(n,)*4, (batch,n,n), (batch,)+(n,)*4))
        opts = OptimizationOptions()
        for limit in (1, 3):
            with self.subTest(packet_attempt_limit=limit):
                ops = initial
                reference = initial
                last_dt = None
                for delta, proposed, tol in ((.001, None, 1e-6), (.15, .15, 1e-7), (.01, 'carry', 1e-8)):
                    first_step = last_dt if proposed == 'carry' else proposed
                    rhs = JointRHS(masks)
                    times = torch.tensor([0.,delta], dtype=torch.float64)
                    settings = {'norm':ode.hamiltonian_norm, 'step_t':times[1:]}
                    if first_step is not None:
                        settings['first_step'] = first_step
                    joint, meta = ode.solve_endpoint(rhs, (*h,*reference), times, rtol=tol, atol=tol,
                        options=settings, optimizations=opts, hamiltonian_only=True, return_metadata=True)
                    reference = joint[2:]
                    received = []
                    def emit(payload, flags, final):
                        nonlocal ops
                        self.assertLessEqual(len(flags),limit)
                        self.assertEqual(payload[0].shape[0], 6*len(flags))
                        self.assertEqual(payload[1].shape[0], 6*len(flags))
                        ops, calls = replay_eta_packet(ops,payload,flags,masks[1],optimizations=opts)
                        self.assertEqual(calls,6*len(flags))
                        received.append((flags,final))
                    last_dt, nfe = produce_eta_interval(h, masks, delta, first_step, rtol=tol, atol=tol,
                        optimizations=opts, emit=emit, max_attempts=limit)
                    flags = [f for local,_ in received for f in local]
                    self.assertEqual(flags,rhs.flags)
                    self.assertEqual(nfe,rhs.calls)
                    self.assertEqual(nfe,1+int(first_step is None)+6*len(flags))
                    self.assertEqual([final for _,final in received], [False]*(len(received)-1)+[True])
                    if proposed == .15:
                        self.assertIn(False,flags)
                        self.assertIn(True,flags)
                    torch.testing.assert_close(last_dt,meta['last_dt'],rtol=0,atol=0)
                    for actual,expected in zip(ops,reference):
                        torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-6)

    @torch.no_grad()
    def test_reverse_replay_drops_only_unused_last_rhs(self):
        n, batch = 4, 2
        generator = torch.Generator().manual_seed(527)
        no = _no_helper_torch(n, 'cpu')
        opts = OptimizationOptions()
        workspace = stage_eta.ForwardReplayWorkspace()

        def sample(shape):
            return torch.randn(shape, generator=generator) * .01

        ops = tuple(sample(shape) for shape in ((batch, n, n), (batch,) + (n,) * 4) * 2)
        for flags in ((False,), (True,), (True, False), (False, True, True), (True, True, False)):
            with self.subTest(flags=flags):
                size = 6 * len(flags)
                e2 = sample((size+1, n, n))
                e4 = sample((size+1,) + (n,) * 4)
                weights = sample((21 * len(flags),))
                # Requesting FSAL forces every stage, as in legacy reverse replay.
                ref, count, _ = stage_eta._replay(
                    ops, (e2, e4, weights), flags, no, opts, None, forward=True)
                self.assertEqual(count, size+1)
                with patch.object(stage_eta, '_operator_rhs', wraps=stage_eta._operator_rhs) as rhs:
                    actual, calls = replay_eta_packet(
                        ops, (e2[:-1], e4[:-1], weights), flags, no, optimizations=opts,
                        _workspace=workspace)
                self.assertEqual(calls, size)
                self.assertEqual(rhs.call_count, size)
                legacy, _ = replay_eta_packet(ops, (e2, e4, weights), flags, no, optimizations=opts)
                for v, old, expected in zip(actual, legacy, ref):
                    torch.testing.assert_close(v, expected, rtol=0, atol=0)
                    torch.testing.assert_close(old, expected, rtol=0, atol=0)
                ops = actual

    @torch.no_grad()
    def test_packed_reverse_reuses_workspace_and_merges_component_calls(self):
        # Keep all production shard widths but shrink n to exercise the real
        # integrator and operator RHS on CPU without multi-GiB allocations.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        n = 4
        generator = torch.Generator().manual_seed(42)
        no = _no_helper_torch(n, 'cpu')
        opts = OptimizationOptions()

        def sample(shape):
            return torch.randn(shape, generator=generator) * .01

        for b in SHARD_WIDTHS:
            reference_ws = stage_eta.ReplayWorkspace()
            packed_ws = stage_eta.ReplayWorkspace(pack_components=True)
            shapes = ((b, n, n), (b,) + (n,) * 4) * 2
            reference = actual = tuple(sample(shape) for shape in shapes)
            stages = None
            for flags in ((False,), (True,), (True, False), (False, True, True)):
                with self.subTest(width=b, flags=flags):
                    nfe = 6 * len(flags)
                    payload = (sample((nfe, n, n)), sample((nfe,) + (n,) * 4),
                               sample((21 * len(flags),)))
                    with patch.object(kernels, 'operator_axis_tail_k', wraps=kernels.operator_axis_tail_k) as rhs:
                        reference, calls = replay_eta_packet(
                            reference, payload, flags, no, optimizations=opts, _workspace=reference_ws)
                        self.assertEqual(rhs.call_count, 2 * nfe)
                        rhs.reset_mock()
                        actual, packed_calls = replay_eta_packet(
                            actual, payload, flags, no, optimizations=opts, _workspace=packed_ws)
                        self.assertEqual(rhs.call_count, nfe)
                        for invocation in rhs.call_args_list:
                            self.assertEqual(invocation.args[2].shape, (2*b, n, n))
                            self.assertEqual(invocation.args[3].shape, (2*b,) + (n,) * 4)
                    self.assertEqual(calls, nfe)
                    self.assertEqual(packed_calls, nfe)
                    self.assertEqual(tuple(v.shape for v in actual), shapes)
                    self.assertEqual(packed_ws.stages.shape, reference_ws.stages.shape)
                    self.assertEqual(packed_ws.endpoint.shape, reference_ws.endpoint.shape)
                    if stages is not None:
                        self.assertIs(packed_ws.stages, stages)
                    stages = packed_ws.stages
                    for v, expected in zip(actual, reference):
                        self.assertTrue(v.is_contiguous())
                        self.assertEqual(v.untyped_storage().data_ptr(), packed_ws.endpoint.untyped_storage().data_ptr())
                        torch.testing.assert_close(v, expected, rtol=0, atol=0)

    def test_packed_reverse_rejects_mismatched_components_before_allocation(self):
        def pair(b):
            return torch.empty(b, 4, 4), torch.empty((b,) + (4,) * 4)

        o2, o4 = pair(2)
        other2, other4 = pair(3)
        for operators in ((o2, o4, other2, o4), (o2, o4, o2, other4), (o2, other4, o2, other4)):
            ws = stage_eta.ReplayWorkspace(pack_components=True)
            with self.assertRaisesRegex(ValueError, 'Mismatched operator shapes'):
                replay_eta_packet(operators, (), (), None, optimizations=OptimizationOptions(), _workspace=ws)
            self.assertIsNone(ws.endpoint)
            self.assertIsNone(ws.stages)

    @torch.no_grad()
    def test_reverse_endpoint_trial_preserves_anchored_packets_and_retries(self):
        n = 4
        masks = (_ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu'))
        generator = torch.Generator().manual_seed(934)
        h = tuple(torch.randn(shape, generator=generator) * .4
                  for shape in ((n, n), (n,) * 4))
        config = OptimizationOptions()
        self.assertFalse(stage_eta._use_fast_forward_controller(h, config))

        def snapshot(value):
            return value.shape, value.dtype, value.contiguous().numpy().tobytes()

        def run(step, delta, limit, enable):
            packets = []

            def emit(payload, flags, final):
                packets.append((tuple(map(snapshot, payload)), flags, final))

            # Override only the shape/device gate. Use real inverse H, error
            # control and RK arithmetic, including the forced rejection.
            with patch.object(stage_eta, '_use_fast_forward_controller', return_value=enable), \
                 patch.object(stage_eta, '_forward_endpoint_trial', wraps=stage_eta._forward_endpoint_trial) as trial:
                last_dt, nfe = produce_eta_interval(h, masks, delta, step, rtol=1e-7, atol=1e-7,
                    optimizations=config, emit=emit, max_attempts=limit)
            return (snapshot(last_dt), nfe, packets), trial.call_count

        cases = ((None, .001, 'first'), (1., .001, 'accept'), (.15, .15, 'reject'),
                 (.001, .02, 'subdivide'), (.01, .01, 'accept'))
        for limit in (1, 3):
            for dt, delta, path in cases:
                with self.subTest(limit=limit, dt=dt, delta=delta):
                    step = None if dt is None else torch.tensor(dt, dtype=torch.float64)
                    expected, generic_trials = run(step, delta, limit, False)
                    actual, fast_trials = run(step, delta, limit, True)
                    self.assertEqual(generic_trials, 0)
                    self.assertEqual(fast_trials, int(path in ('accept', 'reject')))
                    self.assertEqual(actual, expected)
                    flags = [f for _, decisions, _ in actual[2] for f in decisions]
                    self.assertEqual(actual[1], 1 + int(dt is None) + 6 * len(flags))
                    if path == 'reject':
                        self.assertFalse(flags[0])
                        self.assertTrue(flags[-1])
                    elif path == 'accept':
                        self.assertEqual(flags, [True])
                    elif path == 'subdivide':
                        self.assertGreater(sum(flags), 1)

    @torch.no_grad()
    def test_recomputed_h_preserves_retries_and_endpoint_derivatives(self):
        from flow_imb_optimized.pipeline import _make_interval_solver

        def run(enable, proposed, delta):
            key = ('recompute_h', 'cpu')
            initial = (torch.ones(4), torch.ones(16))
            dt = {key: torch.tensor(proposed, dtype=torch.float64)}
            derivatives = {key: -20 * torch.cat(initial)}
            hits = {'recompute_h': 0}
            solve = _make_interval_solver(solver='dopri5', substeps=1, ode_backend='lowmem',
                ode_error_control='hamiltonian', rtol=1e-6, atol=1e-8,
                optimization_settings=OptimizationOptions(), check_operator_finite=False,
                solves={'recompute_h': 0}, previous_first_steps=dt, previous_derivatives=derivatives,
                derivative_cache_hits=hits)
            calls = 0

            def decay(t, state):
                nonlocal calls
                calls += 1
                return tuple(-20 * v for v in state)

            with patch.object(stage_eta, '_use_fast_forward_controller', return_value=enable), \
                 patch.object(stage_eta, '_forward_endpoint_trial', wraps=stage_eta._forward_endpoint_trial) as trial:
                endpoint = solve(decay, initial, delta, 'recompute_h')
            self.assertEqual(hits['recompute_h'], 1)
            state = (*endpoint, dt[key], derivatives[key])
            return (calls, tuple(v.contiguous().numpy().tobytes() for v in state)), trial.call_count

        for proposal, delta in ((.1, .001), (.2, .2), (.001, .02)):
            expected, _ = run(False, proposal, delta)
            actual, fast_calls = run(True, proposal, delta)
            self.assertEqual(actual, expected)
            self.assertEqual(fast_calls, int(proposal >= delta))
            if delta == .2:
                self.assertGreater(actual[0], 6)

    @torch.no_grad()
    def test_forward_endpoint_controller_accept_reject_and_subdivide(self):
        n = 4
        masks = (_ex_helper_torch(n, 'cpu'), _no_helper_torch(n, 'cpu'))
        generator = torch.Generator().manual_seed(934)
        initial = tuple(torch.randn(shape, generator=generator) * .4
                        for shape in ((n, n), (n,) * 4))
        opts = OptimizationOptions()
        h, history, _ = stage_eta.produce_forward_eta_interval(
            initial, masks, .001, None, rtol=1e-7, atol=1e-7, optimizations=opts,
            emit=lambda *packet: None)
        self.assertFalse(stage_eta._use_fast_forward_controller(h, opts))

        def snapshot(tensor):
            return tensor.dtype, tensor.shape, tensor.contiguous().numpy().tobytes()

        def run(seed, delta, limit, enable):
            packets = []

            def emit(payload, flags, final):
                packets.append((tuple(map(snapshot, payload)), flags, final))

            with patch.object(stage_eta, '_use_fast_forward_controller', return_value=enable), \
                 patch.object(stage_eta, '_forward_endpoint_trial', wraps=stage_eta._forward_endpoint_trial) as trial:
                endpoint, carried, nfe = stage_eta.produce_forward_eta_interval(
                    h, masks, delta, seed, rtol=1e-7, atol=1e-7, optimizations=opts,
                    emit=emit, max_attempts=limit)
            state = (*endpoint, carried.last_dt, carried.f1, *carried.eta)
            return (tuple(map(snapshot, state)), nfe, packets), trial.call_count

        # A forced large trial at delta=.2 rejects on this real Hamiltonian.
        # The shorter suggestion takes multiple steps in the reference loop.
        cases = ((1., .001, 'accept'), (1., .2, 'reject'),
                 (.001, .2, 'subdivide'), (.01, .01, 'accept'))
        for limit in (1, 3):
            for suggestion, delta, path in cases:
                with self.subTest(limit=limit, suggestion=suggestion, delta=delta):
                    seed = history._replace(last_dt=torch.tensor(suggestion, dtype=torch.float64))
                    expected, generic_trials = run(seed, delta, limit, False)
                    actual, fast_trials = run(seed, delta, limit, True)
                    self.assertEqual(generic_trials, 0)
                    self.assertEqual(fast_trials, int(path != 'subdivide'))
                    self.assertEqual(actual, expected)
                    flags = [flag for _, packet_flags, _ in actual[2] for flag in packet_flags]
                    if path == 'reject':
                        self.assertFalse(flags[0])
                        self.assertTrue(any(flags[1:]))
                    elif path == 'subdivide':
                        self.assertGreater(sum(flags), 1)
                    else:
                        self.assertEqual(flags, [True])


if __name__ == '__main__':
    unittest.main()

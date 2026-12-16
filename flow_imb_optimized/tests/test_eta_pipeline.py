"""Reverse packet ordering, real completion credits and the H anchor boundary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
import queue
import threading
import unittest
from unittest.mock import Mock, patch
import weakref

import torch

from flow_imb_optimized.eta_pipeline import ReverseEtaBroadcast
from flow_imb_optimized.tests._eta_widths import SHARD_WIDTHS


class _Event:
    def __init__(self, **kwargs):
        pass

    def record(self, stream=None):
        pass

    def synchronize(self):
        pass

    def query(self):
        return True


class _Stream:
    def wait_event(self, event):
        pass

    def record_event(self):
        return _Event()

    def synchronize(self):
        pass


class EtaPipelineTests(unittest.TestCase):
    def test_first_operator_view_does_not_pin_previous_segment_during_replay(self):
        class CudaView(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        # Keep the actual view shapes and lifetime without allocating the
        # roughly 2 GiB endpoint used by a 16-site n=64 shard.
        def views(flat):
            return tuple(part.view(shape).as_subclass(CudaView)
                         for part, shape in zip(flat.split(sizes), shapes))

        stream = _Stream()
        for setting, b, n, packed in [('0', 12, 49, False), ('1', 12, 49, True), ('1', 16, 64, False)]:
            with self.subTest(setting=setting, b=b, n=n), patch.dict(os.environ, QDS_ETA_PACK_O=setting), \
                    patch('torch.cuda.Stream', return_value=stream), patch('torch.cuda.Event', _Event), \
                    patch('torch.cuda.device', return_value=nullcontext()), \
                    patch('torch.cuda.stream', return_value=nullcontext()):
                shapes = ((b, n, n), (b,) + (n,) * 4) * 2
                sizes = (b * n**2, b * n**4) * 2
                flat = torch.empty(sum(sizes), device='meta', dtype=torch.float32)
                states = [list(views(flat))]
                old_view, old_endpoint = weakref.ref(states[0][0]), weakref.ref(flat)
                del flat
                visits = 0

                def replay(operators, payload, flags, no, *, optimizations, _workspace):
                    nonlocal visits
                    self.assertIs(_workspace.pack_components, packed)
                    if visits == 0:
                        self.assertIs(operators[0], old_view())
                        self.assertIsNotNone(old_endpoint())
                    else:
                        self.assertIsNone(old_view())
                        self.assertIsNone(old_endpoint())
                    visits += 1
                    _workspace.endpoint = torch.empty(sum(sizes), device='meta', dtype=torch.float32)
                    return views(_workspace.endpoint), 6

                runner = ReverseEtaBroadcast([torch.device('cuda:0')], [stream], [stream], stream,
                                             [(None, None)], None, 1e-6, 1e-6, False, threading.Event())
                inbox = queue.Queue()
                for _ in range(2):
                    inbox.put(((Mock(),) * 3, _Event(), (True,), True, queue.Queue()))
                inbox.put(None)
                # A mock recording replay arguments would itself keep the views alive.
                with patch('flow_imb_optimized.eta_pipeline.replay_eta_packet', replay):
                    runner.consume_segment(0, inbox, _Event(), states, range(b), 0.)
                runner.close()
                self.assertEqual(visits, 2)

    def test_component_packing_is_opt_in_for_supported_cuda_shards_only(self):
        stream = _Stream()
        device = torch.device('cuda:0')

        def check(enabled, b, n=49, dtype=torch.float32, cuda=True, setting='1'):
            with self.subTest(b=b, n=n, dtype=dtype, cuda=cuda, setting=setting), \
                    patch.dict(os.environ), patch('flow_imb_optimized.eta_pipeline.replay_eta_packet') as replay:
                if setting is None:
                    os.environ.pop('QDS_ETA_PACK_O', None)
                else:
                    os.environ['QDS_ETA_PACK_O'] = setting
                runner = ReverseEtaBroadcast([device], [stream], [stream], stream, [(None, None)],
                                             None, 1e-6, 1e-6, False, threading.Event())
                ops = (Mock(is_cuda=cuda, dtype=dtype, shape=(b, n, n)), Mock()) * 2
                replay.return_value = (ops, 6)
                inbox = queue.Queue()
                for final in (False, True):
                    inbox.put(((Mock(),) * 3, _Event(), (final,), final, queue.Queue()))
                inbox.put(None)
                record = runner.consume_segment(0, inbox, _Event(), [ops], range(b), 0.)[6]
                runner.close()
                first, second = (call.kwargs['_workspace'] for call in replay.call_args_list)
                self.assertIs(first, second)
                self.assertIs(first.pack_components, enabled)
                self.assertEqual(record['eta_o_nfe_by_interval'], [12])
                self.assertEqual(runner.metrics['o_rhs_nfe_by_rank'], [12])

        with patch('torch.cuda.Stream', return_value=stream), patch('torch.cuda.Event', _Event), \
                patch('torch.cuda.device', return_value=nullcontext()), \
                patch('torch.cuda.stream', return_value=nullcontext()):
            for b in SHARD_WIDTHS:
                check(True, b)
            for b in (9, 15, 20, 48, 50):
                check(False, b)
            check(False, 12, n=64)
            check(False, 12, dtype=torch.float64)
            check(False, 12, cuda=False)
            check(False, 12, setting=None)
            check(False, 12, setting='0')

    def test_recompute_overlap_requires_a_lighter_owner_and_two_slots(self):
        from flow_imb_optimized.pipeline import _overlap_h_recompute
        self.assertTrue(_overlap_h_recompute(True, 2, [11, 12, 13, 13]))
        self.assertTrue(_overlap_h_recompute(True, 3, [15, 16, 16, 17]))
        self.assertFalse(_overlap_h_recompute(True, 2, [16]*4))
        self.assertFalse(_overlap_h_recompute(True, 2, [13, 12, 12, 12]))
        self.assertFalse(_overlap_h_recompute(True, 1, [11, 12, 13, 13]))
        self.assertFalse(_overlap_h_recompute(False, 2, [11, 12, 13, 13]))

    def test_flat_endpoint_finite_detects_nonfinite_in_every_component(self):
        from flow_imb_optimized.eta_pipeline import _endpoint_finite
        for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
            self.assertTrue(_endpoint_finite(torch.empty(0, device=device)))
            flat = torch.full((4, 64), torch.finfo(torch.float32).max, device=device)
            self.assertTrue(_endpoint_finite(flat.view(-1)))
            for component in range(4):
                for value in (float('nan'), float('inf'), -float('inf')):
                    changed = flat.clone()
                    changed[component, -1] = value
                    self.assertFalse(_endpoint_finite(changed.view(-1)))

    def test_handoff_registers_all_four_initial_tensors_only_on_their_own_stream(self):
        from flow_imb_optimized.pipeline import _handoff_operator_states
        devices = [torch.device('cuda:1'), torch.device('cuda:0')]
        streams = [Mock(), Mock()]
        states = [[Mock() for _ in range(4)] for _ in devices]
        sources = {device: object() for device in devices}
        with patch('torch.cuda.current_stream', side_effect=sources.__getitem__):
            _handoff_operator_states(devices, streams, states)
        for device, stream, state in zip(devices, streams, states):
            stream.wait_stream.assert_called_once_with(sources[device])
            for value in state:
                value.record_stream.assert_called_once_with(stream)

    def test_two_rank_replay_uses_each_anchor_once_across_segments(self):
        device = torch.device('cpu')
        devices = [device, device]
        streams = [_Stream(), _Stream()]
        controller = []
        deltas = []
        probe = torch.ones(1)

        def produce(h, masks, delta, dt, *, emit, **kwargs):
            controller.append((int(h[0]), dt))
            deltas.append(delta)
            payload = (probe, probe, probe)
            # Send multiple packets in each interval to exercise credit reuse.
            emit(payload, (False,), False)
            emit(payload, (True,), True)
            return len(controller), 14 if dt is None else 13

        def replay(operators, payload, flags, no, **kwargs):
            result = tuple(v + int(flags[-1]) for v in operators)
            kwargs['_workspace'].endpoint = torch.cat(result)
            return result, 6

        with patch('torch.cuda.Stream', return_value=_Stream()), patch('torch.cuda.Event', _Event):
            with patch('torch.cuda.device', return_value=nullcontext()), patch('torch.cuda.stream', return_value=nullcontext()), patch.object(torch.Tensor, 'record_stream', lambda *args: None), patch('flow_imb_optimized.eta_pipeline.produce_eta_interval', produce), patch('flow_imb_optimized.eta_pipeline.replay_eta_packet', replay):
                runner = ReverseEtaBroadcast(devices, streams, streams, streams[0], [(None, None)]*2,
                                             None, 1e-6, 1e-6, True, threading.Event())
                states = [[torch.zeros(1)]*4, [torch.ones(1)]*4]
                records = []
                grid = [0., .125, .25, .4375, .625]
                with ThreadPoolExecutor(max_workers=2) as pool:
                    for start, left, last, anchors in [(2, 1, 4, [2, 3, 4]), (0, 0, 1, [0, 1])]:
                        boxes = [queue.Queue(), queue.Queue()]
                        futures = [pool.submit(runner.consume_segment, rank, boxes[rank], _Event(),
                                               states, [rank], 0.) for rank in range(2)]
                        # If a consumer fails, wake the producer waiting for its credit.
                        def stop_on_failure(future):
                            if future.exception() is not None:
                                runner.stop.set()

                        for future in futures:
                            future.add_done_callback(stop_on_failure)
                        planes = torch.tensor(anchors)
                        records.append(runner.submit_segment((planes, planes), _Event(),
                            grid[left:last + 1], dict(start=start, reverse_left=left), boxes))
                        for f in futures:
                            self.assertEqual(f.result(timeout=5)[6]['eta_o_nfe_by_interval'],
                                             [12] * (last-left))
                runner.close()
        self.assertEqual(deltas, [.1875, .1875, .125, .125])
        self.assertEqual(controller, [(4, None), (3, 1), (2, 2), (1, 3)])
        self.assertEqual([r['eta_trial_decisions'] for r in records], [[[False, True]]*3, [[False, True]]])
        self.assertEqual(runner.metrics['h_rhs_nfe'], 53)
        self.assertEqual(runner.metrics['o_rhs_nfe_by_rank'], [48, 48])
        self.assertEqual(runner.metrics['d2d_bytes'], 8*3*4)
        self.assertEqual([int(state[0]) for state in states], [4, 5])

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two CUDA GPUs')
    def test_reverse_max_step_preserves_subdivision_and_baseline_outputs(self):
        import numpy as np
        from flow_imb_optimized.pipeline import flow_imb_memory_pipeline

        settings = dict(gpu_ids=[0, 1], operator_counts=[2, 2], dl_list=np.array([0., .002, .004, .006]),
                        t_val=10., cutoff=0., ckpt_step=2, segment_slots=2, max_segment_slots=2,
                        solver='dopri5', ode_backend='lowmem', rhs_backend='axis_tail_k',
                        ode_error_control='hamiltonian', rtol=1e-6, atol=1e-6,
                        reverse_max_step=.0011, multigpu_trial_graph=False, check_operator_finite=True,
                        return_operators=True, checkpoint_compression='dense')
        model = dict(dim=2, dis_type='linear', seed=42)
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        normal, eta = (flow_imb_memory_pipeline(4, model, reverse_eta_broadcast=active, **settings)
                       for active in (False, True))
        self.assertFalse(normal['telemetry']['overlap_h_recompute'])
        self.assertFalse(eta['telemetry']['overlap_h_recompute'])
        role = eta['telemetry']['stream_roles'][0]
        self.assertEqual(role['compute'], role['h_compute'])
        for result in (normal, eta):
            np.testing.assert_array_equal(result['dl_list'], settings['dl_list'])
            self.assertEqual(result['checkpoint_steps'], [0, 2, 3])
            self.assertEqual(result['reverse_batch_site_ids'], [[0, 1], [2, 3]])
            self.assertEqual(result['reverse_grid_mode'], 'explicit_subdivision')
            self.assertEqual(result['ode_error_control'], 'hamiltonian')
            self.assertEqual(result['replay_steps'], 6)
            segments = result['reverse_segment_records']
            self.assertEqual([(s['reverse_start_l'], s['reverse_end_l'], s['reverse_intervals'])
                              for s in segments], [(.006, .003, 3), (.003, 0., 3)])
        # One accepted DOPRI5 trial per 0.001 interval. The initial H step-size
        # probe adds one H RHS call to the first interval only.
        self.assertEqual([s['consumer_gpu_nfe'] for s in normal['reverse_segment_records']],
                         [[22, 22], [21, 21]])
        counts = [n for s in eta['reverse_segment_records'] for n in s['eta_interval_h_nfe']]
        flags = [f for s in eta['reverse_segment_records'] for f in s['eta_trial_decisions']]
        self.assertEqual(counts, [8, 7, 7, 7, 7, 7])
        self.assertEqual(flags, [[True]] * 6)
        self.assertEqual(eta['reverse_eta_metrics']['o_rhs_nfe_by_rank'], [36, 36])
        self.assertEqual(normal['nfe']['backward_joint'], 86)
        self.assertEqual(eta['nfe']['backward_eta_h'], 43)
        for name in ('Density', 'Imbalance', 'H0_diag', 'Hint', 'LIOM Interactions'):
            np.testing.assert_array_equal(normal[name], eta[name], err_msg=name)
        for name in ('forward2', 'forward4'):
            np.testing.assert_array_equal(normal['operators'][name], eta['operators'][name], err_msg=name)
        # At n=4/b=2 the joint, H-only and O-only RK columns have 1360, 272
        # and 1088 floats. All are below the fused stage_sum threshold, so the
        # same stage weights reach cuBLAS with different matrix dimensions.
        # A100 real/imag maxima: O2 2^-42 (1 ULP), O4 2^-34 (48 ULP at most).
        # Require BOTH caps elementwise; cancellation in tiny O4 coefficients
        # allows more ULPs, while even 1 ULP near unit magnitude is too large.
        for name, abs_limit, ulp_limit in [('backward2', 2.**-41, 2), ('backward4', 2.**-33, 64)]:
            reference, candidate = normal['operators'][name], eta['operators'][name]
            self.assertEqual(reference.dtype, np.complex64)
            self.assertEqual(candidate.dtype, np.complex64)
            self.assertEqual(reference.shape, candidate.shape)
            for component in ('real', 'imag'):
                with self.subTest(operator=name, component=component):
                    expected, actual = getattr(reference, component), getattr(candidate, component)
                    self.assertTrue(np.isfinite(expected).all() and np.isfinite(actual).all())
                    np.testing.assert_allclose(actual, expected, rtol=0., atol=abs_limit)
                    np.testing.assert_array_max_ulp(actual, expected, maxulp=ulp_limit)

"""Exercise the production probe contract without launching CUDA jobs."""
from copy import deepcopy
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, call, patch

import torch

from flow_imb_optimized import eta_calibration as calibration


def _gpu():
    gpu = MagicMock(OutOfMemoryError=torch.cuda.OutOfMemoryError)
    gpu.max_memory_reserved.side_effect = lambda i: (i + 1) * 1000
    gpu.max_memory_allocated.side_effect = lambda i: (i + 1) * 800
    gpu.memory_reserved.side_effect = lambda i: (i + 1) * 50
    gpu.mem_get_info.side_effect = lambda i: (9000 - i, 12000)
    gpu.memory_stats.side_effect = lambda i: {'num_alloc_retries': i}
    return gpu


def _result(counts):
    out = dict(forward_executor='eta', reverse_eta_broadcast=True, forward_batch_sizes=list(counts),
               reverse_batch_sizes=list(counts), steps_evolved=2, dl_list=[0., .1, .2],
               converged=False, flow_termination_reason='flow_lmax_insufficient',
               nfe={'recompute_h': 8}, timing=dict(forward_joint_s=.2, backward_pipeline_s=.4,
                                                  backward_joint_s=2.))
    for field in ('H0_diag', 'Hint', 'LIOM Interactions', 'Density', 'Imbalance'):
        out[field] = [1.]
    for stage, nfe in [('forward', 13), ('reverse', 12)]:
        out[stage + '_eta_metrics'] = dict(intervals=2, h_rhs_nfe=14, accepted_trials=2,
                                            rejected_trials=0, o_rhs_nfe_by_rank=[nfe] * len(counts))
    return out


class EtaCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.settings = dict(gpu_ids='3,1', ckpt_step=40, forward_executor='eta',
                             reverse_eta_broadcast=True, operator_counts=[12, 13])
        self.model = dict(dim=2, dis_type='linear', seed=42)

    def test_bounded_warmup_ordered_peaks_and_timing(self):
        settings, model = deepcopy(self.settings), deepcopy(self.model)
        gpu = _gpu()
        probe = calibration.make_eta_probe(25, self.model, self.settings)
        with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline') as solve, \
                patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'), \
                patch.object(calibration.time, 'perf_counter', side_effect=[1., 1.7] * 3):
            solve.side_effect = lambda n, model, **kw: _result(kw['operator_counts'])
            samples = [probe(counts) for counts in [(11, 14), (10, 15), (11, 14)]]
        self.assertEqual([(c.kwargs['qmax'], c.kwargs['ckpt_step']) for c in solve.call_args_list],
                         [(5, 2), (82, 40), (5, 2), (82, 40), (82, 40)])
        self.assertTrue(all(c.kwargs['gpu_ids'] == (3, 1) and not c.kwargs['retry_joint_on_failure']
                            for c in solve.call_args_list))
        self.assertEqual(gpu.reset_peak_memory_stats.call_args_list, [call(3), call(1)] * 3)
        self.assertEqual(gpu.synchronize.call_args_list, [call(3), call(1)] * 6)
        self.assertEqual(gpu.empty_cache.call_count, 16)
        self.assertEqual(len({s['work_key'] for s in samples}), 1)
        for sample in samples:
            self.assertEqual(sample['peak_bytes'], (4000, 2000))
            self.assertEqual(sample['allocated_bytes'], (3200, 1600))
            self.assertEqual(sample['free_bytes'], (8997, 8999))
            self.assertEqual(sample['initial_reserved_bytes'], (200, 100))
            self.assertEqual(sample['retry_counts'], (0, 0))
            self.assertEqual(sample['graph_fallbacks'], 0)
            self.assertAlmostEqual(sample['wall_s'], .7)
            self.assertEqual((sample['forward_s'], sample['reverse_s']), (.2, .4))
        self.assertEqual(self.settings, settings)
        self.assertEqual(self.model, model)

    def test_retry_and_graph_counters_exclude_warmup_and_prior_samples(self):
        gpu = _gpu()
        retries = {3: 9, 1: 11}
        graphs = {'forward': {'fallbacks': 2}, 'reverse': {'fallbacks': 5}}
        gpu.memory_stats.side_effect = lambda i: {'num_alloc_retries': retries[i]}
        increments = iter([(7, 9, 1, 1), (3, 1, 1, 1), (0, 2, 0, 0)])

        def solve(n, model, **params):
            a, b, f, r = next(increments)
            retries[3] += a
            retries[1] += b
            graphs['forward']['fallbacks'] += f
            graphs['reverse']['fallbacks'] += r
            return _result(params['operator_counts'])

        with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline', side_effect=solve) as run, \
                patch('flow_imb_optimized.h_stage_graph.stats', side_effect=lambda: deepcopy(graphs)), \
                patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'):
            probe = calibration.make_eta_probe(25, self.model, self.settings, warmup_intervals=2)
            first = probe((11, 14))
            second = probe((11, 14))
        self.assertEqual([c.kwargs['qmax'] for c in run.call_args_list], [3, 82, 82])
        self.assertEqual((first['retry_counts'], first['graph_fallbacks']), ((3, 1), 2))
        self.assertEqual((second['retry_counts'], second['graph_fallbacks']), ((0, 2), 0))
        self.assertEqual(first['work_key'], second['work_key'])

    def test_no_warmup_still_measures_and_cleans(self):
        gpu = _gpu()
        with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline',
                   return_value=_result((11, 14))) as solve, \
                patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'):
            probe = calibration.make_eta_probe(25, self.model, self.settings, warmup_intervals=0)
            sample = probe((11, 14))
        solve.assert_called_once()
        self.assertEqual(solve.call_args.kwargs['qmax'], 82)
        self.assertEqual(gpu.empty_cache.call_count, 4)
        self.assertEqual(gpu.reset_peak_memory_stats.call_args_list, [call(3), call(1)])
        self.assertEqual(sample['free_bytes'], (8997, 8999))
        for value in (True, -1, .5, None):
            with self.subTest(warmup=value), self.assertRaises(ValueError):
                calibration.make_eta_probe(25, self.model, self.settings, warmup_intervals=value)

    def test_no_reserved_blocks_bias_the_next_startup_check(self):
        gpu = _gpu()
        cached = {3, 1}
        active = []

        def context(device):
            ctx = MagicMock()
            ctx.__enter__.side_effect = lambda: active.append(device)
            ctx.__exit__.side_effect = lambda *args: (active.pop(), False)[1]
            return ctx

        def solve(n, model, **kwargs):
            self.assertEqual(cached, set(), 'cached blocks reduce startup mem_get_info')
            cached.update((3, 1))
            return _result(kwargs['operator_counts'])

        def free_memory(device):
            self.assertFalse(cached, 'measure free memory after cleanup and before solving')
            return 9000 - device, 12000

        gpu.device.side_effect = context
        gpu.empty_cache.side_effect = lambda: cached.discard(active[-1])
        gpu.mem_get_info.side_effect = free_memory
        with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline', side_effect=solve), \
                patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'):
            probe = calibration.make_eta_probe(25, self.model, self.settings)
            for counts in ((11, 14), (10, 15), (11, 14)):
                probe(counts)
                self.assertFalse(cached)
        self.assertEqual(gpu.mem_get_info.call_args_list, [call(3), call(1)] * 3)

    def test_only_specific_static_gpu_preflight_failure_is_recoverable(self):
        message = ('Static reverse buffers exceed the GPU budget measured at startup; '
                   'select smaller checkpoint spans or fewer slots before running')
        gpu = _gpu()
        with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline',
                   side_effect=[ValueError(message), ValueError('Invalid GPU budget')]), \
                patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'):
            probe = calibration.make_eta_probe(25, self.model, self.settings, warmup_intervals=0)
            self.assertIsNone(probe((11, 14)))
            self.assertEqual(gpu.empty_cache.call_count, 4)
            with self.assertRaisesRegex(ValueError, 'Invalid GPU budget'):
                probe((12, 13))

    def test_wrapped_cuda_oom_but_not_other_worker_errors(self):
        gpu = _gpu()
        with patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect'):
            for cause in (torch.cuda.OutOfMemoryError('CUDA allocator'), ValueError('invalid')):
                exc = RuntimeError('worker failed')
                exc.__cause__ = cause
                with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline', side_effect=exc):
                    probe = calibration.make_eta_probe(25, self.model, self.settings)
                    if isinstance(cause, ValueError):
                        with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                            probe((11, 14))
                    else:
                        self.assertIsNone(probe((11, 14)))

    def test_preserve_grid_and_respect_existing_limit(self):
        settings = dict(self.settings, dl_list=[0., .01, .04, .1, .13], qmax=3)
        for limit, expected in ((10, 3), (1, 2)):
            probe = calibration.make_eta_probe(25, self.model, settings, intervals=limit)
            with patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline',
                       return_value=_result((13, 12))) as solve, \
                    patch.object(torch, 'cuda', _gpu()), patch.object(calibration.gc, 'collect'):
                probe((13, 12))
            for invocation in solve.call_args_list:
                self.assertEqual(invocation.kwargs['dl_list'], settings['dl_list'])
                self.assertEqual(invocation.kwargs['qmax'], expected)

    def test_only_cuda_oom_is_recoverable(self):
        gpu = _gpu()
        for failure in (torch.cuda.OutOfMemoryError('allocation failed'),
                        RuntimeError('CUDA out of memory'), MemoryError(), ValueError('bad model')):
            with self.subTest(failure=type(failure)), \
                    patch('flow_imb_optimized.pipeline.flow_imb_memory_pipeline', side_effect=failure), \
                    patch.object(torch, 'cuda', gpu), patch.object(calibration.gc, 'collect') as collect:
                probe = calibration.make_eta_probe(25, self.model, self.settings)
                if isinstance(failure, gpu.OutOfMemoryError):
                    self.assertIsNone(probe((11, 14)))
                    self.assertEqual(collect.call_count, 2)
                    self.assertEqual(gpu.empty_cache.call_count, 4)
                else:
                    with self.assertRaises(type(failure)):
                        probe((11, 14))
                    collect.assert_called_once()

    def test_invalid_and_side_effecting_requests_are_rejected_before_warmup(self):
        for key, value in [('save_forward_to', 'x'), ('resume_forward_from', 'x'),
                           ('operator_audit_dir', 'x'), ('progress_callback', lambda _: None),
                           ('forward_only', True), ('forward_checkpoint_end_step', 5),
                           ('h_recompute_policy', 'rotate_low'), ('forward_executor', 'thread'),
                           ('reverse_eta_broadcast', False), ('ode_error_control', 'joint'),
                           ('gpu_ids', '1,1'), ('gpu_ids', [-1]), ('ckpt_step', 0), ('qmax', 1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                calibration.make_eta_probe(25, self.model, dict(self.settings, **{key: value}))
        probe = calibration.make_eta_probe(25, self.model, self.settings)
        for counts in ((0, 25), (11, 11), (25,)):
            with self.assertRaises(ValueError):
                probe(counts)

    def test_work_key_tracks_work_per_site_and_rejects_bad_results(self):
        counts = (12, 13)
        original = _result(counts)
        key = calibration._work_key(original, counts)
        self.assertEqual(key, calibration._work_key(_result((25,)), (25,)))
        changes = [('nfe', 'recompute_h', 9), ('forward_eta_metrics', 'h_rhs_nfe', 20),
                   ('reverse_eta_metrics', 'o_rhs_nfe_by_rank', [18, 18]),
                   ('reverse_eta_metrics', 'rejected_trials', 1),
                   (None, 'converged', True), (None, 'dl_list', [0., .15, .2])]
        for section, field, value in changes:
            other = deepcopy(original)
            (other if section is None else other[section])[field] = value
            self.assertNotEqual(key, calibration._work_key(other, counts))
        with self.assertRaises(RuntimeError):
            calibration._work_key(original, (13, 12))
        with self.assertRaises(RuntimeError):
            calibration._work_key(dict(original, ode_error_control_retry='joint'), counts)
        with self.assertRaises(ValueError):
            calibration._work_key(dict(original, Imbalance=float('nan')), counts)
        original['reverse_eta_metrics']['o_rhs_nfe_by_rank'] = [12, 18]
        with self.assertRaises(RuntimeError):
            calibration._work_key(original, counts)

    def test_runtime_identity_tracks_uuid_order_and_hot_environment(self):
        def properties(i):
            return SimpleNamespace(uuid=f'uuid-{i}', name='test', major=8, minor=0, total_memory=4096)

        with patch('torch.cuda.get_device_properties', side_effect=properties) as gpu, \
                patch('flow_imb_optimized.memory_pipeline_devices.detect_gpu_link_topology',
                      return_value={'pairs': []}), patch.dict(os.environ, QDS_ETA_PACK_O='0'):
            ids, runtime, source = calibration.eta_runtime_key(self.settings)
            self.assertEqual(ids, ['uuid-3', 'uuid-1'])
            json.dumps(runtime, allow_nan=False)
            self.assertRegex(source, '^[a-f0-9]{64}$')
            os.environ['QDS_ETA_PACK_O'] = '1'
            _, changed, same = calibration.eta_runtime_key(self.settings)
            self.assertNotEqual(changed, runtime)
            self.assertEqual(same, source)
            self.assertEqual(calibration.eta_runtime_key({'gpu_ids': [1, 3]})[0], ids[::-1])
            self.assertEqual(calibration.eta_runtime_key({'gpu_ids': 1})[0], ['uuid-1'])
            gpu.side_effect = lambda _: properties(0)
            with self.assertRaises(RuntimeError):
                calibration.eta_runtime_key(self.settings)

"""A single local eta consumer uses the same packet and FSAL rules as a peer."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from flow_imb_optimized import pipeline


class SingleEtaTests(unittest.TestCase):
    def test_single_shard_eta_modes_reach_initialization(self):
        class Initialized(Exception):
            pass

        with patch('torch.cuda.is_available', return_value=True), \
                patch('torch.cuda.device_count', return_value=1), patch('torch.cuda.synchronize'), \
                patch('flow_imb_optimized.memory_pipeline_devices.detect_gpu_link_topology'), \
                patch.object(pipeline, '_ex_helper_torch'), patch.object(pipeline, '_no_helper_torch'), \
                patch.object(pipeline, '_init_flow_imb_memory_gpu_state', side_effect=Initialized):
            for executor, reverse in (('eta', False), ('thread', True), ('eta', True)):
                with self.subTest(executor=executor, reverse=reverse), self.assertRaises(Initialized):
                    pipeline.flow_imb_memory_pipeline(49, {}, gpu_ids=[0], operator_counts=[49],
                        forward_executor=executor, reverse_eta_broadcast=reverse)
            with self.assertRaisesRegex(ValueError, 'reverse_eta_broadcast requires H-only'):
                pipeline.flow_imb_memory_pipeline(49, {}, gpu_ids=[0],
                    reverse_eta_broadcast=True, check_backward_h=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires one CUDA GPU')
    def test_local_eta_replay_across_checkpoints(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        device = torch.cuda.device_count() - 1
        model = dict(dim=2, dis_type='linear', seed=42)
        config = dict(gpu_ids=[device], operator_counts=[4], dl_list=np.linspace(0., .002, 6),
                      ckpt_step=2, cutoff=0., t_val=10., rtol=1e-6, atol=1e-6,
                      checkpoint_compression='dense', check_operator_finite=True,
                      retry_joint_on_failure=False, return_operators=True)
        solve = pipeline.flow_imb_memory_pipeline
        baseline = solve(4, model, **config)
        self.assertIsNone(baseline['forward_eta_metrics'])
        self.assertIsNone(baseline['reverse_eta_metrics'])
        local = solve(4, model, forward_executor='eta', reverse_eta_broadcast=True, **config)
        self.assertEqual(local['checkpoint_steps'], [0, 2, 4, 5])
        self.assertEqual(local['reverse_batch_site_ids'], [[0, 1, 2, 3]])
        self.assertFalse(local['telemetry']['overlap_h_recompute'])
        forward, reverse = local['forward_eta_metrics'], local['reverse_eta_metrics']
        for metrics in (forward, reverse):
            self.assertEqual(metrics['d2d_bytes'], 0)
            self.assertEqual(metrics['intervals'], 5)
        self.assertEqual(forward['final_h_d2d_bytes'], 0)
        self.assertEqual(forward['derivative_cache_hits'], 4)
        self.assertEqual(forward['o_rhs_nfe_by_rank'], [forward['h_rhs_nfe'] - 1])
        self.assertFalse(reverse['replay_endpoint_rhs'])
        self.assertEqual(reverse['o_rhs_nfe_by_rank'],
                         [6 * (reverse['accepted_trials'] + reverse['rejected_trials'])])
        self.assertEqual(local['nfe']['forward_joint'], 0)
        self.assertEqual(local['nfe']['backward_joint'], 0)
        self.assertEqual(local['transfers']['d2d_bytes'], 0)
        np.testing.assert_array_equal(local['dl_list'], baseline['dl_list'])
        for key in ('Density', 'Imbalance', 'H0_diag', 'Hint', 'LIOM Interactions'):
            np.testing.assert_allclose(local[key], baseline[key], atol=1e-6, rtol=0, equal_nan=False)
        for key in ('forward2', 'forward4', 'backward2', 'backward4'):
            np.testing.assert_allclose(local['operators'][key], baseline['operators'][key],
                                       atol=1e-6, rtol=0, equal_nan=False)

"""Shared forward H at the public entry, including the checkpoint boundary."""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from flow_imb_optimized import pipeline
from flow_imb_optimized.forward_snapshot import ForwardSnapshot


class ForwardEtaIntegrationTests(unittest.TestCase):
    def test_joint_control_rejected_before_cuda_allocation(self):
        with patch('torch.cuda.is_available', return_value=True), patch('torch.cuda.device_count', return_value=2):
            with self.assertRaisesRegex(ValueError, "forward_executor='eta' requires H-only"):
                pipeline.flow_imb_memory_pipeline(4, {}, forward_executor='eta', ode_error_control='joint')

    def test_nonfinite_endpoint_retries_with_joint_forward_and_reverse(self):
        endpoint_error = pipeline._FlowOperatorNonFiniteError('nonfinite')
        with patch.object(pipeline, '_flow_imb_memory_pipeline_impl', side_effect=[endpoint_error, {}]) as impl:
            output = pipeline.flow_imb_memory_pipeline(4, {}, forward_executor='eta',
                reverse_eta_broadcast=True, check_operator_finite=True)
        self.assertEqual(output['ode_error_control_retry'], 'joint')
        self.assertEqual(impl.call_count, 2)
        self.assertEqual(impl.call_args.kwargs['forward_executor'], 'thread')
        self.assertFalse(impl.call_args.kwargs['reverse_eta_broadcast'])
        self.assertEqual(impl.call_args.kwargs['ode_error_control'], 'joint')

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two CUDA GPUs')
    def test_pending_operator_failure_precedes_checkpoint_progress_and_h_error(self):
        from flow_imb_optimized.checkpoint_compression import CheckpointWriter
        from flow_imb_optimized.forward_eta import ForwardEtaBroadcast

        advance = ForwardEtaBroadcast.advance
        wait = ForwardEtaBroadcast.wait_for_operators
        add = CheckpointWriter.add
        for h_fails in (False, True):
            with self.subTest(h_fails=h_fails), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'failure'
                allow_failure = threading.Event()
                error = pipeline._FlowOperatorNonFiniteError('delayed O failure')
                checkpoints, progress = [], []

                def delayed_failure(*args, **kwargs):
                    if not allow_failure.wait(timeout=10):
                        raise RuntimeError('Forward waited for O before its observation boundary')
                    raise error

                def advance_h(executor, delta):
                    advance(executor, delta)
                    if h_fails:
                        h2 = executor.states[executor.owner][0]
                        executor.states[executor.owner][0] = torch.full_like(h2, float('nan'))
                        allow_failure.set()

                def wait_at_boundary(executor):
                    allow_failure.set()
                    return wait(executor)

                def record_checkpoint(writer, step, h2, h4):
                    checkpoints.append(step)
                    return add(writer, step, h2, h4)

                with patch('flow_imb_optimized.forward_eta.replay_forward_eta_packet', delayed_failure), \
                     patch.object(ForwardEtaBroadcast, 'advance', advance_h), \
                     patch.object(ForwardEtaBroadcast, 'wait_for_operators', wait_at_boundary), \
                     patch.object(CheckpointWriter, 'add', record_checkpoint):
                    with self.assertRaises(pipeline._FlowOperatorNonFiniteError) as raised:
                        pipeline.flow_imb_memory_pipeline(4, dict(dim=2, dis_type='linear'), gpu_ids=[0, 1],
                            dl_list=[0., .0001, .0002], cutoff=0., ckpt_step=2 if h_fails else 1,
                            forward_executor='eta', check_operator_finite=True, checkpoint_compression='dense',
                            progress_callback=progress.append, save_forward_to=path, forward_only=True)
                self.assertIs(raised.exception, error)
                self.assertEqual(checkpoints, [0])
                self.assertEqual(progress, [])
                self.assertFalse(path.exists())

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two CUDA GPUs')
    def test_nonzero_owner_checkpoint_shards_and_complete_observables(self):
        matmul = torch.backends.cuda.matmul
        self.addCleanup(setattr, matmul, 'allow_tf32', matmul.allow_tf32)
        matmul.allow_tf32 = False
        config = dict(gpu_ids=[1, 0], operator_counts=[2, 2], dl_list=np.linspace(0., .002, 6),
            ckpt_step=2, cutoff=0., t_val=10., rtol=1e-6, atol=1e-6, multigpu_trial_graph=False,
            checkpoint_compression='dense', check_operator_finite=True, return_operators=True)
        model = dict(dim=2, dis_type='linear', seed=42)
        with tempfile.TemporaryDirectory() as directory:
            results, snapshots = [], []
            for executor in ('thread', 'eta'):
                path = Path(directory) / executor
                results.append(pipeline.flow_imb_memory_pipeline(4, model, forward_executor=executor,
                    save_forward_to=path, **config))
                snapshots.append(ForwardSnapshot(path))
            baseline, shared = results
            old, new = snapshots
            self.assertEqual(new.metadata['owner_rank'], 1)
            self.assertEqual(shared['forward_sampling_owner'], 0)
            self.assertEqual(shared['operator_site_ids'], [[0, 1], [2, 3]])
            self.assertEqual(shared['checkpoint_steps'], [0, 2, 4, 5])
            self.assertEqual(shared['checkpoint_steps'], baseline['checkpoint_steps'])
            self.assertEqual(shared['flow_termination_reason'], baseline['flow_termination_reason'])
            self.assertEqual(shared['steps_evolved'], baseline['steps_evolved'])
            np.testing.assert_array_equal(shared['dl_list'], config['dl_list'])
            for component in ('H2', 'H4'):
                np.testing.assert_array_equal(new.array('batch_0_' + component), new.array('batch_1_' + component))
            def compare(actual, reference):
                self.assertTrue(np.isfinite(actual).all() and np.isfinite(reference).all())
                np.testing.assert_allclose(actual, reference, rtol=8*np.finfo('float32').eps, atol=2.**-28)
            for index, (left, right) in enumerate(zip(old.manifest['checkpoints'], new.manifest['checkpoints'], strict=True)):
                self.assertEqual(left['step'], right['step'], index)
                for lkey, rkey in zip(left['arrays'], right['arrays'], strict=True):
                    compare(new.array(rkey), old.array(lkey))
            for name in ('Density', 'Imbalance', 'H0_diag', 'Hint', 'LIOM Interactions'):
                compare(shared[name], baseline[name])
            for name in ('forward2', 'forward4', 'backward2', 'backward4'):
                compare(shared['operators'][name], baseline['operators'][name])
        metrics = shared['forward_eta_metrics']
        self.assertEqual(shared['nfe']['forward_joint'], 0)
        self.assertEqual(shared['ode_solves']['forward_eta_h'], 5)
        self.assertEqual(shared['ode_solves']['forward_eta_o'], 10)
        self.assertEqual(metrics['intervals'], 5)
        self.assertEqual(metrics['derivative_cache_hits'], 4)
        self.assertEqual(2 * metrics['h_rhs_nfe'], baseline['nfe']['forward_joint'])
        self.assertEqual(metrics['h_rhs_nfe'], 2 + 6 * (metrics['accepted_trials'] + metrics['rejected_trials']))
        self.assertEqual(metrics['o_rhs_nfe_by_rank'], [metrics['h_rhs_nfe'] - 1] * 2)
        self.assertEqual(shared['nfe']['forward_eta_o'], sum(metrics['o_rhs_nfe_by_rank']))
        self.assertEqual(metrics['final_h_d2d_bytes'], 4 * (4**2 + 4**4))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, 'requires two CUDA GPUs')
    def test_initial_convergence_has_one_checkpoint_and_zero_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'initial'
            result = pipeline.flow_imb_memory_pipeline(4, dict(dim=2, dis_type='linear', seed=42),
                gpu_ids=[1, 0], forward_executor='eta', dl_list=[0., .002], cutoff=1e3,
                h4_cutoff=1e3, ckpt_step=2, checkpoint_compression='dense', forward_only=True,
                save_forward_to=path)
            snap = ForwardSnapshot(path)
            self.assertEqual([r['step'] for r in snap.manifest['checkpoints']], [0])
            self.assertEqual(snap.metadata['flow_termination_reason'], 'h2_h4_cutoff')
            self.assertTrue(result['converged'])
            self.assertEqual(result['steps_evolved'], 0)
            self.assertEqual(result['forward_eta_metrics']['h_rhs_nfe'], 0)
            self.assertEqual(result['forward_eta_metrics']['o_rhs_nfe_by_rank'], [0, 0])

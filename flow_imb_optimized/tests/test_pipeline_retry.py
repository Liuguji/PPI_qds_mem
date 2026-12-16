"""Lifetime of failed forward states and reverse producer error propagation."""
from concurrent.futures import Future
import gc
import unittest
from unittest.mock import patch
import weakref

import torch

from flow_imb_optimized import pipeline


class PipelineRetryTests(unittest.TestCase):
    def test_failed_future_releases_tensor_before_joint_retry(self):
        refs, modes = [], []

        def solve(*args, **kwargs):
            modes.append(kwargs.get('ode_error_control', 'hamiltonian'))
            if modes[-1] == 'joint':
                self.assertNotIn('checkpoint_group_size', kwargs)
                self.assertNotIn('recompute_lanes', kwargs)
                self.assertIsNone(refs[0](), 'First-attempt tensor survived into the joint retry')
                return {}
            state = torch.empty(16)
            refs.append(weakref.ref(state))
            future = Future()
            future.set_exception(pipeline._FlowOperatorNonFiniteError('nonfinite O'))
            # Future -> exception -> traceback -> frame with the future and tensor.
            future.result()

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            with patch.object(pipeline, '_flow_imb_memory_pipeline_impl', solve), \
                    patch.object(torch.cuda, 'is_available', return_value=False):
                result = pipeline.flow_imb_memory_pipeline(4, {}, forward_executor='eta',
                    reverse_eta_broadcast=True, checkpoint_group_size=4, recompute_lanes=2,
                    check_operator_finite=True)
        finally:
            if was_enabled:
                gc.enable()
        self.assertEqual(modes, ['hamiltonian', 'joint'])
        self.assertEqual(result['ode_error_control_retry'], 'joint')

    def test_recompute_worker_preserves_operator_failure_and_other_errors_keep_their_cause(self):
        error = pipeline._FlowOperatorNonFiniteError('local O is nonfinite')
        with self.assertRaises(pipeline._FlowOperatorNonFiniteError) as raised:
            pipeline._raise_recompute_worker_error(error)
        self.assertIs(raised.exception, error)
        unexpected = ValueError('bad H')
        with self.assertRaisesRegex(RuntimeError, 'Hamiltonian recomputation worker failed') as wrapped:
            pipeline._raise_recompute_worker_error(unexpected)
        self.assertIs(wrapped.exception.__cause__, unexpected)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires one CUDA GPU')
    def test_single_card_reverse_owner_failure_reaches_public_retry(self):
        factory = pipeline._make_interval_solver
        modes = []

        def inject_once(**options):
            solve = factory(**options)

            def interval(rhs, state, delta, counter):
                if counter == 'backward_joint':
                    modes.append(options['ode_error_control'])
                    if len(modes) == 1:
                        raise pipeline._FlowOperatorNonFiniteError('nonfinite reverse owner')
                return solve(rhs, state, delta, counter)
            return interval

        with patch.object(pipeline, '_make_interval_solver', inject_once):
            result = pipeline.flow_imb_memory_pipeline(4, dict(dim=2, dis_type='linear'),
                gpu_ids=[0], dl_list=[0., .0001], cutoff=0., ckpt_step=1,
                check_operator_finite=True, checkpoint_compression='dense')
        self.assertEqual(modes, ['hamiltonian', 'joint'])
        self.assertEqual(result['ode_error_control_retry'], 'joint')

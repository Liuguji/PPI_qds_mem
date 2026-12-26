"""Regression tests for the single-GPU flow and checkpoint design model."""
import unittest
from unittest.mock import patch

from smoke_test import flow, make_hamiltonian, np, torch
from core.flow_replay import StageReplay
from core.memory_pipeline_scheduling import plan_checkpoint_stride


class StrideTest(unittest.TestCase):
    profile = dict(steps=17, checkpoint_bytes=10, dense_h_bytes=100,
                   cpu_archive_bytes=70, gpu_trajectory_bytes=1000,
                   load_decode_s=.5, recompute_step_s=.1, backward_step_s=.2)

    def test_first_feasible_integer(self):
        # Archive requires k>=3, timing requires k>=4, GPU permits k<=5.
        plan = plan_checkpoint_stride(**self.profile)
        self.assertEqual(plan['pipeline_kwargs']['ckpt_step'], 4)
        self.assertEqual(plan['archive_bytes'], 60)
        self.assertEqual(plan['trajectory_bytes'], 800)
        self.assertAlmostEqual(plan['prepare_s'], plan['consume_s'])

    def test_infeasible_and_invalid(self):
        for change in (dict(cpu_archive_bytes=19), dict(gpu_trajectory_bytes=599),
                       dict(replay_max_points=4), dict(recompute_step_s=.25),
                       dict(load_decode_s=float('nan'))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan_checkpoint_stride(**{**self.profile, **change})


@unittest.skipUnless(torch.cuda.is_available(), 'requires a CUDA device')
class ReplayPipelineTest(unittest.TestCase):
    def setUp(self):
        self.args = dict(n=4, hamiltonian=make_hamiltonian(), gpu_ids=[0],
                         dl_list=np.linspace(0, .08, 9), ckpt_step=3, cutoff=1e-12,
                         t_val=.3, rtol=2e-7, atol=2e-8, check_backward_h=True,
                         check_operator_finite=True, return_operators=True)

    def run_flow(self, **kwargs):
        return flow.flow_imb_memory_pipeline(**{**self.args, **kwargs})

    def test_anchors_statistics_and_output(self):
        result = self.run_flow()
        self.assertEqual(result['execution'], 'replay')
        self.assertEqual(result['compression_parameters']['coo_encoding'], 'sliced')
        self.assertTrue(result['compression_parameters']['phase_aware'])
        self.assertEqual(result['checkpoint_steps'], [0, 3, 6, 8])
        self.assertEqual(result['h_recompute_steps'], 5)
        for phase, hits in (('forward_joint', 7), ('recompute_h', 2), ('backward_joint', 0)):
            stats = result['stage_replay'][phase]
            self.assertEqual(stats['fsal_hits'], hits)
            self.assertEqual(stats['step_reuses'], result['ode_solves'][phase] - 1)
            self.assertEqual(stats['h_nfe'], result['nfe'][phase])
            self.assertEqual(stats['o_nfe'], 0 if phase == 'recompute_h' else
                             6 * stats['accepted'] + int(phase == 'forward_joint'))
        self.assertTrue(all(c['max_scaled_error'] <= 1
                            for c in result['checkpoint_compression_records']))
        reference = self.run_flow(execution='joint', checkpoint_compression='dense')
        self.assertFalse(reference['stage_replay'])
        for key in ('H0_diag', 'Hint', 'Density', 'Imbalance'):
            np.testing.assert_allclose(result[key], reference[key], rtol=5e-5, atol=3e-5)
        for key, array in result['operators'].items():
            np.testing.assert_allclose(array, reference['operators'][key], rtol=5e-5, atol=3e-5)

    def test_only_replay_changes_segment_storage_and_codec_defaults(self):
        original_stack = torch.stack
        stacked_points = []

        def observe_stack(tensors, *args, **kwargs):
            if (isinstance(tensors, list) and tensors and
                    tensors[0].shape == (self.args['n'],) * 4):
                stacked_points.append(len(tensors))
            return original_stack(tensors, *args, **kwargs)

        for options, replay in (({}, True), ({'execution': 'joint'}, False),
                                ({'solver': 'rk4', 'substeps': 2}, False),
                                ({'ode_error_control': 'joint'}, False)):
            with self.subTest(options=options), patch.object(torch, 'stack', observe_stack):
                stacked_points.clear()
                result = self.run_flow(checkpoint_compression='dense', **options)
                self.assertEqual(result['execution'], 'replay' if replay else 'joint')
                params = result['compression_parameters']
                self.assertEqual(params['coo_encoding'], 'sliced' if replay else 'flat')
                self.assertEqual(params['phase_aware'], replay)
                self.assertEqual(stacked_points, [] if replay else [3, 3, 3])

    def test_reverse_nonfinite_restarts_in_joint_mode(self):
        advance = StageReplay.advance

        def corrupt_reverse(engine, h, operators, delta):
            h, operators = advance(engine, h, operators, delta)
            if engine.reverse:
                operators[0].fill_(float('nan'))
            return h, operators

        with patch.object(StageReplay, 'advance', corrupt_reverse):
            result = self.run_flow(execution='replay')
        self.assertEqual(result['ode_error_control_retry'], 'joint')
        self.assertEqual(result['execution'], 'joint')
        self.assertTrue(np.isfinite(result['Imbalance']))

    def test_incompatible_configuration(self):
        for change in (dict(ode_error_control='joint'), dict(solver='rk4')):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'requires one GPU'):
                self.run_flow(execution='replay', **change)


if __name__ == '__main__':
    unittest.main()

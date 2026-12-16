import math
import unittest

from flow_imb_optimized.trajectory_sampling import (
    GIB_BYTES,
    OnlineSamplingController,
    SamplingHardwareProfile,
    dense_hamiltonian_bytes,
    plan_ppt_checkpoint_schedule,
    plan_trajectory_sampling,
    thin_checkpoint_indices,
)


class TrajectorySamplingTests(unittest.TestCase):
    def test_dense_hamiltonian_bytes(self):
        self.assertEqual(dense_hamiltonian_bytes(49), 4 * (49**2 + 49**4))

    def test_ppt_schedule_chooses_integer_optimum_and_reserves_prefetch(self):
        frame = dense_hamiltonian_bytes(4)
        profile = dict(n=4, total_steps=100, cpu_memory_budget_bytes=108 * frame,
                       gpu_buffer_budget_bytes=300 * frame,
                       archive_bytes_per_checkpoint=frame, max_staged_checkpoint_bytes=frame,
                       t_recompute_step_s=.01, t_checkpoint_s=.05, t_prefetch_p95_s=.45,
                       t_reverse_step_s=.01)
        plan = plan_ppt_checkpoint_schedule(**profile)
        self.assertEqual(plan['k'], 20)
        self.assertEqual(plan['checkpoint_count'], 6)
        self.assertEqual(plan['h_recompute_intervals'], 95)
        self.assertEqual(plan['max_checkpoints_in_prefetch_window'], 4)
        self.assertEqual(plan['pipeline_kwargs']['checkpoint_prefetch_slots'], 4)

        overlapped = plan_ppt_checkpoint_schedule(
            **dict(profile, t_prefetch_p95_s=.01, t_prefetch_slack_per_step_s=.002))
        self.assertEqual(overlapped['k'], 20)
        self.assertEqual(overlapped['max_checkpoints_in_prefetch_window'], 1)
        self.assertEqual(overlapped['pipeline_kwargs']['checkpoint_prefetch_slots'], 2)

        profile.update(cpu_memory_budget_bytes=103 * frame, t_checkpoint_s=0.)
        plan = plan_ppt_checkpoint_schedule(**profile)
        self.assertEqual(plan['k'], 1)
        self.assertEqual(plan['checkpoint_count'], 101)
        self.assertEqual(plan['pipeline_kwargs']['checkpoint_prefetch_ahead'], 1)
        self.assertEqual(plan['archive_bytes'] + plan['pinned_staging_bytes'], 103 * frame)
        profile.update(gpu_buffer_budget_bytes=7 * frame)
        with self.assertRaisesRegex(ValueError, 'No feasible PPT checkpoint stride'):
            plan_ppt_checkpoint_schedule(**profile)

    def test_feasible_bounds_and_infeasible_raises(self):
        s_bytes = dense_hamiltonian_bytes(49)
        profile = SamplingHardwareProfile(
            n=49,
            total_steps=6352,
            cpu_memory_budget_bytes=1 * GIB_BYTES,
            gpu_segment_budget_bytes=4 * GIB_BYTES,
            avg_retained_ratio=0.142,
            segment_slots=1,
            replay_max_points=1024,
        )
        plan = plan_trajectory_sampling(profile)
        self.assertGreaterEqual(plan.k, plan.k_min)
        self.assertLessEqual(plan.k, plan.k_max)
        self.assertLessEqual(plan.estimated_cpu_bytes, profile.cpu_memory_budget_bytes + int(math.ceil(plan.compressed_ckpt_bytes)))
        self.assertLessEqual(plan.estimated_gpu_segment_bytes, profile.gpu_segment_budget_bytes)
        self.assertEqual(plan.dense_h_bytes, s_bytes)

        # Infeasible: CPU requires large k, GPU allows only tiny k
        bad = SamplingHardwareProfile(
            n=49,
            total_steps=6352,
            cpu_memory_budget_bytes=200 * 1024 * 1024,
            gpu_segment_budget_bytes=5 * s_bytes,
            avg_retained_ratio=0.5,
            segment_slots=1,
        )
        with self.assertRaisesRegex(ValueError, 'No feasible sampling stride'):
            plan_trajectory_sampling(bad)

    def test_time_optimal_and_marginal_gain_knee(self):
        # Async pipeline completely hides comm/encode -> chooses k_min when knee disabled
        fast_async = SamplingHardwareProfile(
            n=49,
            total_steps=6352,
            cpu_memory_budget_bytes=16 * GIB_BYTES,
            gpu_segment_budget_bytes=8 * GIB_BYTES,
            avg_retained_ratio=0.15,
            t_recompute_step_s=0.025,
            t_encode_s=0.008,
            t_decode_s=0.001,
            t_forward_step_s=0.45,
            t_backward_step_s=0.90,
            overlap_d2h=1.0,
            overlap_h2d=1.0,
            overlap_encode=1.0,
            marginal_gain_min_s_per_gib=0.0,
        )
        plan_min = plan_trajectory_sampling(fast_async)
        self.assertEqual(plan_min.k, plan_min.k_min)
        self.assertEqual(plan_min.reason, 'time_optimal_lower_bound')

        # With high marginal gain threshold, refuses to burn huge CPU memory for tiny time savings
        knee_profile = SamplingHardwareProfile(
            n=49,
            total_steps=6352,
            cpu_memory_budget_bytes=64 * GIB_BYTES,
            gpu_segment_budget_bytes=8 * GIB_BYTES,
            avg_retained_ratio=0.15,
            t_recompute_step_s=0.025,
            t_encode_s=0.008,
            t_decode_s=0.001,
            t_forward_step_s=0.45,
            t_backward_step_s=0.90,
            overlap_d2h=1.0,
            overlap_h2d=1.0,
            overlap_encode=1.0,
            marginal_gain_min_s_per_gib=10.0,
        )
        plan_knee = plan_trajectory_sampling(knee_profile)
        self.assertGreater(plan_knee.k, plan_min.k)
        self.assertEqual(plan_knee.reason, 'time_optimal_marginal_gain_knee')

        # Sync slow comm/encode -> interior optimum sqrt(M * (c_ckpt - t_H) / (lambda * t_H))
        sync_slow = SamplingHardwareProfile(
            n=49,
            total_steps=6352,
            cpu_memory_budget_bytes=64 * GIB_BYTES,
            gpu_segment_budget_bytes=8 * GIB_BYTES,
            avg_retained_ratio=0.5,
            d2h_bytes_per_s=2e8,
            h2d_bytes_per_s=2e8,
            t_recompute_step_s=0.02,
            t_encode_s=0.20,
            t_decode_s=0.02,
            overlap_d2h=0.0,
            overlap_h2d=0.0,
            overlap_encode=0.0,
            marginal_gain_min_s_per_gib=0.0,
        )
        plan_sync = plan_trajectory_sampling(sync_slow)
        self.assertEqual(plan_sync.reason, 'time_optimal_comm_vs_bubble')
        self.assertGreater(plan_sync.k, plan_sync.k_min)
        self.assertLess(plan_sync.k, plan_sync.k_max)

    def test_joint_mem_weight_generalizes_sqrt_rule(self):
        # When time terms vanish (tiny t_H/comm vs large mem_weight), rho=1, s=1, C_CPU=C_GPU -> k ~= sqrt(M)
        s_bytes = dense_hamiltonian_bytes(25)
        budget = 1000 * s_bytes
        p_dense = SamplingHardwareProfile(
            n=25,
            total_steps=6400,
            cpu_memory_budget_bytes=budget,
            gpu_segment_budget_bytes=budget,
            avg_retained_ratio=1.0,
            segment_slots=1,
            t_recompute_step_s=1e-6,
            t_encode_s=0.0,
            t_decode_s=0.0,
            segment_overhead_s=0.0,
            mem_weight=100.0,
        )
        plan_dense = plan_trajectory_sampling(p_dense)
        self.assertAlmostEqual(plan_dense.k, 80, delta=2)

        # With rho=0.25, joint equilibrium shifts down by sqrt(rho) = 0.5 -> k ~= 40
        p_comp = SamplingHardwareProfile(
            n=25,
            total_steps=6400,
            cpu_memory_budget_bytes=budget,
            gpu_segment_budget_bytes=budget,
            avg_retained_ratio=0.25,
            segment_slots=1,
            t_recompute_step_s=1e-6,
            t_encode_s=0.0,
            t_decode_s=0.0,
            segment_overhead_s=0.0,
            mem_weight=100.0,
        )
        plan_comp = plan_trajectory_sampling(p_comp)
        self.assertAlmostEqual(plan_comp.k, 40, delta=2)

    def test_online_controller_and_thinning(self):
        self.assertEqual(thin_checkpoint_indices(0), [])
        self.assertEqual(thin_checkpoint_indices(1), [0])
        self.assertEqual(thin_checkpoint_indices(5), [0, 2, 4])
        self.assertEqual(thin_checkpoint_indices(6), [0, 2, 4, 5])

        ctrl = OnlineSamplingController(
            n=25,
            grid_max_steps=10000,
            cpu_memory_budget_bytes=512 * 1024 * 1024,
            gpu_segment_budget_bytes=2 * GIB_BYTES,
        )
        self.assertTrue(ctrl.should_sample(0))
        self.assertTrue(ctrl.should_sample(13, is_final=True))
        plan2 = ctrl.calibrate(
            avg_retained_ratio=0.2,
            t_recompute_step_s=0.01,
            t_encode_s=0.004,
            t_decode_s=0.001,
            t_forward_step_s=0.2,
            t_backward_step_s=0.4,
            d2h_bytes_per_s=12e9,
            h2d_bytes_per_s=12e9,
            estimated_total_steps=5000,
        )
        self.assertTrue(ctrl.calibrated)
        self.assertEqual(ctrl.stride, plan2.k)
        old_stride = ctrl.stride
        doubled = ctrl.maybe_double_stride_for_memory(int(0.9 * 512 * 1024 * 1024))
        self.assertTrue(doubled)
        self.assertEqual(ctrl.stride, old_stride * 2)

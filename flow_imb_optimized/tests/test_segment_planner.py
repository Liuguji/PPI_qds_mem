"""CPU-only calibration, validity and capacity checks for grouped replay."""

import math
import unittest

from flow_imb_optimized.segment_planner import plan_eta_segments


MIB = 2**20
GIB = 2**30
DENSE = 4 * (64**4 + 64**2)


class SegmentPlannerTests(unittest.TestCase):
    base = (40, 1, 2, 1)
    fast = (20, 2, 2, 2)
    other = (10, 4, 3, 2)
    counts = (13, 17, 17, 17)

    def sample(self, case, **changes):
        k, batch, _, _ = case
        value = {self.base: 65.0, self.fast: 61.0, self.other: 63.0}.get(case, 64.0)
        chains = math.ceil(120 / k)
        data = dict(
            wall_s=value,
            forward_s=20.0,
            reverse_s=value - 21.0,
            grid_key="prefix-120",
            work_key=f"recompute-{120 - chains}-{k}",
            peak_bytes=(35 * GIB, 34 * GIB, 34 * GIB, 34 * GIB),
            checkpoint_cpu_bytes=(chains + 1) * 3 * MIB,
            pinned_staging_bytes=min(chains, 4 * batch) * 3 * MIB,
            correct=True,
        )
        return dict(data, **changes)

    def plan(self, *, settings=None, **changes):
        config = dict(
            gpu_ids=[0, 1, 2, 3],
            operator_counts=self.counts,
            ckpt_step=40,
            segment_slots=2,
            checkpoint_prefetch_slots=4,
            prefetch=True,
            forward_executor="eta",
            reverse_eta_broadcast=True,
            ode_error_control="hamiltonian",
            h_recompute_policy="current",
        )
        config.update(settings or {})
        options = dict(
            total_steps=6397,
            intervals=120,
            gpu_memory_budget_bytes=(37 * GIB,) * 4,
            checkpoint_memory_budget_bytes=64 * GIB,
            schedules=[self.base, self.fast, self.other],
            probe=self.sample,
        )
        options.update(changes)
        return plan_eta_segments(64, {}, config, **options)

    def assert_case(self, plan, case):
        kw = plan.pipeline_kwargs
        fields = ("ckpt_step", "checkpoint_group_size", "segment_slots", "recompute_lanes")
        self.assertEqual(tuple(kw[name] for name in fields), case)
        self.assertEqual(kw["max_segment_slots"], case[2])
        self.assertEqual(tuple(kw["operator_counts"]), self.counts)
        self.assertIs(kw["adaptive_checkpoint"], False)

    def test_changes_k_without_confusing_recompute_with_grid_work(self):
        result = self.plan()
        self.assert_case(result, self.fast)
        self.assertEqual(len(result.trials), 3)
        self.assertFalse(result.excluded)

    def test_common_window_duplicate_removal_and_alternating_order(self):
        visits = []

        def record(case):
            visits.append(case)
            return self.sample(case)

        candidates = [self.base, self.other, self.fast]
        result = self.plan(intervals=None, schedules=[*candidates, self.fast], repeats=2, probe=record)
        self.assertEqual(result.intervals, 120)  # Three slots of four ten-step spans.
        self.assertEqual(visits, candidates + candidates[::-1])
        self.assertEqual(len(result.trials), 3)

    def test_default_search_and_replay_limit_include_final_anchor(self):
        result = self.plan(schedules=None)
        self.assertIn(self.base, [trial.case for trial in result.trials])
        self.assertIn(self.fast, [trial.case for trial in result.trials])
        self.assert_case(self.plan(settings=dict(replay_max_points=41)), self.fast)
        with self.assertRaises(ValueError):
            self.plan(
                settings=dict(replay_max_points=40),
                probe=lambda case: self.fail("Unsafe geometry reached a probe"),
            )

    def test_same_k_needs_matching_work_and_all_k_need_matching_grid(self):
        twin = (20, 2, 2, 1)
        for pair, field in [([self.fast, twin], "work_key"), ([self.fast, self.base], "grid_key")]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.plan(schedules=pair, probe=lambda c, f=field: self.sample(c, **{f: str(c)}))

    def test_gain_threshold_applies_only_to_feasible_current_settings(self):
        def close(case):
            return self.sample(case, wall_s={self.base: 65.0, self.fast: 64.6, self.other: 64.8}[case])

        self.assert_case(self.plan(probe=close), self.base)
        self.assert_case(self.plan(probe=close, min_gain=0), self.fast)
        self.assert_case(self.plan(probe=close, schedules=[self.other, self.fast]), self.fast)
        failed = self.plan(probe=lambda c: None if c == self.base else close(c))
        self.assert_case(failed, self.fast)
        self.assertTrue(failed.excluded)

    def test_repetitions_use_median_and_worst_rank_memory(self):
        noisy = iter([61.0, 97.0, 62.0])
        result = self.plan(
            repeats=3,
            probe=lambda c: self.sample(c, wall_s=next(noisy)) if c == self.fast else self.sample(c),
        )
        self.assert_case(result, self.fast)
        peaks = iter([34, 38, 34])

        def intermittent(case):
            if case != self.fast:
                return self.sample(case)
            return self.sample(case, peak_bytes=(34 * GIB,) * 3 + (next(peaks) * GIB,))

        result = self.plan(repeats=3, probe=intermittent)
        self.assert_case(result, self.other)
        self.assertTrue(result.excluded)

    def test_full_archive_and_pinned_window_are_both_charged(self):
        # The probe covers only 120 steps. Production has ceil(6397/20)=320
        # intervals, plus H0 and four staging slots holding two anchors each.
        for archive in (DENSE, 4 * MIB):
            required = 321 * archive + 8 * DENSE
            options = dict(schedules=[self.fast])
            if archive != DENSE:
                options["archive_bytes_per_checkpoint"] = archive
            with self.subTest(archive=archive):
                self.assert_case(self.plan(**options, checkpoint_memory_budget_bytes=required), self.fast)
                with self.assertRaises(ValueError):
                    self.plan(**options, checkpoint_memory_budget_bytes=required - 1)
        result = self.plan(checkpoint_memory_budget_bytes=12 * GIB)
        self.assert_case(result, self.base)
        self.assertTrue(result.excluded)

    def test_staging_capped_by_chain_count_or_disabled(self):
        # Twelve chains fit within the nominal sixteen-anchor staging window.
        for prefetch, extra in ((True, 12), (False, 0)):
            options = dict(
                schedules=[self.other],
                total_steps=120,
                settings=dict(prefetch=prefetch),
                probe=self.sample if prefetch else lambda c: self.sample(c, pinned_staging_bytes=0),
            )
            bound = (13 + extra) * DENSE
            with self.subTest(prefetch=prefetch):
                self.assert_case(self.plan(**options, checkpoint_memory_budget_bytes=bound), self.other)
                with self.assertRaises(ValueError):
                    self.plan(**options, checkpoint_memory_budget_bytes=bound - 1)

    def test_observed_payload_and_numeric_validity_override_speed(self):
        result = self.plan(probe=lambda case: self.sample(case, correct=case != self.fast))
        self.assert_case(result, self.other)
        # A four-MiB archive estimate plus three dense staged anchors fits.
        # Actual measurements at 35 MiB per saved/staged point break the cap.
        with self.assertRaises(ValueError):
            self.plan(
                schedules=[self.base],
                total_steps=120,
                archive_bytes_per_checkpoint=4 * MIB,
                checkpoint_memory_budget_bytes=220 * MIB,
                probe=lambda case: self.sample(
                    case, checkpoint_cpu_bytes=140 * MIB, pinned_staging_bytes=105 * MIB
                ),
            )

    def test_working_set_rechecks_driver_capacity_and_retries(self):
        def measure(case, **changes):
            details = dict(
                peak_bytes=(38 * GIB,) * 4,
                allocated_bytes=(24 * GIB,) * 4,
                free_bytes=(39 * GIB,) * 4,
                retry_counts=(0, 0, 0, 0),
            )
            return self.sample(case, **dict(details, **changes))

        options = dict(schedules=[self.fast], memory_policy="working_set")
        self.assert_case(self.plan(**options, probe=measure), self.fast)
        with self.assertRaises(ValueError):
            self.plan(schedules=[self.fast], probe=measure, memory_policy="reserved")
        for update in (
            dict(allocated_bytes=(38 * GIB,) * 4),
            dict(free_bytes=(38 * GIB,) * 4),
            dict(retry_counts=(0, 0, 0, 1)),
        ):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.plan(**options, probe=lambda c, change=update: measure(c, **change))
        self.assert_case(
            self.plan(
                **options, max_alloc_retries=1, probe=lambda c: measure(c, retry_counts=(0, 0, 0, 1))
            ),
            self.fast,
        )

    def test_rejects_invalid_or_unusable_samples(self):
        with self.assertRaises(ValueError):
            self.plan(probe=lambda c: None)
        for bad in (
            dict(correct=False),
            dict(wall_s=math.nan),
            dict(forward_s=math.inf),
            dict(reverse_s=0),
            dict(grid_key=""),
            dict(work_key=""),
            dict(peak_bytes=(34 * GIB,) * 3),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.plan(probe=lambda c, change=bad: self.sample(c, **change))

    def test_static_selector_combines_partition_and_segments(self):
        from flow_imb_optimized import select_static_schedule

        def make(counts, seconds, batch, lanes):
            return dict(
                schedule=dict(
                    operator_counts=counts,
                    ckpt_step=20,
                    segment_slots=2,
                    checkpoint_group_size=batch,
                    recompute_lanes=lanes,
                ),
                seconds=[seconds],
                gpu_peak_bytes=[30] * 4,
            )

        choice = select_static_schedule(
            [make([16] * 4, 12, 1, 1), make(self.counts, 11, 2, 2)],
            n=64,
            gpu_memory_budget_bytes=[31] * 4,
        )
        self.assertEqual((choice["checkpoint_group_size"], choice["recompute_lanes"]), (2, 2))
        self.assertEqual(tuple(choice["operator_counts"]), self.counts)
        with self.assertRaises(ValueError):
            select_static_schedule([make(self.counts, 12, 1, 2)], n=64, gpu_memory_budget_bytes=[40] * 4)

    def test_observations_include_failed_measurements(self):
        log = []
        plan = self.plan(
            probe=lambda c: None if c == self.other else self.sample(c),
            on_sample=lambda *args: log.append(args),
        )
        self.assertEqual(len(plan.observations), 3)
        self.assertEqual(log[-1], (self.other, 0, None))
        self.assertEqual(plan.observations[-1]["reason"], "oom")

    def test_rejects_invalid_schedule_parameters(self):
        for case in ((0, 1, 2, 1), (20, 0, 2, 1), (20, 2, 0, 1), (20, 2, 2, 3)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.plan(schedules=[case])
        for change in (
            dict(total_steps=0),
            dict(repeats=0),
            dict(memory_policy="invalid"),
            dict(gpu_memory_budget_bytes=(37 * GIB,) * 3),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.plan(**change)


if __name__ == "__main__":
    unittest.main()

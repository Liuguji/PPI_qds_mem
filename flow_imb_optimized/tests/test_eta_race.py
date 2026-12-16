"""CPU-only race tests with synthetic per-rank memory telemetry."""

from math import inf, nan
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from flow_imb_optimized import eta_candidates, plan_eta_schedule


class EtaRaceTests(unittest.TestCase):
    base = (4, 4)
    fast = (3, 5)
    caps = (80, 100)

    def sample(self, counts, *, key="full-grid", detailed=True, **overrides):
        seconds = {self.fast: 1, self.base: 10}.get(counts, 20)
        sample = dict(
            wall_s=seconds,
            forward_s=seconds / 4,
            reverse_s=seconds * 3 / 4,
            work_key=key,
            peak_bytes=(90 if counts == self.fast else 80, 100),
        )
        if detailed:
            sample.update(
                allocated_bytes=(80, 85),
                free_bytes=(120, 150),
                retry_counts=(0, 0),
                graph_fallbacks=0,
            )
        sample.update(overrides)
        return sample

    def screen(self, counts):
        return self.sample(counts, key="short-grid", peak_bytes=(80, 100))

    def plan(self, **overrides):
        options = dict(
            gpu_memory_budget_bytes=self.caps,
            strategy="race",
            memory_policy="working_set",
            headroom_fraction=0.1,
            screen_probe=self.screen,
            probe=self.sample,
        )
        options.update(overrides)
        return plan_eta_schedule(8, {}, dict(gpu_ids=[0, 1]), **options)

    def test_reserved_budget_and_legacy_probes(self):
        def legacy(counts):
            return self.sample(counts, detailed=False)

        for probe in (legacy, self.sample):
            with self.subTest(probe=probe):
                result = self.plan(memory_policy="reserved", probe=probe, screen_probe=probe)
                self.assertEqual(result.operator_counts, self.base)
                self.assertIn((self.fast, "memory"), result.excluded)
        with self.assertRaises(ValueError):
            self.plan(probe=legacy)

    def test_working_set_can_fit_despite_a_larger_reservation(self):
        plan = self.plan()
        self.assertEqual(plan.operator_counts, self.fast)
        winner = plan.trials[0]
        self.assertEqual(winner.allocated, (80, 85))
        self.assertEqual(winner.peaks, (90, 100))
        self.assertEqual(winner.free, (120, 150))
        self.assertEqual(winner.retries, (0, 0))

    def test_reserved_only_table_requires_a_real_probe_to_relax_budget(self):
        tables = ({3: (1, 1, 90)}, {5: (1, 1, 100)})
        self.assertEqual(self.plan(rank_costs=tables).operator_counts, self.fast)
        with self.assertRaisesRegex(ValueError, "No feasible"):
            self.plan(rank_costs=tables, max_candidates=0)

    def test_failed_full_grid_verification_promotes_next_candidate(self):
        failures = {
            "oom": None,
            "allocated": dict(allocated_bytes=(81, 85)),
            "headroom": dict(free_bytes=(99, 150)),
            "allocator_retry": dict(retry_counts=(0, 1)),
        }
        for reason, updates in failures.items():

            def verify(counts, updates=updates):
                if counts != self.fast:
                    return self.sample(counts)
                return None if updates is None else self.sample(counts, **updates)

            with self.subTest(reason=reason):
                result = self.plan(probe=verify)
                self.assertIn((self.fast, reason), result.excluded)
                self.assertEqual(result.operator_counts, self.base)
                self.assertNotIn(self.fast, [x.counts for x in result.trials])

    def test_screen_oom_is_not_promoted_and_all_oom_fails_closed(self):
        def verify(counts):
            self.assertNotEqual(counts, self.fast)
            return self.sample(counts)

        result = self.plan(
            screen_probe=lambda b: None if b == self.fast else self.screen(b),
            probe=verify,
        )
        self.assertIn((self.fast, "oom"), result.excluded)
        self.assertEqual(result.operator_counts, self.base)
        for field in ("screen_probe", "probe"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "No measured"):
                self.plan(**{field: lambda b: None})

    def test_cache_checks_reserved_peak_against_current_free_after_headroom(self):
        def unexpected(counts):
            self.fail(f"Cache hit should not measure {counts}")

        with TemporaryDirectory() as tmp:
            cache = dict(
                cache_path=Path(tmp) / "race.json",
                runtime_key=(["A", "B"], {"tf32": False}, "source-id"),
            )
            cold = self.plan(**cache, available_bytes=(120, 150))
            self.assertEqual(cold.operator_counts, self.fast)
            warm = self.plan(
                **cache, available_bytes=(100, 150), probe=unexpected, screen_probe=unexpected
            )
            self.assertEqual((warm.origin, warm.operator_counts), ("cache", self.fast))
            # Rank 0 now has 89 usable bytes. Its live 80 would still fit,
            # but the full grid's reserved 90 exceeds the fresh driver cap.
            reduced = (99, 150)
            current = self.plan(
                **cache,
                available_bytes=reduced,
                screen_probe=lambda b: dict(self.screen(b), free_bytes=reduced),
                probe=lambda b: self.sample(b, free_bytes=reduced),
            )
            self.assertEqual((current.origin, current.operator_counts), ("measured", self.base))
            self.assertIn((self.fast, "headroom"), current.excluded)
            for available in (None, (120,), (120, 150, 150)):
                with self.subTest(available=available), self.assertRaises(ValueError):
                    self.plan(**cache, available_bytes=available)

    def test_bad_telemetry_is_an_error_not_an_oom(self):
        for malformed in (
            dict(wall_s=nan),
            dict(forward_s=0),
            dict(reverse_s=inf),
            dict(peak_bytes=(80,)),
            dict(allocated_bytes=(80, 101)),
            dict(free_bytes=(120, -1)),
            dict(retry_counts=(0, False)),
            dict(graph_fallbacks=-1),
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                self.plan(probe=lambda b, malformed=malformed: self.sample(b, **malformed))

    def test_work_must_match_within_each_grid(self):
        with self.assertRaisesRegex(ValueError, "numerical work"):
            self.plan(screen_probe=lambda b: self.sample(b, key=str(b)))
        with self.assertRaisesRegex(ValueError, "numerical work"):
            self.plan(probe=lambda b: self.sample(b, key=""))

    def test_real_stride_can_overturn_short_ranking(self):
        calls = []

        def slower(counts):
            calls.append(counts)
            return self.sample(counts, wall_s=10.1 if counts == self.fast else 10.0)

        result = self.plan(probe=slower)
        self.assertEqual(result.screening[0].counts, self.fast)
        self.assertEqual(result.operator_counts, self.base)
        self.assertEqual(calls, [self.fast, self.base])
        self.assertEqual(len(result.trials), 2)
        self.assertEqual(self.plan(probe=slower, finalists=1).operator_counts, self.fast)
        with self.assertRaisesRegex(ValueError, "numerical work"):
            self.plan(probe=lambda b: self.sample(b, key=str(b)))

    def test_only_real_stride_determines_allocator_pressure(self):
        plan = self.plan(
            screen_probe=lambda b: self.sample(b, free_bytes=(1, 1), retry_counts=(9, 9)),
            probe=lambda b: self.sample(
                b, initial_reserved_bytes=(19, 10), free_bytes=(80, 100), retry_counts=(1, 0)
            ),
            max_alloc_retries=1,
        )
        self.assertEqual(plan.operator_counts, self.fast)
        self.assertEqual(plan.trials[0].additional_reserved, (71, 90))
        with self.assertRaisesRegex(ValueError, "Starting reservation"):
            self.plan(probe=lambda b: self.sample(b, initial_reserved_bytes=(110, 10)))

    def test_initial_reservations_not_double_charged_on_cache_hit(self):
        with TemporaryDirectory() as tmp:
            cache = dict(
                cache_path=Path(tmp) / "warm.json",
                runtime_key=(["A", "B"], {"tf32": False}, "source"),
                available_bytes=(80, 100),
            )
            cold = self.plan(
                **cache,
                probe=lambda b: self.sample(b, initial_reserved_bytes=(19, 10), free_bytes=(80, 100)),
            )
            warm = self.plan(**cache, probe=lambda b: self.fail("cache miss"))
            self.assertEqual((cold.operator_counts, warm.origin), (self.fast, "cache"))
            changed = self.plan(**cache, finalists=1)
            self.assertNotEqual(changed.cache_key, cold.cache_key)

    def test_production_frontier_skips_short_grid(self):
        probes = []

        def mark(b):
            probes.append(b)
            return self.sample(b)

        chosen = self.plan(
            strategy="frontier", screen_probe=None, probe=mark, repeats=1, max_candidates=2
        )
        self.assertEqual(probes, [self.base, self.fast])
        self.assertFalse(chosen.screening)
        self.assertEqual(chosen.operator_counts, self.fast)
        options = dict(strategy="frontier", gpu_memory_budget_bytes=[40] * 4, max_candidates=3)
        self.assertEqual(
            eta_candidates(64, **options), ((16, 16, 16, 16), (13, 17, 17, 17), (10, 18, 18, 18))
        )
        self.assertEqual(
            eta_candidates(49, **options), ((13, 12, 12, 12), (10, 13, 13, 13), (7, 14, 14, 14))
        )
        shapes = eta_candidates(64, **dict(options, max_candidates=5, max_peer_extra=1))
        self.assertIn((14, 16, 17, 17), shapes)
        self.assertLessEqual(max(max(b[1:]) for b in shapes), 17)

    def test_multislot_grid_and_short_warmup(self):
        from unittest.mock import patch

        def factory(n, model, settings, **options):
            return self.screen if settings["ckpt_step"] == 4 else self.sample

        with patch("flow_imb_optimized.eta_calibration.make_eta_probe", side_effect=factory) as create:
            plan_eta_schedule(
                8,
                {},
                dict(gpu_ids=[0, 1], ckpt_step=30, segment_slots=3),
                strategy="race",
                gpu_memory_budget_bytes=self.caps,
                memory_policy="working_set",
            )
            self.assertEqual([c.kwargs["intervals"] for c in create.call_args_list], [9, 90])

    def test_full_verification_covers_grouped_resident_slots(self):
        from unittest.mock import patch

        with patch(
            "flow_imb_optimized.eta_calibration.make_eta_probe", return_value=self.sample
        ) as create:
            plan_eta_schedule(
                8,
                {},
                dict(gpu_ids=[0, 1], ckpt_step=10, segment_slots=3, checkpoint_group_size=4),
                strategy="frontier",
                gpu_memory_budget_bytes=self.caps,
                memory_policy="working_set",
            )
            self.assertEqual(create.call_args.kwargs["intervals"], 120)

    def test_invalid_custom_probe_configuration(self):
        for options in (
            dict(screen_probe=None),
            dict(strategy="sweep"),
            dict(strategy="unknown"),
            dict(finalists=0),
            dict(max_alloc_retries=-1),
            dict(memory_policy="unknown"),
            dict(headroom_fraction=-0.1),
            dict(headroom_fraction=1),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.plan(**options)


if __name__ == "__main__":
    unittest.main()

import math
from pathlib import Path
import tempfile
import unittest

from flow_imb_optimized import eta_candidates, plan_eta_operator_counts, plan_eta_schedule


class EtaPlanTests(unittest.TestCase):
    caps = (40,) * 4
    settings = dict(gpu_ids=[0, 1, 2, 3])
    runtime = (["A", "B", "C", "D"], {"tf32": False}, "revision-1")

    @staticmethod
    def sample(value, peak=30, key="same"):
        return dict(
            wall_s=value,
            forward_s=value / 3,
            reverse_s=2 * value / 3,
            work_key=key,
            peak_bytes=[peak] * 4,
        )

    def plan(self, probe, **options):
        return plan_eta_schedule(
            49, {}, self.settings, probe=probe, gpu_memory_budget_bytes=self.caps, **options
        )

    def test_even_and_enumerated_choices(self):
        choices = eta_candidates(49, gpu_memory_budget_bytes=self.caps)
        self.assertEqual(
            choices, ((13, 12, 12, 12), (12, 12, 12, 13), (11, 12, 13, 13), (10, 13, 13, 13))
        )
        self.assertEqual(
            eta_candidates(49, gpu_memory_budget_bytes=self.caps, max_candidates=2),
            (choices[0], choices[-1]),
        )
        for n in (36, 49, 64, 100):
            for g in (1, 2, 3, 4, 6, 8):
                candidates = eta_candidates(n, gpu_memory_budget_bytes=[1] * g)
                self.assertTrue(1 <= len(candidates) <= 4)
                self.assertEqual(len(candidates), len(set(candidates)))
                for b in candidates:
                    self.assertEqual((sum(b), len(b)), (n, g))
                    self.assertGreater(min(b), 0)

    def test_choose_by_total_and_repeat_in_reverse(self):
        calls = []

        def probe(b):
            calls.append(b)
            return self.sample({13: 14, 12: 13, 11: 12, 10: 10}[b[0]])

        plan = self.plan(probe)
        self.assertEqual(calls[:4], calls[7:3:-1])
        self.assertEqual(plan.operator_counts, (10, 13, 13, 13))
        self.assertEqual(plan.trials[0].median_s, 10)
        self.assertEqual(plan.origin, "measured")
        self.assertIn(plan.break_even_runs(6352, 81), (0, 1))

    def test_skip_unavailable_or_over_budget_and_reject_mixed_work(self):
        def probe(b):
            if b[0] == 10:
                return None
            return self.sample(b[0], 41 if b[0] == 11 else 40)

        p = self.plan(probe)
        self.assertEqual(p.operator_counts, (12, 12, 12, 13))
        self.assertEqual(len(p.excluded), 2)
        with self.assertRaisesRegex(ValueError, "No measured"):
            self.plan(lambda b: None)
        with self.assertRaisesRegex(ValueError, "numerical work"):
            self.plan(lambda b: self.sample(10, key=str(b)))
        with self.assertRaises(MemoryError):
            self.plan(lambda b: (_ for _ in ()).throw(MemoryError()))
        for value in (0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                self.plan(lambda b: self.sample(value))

    def test_explicit_and_single_never_invoke_probes(self):
        fail = lambda b: self.fail("unexpected probe")
        manual = (9, 12, 13, 15)
        p = plan_eta_schedule(
            49,
            {},
            dict(self.settings, operator_counts=manual),
            probe=fail,
            gpu_memory_budget_bytes=self.caps,
        )
        self.assertEqual(p.operator_counts, manual)
        q = plan_eta_schedule(49, {}, dict(gpu_ids=0), probe=fail, gpu_memory_budget_bytes=[40])
        self.assertEqual(q.origin, "single")
        self.assertEqual(self.plan(fail, max_candidates=0).origin, "balanced")
        self.assertEqual(
            self.plan(lambda b: self.sample(9.99 if b[0] == 10 else 10)).operator_counts, (13, 12, 12, 12)
        )

    def test_heterogeneous_budgets_discrete_widths_and_two_phase_cost(self):
        # (3,3) gives phase maxima (6,6), (4,2) gives (9,2).
        # The third candidate would win by time alone but cannot fit rank 1.
        tables = ({2: (1, 1, 4), 3: (6, 1, 6), 4: (9, 2, 8)}, {2: (1, 1, 4), 3: (1, 6, 6), 4: (1, 1, 8)})
        budgets = (8, 6)
        self.assertEqual(
            plan_eta_operator_counts(6, tables, gpu_memory_budget_bytes=budgets), ((4, 2), 9, 2)
        )
        p = plan_eta_schedule(
            6,
            {},
            dict(gpu_ids="0,1"),
            rank_costs=tables,
            max_candidates=0,
            gpu_memory_budget_bytes=budgets,
        )
        self.assertEqual((p.operator_counts, p.origin), ((4, 2), "model"))
        self.assertEqual(
            set(eta_candidates(6, rank_costs=tables, gpu_memory_budget_bytes=budgets)), {(4, 2), (3, 3)}
        )
        with self.assertRaisesRegex(ValueError, "No feasible"):
            plan_eta_operator_counts(6, tables, gpu_memory_budget_bytes=(4, 4))

    def test_cached_choice_costs_no_extra_solve(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "plans.json"

            def run(probe, key=self.runtime):
                return self.plan(probe, cache_path=file, runtime_key=key)

            best = run(lambda b: self.sample(b[0]))
            warm = run(lambda b: self.fail("cache missed"))
            self.assertEqual(warm.origin, "cache")
            self.assertEqual(warm.operator_counts, best.operator_counts)
            ids, runtime, src = self.runtime
            new = run(lambda b: self.sample(20 - b[0]), (ids[::-1], runtime, src))
            self.assertEqual((new.origin, new.operator_counts), ("measured", (13, 12, 12, 12)))

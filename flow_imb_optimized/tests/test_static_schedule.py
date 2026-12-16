import unittest
from itertools import product
from random import Random

from flow_imb_optimized import plan_static_operator_counts, select_static_schedule
from flow_imb_optimized.memory_pipeline_scheduling import static_buffer_settings, static_operator_counts


class StaticScheduleTests(unittest.TestCase):
    def test_planned_operator_counts_use_each_devices_measured_cost(self):
        costs = ({11: 5.60, 12: 6.05, 13: 6.41}, {12: 6.04, 13: 6.39},
                 {12: 6.08, 13: 6.60}, {12: 6.04, 13: 6.40})
        self.assertEqual(plan_static_operator_counts(49, costs, h_seconds=.726),
                         ((11, 13, 12, 13), 6.40))

    def test_planned_operator_counts_match_exhaustive_minimax(self):
        random = Random(49)
        reference = (3, 3, 2)
        for _ in range(80):
            tables = [{b: random.randint(1, 12) for b in range(1, 5) if random.random() < .8}
                      for _ in reference]
            producer = random.randrange(len(tables))
            h_seconds = random.randint(0, 5)
            expected = min((
                (max(tables[i][b] + (h_seconds if i == producer else 0)
                     for i, b in enumerate(counts)),
                 sum(abs(b - r) for b, r in zip(counts, reference)), counts)
                for counts in product(*tables) if sum(counts) == sum(reference)),
                default=None)
            if expected is None:
                with self.assertRaisesRegex(ValueError, 'No feasible measured'):
                    plan_static_operator_counts(8, tables, producer_rank=producer, h_seconds=h_seconds)
            else:
                counts, period = plan_static_operator_counts(
                    8, tables, producer_rank=producer, h_seconds=h_seconds)
                self.assertEqual((period, counts), (expected[0], expected[2]))

    def test_operator_counts_default_explicit_and_invalid(self):
        self.assertEqual(static_operator_counts(49, 4), (13, 12, 12, 12))
        self.assertEqual(static_operator_counts(49, 4, [11, 13, 13, 12]), (11, 13, 13, 12))
        for counts in ([11, 13, 13], [0, 13, 18, 18], [12, 12, 12, 12],
                       [11.0, 13, 13, 12], [True, 16, 16, 16]):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                static_operator_counts(49, 4, counts)

    def test_prefetch_limits(self):
        self.assertEqual(static_buffer_settings(2, 3, 0), (2, 3, 0))
        self.assertEqual(static_buffer_settings(2, 3, 2), (2, 3, 2))
        for settings in ((0, 3, 0), (2, 1, 0), (2, 3, 3), (2, 3, -1), (2, 3, 1.0)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                static_buffer_settings(*settings)

    @staticmethod
    def sample(slots, seconds, peaks=(7, 7, 7, 7), host_bytes=9):
        return dict(schedule=dict(ckpt_step=40, segment_slots=slots,
                                  operator_counts=(11, 13, 13, 12)),
                    seconds=seconds, gpu_peak_bytes=peaks, checkpoint_cpu_bytes=host_bytes)

    def test_fastest_feasible_candidate_uses_median_and_per_gpu_caps(self):
        candidates = [self.sample(1, [3, 3, 1]), self.sample(2, [2, 2, 4]),
                      self.sample(3, [1, 1, 1], peaks=(7, 7, 11, 7)),
                      self.sample(4, [.9, .9, .9], host_bytes=11)]
        chosen = select_static_schedule(candidates, n=49, gpu_memory_budget_bytes=[10] * 4,
                                        checkpoint_memory_budget_bytes=10)
        self.assertEqual(chosen['segment_slots'], 2)
        self.assertEqual(chosen['max_segment_slots'], 2)
        self.assertEqual(chosen['operator_counts'], (11, 13, 13, 12))
        self.assertEqual(chosen['h_recompute_policy'], 'current')

    def test_equal_time_prefers_lower_pressure_independent_of_input_order(self):
        low = self.sample(1, [2], (8, 8, 8, 8))
        high = self.sample(2, [2], (9, 9, 9, 9))
        for candidates in ([low, high], [high, low]):
            self.assertEqual(select_static_schedule(candidates, n=49,
                gpu_memory_budget_bytes=[10] * 4)['segment_slots'], 1)

    def test_rejects_invalid_measurements_and_infeasible_plan(self):
        for seconds, peaks in (([float('nan')], [7] * 4), ([], [7] * 4), ([1], [7] * 3)):
            with self.subTest(seconds=seconds, peaks=peaks), self.assertRaises(ValueError):
                select_static_schedule([self.sample(2, seconds, peaks)], n=49,
                                       gpu_memory_budget_bytes=[10] * 4)
        with self.assertRaisesRegex(ValueError, 'No measured schedule fits'):
            select_static_schedule([self.sample(2, [1])], n=49,
                                   gpu_memory_budget_bytes=[6] * 4)

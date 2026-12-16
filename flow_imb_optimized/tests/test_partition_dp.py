"""CPU-only regression tests for the exact two-phase partition optimizer."""
from fractions import Fraction
from itertools import product
import math
from random import Random
import unittest

from flow_imb_optimized._partition_dp import optimize_partition


def _exhaustive(n, tables, reference):
    if reference is None:
        q, r = divmod(n, len(tables))
        reference = (q + 1,) * r + (q,) * (len(tables) - r)
    candidates = []
    for widths in product(*tables):
        if sum(widths) != n:
            continue
        f, r = map(max, zip(*(row[w] for row, w in zip(tables, widths))))
        distance = sum(abs(w - target) for w, target in zip(widths, reference))
        candidates.append((f + r, distance, widths, f, r))
    return min(candidates)[2:] if candidates else None


class PartitionTests(unittest.TestCase):
    def test_larger_prefix_sum_can_win(self):
        # Prefix (1, 2) costs 5 and (2, 1) costs 6. The last rank hides
        # all of the latter's reverse time but none of the former's forward.
        rows = [{1: (5, 0), 2: (0, 6)}, {1: (0, 0), 2: (0, 0)}, {2: (0, 10)}]
        self.assertEqual(optimize_partition(5, rows), ((2, 1, 2), 0, 10))

    def test_two_separate_phase_barriers(self):
        # (1, 3) wins under max(F+R), while (3, 1) has the fastest reverse.
        rows = [{1: (2, 0), 2: (3, 2), 3: (6, 0)},
                {1: (0, 0), 2: (1, 1), 3: (0, 4)}]
        self.assertEqual(optimize_partition(4, rows), ((2, 2), 3, 2))

    def test_reference_breaks_tie_between_thresholds(self):
        rows = [{2: (3, 1), 3: (1, 3)}, {2: (0, 0), 3: (0, 0)}]
        self.assertEqual(optimize_partition(5, rows), ((3, 2), 1, 3))
        self.assertEqual(optimize_partition(5, rows, reference=[2, 3]), ((2, 3), 3, 1))

    def test_lexicographic_order_with_sparse_tables(self):
        rows = [{3: (0, 0), 1: (0, 0)}] * 2
        self.assertEqual(optimize_partition(4, rows), ((1, 3), 0, 0))
        with self.assertRaisesRegex(ValueError, 'No feasible'):
            optimize_partition(5, rows)

    def test_floating_point_plateau(self):
        rows = [{2: (1e20, 1), 3: (1e20, 2)}, {2: (0, 0), 3: (0, 0)}]
        self.assertEqual(optimize_partition(5, rows), ((3, 2), 1e20, 2))
        self.assertEqual(optimize_partition(5, rows, reference=[2, 3]), ((2, 3), 1e20, 1))

    def test_large_and_exact_times(self):
        rows = [{2: (1e308, 9e307), 3: (1e308, 1e308)}, {2: (0, 0), 3: (0, 0)}]
        self.assertEqual(optimize_partition(5, rows), ((2, 3), 1e308, 9e307))
        small = Fraction(1, 10**30)
        rows = [{2: (1, small), 3: (1, 2 * small)}, {2: (0, 0), 3: (0, 0)}]
        self.assertEqual(optimize_partition(5, rows), ((2, 3), 1, small))

    def test_single_rank(self):
        self.assertEqual(optimize_partition(2, [{2: (1, 4), 5: (0, 0)}]), ((2,), 1, 4))

    def test_invalid_inputs(self):
        one = {1: (1, 1)}
        for n in [True, 0, -2, 1.0, None]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                optimize_partition(n, [one])
        for costs in [None, one, [], [one, one], [None], [{}], [[(1, (1, 1))]],
                      [{2: (0, 0)}], [{False: (0, 0)}], [{1.0: (0, 0)}],
                      [{-1: (0, 0)}], [{0: (0, 0)}]]:
            with self.subTest(costs=costs), self.assertRaises(ValueError):
                optimize_partition(1, costs)
        for pair in [None, (0,), (1, 2, 3), '00', {1, 2}, (False, 0), (None, 0),
                     (1, -1), (math.inf, 1), (0, math.nan), (1j, 1), ('1', 1)]:
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                optimize_partition(1, [{1: pair}])
        for ref in [[], [2], [0, 2], [1.0, 1], [True, 1], [1, 2], {1, 2}]:
            with self.subTest(reference=ref), self.assertRaises(ValueError):
                optimize_partition(2, [one, one], reference=ref)

    def test_random_sparse_tables_against_exhaustive_oracle(self):
        rng = Random(93632)
        for trial in range(800):
            ranks = rng.randint(1, 4)
            n = rng.randint(ranks, min(16, 6 * ranks))
            rows = []
            for _ in range(ranks):
                widths = rng.sample(range(1, 7), rng.randint(2, 6))
                rows.append({w: (rng.randrange(6), rng.randrange(6)) for w in widths})
            reference = None
            if trial % 2:
                cuts = [0, *sorted(rng.sample(range(1, n), ranks - 1)), n]
                reference = [b - a for a, b in zip(cuts, cuts[1:])]
            expected = _exhaustive(n, rows, reference)
            with self.subTest(trial=trial, n=n, rows=rows, reference=reference):
                if expected is None:
                    with self.assertRaises(ValueError):
                        optimize_partition(n, rows, reference=reference)
                else:
                    self.assertEqual(optimize_partition(n, rows, reference=reference), expected)

    def test_dense_eight_rank_table(self):
        rows = [{w: (w, 2 * w) for w in range(1, 257)} for _ in range(8)]
        self.assertEqual(optimize_partition(256, rows), ((32,) * 8, 32, 64))


if __name__ == '__main__':
    unittest.main()

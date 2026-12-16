"""CPU checks for producer-aware search on homogeneous GPUs."""

from itertools import combinations
import unittest

from flow_imb_optimized._eta_search import owner_frontier, owner_neighbors


class OwnerFrontierTests(unittest.TestCase):
    def test_uneven_split_has_a_free_reduction(self):
        expected = ((13, 12, 12, 12), (10, 13, 13, 13), (7, 14, 14, 14))
        self.assertEqual(owner_frontier(49, 4), expected)
        self.assertEqual(owner_frontier(49, 4, max_peer_extra=0), expected[:2])

    def test_even_split_and_extra_caps(self):
        expected = ((16, 16, 16, 16), (13, 17, 17, 17), (10, 18, 18, 18))
        self.assertEqual(owner_frontier(64, 4, max_peer_extra=0), expected[:1])
        self.assertEqual(owner_frontier(64, 4), expected[:2])
        self.assertEqual(owner_frontier(64, 4, max_peer_extra=2), expected)

    def test_owner_floor_and_late_peer_remainders(self):
        self.assertEqual(owner_frontier(49, 1), ((49,),))
        self.assertEqual(owner_frontier(4, 4), ((1, 1, 1, 1),))
        self.assertEqual(owner_frontier(6, 4, max_peer_extra=10**8),
                         ((2, 2, 1, 1), (1, 1, 2, 2)))
        self.assertEqual(owner_frontier(13, 5), ((3, 3, 3, 2, 2), (1, 3, 3, 3, 3)))
        self.assertEqual(owner_frontier(5, 2, max_peer_extra=9), ((3, 2), (2, 3), (1, 4)))

    def test_each_omitted_split_is_dominated_in_the_search_window(self):
        # Any monotone two-phase cost on (owner width, largest peer width)
        # preserves this coordinate-wise order, including max(F) + max(R).
        for n in range(2, 14):
            for cards in range(2, min(n, 6) + 1):
                limit = (n + cards - 1) // cards
                for extra in (0, 1, 3):
                    layouts = owner_frontier(n, cards, max_peer_extra=extra)
                    self.assertEqual(len(layouts), len(set(layouts)))
                    self.assertEqual(layouts[0][0], limit)
                    for index, row in enumerate(layouts):
                        self.assertEqual((len(row), sum(row)), (cards, n))
                        self.assertGreaterEqual(min(row), 1)
                        self.assertLessEqual(max(row[1:]), limit + extra)
                        self.assertLessEqual(max(row[1:]) - min(row[1:]), 1)
                        if index:
                            self.assertLess(row[0], layouts[index - 1][0])
                            self.assertEqual(row[1:], tuple(sorted(row[1:])))
                    for cuts in combinations(range(1, n), cards - 1):
                        widths = tuple(b - a for a, b in zip((0, *cuts), (*cuts, n)))
                        largest = max(widths[1:])
                        if widths[0] <= limit and largest <= limit + extra:
                            self.assertTrue(
                                any(row[0] <= widths[0] and max(row[1:]) <= largest
                                    for row in layouts),
                                (widths, layouts),
                            )

    def test_nonmonotone_owner_can_favor_a_skipped_neighbor(self):
        def seconds(row):
            return max({1: 8, 2: 1, 3: 7}[row[0]], *row[1:])

        layouts = owner_frontier(9, 3)
        neighbor = (2, 3, 4)
        self.assertIn(neighbor, owner_neighbors(9, layouts[-1]))
        self.assertLess(seconds(neighbor), min(map(seconds, layouts)))

    def test_invalid_frontier_inputs(self):
        for args in [(0, 1, 1), (5, 0, 1), (3, 4, 1), (3, 2, -1),
                     (True, 1, 0), (5, 2.0, 0), (5, 2, False), (5, 2, 1.5)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                owner_frontier(*args[:2], max_peer_extra=args[2])


class OwnerNeighborTests(unittest.TestCase):
    def test_neighbors_rebalance_all_peers(self):
        expected = ((9, 13, 13, 14), (11, 12, 13, 13))
        self.assertEqual(owner_neighbors(49, (10, 13, 13, 13)), expected)
        self.assertEqual(owner_neighbors(49, [10, 11, 16, 12]), expected)

    def test_owner_boundaries_and_single_card(self):
        self.assertEqual(owner_neighbors(49, (13, 12, 12, 12)), ((12, 12, 12, 13),))
        self.assertEqual(owner_neighbors(6, (1, 1, 2, 2)), ((2, 1, 1, 2),))
        self.assertEqual(owner_neighbors(4, (1, 1, 1, 1)), ())
        self.assertEqual(owner_neighbors(49, (49,)), ())

    def test_invalid_neighbor_inputs(self):
        for counts in [None, (), 4, {1, 3}, {1: 3, 3: 1}, [1, 2], (0, 4),
                       (True, 3), (1.0, 3), (1, 1, 1, 1, 1)]:
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                owner_neighbors(4, counts)
        with self.assertRaises(ValueError):
            owner_neighbors(2.0, [1, 1])


if __name__ == "__main__":
    unittest.main()

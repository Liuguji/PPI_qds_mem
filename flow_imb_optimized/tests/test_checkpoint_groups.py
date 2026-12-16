"""Exhaustive CPU checks for replay indices and saved-anchor reuse."""

import unittest
from itertools import combinations

from flow_imb_optimized._checkpoint_groups import build_checkpoint_groups


def legacy(mesh, check):
    """Original one-checkpoint-at-a-time schedule, prior to grouping."""
    result = []
    for i in range(len(mesh) - 2, -1, -1):
        start, end = mesh[i], mesh[i + 1]
        first = i == len(mesh) - 2
        lo, hi = max(0, start - 1), end if first else end - 1
        if hi != lo or check:
            result.append(dict(checkpoint_idx=i, start=start, end=end, reverse_left=lo,
                               reverse_right=hi, first=first, points=end - start + int(first)))
    return result


class CheckpointGroupTests(unittest.TestCase):
    def test_initial_anchor_only(self):
        for check in (True, False):
            self.assertEqual(build_checkpoint_groups([0], 4, check_backward_h=check), [])

    def test_ragged_mesh_is_grouped_from_the_end(self):
        mesh = [0, 3, 7, 12, 18, 19]
        plans = build_checkpoint_groups(mesh, 2)
        self.assertEqual([p["indices"] for p in plans], [(4, 3), (2, 1), (0,)])
        self.assertEqual([p["points"] for p in plans], [8, 9, 3])
        self.assertEqual([(p["reverse_left"], p["reverse_right"]) for p in plans],
                         [(11, 19), (2, 11), (0, 2)])
        self.assertEqual(build_checkpoint_groups(mesh, 10**8)[0]["points"], 20)

    def test_zero_work_tail_only_for_endpoint_check(self):
        mesh = [0, 1, 4, 7]
        self.assertEqual(len(build_checkpoint_groups(mesh, 2)), 1)
        tail = build_checkpoint_groups(mesh, 2, check_backward_h=True)[-1]
        self.assertEqual((tail["indices"], tail["points"]), ((0,), 1))
        self.assertEqual((tail["reverse_left"], tail["reverse_right"]), (0, 0))
        self.assertEqual(build_checkpoint_groups([0, 1], 1)[0]["points"], 2)

    def test_all_partitions_and_group_widths(self):
        for m in range(1, 10):
            for count in range(1, m + 1):
                for cuts in combinations(range(1, m), count - 1):
                    mesh = (0, *cuts, m)
                    for check in (False, True):
                        for width in range(1, count + 2):
                            plans = build_checkpoint_groups(mesh, width, check_backward_h=check)
                            if width == 1:
                                self.assertEqual(
                                    [{k: v for k, v in p.items() if k != "indices"} for p in plans],
                                    legacy(mesh, check),
                                )
                            anchors, rebuilt = [], []
                            indices = list(range(count - 1, -1, -1))
                            for pos, plan in enumerate(plans):
                                batch = tuple(indices[:width])
                                del indices[:width]
                                self.assertEqual(plan["indices"], batch)
                                self.assertEqual(plan["checkpoint_idx"], batch[-1])
                                self.assertEqual(plan["start"], mesh[batch[-1]])
                                self.assertEqual(plan["end"], mesh[batch[0] + 1])
                                self.assertIs(plan["first"], pos == 0)
                                # Rebuild H storage from independent chains, then index it
                                # with the exact offsets used by the inverse eta dispatcher.
                                points = []
                                for i in reversed(batch):
                                    points.append(mesh[i])
                                    inner = range(mesh[i] + 1, mesh[i + 1])
                                    points.extend(inner)
                                    rebuilt.extend(inner)
                                if pos == 0:
                                    points.append(m)
                                self.assertEqual(len(points), plan["points"])
                                for j in range(plan["reverse_right"], plan["reverse_left"], -1):
                                    offset = j - plan["start"]
                                    self.assertTrue(0 <= offset < len(points))
                                    anchors.append(points[offset])
                            if indices:
                                self.assertFalse(check)
                                self.assertEqual(indices, [0])
                                self.assertEqual(mesh[1], 1)
                            self.assertEqual(anchors, list(range(m, 0, -1)))
                            self.assertEqual(sorted(rebuilt), sorted(set(range(m + 1)) - set(mesh)))
                            self.assertEqual(len(rebuilt), m - count)

    def test_invalid_inputs(self):
        for mesh in (None, 0, [], [1], [0, 2, 1], [0, 0], [0, -1], [0, True], [0, 1.0],
                     "01", b"\x00\x01", {0, 1}, {0: 1}):
            with self.subTest(mesh=mesh), self.assertRaises(ValueError):
                build_checkpoint_groups(mesh, 1)
        for size in (0, -1, False, True, 1.5, "1", None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                build_checkpoint_groups([0, 1], size)
        with self.assertRaises(ValueError):
            build_checkpoint_groups([0], 1, check_backward_h=1)


if __name__ == "__main__":
    unittest.main()

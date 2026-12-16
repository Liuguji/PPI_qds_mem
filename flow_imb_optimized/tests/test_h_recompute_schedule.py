import unittest
from flow_imb_optimized.h_recompute_schedule import HRecomputeSchedule

class HScheduleTests(unittest.TestCase):
    def test_low_owners_and_priority(self):
        s = HRecomputeSchedule([17,16,16], 'rotate_low')
        self.assertEqual([s.producer(i) for i in range(4)], [1,2,1,2])
        self.assertTrue(s.hold_operator(0,2,4,2))
        self.assertFalse(s.hold_operator(0,2,4,1))
        self.assertFalse(s.hold_operator(3,1,4,2))

    def test_fixed_control_and_existing_policy(self):
        self.assertEqual(HRecomputeSchedule([17,16,16], 'fixed_low').candidates, (1,))
        self.assertEqual(HRecomputeSchedule([17,16,16]).candidates, (0,))
        with self.assertRaises(ValueError):
            HRecomputeSchedule([17,16], 'rotate_low')

    def test_four_gpu_rotation(self):
        s = HRecomputeSchedule([13,12,12,12], 'rotate_low')
        self.assertEqual([s.producer(i) for i in range(7)], [1,2,3,1,2,3,1])
        self.assertTrue(s.hold_operator(0, 2, 8, 2))
        self.assertFalse(s.hold_operator(0, 2, 8, 1))
        self.assertFalse(s.hold_operator(7, 3, 8, 2))

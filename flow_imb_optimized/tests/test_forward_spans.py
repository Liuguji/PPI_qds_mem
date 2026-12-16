import unittest

import numpy as np
import torch

from flow_imb_optimized.pipeline import _forward_spans, flow_imb_memory_pipeline


class ForwardSpanTests(unittest.TestCase):
    def test_fine_grid_and_fixed_checkpoint_coverage(self):
        self.assertEqual(list(_forward_spans(5, 3, None)),
                         [(0, 1), (1, 2), (2, 3), (3, 4)])
        self.assertEqual(list(_forward_spans(10, 3, 8)), [(0, 3), (3, 6), (6, 8)])
        self.assertEqual(list(_forward_spans(10, 3, 6)), [(0, 3), (3, 6)])
        self.assertEqual(list(_forward_spans(10, 3, 0)), [])
        self.assertEqual(list(_forward_spans(1, 3, None)), [])

    def test_index_must_belong_to_the_effective_grid(self):
        for index in (-1, 5, 2.5, True):
            with self.subTest(index=index), self.assertRaises(ValueError):
                list(_forward_spans(5, 3, index))

    @unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
    def test_fixed_endpoint_overrides_early_cutoff_but_preserves_fine_reverse(self):
        grid = np.linspace(0., .002, 9)
        result = flow_imb_memory_pipeline(
            4, dict(dim=2, dis_type='linear'), dl_list=grid, cutoff=2.,
            gpu_ids=[0], ckpt_step=3, forward_checkpoint_end_step=8,
            segment_slots=1, checkpoint_compression='dense')
        self.assertEqual(result['flow_termination_reason'], 'fixed_forward_endpoint')
        self.assertTrue(result['converged'])
        self.assertEqual(result['checkpoint_count'], 4)
        self.assertEqual(result['ode_solves'],
                         dict(forward_joint=3, recompute_h=5, backward_joint=8))
        np.testing.assert_array_equal(result['dl_list'], grid)

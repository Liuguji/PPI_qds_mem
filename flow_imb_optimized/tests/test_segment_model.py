"""Analytical and discrete checks for the grouped checkpoint predictor."""

import math
import unittest

from flow_imb_optimized._segment_model import calibrate_segment_model


def sample(k, steps=120):
    return dict(
        k=k,
        steps=steps,
        forward_s=0.3 * steps + 0.5 * math.ceil(steps / k),
        h_s=2 + 0.25 * (2 * k - 2),
        o_s=1 + 0.5 * (2 * k),
    )


def fit(slots=2, overlap=True):
    return calibrate_segment_model(
        [sample(2), sample(4, 41), sample(8, 64)], batch=2, slots=slots, overlap=overlap
    )


class SegmentModelTests(unittest.TestCase):
    def test_calibrates_different_windows_and_rounded_checkpoint_counts(self):
        model = fit()
        for coefficients, expected in (
            (model.forward, (0.3, 0.5)),
            (model.h, (2, 0.25)),
            (model.o, (1, 0.5)),
        ):
            for actual, reference in zip(coefficients, expected):
                self.assertAlmostEqual(actual, reference)

    def test_partial_chain_and_underfilled_group(self):
        # M=14, K=3, B=2. Reverse chains [12,14]+[9,12], [6,9]+[3,6], [0,3].
        # H services: 2.75, 3, 2.5. O services: 4, 4, 2 (terminal anchor then no H0).
        # With two slots producer 3 waits for O1 and O2 hides that delay.
        out = fit().predict(3, 14)
        self.assertEqual((out["groups"], out["checkpoints"], out["recompute_steps"]), (3, 6, 9))
        self.assertAlmostEqual(out["forward_s"], 6.7)
        self.assertAlmostEqual(out["reverse_s"], 12.75)
        self.assertAlmostEqual(out["total_s"], 19.45)
        self.assertAlmostEqual(fit(slots=3).predict(3, 14)["reverse_s"], 12.75)
        for model in (fit(slots=1), fit(overlap=False)):
            self.assertAlmostEqual(model.predict(3, 14)["reverse_s"], 18.25)
            self.assertTrue(all(v is None for v in model.stationary_points(14).values()))

    def test_single_group_and_unit_stride(self):
        self.assertAlmostEqual(fit().predict(3, 4)["reverse_s"], 5.5)
        out = fit().predict(1, 5)
        # A leftmost H0-only group needs neither O nor H work.
        self.assertEqual((out["groups"], out["recompute_steps"], out["checkpoints"]), (2, 0, 6))
        self.assertAlmostEqual(out["reverse_s"], 6.5)

    def test_stationary_points_on_both_branches(self):
        o_limited = fit().stationary_points(50)
        self.assertAlmostEqual(o_limited["o_limited"], 10)
        self.assertAlmostEqual(o_limited["crossover"], 1)
        self.assertIsNone(o_limited["h_limited"])
        samples = [dict(sample(k), h_s=2 * k, o_s=1 + 0.5 * k) for k in (2, 4)]
        model = calibrate_segment_model(samples, batch=1, slots=2)
        points = model.stationary_points(100)
        self.assertAlmostEqual(points["h_limited"], 10)
        self.assertIsNone(points["o_limited"])
        self.assertIsNone(points["crossover"])

    def test_initial_h_excludes_steady_stream_contention(self):
        data = [dict(sample(k), initial_h_s=0.8 + 0.1 * (2 * k - 2)) for k in (2, 4, 8)]
        model = calibrate_segment_model(data, batch=2, slots=2)
        self.assertAlmostEqual(model.initial_h[1], 0.1)
        self.assertAlmostEqual(model.stationary_points(50)["o_limited"], math.sqrt(250))
        # The other groups have identical steady service in this O-bound case.
        self.assertAlmostEqual(fit().predict(4, 32)["total_s"] - model.predict(4, 32)["total_s"], 2.1)
        with self.assertRaises(ValueError):
            calibrate_segment_model([sample(4), data[0]], batch=2, slots=2)

    def test_integer_selection_respects_candidate_set(self):
        model = fit()
        candidates = [5, 13, 4, 7, 20]
        expected = min(candidates, key=lambda k: model.predict(k, 70)["total_s"])
        self.assertEqual(model.select(70, reversed(candidates)), model.predict(expected, 70))
        self.assertEqual(model.select(70, [18])["k"], 18)
        with self.assertRaises(ValueError):
            model.select(70, [])

    def test_noisy_inputs_keep_services_nonnegative(self):
        samples = [dict(sample(2), h_s=3, o_s=0.1), dict(sample(4), h_s=1, o_s=4)]
        model = calibrate_segment_model(samples, batch=2, slots=2)
        self.assertEqual(model.h, (2, 0))
        self.assertEqual(model.o[0], 0)
        self.assertGreater(model.predict(80, 101)["reverse_s"], 0)
        self.assertIsNone(model.stationary_points(100)["o_limited"])

    def test_requires_measured_full_groups_and_valid_times(self):
        for rows in ([], [sample(2)], [sample(2), sample(2)], [sample(2), sample(4, 7)]):
            with self.assertRaises(ValueError):
                calibrate_segment_model(rows, batch=2, slots=2)
        for field, val in (
            ("forward_s", math.nan),
            ("h_s", math.inf),
            ("o_s", -1),
            ("k", True),
            ("steps", 2.5),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                calibrate_segment_model([sample(2), dict(sample(4), **{field: val})], batch=2, slots=2)
        with self.assertRaises(ValueError):
            fit(overlap=1)
        with self.assertRaises(ValueError):
            fit(slots=0)
        with self.assertRaises(ValueError):
            fit().predict(0, 10)


if __name__ == "__main__":
    unittest.main()

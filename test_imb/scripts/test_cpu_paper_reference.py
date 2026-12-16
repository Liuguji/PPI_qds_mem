"""Pure NumPy regression tests for CPU paper references; no flow integration."""
import copy
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpu_paper_reference as ref


def free_case(n=4, time=0.7):
    rng = np.random.RandomState(23)
    h2 = rng.normal(size=(n, n))
    h2 = (h2 + h2.T) / 2
    h4 = np.zeros((n,) * 4)
    energies, vectors = np.linalg.eigh(h2)
    u = (vectors * np.exp(-1j * energies * time)) @ vectors.conj().T
    density = np.sum(np.abs(u[:, ::2]) ** 2, axis=1)
    result = dict(n=n, t_val=time, completed=True, all_sites_computed=True,
                  sites=list(range(n)), density=density.tolist(),
                  imbalance=float(2 / n * np.dot((-1.) ** np.arange(n), density)),
                  flow_time_reached=2.0,
                  arrays=dict(H0_diag=h2.copy(), Hint_diag=h4.copy(), dl_list=np.array([0., 2.])))
    return h2, h4, result


def initial_operators(n):
    o2 = np.zeros((n, n, n))
    for site in range(n):
        o2[site, site, site] = 1
    o4 = np.zeros((n,) * 5)
    return dict(site_ids=list(range(n)), forward2=o2.copy(), forward4=o4.copy(),
                backward2=o2.astype(complex), backward4=o4.astype(complex))


class ReferenceTests(unittest.TestCase):
    def test_independent_free_evolution(self):
        h2, h4, result = free_case()
        report = ref.evaluate_reference(h2, h4, result)
        self.assertTrue(report["physical_accuracy_certified"])
        self.assertIsNone(report["reference_error"])
        self.assertLess(report["physical_reference"]["density_error"]["max_abs_error"], 1e-12)
        json.dumps(report, allow_nan=False)

    def test_odd_n_normalization(self):
        h2, h4, result = free_case(n=3, time=0.)
        report = ref.evaluate_reference(h2, h4, result, initial_operators(3))
        self.assertTrue(report["physical_accuracy_certified"])
        self.assertTrue(report["mechanism_checks_passed"])
        self.assertEqual(report["observables"]["expected_particle_number"], 2)
        self.assertAlmostEqual(report["observables"]["initial_imbalance"], 4 / 3)

    def test_partial_never_invents_global_observables(self):
        h2, h4, result = free_case()
        result.update(sites=[0, 2], completed=False, all_sites_computed=False,
                      density=[result["density"][0], None, result["density"][2], None], imbalance=None)
        report = ref.evaluate_reference(h2, h4, result)
        self.assertIsNone(report["physical_accuracy_certified"])
        self.assertIsNone(report["observables"]["imbalance"])
        self.assertIsNone(report["observables"]["particle_number"])
        self.assertEqual(report["physical_reference"]["reason"], "partial_site_coverage")

    def test_roundtrip_and_error_are_diagnostics(self):
        h2, h4, result = free_case(time=0.)
        operators = initial_operators(4)
        report = ref.evaluate_reference(h2, h4, result, operators)
        self.assertTrue(report["mechanism_checks_passed"])
        operators["backward4"][0, 0, 1, 2, 3] = .01
        report = ref.evaluate_reference(h2, h4, result, operators)
        self.assertFalse(report["mechanism_checks_passed"])
        self.assertIsNone(report["reference_error"])
        result["density"][0] += .1
        report = ref.evaluate_reference(h2, h4, result, operators)
        self.assertFalse(report["physical_accuracy_certified"])
        self.assertIsNone(report["reference_error"])

    def test_bad_reference_is_visible(self):
        h2, h4, result = free_case()
        h2[0, 1] += 1
        report = ref.evaluate_reference(h2, h4, result)
        self.assertIsNone(report["physical_accuracy_certified"])
        self.assertEqual(report["reference_error"]["type"], "AssertionError")

    def test_large_system_skips_ed(self):
        h2, h4, result = free_case(n=10)
        report = ref.evaluate_reference(h2, h4, result)
        self.assertIsNone(report["physical_accuracy_certified"])
        self.assertEqual(report["physical_reference"]["reason"], "n_exceeds_ed_limit")

    def test_nonfinite_diagnostics_are_json_safe(self):
        h2, h4, result = free_case()
        result["density"][0] = float("nan")
        report = ref.evaluate_reference(h2, h4, result)
        self.assertFalse(report["physical_accuracy_certified"])
        self.assertFalse(report["finite"]["measured_density"])
        json.dumps(report, allow_nan=False)

    def test_comparison_aligns_sites_and_requires_endpoint(self):
        _, _, baseline = free_case()
        actual = copy.deepcopy(baseline)
        actual["sites"] = [3, 2, 1, 0]
        ops = initial_operators(4)
        reverse = {key: value[::-1].copy() for key, value in ops.items() if key != "site_ids"}
        reverse["site_ids"] = [3, 2, 1, 0]
        report = ref.compare_outputs(baseline, ops, actual, reverse)
        self.assertTrue(report["passed"])
        actual["flow_time_reached"] = 3.
        report = ref.compare_outputs(baseline, ops, actual, reverse)
        self.assertFalse(report["passed"])
        self.assertFalse(report["same_flow_endpoint"])

    def test_comparison_reports_missing_tensor(self):
        _, _, baseline = free_case()
        actual = copy.deepcopy(baseline)
        del actual["arrays"]["Hint_diag"]
        report = ref.compare_outputs(baseline, None, actual, None)
        self.assertFalse(report["passed"])
        self.assertEqual(report["comparisons"]["H4"]["reason"], "missing_tensor_on_one_side")

    def test_comparison_does_not_accept_different_physical_times(self):
        _, _, baseline = free_case()
        actual = copy.deepcopy(baseline)
        actual["t_val"] = 10.
        report = ref.compare_outputs(baseline, None, actual, None)
        self.assertFalse(report["passed"])
        self.assertFalse(report["same_physical_time"])

    def test_ed_self_tests(self):
        self.assertTrue(ref.reference_self_tests()["passed"])


if __name__ == "__main__":
    unittest.main()

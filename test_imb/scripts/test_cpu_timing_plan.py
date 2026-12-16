#!/usr/bin/env python3
"""Plan/provenance checks only; these tests never import a solver or run a flow."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
import zipfile

import cpu_timing_plan as plan

try:
    import numpy as np
except ImportError:
    np = None


ROOT = Path(__file__).resolve().parents[2]


class TimingPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = plan.build_plan(ROOT)
        cls.design = json.loads((ROOT / plan.DEFAULT_DESIGN).read_text())
        cls.linear = next(c for c in cls.manifest["cases"]
                          if c["dis_type"] == "linear" and c["n"] == 4)

    def test_matrix_budget_and_pending_execution(self):
        p = self.manifest
        self.assertEqual(p["schema"], "executable_cpu_timing_v1")
        self.assertFalse(p["execution_started"])
        history_count = len(p["history_results"])
        self.assertEqual(p["counts"], {"targets": 24, "history_verified": history_count,
                                     "run_candidates": 16, "history_resolution_needed": 8 - history_count})
        self.assertEqual(sum(c["sites_scope"] == "full_sites" for c in p["cases"]), 4)
        self.assertEqual(sum(c["sites_scope"] == "sample2" for c in p["cases"]), 20)
        self.assertEqual([g["budget_s"] for g in p["parameter_groups"]], [0, 360000, 360000, 360000])
        self.assertEqual(p["budget"], plan.BUDGET)
        for c in p["cases"]:
            self.assertEqual(c["sites"], plan.expected_sites(c["n"]))
            self.assertEqual(c["protocol_id"], plan.PROTOCOL_ID)
            self.assertEqual(c["nan_policy"], "zero")
            self.assertTrue(c["until_converged"])
            self.assertFalse(c["return_operators"])

    def test_history_is_audited_subset_not_whole_worker_time(self):
        history = self.manifest["history_results"]
        if not history:
            self.skipTest("Historical CPU run archive is required")
        for case_id, result in history.items():
            self.assertEqual(result["status"], "historical_stage_subset_verified")
            self.assertTrue(result["audit"]["source_manifest_verified"])
            self.assertFalse(result["audit"]["current_protocol_exact_reuse"])
            self.assertEqual(result["stage_sum_s"], result["H_s"] + sum(s["total_s"] for s in result["site_timings"]))
            self.assertIsNone(result["solver_wall_s"])
            self.assertIsNone(result["worker_wall_s"])
            self.assertIsNone(result["peak_rss_bytes"])
            self.assertFalse(result["includes_new_nan_policy_cost"])
            if "linear" in case_id:
                self.assertTrue(result["audit"]["linear_unused_seed_normalized"])
        # The declared random snapshots omit arrays. Only an identical-result
        # backup supplies the missing full input/source evidence.
        random = next((v for k, v in history.items() if "random_n9" in k), None)
        if random is not None:
            self.assertTrue(random["source_result"].startswith("backups/"))
        if self.linear["id"] in history:
            self.assertAlmostEqual(history[self.linear["id"]]["stage_sum_s"], 66.51565079499778)

    def test_all_packaged_artifacts_match_actual_files(self):
        for artifact in self.manifest["artifacts"]:
            p = ROOT / artifact["path"]
            self.assertEqual(p.stat().st_size, artifact["bytes"])
            self.assertEqual(plan.sha256_file(p), artifact["sha256"])
            self.assertFalse(Path(artifact["path"]).is_absolute())

    def test_design_scope_protocol_and_group_drift_rejected(self):
        for field, value in (("sites", [0]), ("protocol_id", "old"), ("d", 4.0)):
            changed = copy.deepcopy(self.design)
            changed["cases"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                plan.validate_design(changed)
        changed = copy.deepcopy(self.design)
        changed["parameter_groups"][1]["budget"]["new_execution_budget_s"] = 720000
        with self.assertRaises(ValueError):
            plan.validate_design(changed)

    def test_missing_history_never_turns_into_automatic_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "design.json"
            path.write_text(json.dumps(self.design))
            result = plan.build_plan(tmp, path)
        self.assertEqual(result["counts"]["history_resolution_needed"], 8)
        self.assertEqual(result["counts"]["run_candidates"], 16)
        self.assertTrue(all(c["action"] == "history_resolution_needed"
                            for c in result["cases"] if c["dis_type"] == "linear"))

    def _fixture(self, root):
        source_result = self.manifest["history_results"].get(self.linear["id"])
        if source_result is None:
            self.skipTest("Historical n=4 CPU run archive is required")
        original = ROOT / source_result["source_result"]
        folder = root / "legacy/results/L2_n4/run1_full"
        folder.mkdir(parents=True)
        for name in ("result.json", "inputs.npz", "final_arrays.npz", "environment.json", "case.json"):
            shutil.copyfile(original.parent / name, folder / name)
        sources = root / "legacy/sources"
        for relative, path in source_result["audit"]["source_artifact_paths"].items():
            target = sources / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, target)
        manifest = root / "legacy/results/manifest.json"
        manifest.write_text(json.dumps({"source_hashes": source_result["audit"]["source_hashes"]}))
        return folder / "result.json", sources, manifest

    def test_failed_or_incomplete_stage_evidence_rejected(self):
        for mutation in ("failed", "missing_backward", "wrong_prefix"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                result, sources, manifest = self._fixture(root)
                data = json.loads(result.read_text())
                case = copy.deepcopy(self.linear)
                if mutation == "failed":
                    data["status"] = "failed"
                elif mutation == "missing_backward":
                    del data["timing"]["sites"][0]["operator_backward_s"]
                else:
                    case["sites"] = [1, 2]
                result.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    plan.audit_stage_subset(root, result, case, sources, manifest)

    def test_actual_input_coefficients_not_only_headers_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, sources, manifest = self._fixture(root)
            path = result.parent / "inputs.npz"
            with zipfile.ZipFile(path) as archive:
                data = {name: archive.read(name) for name in archive.namelist()}
            # Valid CRC/header/dtype/shape, but a changed last H2 diagonal value.
            data["H2.npy"] = data["H2.npy"][:-4] + struct.pack("<f", 3.25)
            with zipfile.ZipFile(path, "w") as archive:
                for name, payload in data.items():
                    archive.writestr(name, payload)
            with self.assertRaisesRegex(ValueError, "coefficients mismatch"):
                plan.audit_stage_subset(root, result, self.linear, sources, manifest)

    def test_source_hash_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result, sources, manifest = self._fixture(root)
            core = sources / "code/core/cpu_baseline.py"
            core.write_bytes(core.read_bytes() + b"\n# changed\n")
            with self.assertRaisesRegex(ValueError, "source/manifest hash mismatch"):
                plan.audit_stage_subset(root, result, self.linear, sources, manifest)

    def test_backup_requires_identical_declared_result_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            declared = root / "declared.json"
            declared.write_text('{"result": "original"}')
            candidate = root / "backups/lab_experiments_test/server/root/ppi_cpu_baseline_20261020_now/results/L2_n4/run1_full/result.json"
            candidate.parent.mkdir(parents=True)
            candidate.write_text('{"result": "different"}')
            self.assertEqual(list(plan._candidate_paths(root, self.linear, declared)), [declared.resolve()])


@unittest.skipIf(np is None, "NumPy is only needed for input-builder cross-checks")
class InputBuilderTests(unittest.TestCase):
    def test_legacy_rng_matches_numpy_without_global_rng_changes(self):
        from run_cpu_baseline import build_model
        for seed in (0, 42, 2026):
            for count in (4, 49, 1000):
                actual = np.asarray(plan._legacy_uniform(seed, count, 1.0), dtype=np.float32)
                expected = np.random.RandomState(seed).uniform(-1., 1., count).astype(np.float32)
                np.testing.assert_array_equal(actual, expected)
        np.random.seed(123)
        before = np.random.get_state()
        model = build_model({"dis_type": "random", "seed": 42, "d": 1., "J": 1., "delta": .1}, 3)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        np.testing.assert_array_equal(np.diag(model.H2_spinless), np.random.RandomState(42).uniform(-1., 1., 9).astype(np.float32))

    def test_curved_and_qp_are_explicit_deterministic_and_rng_neutral(self):
        from run_cpu_baseline import build_model
        import math
        base = {"d": 1., "J": 1., "delta": .1, "seed": None}
        np.random.seed(123)
        before = np.random.get_state()
        curved = build_model({**base, "dis_type": "curved", "curvature_ratio": .5, "x": 8/3}, 2)
        np.testing.assert_array_equal(np.diag(curved.H2_spinless), np.asarray([0., 7/6, 8/3, 4.5], dtype=np.float32))
        qp = build_model({**base, "dis_type": "QPgolden", "phase_row": 0., "phase_col": 0.}, 2)
        row_cos = math.cos(2*math.pi/((1+math.sqrt(5))/2))
        col_cos = math.cos(2*math.pi/(1+math.sqrt(2)))
        np.testing.assert_allclose(np.diag(qp.H2_spinless), [2., 1+col_cos, row_cos+1, row_cos+col_cos], rtol=1e-7)
        changed = build_model({**base, "dis_type": "QPgolden", "phase_row": .2, "phase_col": -.1}, 2)
        self.assertFalse(np.array_equal(qp.H2_spinless, changed.H2_spinless))
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        with self.assertRaises(ValueError):
            build_model({**base, "dis_type": "curved", "curvature_ratio": .5, "x": 99}, 2)
        with self.assertRaises(ValueError):
            build_model({**base, "dis_type": "QPgolden"}, 2)


if __name__ == "__main__":
    unittest.main()

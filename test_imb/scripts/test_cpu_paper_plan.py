#!/usr/bin/env python3
"""Portable, stdlib-only tests of the paper plan and evidence refusal rules."""
import copy
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import cpu_paper_plan as plan


def npz_file(path, arrays):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, (shape, dtype) in arrays.items():
            header = repr({"descr": dtype, "fortran_order": False, "shape": tuple(shape)}).encode("ascii")
            header += b" " * ((64 - (10 + len(header) + 1) % 64) % 64) + b"\n"
            data = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header
            data += bytes(math.prod(shape) * int(dtype[2:]))
            archive.writestr(name + ".npy", data)


def fake_evidence(root, config, case):
    return {"id": "history_" + case["id"], "groups": list(case["groups"]),
            "reason": "Verified test fixture", "artifacts": [],
            "compatibility": "historical_result_not_current_version_rerun"}


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        with patch.object(plan, "_historical", side_effect=fake_evidence):
            self.result = plan.build_plan(self.root)

    def test_approved_axes_counts_and_reuse(self):
        self.assertEqual(self.result["summary"], {
            "total_cases": 85, "run_cases": 77, "reuse_cases": 8,
            "groups": {"A": {"total": 6, "run": 0, "reuse": 6},
                       "D": {"total": 32, "run": 28, "reuse": 4},
                       "E": {"total": 28, "run": 28, "reuse": 0},
                       "C": {"total": 23, "run": 21, "reuse": 2}}})
        self.assertTrue(all(not (set(c["groups"]) & {"B", "F", "G"}) for c in self.result["cases"]))
        self.assertEqual({c["n"] for c in self.result["cases"] if "A" in c["groups"]}, {4, 9, 16, 25, 36, 49})
        self.assertTrue(all(c["action"] == "reuse" for c in self.result["cases"] if "A" in c["groups"]))
        self.assertEqual(len({plan.physical_key(c) for c in self.result["cases"]}), 85)
        self.assertEqual(len({c["id"] for c in self.result["cases"]}), 85)
        self.assertEqual(len(self.result["reference_groups"]), 4)

    def test_sites_precision_and_cpu_contract(self):
        required = {"id", "groups", "n", "dim", "dis_type", "d", "J", "delta", "seed", "t_val",
                    "cutoff", "h_rtol", "h_atol", "o_rtol", "o_atol", "sites", "physical_cores",
                    "until_converged", "stop_at_cutoff", "extension_step", "grid", "return_operators", "depends_on"}
        for case in self.result["cases"]:
            self.assertLessEqual(required, set(case))
            self.assertEqual(case["physical_cores"], 64)
            self.assertEqual(case["dim"], 2)
            self.assertEqual(case["sites"], list(range(case["n"] if case["n"] <= 16 else 10)))
            self.assertEqual(case["grid"]["points"], 10000)
            self.assertTrue(case["grid"]["initial_zero"])

    def test_c_unlimited_complete_axes_and_last(self):
        cases = [case for case in self.result["cases"] if "C" in case["groups"]]
        expected = {(n, d, s) for n in (4, 9) for d in (1, 4, 8) for s in (17, 42, 2026)}
        expected |= {(n, d, 42) for n in (16, 25) for d in (4, 8)} | {(16, 1, 42)}
        self.assertEqual({(c["n"], c["d"], c["seed"]) for c in cases}, expected)
        self.assertTrue(all(c["until_converged"] and c["stop_at_cutoff"] for c in cases))
        self.assertTrue(all(c.get(k) is None for c in cases for k in ("max_steps", "max_flow_time", "wall_timeout_s")))
        self.assertTrue(all(self.result["defaults"][k] is None for k in ("max_steps", "max_flow_time", "wall_timeout_s")))
        execution = [c for c in self.result["cases"] if c["action"] == "run"]
        first_c = next(i for i, c in enumerate(execution) if "C" in c["groups"])
        self.assertTrue(all("C" in c["groups"] for c in execution[first_c:]))
        self.assertEqual(execution[-1]["id"], "C_random_n16_d1_seed42")

    def test_d_one_factor_sweeps_dedup_shared_point(self):
        for n in (4, 9):
            for disorder in ("linear", "random"):
                cases = [c for c in self.result["cases"] if "D" in c["groups"] and c["n"] == n and c["dis_type"] == disorder]
                self.assertEqual(len(cases), 8)
                pairs = {(c["delta"], c["t_val"]) for c in cases}
                self.assertEqual(pairs, {(d, 10) for d in (0, .05, .1, .2)} | {(.1, t) for t in (0, .1, 1, 5, 10)})
                self.assertEqual(sum(c["action"] == "reuse" for c in cases), 1)

    def test_e_saved_operators_common_endpoint_and_independent_cutoff(self):
        by_id = {c["id"]: c for c in self.result["cases"]}
        for group in self.result["reference_groups"]:
            base = by_id[group["base_case_id"]]
            self.assertTrue(base["return_operators"])
            self.assertEqual(base["action"], "run")
            self.assertEqual(base["depends_on"], [])
            self.assertEqual(len(group["variations"]), 6)
            self.assertEqual(base["comparison_kind"], "base")
            for item in group["variations"]:
                case = by_id[item["case_id"]]
                self.assertTrue(case["return_operators"])
                self.assertFalse(case["until_converged"])
                if item["comparison_kind"] in ("grid", "tolerance"):
                    self.assertEqual(case["depends_on"], [base["id"]])
                    self.assertEqual(case["grid"]["anchor_case_id"], base["id"])
                    self.assertFalse(case["stop_at_cutoff"])
                else:
                    self.assertEqual(item["comparison_kind"], "cutoff")
                    self.assertEqual(case["depends_on"], [])
                    self.assertIsNone(case["grid"]["anchor_case_id"])
                    self.assertTrue(case["stop_at_cutoff"])
                    self.assertEqual(case["grid"]["refinement"], 0)
            refinement = [by_id[x["case_id"]]["grid"]["refinement"] for x in group["variations"] if x["comparison_kind"] == "grid"]
            self.assertEqual(refinement, [1, 2])

    def test_complete_identity_does_not_merge_protocol_or_outputs(self):
        original = self.result["cases"][0]
        for key, value in (("seed", 17), ("J", 2), ("delta", .2), ("sites", [0]),
                           ("until_converged", True), ("return_operators", True), ("o_rtol", 1e-4)):
            changed = copy.deepcopy(original)
            changed[key] = value
            self.assertNotEqual(plan.physical_key(original), plan.physical_key(changed), key)

    def test_missing_history_does_not_schedule_a_rerun(self):
        with self.assertRaisesRegex(ValueError, "No verified historical evidence for A_linear_n4"):
            plan.build_plan(self.root)

    def test_invalid_protocol_fails_before_history_lookup(self):
        for change in ({"defaults": {"physical_cores": 32}},
                       {"C": {"max_steps": 10000}}, {"C": {"max_flow_time": 1000}},
                       {"C": {"wall_timeout_s": 10}}, {"C": {"until_converged": False}},
                       {"enabled_groups": ["A", "B", "C"]},
                       {"E": {"return_operators": False}}):
            with self.assertRaises(ValueError):
                plan.build_plan(self.root, change)

    def test_json_safe_deterministic_and_does_not_mutate_config(self):
        config = plan.load_config()
        before = copy.deepcopy(config)
        with patch.object(plan, "_historical", side_effect=fake_evidence):
            other = plan.build_plan(self.root, config)
        self.assertEqual(config, before)
        self.assertEqual(other, self.result)
        self.assertEqual(json.loads(json.dumps(self.result)), self.result)


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.run = self.root / "historical_run"
        self.run.mkdir()
        self.config = plan.load_config()
        self.case = plan._case(self.config, "C_random_n4_d1_seed42", "C", 4, "random", 1, until_converged=True)
        old_config = {k: self.case[k] for k in plan.PHYSICAL_FIELDS if k != "n"}
        old_config.update({"schema_version": 1, "grid": self.config["defaults"]["grid"],
                           "optimizations": self.config["defaults"]["optimizations"]})
        self.result = {"status": "complete", "converged": True, "stop_reason": "h2_cutoff",
                       "n": 4, "sites": list(range(4)), "t_val": 10., "h2_cutoff": .001,
                       "H2_offdiag_max": .0009, "density": [.1, .9, .1, .9],
                       "flow_time_reached": 2., "steps_evolved": 2,
                       "arrays_file": "final_arrays.npz", "identity": {"n": 4, "config": old_config},
                       "numerical": {"backend": "jax_cpu", "h_dtype": "float32",
                                     "operator_h_mode": "fixed_left_endpoint", "normal_ordering": False,
                                     **{k: self.case[k] for k in ("h_rtol", "h_atol", "o_rtol", "o_atol")}}}
        self.write_result()
        npz_file(self.run / "inputs.npz", {"H2": ((4, 4), "<f4"), "H4": ((4,) * 4, "<f4"), "dl_list": ((10000,), "<f8")})
        npz_file(self.run / "final_arrays.npz", {"H0_diag": ((4, 4), "<f4"), "Hint_diag": ((4,) * 4, "<f4"), "dl_list": ((3,), "<f8")})
        (self.run / "environment.json").write_text('{"test": true}')
        self.source = self.root / "sources/code/core"
        self.source.mkdir(parents=True)
        (self.source / "cpu_baseline.py").write_text("# old source\n")
        current = self.root / "code/core"
        current.mkdir(parents=True)
        (current / "cpu_baseline.py").write_text("# new source\n")

    def write_result(self):
        (self.run / "result.json").write_text(json.dumps(self.result), encoding="utf-8")

    def audit(self):
        return plan.audit_historical_result(self.root, self.run / "result.json", self.case,
                                            self.root / "sources", ["code/core/cpu_baseline.py"])

    def test_audit_prefix_provenance_relative_paths_and_hash_verification(self):
        evidence = self.audit()
        self.assertTrue(evidence["audit"]["unlimited_prefix_compatible"])
        self.assertEqual(evidence["compatibility"], "historical_result_not_current_version_rerun")
        self.assertEqual(evidence["audit"]["source_comparison"]["code/core/cpu_baseline.py"], "different")
        self.assertTrue(evidence["provenance_limitations"])
        self.assertEqual(plan.verify_evidence(self.root, evidence), [])
        for artifact in evidence["artifacts"]:
            self.assertFalse(Path(artifact["path"]).is_absolute())
            self.assertEqual(len(artifact["sha256"]), 64)
        (self.run / "environment.json").write_text('{"test": false}')
        self.assertIn("changed: historical_run/environment.json", plan.verify_evidence(self.root, evidence))

    def test_metadata_completion_and_identity_must_match(self):
        original = copy.deepcopy(self.result)
        mutations = [("status", "failed"), ("converged", False), ("sites", [0]),
                     ("H2_offdiag_max", .1), ("density", [float("nan"), .9, .1, .9]),
                     ("flow_time_reached", 1000)]
        for key, value in mutations:
            self.result = copy.deepcopy(original)
            self.result[key] = value
            self.write_result()
            with self.assertRaises(ValueError, msg=key):
                self.audit()
        self.result = copy.deepcopy(original)
        self.result["identity"]["config"]["delta"] = .2
        self.write_result()
        with self.assertRaisesRegex(ValueError, "delta mismatch"):
            self.audit()

    def test_full_operators_cannot_reuse_density_only_history(self):
        self.case["return_operators"] = True
        with self.assertRaisesRegex(ValueError, "cannot supply E full operators"):
            self.audit()

    def test_missing_corrupt_or_wrong_shape_arrays_rejected(self):
        path = self.run / "inputs.npz"
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.audit()
        path.write_bytes(b"broken archive")
        with self.assertRaises(zipfile.BadZipFile):
            self.audit()
        npz_file(path, {"H2": ((2, 2), "<f4"), "H4": ((4,) * 4, "<f4"), "dl_list": ((10000,), "<f8")})
        with self.assertRaisesRegex(ValueError, "Wrong shape"):
            self.audit()

    def test_hash_manifest_cannot_escape_project(self):
        evidence = self.audit()
        evidence["artifacts"][0]["path"] = "../../outside/result.json"
        self.assertTrue(any(x.startswith("invalid:") for x in plan.verify_evidence(self.root, evidence)))

    def test_valid_zip_with_truncated_npy_payload_rejected(self):
        path = self.run / "inputs.npz"
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data[:-4] if name == "H2.npy" else data)
        with self.assertRaisesRegex(ValueError, "Truncated/oversized"):
            self.audit()


if __name__ == "__main__":
    unittest.main()

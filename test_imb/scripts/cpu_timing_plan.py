#!/usr/bin/env python3
"""Validate the timing design and audit legacy stage subsets; never run a solver.

Planning and legacy-input auditing use only the standard library. Artifact paths
are relative to project_root and hashes cover the actual packaged files.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

from cpu_paper_plan import audit_historical_result, sha256_file


PROTOCOL_ID = "cpu_timing_sample2_nan_zero_v1"
SCHEMA = "executable_cpu_timing_v1"
DEFAULT_DESIGN = "test_imb/configs/cpu_timing_sample2_20261110.json"


def expected_sites(n):
    """n=4 keeps its four sites; every larger scale samples sites 0 and 1."""
    return list(range(4)) if n == 4 else [0, 1]
SCALES = (4, 9, 16, 25, 36, 49)
LAYOUTS = ("linear", "curved", "QPgolden", "random")
BUDGET = {"setup_s": 86400, "compute_s": 1080000, "report_s": 43200,
          "compute_deadline_offset_s": 1166400, "campaign_total_s": 1209600}
SOURCE_FILES = (
    "code/core/cpu_baseline.py", "code/core/dynamics_exact.py",
    "code/core/diag_routines/spinless_fermion copy.py", "code/core/contract.py",
    "code/models/models.py", "test_imb/scripts/run_cpu_baseline.py",
)
# These are the archived finite-guard implementation whose [0,t][-1] physical
# evolution and serial fixed-H site timings were reviewed, not current code.
LEGACY_CORE_HASHES = {
    "code/core/cpu_baseline.py": "bdbaa2f94155a953ef443d1924a1223c768be4ff5f5844a538270425ff4cbaf2",
    "code/core/dynamics_exact.py": "5f1f82d8278997aed3c14b2b766371154719309982cef40c9034afeee459595a",
}


def _read(path):
    return json.loads(Path(path).read_text())


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(root, path):
    path = Path(path)
    path = (path if path.is_absolute() else root / path).resolve()
    path.relative_to(root.resolve())  # also rejects escaping symlinks
    return path


def _artifact(root, path, kind):
    path = _path(root, path)
    return {"path": path.relative_to(root).as_posix(), "kind": kind,
            "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _group_hash(key):
    raw = json.dumps(key, sort_keys=True, separators=(",", ":")).encode()
    return "cpu_pg_" + hashlib.sha256(raw).hexdigest()[:16]


def validate_design(design):
    """Reject scope/protocol drift before turning this specific design executable."""
    d = design
    _require(d.get("revision") == 7 and d.get("design_schema_version") == 7,
             "Expected revision/schema 7 timing design")
    _require(d.get("protocol_id") == PROTOCOL_ID and d.get("status") == "design_only",
             "Unexpected timing protocol or design state")
    _require(d["execution_contract"].get("executable") is False,
             "Input must be the non-executable design, not an execution manifest")
    defaults = d["defaults"]
    fixed = {"dim": 2, "d": 1.0, "J": 1.0, "delta": .1, "t": 10.0,
             "h_dtype": "float32", "forward_operator_dtype": "float32",
             "time_evolution_dtype": "complex64", "reverse_operator_dtype": "complex64",
             "h_rtol": 1e-6, "h_atol": 1e-6, "o_rtol": 1e-6, "o_atol": 1e-6,
             "cutoff": 1e-3, "boundary": "existing_2d_open_boundary"}
    for key, value in fixed.items():
        _require(defaults.get(key) == value, "Unexpected default: " + key)
    _require(defaults["initial_state"] == "CDW: even flattened site indices occupied, odd indices empty"
             and defaults["indexing"] == "row-major: i=row*L+col, row,col in 0..L-1"
             and defaults["imbalance_normalization"] == "2/n; odd-n initial imbalance is (n+1)/n",
             "Unexpected initial state or geometry")
    cpu = defaults["cpu"]
    _require(cpu["physical_cores"] == 64 and cpu["backend"] == "jax_cpu"
             and cpu["solver"] == "jax_odeint_dopri5"
             and cpu["operator_h_mode"] == "fixed_left_endpoint"
             and cpu["site_execution"] == "serial"
             and not any(cpu["optimizations"].values()), "Unexpected CPU method")
    for key, value in {"points": 10000, "initial_zero": True,
                       "log10_min": -3., "log10_max": 3., "host_dtype": "float64"}.items():
        _require(defaults["grid"].get(key) == value, "Unexpected grid: " + key)
    convergence = defaults["convergence"]
    _require(convergence["until_converged"] is True
             and convergence["extension_step"] == .1
             and convergence["max_steps"] is None
             and convergence["max_flow_time"] is None
             and convergence["wall_timeout_policy"] == "inherit_group_remaining_budget",
             "Unexpected convergence/budget policy")
    workload = defaults["workload"]
    _require(workload["policy_id"] == "cpu_timing_first_min_n_2_sites"
             and workload["maximum_requested_site_count"] == 2
             and workload["site_selection"] == "list(range(min(n,2)))"
             and workload["n_eq_4"] == {"sites_scope": "full_sites", "sites": [0, 1, 2, 3]}
             and workload["n_ge_9"] == {"sites_scope": "sample2", "sites": [0, 1]},
             "Unexpected workload policy")
    nan = d["nan_policy"]
    _require(nan["policy_id"] == "returned_endpoint_nan_zero_v1" and nan["enabled"] is True
             and nan["rhs_internal_modification_allowed"] is False
             and nan["adaptive_solver_internal_repair_allowed"] is False
             and nan["retry_on_nan_or_exception"] is False, "Unexpected NaN policy")
    _require(set(nan["allowed_repair_phases"]) == {
        "hamiltonian_endpoint", "operator_forward_endpoint", "physical_time_output",
        "operator_backward_endpoint", "density_scalar"}, "Unexpected NaN repair phases")
    _require(d["result_contract"]["numerical_validation"] == "not_run_by_design"
             and d["future_gpu"]["blocks_current_cpu_execution"] is False,
             "Timing-only execution must not depend on accuracy/GPU validation")
    budget = d["budget_contract"]
    _require(budget["campaign_start_at"] is None and budget["campaign_total_s"] == BUDGET["campaign_total_s"]
             and budget["combined_group_budget_s"] == BUDGET["compute_s"]
             and budget["new_execution_group_budget_s"] == 360000
             and budget["unused_budget_transfer_allowed"] is False,
             "Unexpected campaign budget")
    for phase, seconds in (("setup", 86400), ("compute", 1080000), ("report", 43200)):
        _require(budget["phase_allocations"][phase]["budget_s"] == seconds,
                 "Unexpected phase budget: " + phase)
    _require(budget["phase_allocations"]["compute"]["deadline_offset_s"] == 1166400,
             "Unexpected compute deadline")
    cases = d["cases"]
    _require(len(cases) == 24 and len({c["case_id"] for c in cases}) == 24,
             "Expected 24 unique cases")
    _require({(c["layout"], c["n"]) for c in cases} ==
             {(layout, n) for layout in LAYOUTS for n in SCALES}, "Incomplete matrix")
    by_id = {c["case_id"]: c for c in cases}
    for c in cases:
        n, layout = c["n"], c["layout"]
        _require(c["protocol_id"] == PROTOCOL_ID and c["L"] ** 2 == n
                 and c["sites"] == expected_sites(n) and c["site_count"] == len(expected_sites(n))
                 and c["sites_scope"] == ("full_sites" if n == 4 else "sample2")
                 and c["repeats"] == 1 and c["optional"] is False, "Invalid scope: " + c["case_id"])
        for key in ("dim", "d", "J", "delta", "t"):
            _require(c[key] == fixed[key], "Unexpected case parameter: " + key)
        _require(c["backend"] == "jax_cpu" and c["implementation"] == "original_fixed_left_endpoint_serial",
                 "Unexpected implementation")
        _require(c["seed"] == (42 if layout == "random" else None), "Unexpected seed")
        _require(c["new_run_allowed"] == (layout != "linear"), "Linear must be reuse-only")
        if layout == "curved":
            _require(c["curvature_ratio"] == .5 and math.isclose(c["x"], .5*n*n/(n-1), rel_tol=1e-12),
                     "Invalid curved parameterization")
        else:
            _require(c["curvature_ratio"] is None and c["x"] == (0.0 if layout == "linear" else None),
                     "Unexpected curvature parameters")
        if layout == "QPgolden":
            _require(c["phase_id"] == "q0" and c["phase_row"] == 0 and c["phase_col"] == 0,
                     "QP phases must be explicit q0")
        else:
            _require(c["phase_id"] is None and c["phase_row"] is None and c["phase_col"] is None,
                     "Unused phases must be null")
    groups = d["parameter_groups"]
    _require(len(groups) == 4 and [g["layout"] for g in groups] == list(LAYOUTS),
             "Unexpected group order")
    ownership = []
    for order, g in enumerate(groups, 1):
        ids = g["ordered_case_ids"]
        _require(g["group_order"] == order and g["n_values"] == list(SCALES)
                 and len(ids) == 6 and all(cid in by_id for cid in ids), "Invalid group ladder")
        _require(g["group_id"] == _group_hash(g["key"]), "Group key hash mismatch")
        _require(g["key"]["protocol_id"] == PROTOCOL_ID
                 and g["key"]["workload_policy"] == defaults["workload"]
                 and g["key"]["convergence"] == convergence, "Group protocol mismatch")
        key = g["key"]
        _require(key["backend"] == "jax_cpu" and key["implementation"] == "original_fixed_left_endpoint_serial"
                 and key["dim"] == 2 and key["solver"] == "jax_odeint_dopri5"
                 and key["operator_h_mode"] == "fixed_left_endpoint"
                 and key["cpu_physical_cores"] == 64 and not any(key["cpu_optimizations"].values()),
                 "Group method mismatch")
        _require(key["physical_parameters"] == {"J": 1., "delta": .1, "t": 10.},
                 "Group physical parameters mismatch")
        for field in ("h_dtype", "forward_operator_dtype", "time_evolution_dtype", "reverse_operator_dtype"):
            _require(key["precision"][field] == defaults[field], "Group precision mismatch")
        potential = key["potential"]
        _require(potential["layout"] == g["layout"] and potential["d"] == 1.
                 and potential["W"] is None
                 and potential["seed"] == (42 if g["layout"] == "random" else None)
                 and potential["curvature_ratio"] == (.5 if g["layout"] == "curved" else None)
                 and potential["phase_row"] == (0. if g["layout"] == "QPgolden" else None)
                 and potential["phase_col"] == (0. if g["layout"] == "QPgolden" else None),
                 "Group potential identity mismatch")
        _require(g["budget"]["new_execution_budget_s"] == (0 if order == 1 else 360000),
                 "Invalid group budget")
        for index, cid in enumerate(ids):
            c = by_id[cid]
            _require(c["n"] == SCALES[index] and c["layout"] == g["layout"]
                     and c["parameter_group_id"] == g["group_id"] and c["group_order"] == order
                     and c["scale_order"] == index + 1, "Invalid group membership")
            previous = ids[index-1] if index else None
            _require(c["previous_scale_case_id"] == previous
                     and c["execution_dependency_case_ids"] == ([previous] if previous else []),
                     "Invalid scale dependency")
        ownership.extend(ids)
    _require(len(set(ownership)) == 24, "Cases must have exactly one group")


def normalize_case(case, defaults):
    """Return the flat worker/controller case, without running or importing NumPy."""
    c = {k: copy.deepcopy(case[k]) for k in (
        "n", "L", "dim", "d", "J", "delta", "seed", "curvature_ratio", "x",
        "phase_id", "phase_row", "phase_col", "sites", "sites_scope",
        "parameter_group_id", "group_order", "scale_order", "new_run_allowed")}
    c.update({"id": case["case_id"], "case_id": case["case_id"], "protocol_id": PROTOCOL_ID,
              "dis_type": case["layout"], "t_val": case["t"], "action": "run",
              "groups": [case["parameter_group_id"]],
              "depends_on": list(case["execution_dependency_case_ids"]),
              "nan_policy": "zero", "diagnostics_policy": "timing",
              "until_converged": True, "stop_at_cutoff": True, "extension_step": .1,
              "return_operators": False, "physical_cores": 64,
              "numerical_validation": "not_run_by_design", "backend": "jax_cpu",
              "implementation": "original_fixed_left_endpoint_serial",
              "grid": {k: defaults["grid"][k] for k in
                       ("points", "initial_zero", "log10_min", "log10_max")}})
    c["grid"].update({"refinement": 0, "anchor_case_id": None})
    for key in ("cutoff", "h_rtol", "h_atol", "o_rtol", "o_atol"):
        c[key] = defaults[key]
    return c


def _npy_payload(path, member):
    with zipfile.ZipFile(path) as archive, archive.open(member + ".npy") as stream:
        _require(stream.read(6) == b"\x93NUMPY", "Invalid NPY magic")
        version = tuple(stream.read(2))
        _require(version in ((1, 0), (2, 0), (3, 0)), "Unsupported NPY version")
        size = struct.unpack("<H" if version == (1, 0) else "<I",
                             stream.read(2 if version == (1, 0) else 4))[0]
        _require(size <= 65536, "Oversized NPY header")
        header = ast.literal_eval(stream.read(size).decode("utf-8"))
        payload = stream.read()
    _require(header["fortran_order"] is False, "Only C-order saved inputs are accepted")
    return header, payload


def _legacy_uniform(seed, count, width):
    """NumPy RandomState's scalar uint32 MT19937 seed and 53-bit uniform draws."""
    state = [seed]
    for i in range(1, 624):
        state.append((1812433253 * (state[-1] ^ (state[-1] >> 30)) + i) & 0xffffffff)
    position = 624

    def uint32():
        nonlocal position
        if position == 624:
            for i in range(624):
                y = (state[i] & 0x80000000) | (state[(i+1) % 624] & 0x7fffffff)
                state[i] = state[(i+397) % 624] ^ (y >> 1) ^ (0x9908b0df if y & 1 else 0)
            position = 0
        y = state[position]
        position += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9d2c5680
        y ^= (y << 15) & 0xefc60000
        return y ^ (y >> 18)

    return [-width + 2*width * ((uint32() >> 5)*67108864.0 + (uint32() >> 6))/9007199254740992.0
            for _ in range(count)]


def _audit_actual_inputs(inputs_path, case):
    """Compare actual H2/H4 bytes to model construction, not just their headers."""
    n, length = case["n"], math.isqrt(case["n"])
    _require(case["dis_type"] in ("linear", "random"), "No legacy source for this potential")
    onsite = ([i * case["d"] for i in range(n)] if case["dis_type"] == "linear"
              else _legacy_uniform(case["seed"], n, case["d"]))
    h2, h4 = bytearray(n*n*4), bytearray(n**4*4)
    for i, value in enumerate(onsite):
        struct.pack_into("<f", h2, (i*n+i)*4, value)
        neighbors = ([i+1] if i % length + 1 < length else []) + ([i+length] if i+length < n else [])
        for j in neighbors:
            for a, b in ((i, j), (j, i)):
                struct.pack_into("<f", h2, (a*n+b)*4, case["J"])
                struct.pack_into("<f", h4, (((a*n+a)*n+b)*n+b)*4, case["delta"]/2)
    hashes = {}
    for name, expected, shape in (("H2", h2, (n, n)), ("H4", h4, (n,)*4)):
        header, payload = _npy_payload(inputs_path, name)
        _require(header["descr"] == "<f4" and tuple(header["shape"]) == shape,
                 "Legacy input dtype/shape mismatch: " + name)
        _require(payload == expected, "Legacy input coefficients mismatch: " + name)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    header, payload = _npy_payload(inputs_path, "dl_list")
    grid = case["grid"]
    _require(header["descr"] == "<f8" and tuple(header["shape"]) == (grid["points"],)
             and len(payload) == grid["points"]*8, "Invalid saved grid")
    previous = -1.
    for index, (value,) in enumerate(struct.iter_unpack("<d", payload)):
        expected = 0. if index == 0 else 10. ** (grid["log10_min"] +
            (grid["log10_max"]-grid["log10_min"])*(index-1)/(grid["points"]-2))
        _require(math.isfinite(value) and value > previous
                 and math.isclose(value, expected, rel_tol=1e-12, abs_tol=0.),
                 "Saved grid differs from declared G0 construction")
        previous = value
    hashes["dl_list"] = hashlib.sha256(payload).hexdigest()
    return hashes


def _source_locations(result_path, disorder):
    run_root = result_path.parents[3]
    source_root = (run_root if disorder == "linear" else
                   run_root.parent / "ppi_random_baseline_20261025") / "sources"
    return source_root, result_path.parents[2] / "manifest.json"


def audit_stage_subset(project_root, result_path, case, source_root=None, manifest_path=None):
    """Strict source/input audit and selected-stage extraction for one old result."""
    root = Path(project_root).resolve()
    result_path = _path(root, result_path)
    result = _read(result_path)
    source_default, manifest_default = _source_locations(result_path, case["dis_type"])
    source_root = _path(root, source_root or source_default)
    manifest_path = _path(root, manifest_path or manifest_default)
    manifest = _read(manifest_path)
    source_paths = {}
    for name in SOURCE_FILES:
        expected_hash = manifest.get("source_hashes", {}).get(name)
        # The first linear round archived its original control scripts before
        # replacing the live source tree with a five-hour scheduling policy.
        # Select only a saved file whose bytes match that round's manifest.
        choices = [source_root / name,
                   result_path.parents[3] / "control_before_5h" / name]
        source = next((p for p in choices if p.is_file()
                       and sha256_file(p) == expected_hash), None)
        _require(source is not None, "Historical source/manifest hash mismatch: " + name)
        source_paths[name] = _path(root, source)
        actual = sha256_file(source)
        if name in LEGACY_CORE_HASHES:
            _require(actual == LEGACY_CORE_HASHES[name], "Unreviewed legacy numerical source: " + name)
    old_config = result.get("identity", {}).get("config", {})
    original_sites = result.get("sites", [])
    _require(original_sites == list(range(len(original_sites)))
             and original_sites[:len(case["sites"])] == case["sites"],
             "Requested sites are not the saved serial prefix")
    expected = copy.deepcopy(case)
    expected["sites"] = original_sites
    # Linear seed is unused by build_model. Preserve the actual historical seed
    # only for the old audit's strict config comparison; it is not a new RNG input.
    if case["dis_type"] == "linear":
        expected["seed"] = old_config.get("seed")
        _require(type(expected["seed"]) is int and 0 <= expected["seed"] < 2**32,
                 "Invalid legacy seed metadata")
    direct_sources = [name for name in SOURCE_FILES if source_paths[name] == source_root / name]
    evidence = audit_historical_result(root, result_path, expected, source_root, direct_sources)
    for name in SOURCE_FILES:
        if name not in direct_sources:
            artifact = _artifact(root, source_paths[name], "source")
            artifact["source_relative_path"] = name
            evidence["artifacts"].append(artifact)
            evidence["audit"]["source_hashes"][name] = artifact["sha256"]
    numerical = result["numerical"]
    for field, value in {"solver": "jax_odeint_dopri5", "contractions": "einsum",
                         "forward_operator_dtype": "float32", "backward_operator_dtype": "complex64",
                         "host_grid_dtype": "float64", "ode_time_dtype": "float32",
                         "jax_x64_enabled": False, "includes_first_compilation": True}.items():
        _require(numerical.get(field) == value, "Historical numerical mismatch: " + field)
    environment_path = result_path.parent / "environment.json"
    environment = _read(environment_path)
    _require(len(environment.get("affinity", [])) == 64
             and environment.get("environment", {}).get("JAX_PLATFORMS") == "cpu",
             "Historical CPU environment mismatch")
    actual_hashes = _audit_actual_inputs(result_path.parent / "inputs.npz", expected)
    timing = result["timing"]
    site_timings = timing.get("sites", [])
    _require([s.get("site") for s in site_timings] == original_sites,
             "Historical site timings do not cover the saved serial scope")
    h_s = timing.get("hamiltonian_s")
    _require(type(h_s) in (int, float) and math.isfinite(h_s) and h_s >= 0, "Invalid H timing")
    phases = ("operator_forward_s", "physical_time_s", "operator_backward_s", "observable_s")
    for s in site_timings:
        _require(all(type(s.get(k)) in (int, float) and math.isfinite(s[k]) and s[k] >= 0
                     for k in (*phases, "total_s")), "Incomplete/nonfinite site timing")
        _require(s["total_s"] + 1e-6 >= sum(s[k] for k in phases), "Site total omits recorded phases")
    selected = copy.deepcopy(site_timings[:len(case["sites"])])
    artifacts = list(evidence["artifacts"])
    artifacts.append(_artifact(root, manifest_path, "historical_manifest"))
    return {
        "id": case["id"], "case_id": case["id"], "protocol_id": PROTOCOL_ID,
        "status": "historical_stage_subset_verified", "timing_kind": "historical_stage_subset",
        "derived_timing": True, "n": case["n"], "sites": list(case["sites"]),
        "requested_sites": list(case["sites"]), "completed_sites": list(case["sites"]),
        "sites_scope": case["sites_scope"], "H_s": h_s, "site_timings": selected,
        "stage_sum_s": h_s + sum(s["total_s"] for s in selected),
        "solver_wall_s": None, "worker_wall_s": None, "peak_rss_bytes": None,
        "current_protocol_measured": False, "includes_new_nan_policy_cost": False,
        "stop_criterion_met": True, "original_h_converged": True,
        "numerical_validation": "not_run_by_design", "nan_count_total": None,
        "h_was_repaired": False, "nfe": None,
        "flow_time_reached": result["flow_time_reached"],
        "actual_H_outer_intervals": result["steps_evolved"],
        "source_original_sites": original_sites,
        "source_result": result_path.relative_to(root).as_posix(),
        "source_protocol_id": None, "artifacts": artifacts,
        "audit": {**evidence["audit"], "actual_input_payload_sha256": actual_hashes,
                  "source_manifest_verified": True, "site_prefix_verified": True,
                  "source_artifact_paths": {name: path.relative_to(root).as_posix()
                                            for name, path in source_paths.items()},
                  "kind": "historical_stage_subset", "current_protocol_exact_reuse": False,
                  "linear_unused_seed_normalized": case["dis_type"] == "linear"},
        "limitations": ["Derived H plus selected complete site totals, not a fresh protocol wall measurement.",
                        "Old whole-run wall time and RSS are not two-site measurements.",
                        "New NaN-handling overhead and costs of a repaired path are not measured here."],
    }


def _candidate_paths(root, case, declared):
    """A backup may supply omitted arrays only for the identical result file."""
    declared = _path(root, declared)
    anchor_hash = sha256_file(declared) if declared.is_file() else None
    yield declared
    n, length = case["n"], case["L"]
    if case["dis_type"] == "linear":
        name = "ppi_cpu_baseline_20261020_now" if n <= 16 else "ppi_cpu_baseline_20261021_10sites"
        tail = f"results/L{length}_n{n}/" + ("run1_full" if n <= 16 else "run1_site_count")
    else:
        name = "ppi_random_baseline_20261025" if n == 4 else "ppi_random_baseline_resume_20261025"
        tail = f"cpu_full/L{length}_n{n}/run1_full"
    # If the declared result is absent, there is no verified identity bridge to
    # another copy. Report an unresolved history gap instead of picking a run.
    if anchor_hash is not None:
        for backup in sorted(root.glob("backups/lab_experiments_*/server/root"), reverse=True):
            path = backup / name / tail / "result.json"
            if path.is_file() and sha256_file(path) == anchor_hash:
                yield path


def build_plan(project_root, design_path=None):
    root = Path(project_root).resolve()
    design_path = _path(root, design_path or DEFAULT_DESIGN)
    design = _read(design_path)
    validate_design(design)
    cases, history, artifacts = [], {}, [_artifact(root, design_path, "timing_design")]
    for source_case in design["cases"]:
        case = normalize_case(source_case, design["defaults"])
        declared = source_case.get("historical_candidate_result")
        if declared:
            errors = []
            for candidate in _candidate_paths(root, case, declared):
                try:
                    record = audit_stage_subset(root, candidate, case)
                except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, struct.error) as exc:
                    errors.append(f"{candidate.relative_to(root)}: {exc}")
                    continue
                history[case["id"]] = record
                declared_path = _path(root, declared)
                record["audit"]["declared_source_result_path"] = declared_path.relative_to(root).as_posix()
                record["audit"]["declared_source_result_sha256"] = sha256_file(declared_path)
                if declared_path != candidate.resolve():
                    record["artifacts"].append(_artifact(root, declared_path, "declared_historical_result"))
                artifacts.extend(record["artifacts"])
                case["action"] = "historical_stage_subset_verified"
                case["history_result_id"] = case["id"]
                break
            else:
                case["action"] = "history_resolution_needed"
                case["history_audit_errors"] = errors
        elif not case["new_run_allowed"]:
            case["action"] = "history_resolution_needed"
            case["history_audit_errors"] = ["Reuse-only linear has no declared historical result"]
        cases.append(case)
    unique_artifacts = {}
    for artifact in artifacts:
        previous = unique_artifacts.setdefault(artifact["path"], artifact)
        _require(previous["sha256"] == artifact["sha256"], "Artifact changed during audit")
    groups = [{"group_id": g["group_id"], "group_order": g["group_order"],
               "layout": g["layout"], "ordered_case_ids": list(g["ordered_case_ids"]),
               "budget_s": g["budget"]["new_execution_budget_s"],
               "reuse_only": g["layout"] == "linear"} for g in design["parameter_groups"]]
    return {"schema": SCHEMA, "schema_version": 1, "protocol_id": PROTOCOL_ID,
            "executable": True, "execution_started": False,
            "design_path": design_path.relative_to(root).as_posix(),
            "design_sha256": sha256_file(design_path), "cases": cases,
            "parameter_groups": groups, "history_results": history,
            "artifacts": sorted(unique_artifacts.values(), key=lambda a: a["path"]),
            "budget": dict(BUDGET), "budget_contract": copy.deepcopy(design["budget_contract"]),
            "nan_policy_contract": copy.deepcopy(design["nan_policy"]),
            "result_contract": copy.deepcopy(design["result_contract"]),
            "resource_policy": copy.deepcopy(design["defaults"]["resource_policy"]),
            "counts": {"targets": 24, "history_verified": len(history),
                       "run_candidates": sum(c["action"] == "run" for c in cases),
                       "history_resolution_needed": sum(c["action"] == "history_resolution_needed" for c in cases)},
            "actual_new_run_count": None,
            "limitations": ["Plan construction and historical subset auditing do not launch workers.",
                            "Historical derived timing is not a current-protocol wall or memory measurement."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--design", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    value = json.dumps(build_plan(args.project_root, args.design), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(value)
    else:
        print(value, end="")


if __name__ == "__main__":
    main()

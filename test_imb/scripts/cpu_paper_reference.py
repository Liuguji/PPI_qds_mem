"""Independent small-system references and diagnostics for the CPU paper suite.

Only NumPy and the existing standalone ED validator are used. Importing this
module neither imports the CPU solver nor initializes a GPU. Thresholds below
are explicitly diagnostic targets, not bounds on the flow approximation.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import math
from pathlib import Path
import traceback

import numpy as np


PHYSICAL_ATOL = 1e-3
PHYSICAL_RTOL = 1e-3
MECHANISM_ATOL = 5e-4
MECHANISM_RTOL = 5e-4


@lru_cache(maxsize=1)
def _ed_module():
    path = (Path(__file__).resolve().parents[2] / "test_memory_pipeline" /
            "scripts" / "validate_random_full_experiment.py")
    spec = importlib.util.spec_from_file_location("cpu_paper_independent_ed", path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load independent ED validator: " + str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_self_tests():
    """Check ED signs, the two half-bond convention and free-particle dynamics."""
    return json_safe(_ed_module().ed_self_tests())


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _norm(value):
    magnitude = np.abs(value)
    scale = float(np.max(magnitude, initial=0.0))
    if scale == 0:
        return 0.0
    return scale * float(np.sqrt(np.sum((magnitude / scale) ** 2)))


def compare_arrays(actual, expected, *, atol, rtol):
    """Report absolute, RMS, scaled and Frobenius errors without raising on fail."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    dtype = np.complex128 if (np.iscomplexobj(actual) or np.iscomplexobj(expected)) else np.float64
    actual, expected = actual.astype(dtype), expected.astype(dtype)
    finite = bool(np.isfinite(actual).all() and np.isfinite(expected).all())
    report = dict(actual_shape=list(actual.shape), expected_shape=list(expected.shape),
                  finite=finite, atol=float(atol), rtol=float(rtol), passed=False,
                  max_abs_error=None, rms_error=None, max_scaled_error=None,
                  relative_fro_error=None, reference_fro_norm=None)
    if actual.shape != expected.shape or not finite:
        return report
    difference = np.abs(actual - expected)
    scale = atol + rtol * np.abs(expected)
    scaled = np.divide(difference, scale, out=np.full_like(difference, np.inf), where=scale > 0)
    scaled = np.where((scale == 0) & (difference == 0), 0.0, scaled)
    norm = _norm(expected)
    delta_norm = _norm(difference)
    report.update(max_abs_error=float(np.max(difference, initial=0.0)),
                  rms_error=delta_norm / math.sqrt(difference.size) if difference.size else 0.0,
                  max_scaled_error=float(np.max(scaled, initial=0.0)),
                  relative_fro_error=delta_norm / max(norm, 1e-30),
                  reference_fro_norm=norm,
                  passed=bool(np.all(difference <= scale)))
    return json_safe(report)


def _density_view(result, n):
    raw = result.get("density", result.get("Density"))
    sites = result.get("sites", result.get("site_ids"))
    if sites is None:
        sites = list(range(n)) if raw is not None and len(raw) == n else []
    valid_sites = (isinstance(sites, (list, tuple, np.ndarray)) and
                   all(isinstance(site, (int, np.integer)) and not isinstance(site, (bool, np.bool_))
                       and 0 <= int(site) < n for site in sites))
    sites = [int(site) for site in sites] if valid_sites else []
    valid_sites = bool(valid_sites and len(sites) == len(set(sites)))
    shape_valid = raw is not None and np.asarray(raw, dtype=object).shape == (n,)
    measured = []
    if shape_valid and valid_sites:
        measured = [raw[site] for site in sites]
    supplied = bool(measured) and all(value is not None for value in measured)
    values = np.asarray(measured, dtype=np.float64) if supplied else np.empty(0)
    finite = bool(supplied and np.isfinite(values).all())
    declared_all = bool(result.get("all_sites_computed", result.get("completed", False)))
    complete = bool(shape_valid and valid_sites and set(sites) == set(range(n)) and declared_all)
    coverage = dict(n=n, sites=sites, selected_count=len(sites), sites_valid=valid_sites,
                    density_shape_valid=bool(shape_valid), all_sites_computed=complete,
                    measured_density_present=supplied)
    return coverage, values, finite


def _roundtrip(operators, n, selected):
    if operators is None:
        return dict(checked=False, passed=None, reason="operators_not_saved")
    ids = [int(site) for site in operators.get("site_ids", selected)]
    if len(ids) != len(set(ids)) or set(ids) != set(selected):
        return dict(checked=True, passed=False, reason="operator_site_coverage_mismatch")
    o2 = np.zeros((len(ids), n, n), dtype=np.float64)
    o4 = np.zeros((len(ids), n, n, n, n), dtype=np.float64)
    for row, site in enumerate(ids):
        o2[row, site, site] = 1.0
    reports = {}
    for name, expected in (("backward2", o2), ("backward4", o4)):
        if name not in operators:
            reports[name] = dict(passed=False, reason="missing_operator")
        else:
            reports[name] = compare_arrays(operators[name], expected,
                                            atol=MECHANISM_ATOL, rtol=MECHANISM_RTOL)
    return dict(checked=True, passed=all(item["passed"] for item in reports.values()),
                site_ids=ids, comparisons=reports)


def evaluate_reference(h2, h4, result, operators=None):
    """Evaluate CPU output; reference failures are explicit, never silently passed.

    ``result`` uses ``run_original_cpu`` keys. Its optional ``arrays`` and
    ``operators`` entries may still be attached. The ED certification concerns
    only the tested density and imbalance at this time, not all observables.
    Partial site runs never synthesize a global imbalance or particle number.
    """
    report = dict(schema_version=1, reference_error=None,
                  physical_accuracy_certified=None, mechanism_checks_passed=None,
                  certification_scope="tested_density_and_imbalance_at_one_time",
                  thresholds=dict(physical_atol=PHYSICAL_ATOL, physical_rtol=PHYSICAL_RTOL,
                                  mechanism_atol=MECHANISM_ATOL, mechanism_rtol=MECHANISM_RTOL))
    try:
        h2, h4 = np.asarray(h2), np.asarray(h4)
        if h2.ndim != 2 or h2.shape[0] != h2.shape[1]:
            raise ValueError("initial H2 must be square")
        n = h2.shape[0]
        if n < 1 or h4.shape != (n,) * 4 or int(result.get("n", n)) != n:
            raise ValueError("initial Hamiltonian/result dimensions differ")
        physical_time = float(result["t_val"])
        if not math.isfinite(physical_time):
            raise ValueError("t_val must be finite")
        operators = result.get("operators") if operators is None else operators
        coverage, density, finite_density = _density_view(result, n)
        report["coverage"] = coverage
        report["n"], report["t_val"] = n, physical_time
        imbalance = result.get("imbalance", result.get("Imbalance"))
        finite_imbalance = imbalance is not None and bool(np.isfinite(imbalance))
        finite = dict(initial_H2=bool(np.isfinite(h2).all()),
                      initial_H4=bool(np.isfinite(h4).all()),
                      measured_density=finite_density,
                      imbalance=bool(finite_imbalance) if coverage["all_sites_computed"] else None)
        arrays = result.get("arrays", {})
        for key in ("H0_diag", "Hint_diag", "H2", "H4"):
            if key in arrays:
                finite[key] = bool(np.isfinite(arrays[key]).all())
        if operators is not None:
            for key in ("forward2", "forward4", "backward2", "backward4"):
                if key in operators:
                    finite[key] = bool(np.isfinite(operators[key]).all())
        report["finite"] = finite
        report["all_recorded_values_finite"] = all(value for value in finite.values() if value is not None)
        expected_particles = (n + 1) // 2
        complete = coverage["all_sites_computed"]
        observations = dict(expected_particle_number=expected_particles,
                            initial_imbalance=2.0 * expected_particles / n,
                            density_min=float(density.min()) if finite_density else None,
                            density_max=float(density.max()) if finite_density else None,
                            density_bound_violation=(float(max(0.0, -density.min(), density.max() - 1.0))
                                                     if finite_density else None),
                            particle_number=float(density.sum()) if finite_density and complete else None,
                            particle_number_abs_drift=(float(abs(density.sum() - expected_particles))
                                                       if finite_density and complete else None),
                            imbalance=float(imbalance) if complete and finite_imbalance else None)
        report["observables"] = observations
        if physical_time == 0.0:
            trip = _roundtrip(operators, n, coverage["sites"])
            report["t0_roundtrip"] = trip
            report["mechanism_checks_passed"] = trip["passed"]
        else:
            report["t0_roundtrip"] = dict(checked=False, passed=None, reason="nonzero_physical_time")
        if n > 9 or not complete:
            report["physical_reference"] = dict(
                checked=False, reason="n_exceeds_ed_limit" if n > 9 else "partial_site_coverage")
            return json_safe(report)
        reference = _ed_module().exact_reference(h2.astype(np.float64), h4.astype(np.float64),
                                                [physical_time])
        row = reference["rows"][physical_time]
        # Density may have been requested in a different site order.
        expected = np.asarray(row["density"])[coverage["sites"]]
        density_error = compare_arrays(density, expected, atol=PHYSICAL_ATOL, rtol=PHYSICAL_RTOL)
        imbalance_error = (compare_arrays(imbalance, row["imbalance"],
                                          atol=PHYSICAL_ATOL, rtol=PHYSICAL_RTOL)
                           if imbalance is not None else dict(passed=False, reason="missing_imbalance"))
        report["physical_reference"] = dict(
            checked=True, method="independent_fixed_particle_number_ED",
            convention=_ed_module().CONVENTION,
            hamiltonian_sha256=reference["hamiltonian_sha256"],
            particle_number=reference["particle_number"], sector_dimension=reference["sector_dimension"],
            density=row["density"], imbalance=row["imbalance"],
            probability_norm=row["probability_norm"], density_error=density_error,
            imbalance_error=imbalance_error)
        report["physical_accuracy_certified"] = bool(
            report["all_recorded_values_finite"] and density_error["passed"] and imbalance_error["passed"])
    except Exception as exc:
        report["reference_error"] = dict(type=type(exc).__name__, message=str(exc),
                                         traceback=traceback.format_exc())
        report["physical_accuracy_certified"] = None
    return json_safe(report)


def _endpoint(result):
    if result.get("flow_time_reached") is not None:
        return float(result["flow_time_reached"])
    grid = result.get("arrays", {}).get("dl_list")
    return float(grid[-1]) if grid is not None and len(grid) else None


def compare_outputs(reference_result, reference_ops, actual_result, actual_ops,
                    atol=MECHANISM_ATOL, rtol=MECHANISM_RTOL):
    """Compare same-task, common-flow-endpoint results with explicit site mapping.

    Final H arrays should be attached as ``result['arrays']`` with CPU keys
    ``H0_diag``/``Hint_diag`` (``H2``/``H4`` aliases are also accepted). Missing
    tensor families are reported, not silently asserted equal. ``passed``
    requires matching endpoints, coverage and every comparison performed.
    """
    report = dict(schema_version=1, passed=False, comparison_error=None,
                  atol=float(atol), rtol=float(rtol), comparisons={}, skipped=[])
    try:
        if not (math.isfinite(atol) and math.isfinite(rtol) and atol >= 0 and rtol >= 0):
            raise ValueError("comparison tolerances must be finite and nonnegative")
        n = int(reference_result["n"])
        if int(actual_result["n"]) != n:
            raise ValueError("system sizes differ")
        left_time, right_time = _endpoint(reference_result), _endpoint(actual_result)
        report["flow_endpoints"] = dict(reference=left_time, actual=right_time)
        report["same_flow_endpoint"] = bool(left_time is not None and right_time is not None and
                                              math.isclose(left_time, right_time, rel_tol=1e-12, abs_tol=1e-12))
        ref_t, act_t = reference_result.get("t_val"), actual_result.get("t_val")
        report["same_physical_time"] = bool(ref_t is not None and act_t is not None and
                                            math.isfinite(float(ref_t)) and math.isfinite(float(act_t)) and
                                            math.isclose(float(ref_t), float(act_t), rel_tol=0, abs_tol=1e-12))
        ref_cov, ref_density, _ = _density_view(reference_result, n)
        act_cov, act_density, _ = _density_view(actual_result, n)
        ref_ids, act_ids = ref_cov["sites"], act_cov["sites"]
        same_sites = bool(ref_cov["sites_valid"] and act_cov["sites_valid"] and
                          ref_ids and set(ref_ids) == set(act_ids))
        report["same_site_coverage"] = same_sites
        if same_sites and ref_cov["measured_density_present"] and act_cov["measured_density_present"]:
            reordered = act_density[[act_ids.index(site) for site in ref_ids]]
            report["comparisons"]["density"] = compare_arrays(reordered, ref_density, atol=atol, rtol=rtol)
        else:
            report["comparisons"]["density"] = dict(passed=False, reason="coverage_or_density_missing")
        if ref_cov["all_sites_computed"] and act_cov["all_sites_computed"]:
            ri, ai = reference_result.get("imbalance"), actual_result.get("imbalance")
            report["comparisons"]["imbalance"] = (compare_arrays(ai, ri, atol=atol, rtol=rtol)
                                                      if ri is not None and ai is not None
                                                      else dict(passed=False, reason="missing_imbalance"))
        else:
            report["skipped"].append("global_imbalance_for_partial_output")
        ra, aa = reference_result.get("arrays", {}), actual_result.get("arrays", {})
        for label, key in (("H2", "H0_diag"), ("H4", "Hint_diag")):
            ref, actual = ra.get(key, ra.get(label)), aa.get(key, aa.get(label))
            if ref is None and actual is None:
                report["skipped"].append(label)
            elif ref is None or actual is None:
                report["comparisons"][label] = dict(passed=False, reason="missing_tensor_on_one_side")
            else:
                report["comparisons"][label] = compare_arrays(actual, ref, atol=atol, rtol=rtol)
        reference_ops = reference_result.get("operators") if reference_ops is None else reference_ops
        actual_ops = actual_result.get("operators") if actual_ops is None else actual_ops
        if reference_ops is None and actual_ops is None:
            report["skipped"].append("operators")
        elif reference_ops is None or actual_ops is None:
            report["comparisons"]["operators"] = dict(passed=False, reason="operators_missing_on_one_side")
        else:
            rids = [int(site) for site in reference_ops.get("site_ids", ref_ids)]
            aids = [int(site) for site in actual_ops.get("site_ids", act_ids)]
            if (len(rids) != len(set(rids)) or len(aids) != len(set(aids)) or
                    set(rids) != set(aids) or set(rids) != set(ref_ids)):
                report["comparisons"]["operators"] = dict(passed=False, reason="operator_site_mapping_mismatch")
            else:
                order = [aids.index(site) for site in rids]
                for key in ("forward2", "forward4", "backward2", "backward4"):
                    if key not in reference_ops or key not in actual_ops:
                        report["comparisons"][key] = dict(passed=False, reason="operator_tensor_missing")
                    else:
                        report["comparisons"][key] = compare_arrays(np.asarray(actual_ops[key])[order],
                                                                   reference_ops[key], atol=atol, rtol=rtol)
        report["passed"] = bool(report["same_flow_endpoint"] and report["same_physical_time"] and same_sites and
                                 all(item["passed"] for item in report["comparisons"].values()))
    except Exception as exc:
        report["comparison_error"] = dict(type=type(exc).__name__, message=str(exc),
                                          traceback=traceback.format_exc())
    return json_safe(report)

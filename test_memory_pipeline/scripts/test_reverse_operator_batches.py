"""Validate checkpoint-local reverse operator batching on CUDA.

Compare every site's density and complete forward/backward operators with the
original all-site reverse solve. These short-grid checks exercise checkpoint
boundaries and batching; they are not a converged n=49 measurement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_converged_run import Instrumentation, safe_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--sizes', type=int, nargs='+', default=[4, 9])
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2, 17])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-rtol', type=float, default=5e-5)
    parser.add_argument('--compare-atol', type=float, default=5e-6)
    args = parser.parse_args()
    if not args.sizes or any(n < 1 or math.isqrt(n) ** 2 != n for n in args.sizes):
        parser.error('--sizes must contain positive square lattice sizes')
    if not args.batch_sizes or any(value < 1 for value in args.batch_sizes):
        parser.error('--batch-sizes must contain positive integers')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'validation.json').exists():
        parser.error('refusing to overwrite an existing validation')
    started = time.perf_counter()
    metadata = dict(started_at=datetime.now(timezone.utc).isoformat(), config=vars(args),
        scope='checkpoint-local reverse batching, full operators, H replay reuse and instrumentation',
        formal_n49_measurement=False, completed=False, passed=False, cases=[])
    failure = None
    try:
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
            os.environ.setdefault(key, '1')
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')
        sys.path.insert(0, str(ROOT / 'code'))
        import numpy as np
        import torch
        flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
        codec = importlib.import_module('core.checkpoint_compression')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required; validation has no CPU fallback')
        torch.set_num_threads(1)
        torch.cuda.set_device(args.gpu_id)
        source = Path(flow.__file__).resolve()
        if source != (ROOT / 'code/core/diag_routines/spinless_fermion copy.py').resolve():
            raise RuntimeError('validation imported a different source file')
        metadata['source_sha256'] = {str(path.relative_to(ROOT)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                source, Path(__file__).resolve(),
                ROOT / 'test_memory_pipeline/scripts/profile_converged_run.py',
                ROOT / 'code/core/checkpoint_compression.py')}
        metadata['versions'] = {name: importlib.metadata.version(name)
            for name in ('torch', 'torchdiffeq', 'numpy')}
        metadata['gpu'] = dict(logical_id=args.gpu_id,
            name=torch.cuda.get_device_name(args.gpu_id),
            total_memory_bytes=torch.cuda.get_device_properties(args.gpu_id).total_memory)
        # Seven intervals and ckpt_step=3 give saved boundaries plus a short
        # final block. The zero-work first-checkpoint block exercises deferred
        # H endpoint checking after the last nonempty reverse block.
        grid = np.arange(8, dtype=np.float64) * .002
        metadata['grid'] = grid.tolist()
        metadata['solver'] = dict(method='dopri5', rtol=1e-6, atol=1e-6,
            ode_error_control='hamiltonian', automatic_joint_retry=False)
        common = dict(dl_list=grid, cutoff=1e-12, gpu_ids=(args.gpu_id,),
            ckpt_step=3, adaptive_checkpoint=False,
            segment_slots=1, max_segment_slots=1, adaptive_scheduling=False,
            checkpoint_compression='dense', solver='dopri5', rtol=1e-6, atol=1e-6,
            ode_error_control='hamiltonian', check_operator_finite=True,
            check_backward_h=True, diagnostics=True, return_operators=True,
            retry_joint_on_failure=False)
        model = dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42)

        def workers():
            prefixes = ('memory-flow-', 'checkpoint-', 'forward-flow', 'physical-time')
            return {thread.ident: thread.name for thread in threading.enumerate()
                    if thread.name.startswith(prefixes)}

        def invoke(n, t_val, batch_size, *, instrumentation=False):
            tracker = None
            observed_events = []
            state = dict(phase='forward')

            def progress(record):
                observed_events.append(dict(record))
                state['phase'] = record.get('phase', state['phase'])

            if instrumentation:
                tracker = Instrumentation(flow, codec, torch, queue.Queue(), state, 16)
                tracker.install()
            before = workers()
            torch.cuda.synchronize(args.gpu_id)
            torch.cuda.reset_peak_memory_stats(args.gpu_id)
            call_started = time.perf_counter()
            try:
                result = flow.flow_imb_memory_pipeline(n, model, t_val=t_val,
                    reverse_operator_batch_size=batch_size, progress_callback=progress, **common)
                torch.cuda.synchronize(args.gpu_id)
                wall = time.perf_counter() - call_started
                report = tracker.report() if tracker is not None else None
                peak = torch.cuda.max_memory_allocated(args.gpu_id)
            finally:
                if tracker is not None:
                    tracker.restore()
            leaked = {key: value for key, value in workers().items() if key not in before}
            if leaked:
                raise AssertionError(f'pipeline leaked worker threads: {leaked}')
            return result, dict(wall_s=wall, peak_allocated_bytes=peak,
                no_worker_leaks=True, events=observed_events, instrumentation=report)

        def compare(actual, expected):
            pairs = {key: (actual[key], expected[key])
                for key in ('H0_diag', 'Hint', 'Density', 'Imbalance')}
            pairs.update({'operators.' + key:
                (actual['operators'][key], expected['operators'][key])
                for key in ('forward2', 'forward4', 'backward2', 'backward4')})
            comparisons = {}
            for key, (a, b) in pairs.items():
                a, b = np.asarray(a), np.asarray(b)
                shape_ok = a.shape == b.shape
                comparisons[key] = dict(shape=list(a.shape), reference_shape=list(b.shape),
                    max_abs_error=float(np.max(np.abs(a - b))) if shape_ok else None,
                    allclose=shape_ok and bool(np.allclose(a, b, rtol=args.compare_rtol,
                        atol=args.compare_atol, equal_nan=False)))
            return comparisons

        def structure_checks(actual, baseline, n, batch_size, events):
            count = math.ceil(n / batch_size)
            ranges = [[lo, min(n, lo + batch_size)] for lo in range(0, n, batch_size)]
            starts = [row for row in events if row.get('phase') == 'reverse_batch_start']
            ends = [row for row in events if row.get('phase') == 'reverse_batch_complete']
            identity_fields = ('segment_index', 'reverse_batch_index', 'reverse_batch_size',
                               'reverse_batch_site_ids')
            start_ids = [[row.get(key) for key in identity_fields] for row in starts]
            end_ids = [[row.get(key) for key in identity_fields] for row in ends]
            segment_groups = {}
            for row in starts:
                segment_groups.setdefault(row.get('segment_index'), []).append(row)
            coverage = bool(segment_groups)
            for rows in segment_groups.values():
                coverage = coverage and [row.get('reverse_batch_index') for row in rows] == list(range(count))
                coverage = coverage and [row.get('reverse_batch_site_ids') for row in rows] == [
                    list(range(lo, hi)) for lo, hi in ranges]
                coverage = coverage and [row.get('reverse_batch_size') for row in rows] == [
                    hi - lo for lo, hi in ranges]
            h_counts = {stage: dict(actual=actual['ode_solves'][stage],
                expected=baseline['ode_solves'][stage],
                nfe_actual=actual['nfe'][stage], nfe_expected=baseline['nfe'][stage])
                for stage in ('forward_joint', 'recompute_h')}
            checks = dict(
                h_solve_and_rhs_counts_unchanged=all(row['actual'] == row['expected']
                    and row['nfe_actual'] == row['nfe_expected'] for row in h_counts.values()),
                h_recompute_steps_unchanged=actual['h_recompute_steps'] == baseline['h_recompute_steps'],
                reverse_solve_count_scaled=actual['ode_solves']['backward_joint']
                    == baseline['ode_solves']['backward_joint'] * count,
                actual_mesh_unchanged=np.array_equal(actual['dl_list'], baseline['dl_list']),
                checkpoint_steps_unchanged=actual['checkpoint_steps'] == baseline['checkpoint_steps'],
                multi_checkpoint_short_final_block=len(actual['checkpoint_steps']) >= 3
                    and actual['checkpoint_steps'][-1] - actual['checkpoint_steps'][-2] == 1,
                all_sites_still_resident=actual['reverse_batch_site_ids'] == [list(range(n))]
                    and actual['reverse_batch_sizes'] == [n],
                batch_ranges=actual.get('reverse_operator_batch_ranges') == ranges,
                batch_size=actual.get('reverse_operator_batch_size') == batch_size,
                batch_count=actual.get('reverse_operator_batch_count') == count,
                batch_policy=actual.get('reverse_operator_batch_policy')
                    == 'checkpoint_segment_outer_operator_batch_inner',
                storage=actual.get('reverse_operator_storage') == 'gpu',
                no_operator_cpu_swaps=actual.get('operator_cpu_swap_bytes') == 0,
                batch_start_complete_pairs=bool(starts) and start_ids == end_ids,
                segment_site_coverage=coverage,
                every_segment_observed=len(segment_groups) == actual['telemetry']['segment_count'],
                backward_h_check=actual['backward_h_check_passed'] is True
                    and np.isfinite(actual['h_step_roundtrip_max_scaled'])
                    and actual['h_step_roundtrip_max_scaled'] <= 100.,
                boundary_diagnostic_recorded=np.isfinite(actual['diagnostics']['h_saved_boundary_max_abs']))
            return dict(checks={key: bool(value) for key, value in checks.items()},
                h_counts=h_counts, reverse_solves=actual['ode_solves']['backward_joint'],
                expected_reverse_solves=baseline['ode_solves']['backward_joint'] * count,
                segments_observed=len(segment_groups), batch_ranges=ranges,
                passed=all(checks.values()))

        def append_case(row):
            metadata['cases'].append(row)
            write_json(output / 'validation.json', metadata)
            print('VALIDATION ' + json.dumps(safe_json(row)), flush=True)

        for n in args.sizes:
            for t_val in (0., 10.):
                baseline, baseline_meta = invoke(n, t_val, None)
                for batch_size in args.batch_sizes:
                    actual, actual_meta = invoke(n, t_val, batch_size)
                    comparisons = compare(actual, baseline)
                    structure = structure_checks(actual, baseline, n, batch_size, actual_meta['events'])
                    identity = None
                    if t_val == 0.:
                        density_error = float(np.max(np.abs(np.asarray(actual['Density'])
                            - (np.arange(n) % 2 == 0))))
                        expected_imbalance = 2. * ((n + 1) // 2) / n
                        imbalance_error = abs(float(actual['Imbalance']) - expected_imbalance)
                        identity = dict(density_max_abs_error=density_error,
                            imbalance_abs_error=imbalance_error, expected_imbalance=expected_imbalance,
                            passed=density_error <= 2e-5 and imbalance_error <= 2e-5)
                    row = dict(n=n, t_val=t_val, batch_size=batch_size,
                        comparisons=comparisons, structure=structure, t0_identity=identity,
                        baseline=baseline_meta, batched=actual_meta,
                        passed=all(value['allclose'] for value in comparisons.values())
                            and structure['passed'] and (identity is None or identity['passed']))
                    append_case(row)
                    del actual
                del baseline

        n, batch_size = max(args.sizes), min(2, max(args.sizes))
        off, off_meta = invoke(n, 10., batch_size)
        on, on_meta = invoke(n, 10., batch_size, instrumentation=True)
        comparisons = compare(on, off)
        stage_rows = on_meta['instrumentation'].get('compute_stage_totals', [])
        coverage = {}
        for stage in ('forward_joint', 'recompute_h', 'backward_joint'):
            counts = {function: sum(row['count'] for row in stage_rows
                if row['stage'] == stage and row['function'] == function)
                for function in ('_h_rhs', '_operator_rhs', 'ode_solve')}
            expected_o = 0 if stage == 'recompute_h' else on['nfe'][stage] * (
                2 if stage == 'backward_joint' else 1)
            coverage[stage] = dict(counts=counts, expected_h_rhs=on['nfe'][stage],
                expected_o_rhs=expected_o, expected_ode_solves=on['ode_solves'][stage],
                passed=counts['_h_rhs'] == on['nfe'][stage]
                    and counts['_operator_rhs'] == expected_o
                    and counts['ode_solve'] == on['ode_solves'][stage])
        counts_equal = on['ode_solves'] == off['ode_solves'] and on['nfe'] == off['nfe']
        metadata['control_instrumentation'] = dict(n=n, batch_size=batch_size,
            comparisons=comparisons, coverage=coverage, counts_equal=counts_equal,
            off=off_meta, on=on_meta,
            passed=all(value['allclose'] for value in comparisons.values())
                and all(row['passed'] for row in coverage.values()) and counts_equal
                and bool(stage_rows) and all(row['incomplete'] == 0 for row in stage_rows))
        del on, off

        invalid = []
        for value in (0, -1, True, False, 1.5):
            error = None
            try:
                flow.flow_imb_memory_pipeline(4, model, t_val=0.,
                    reverse_operator_batch_size=value, **common)
            except (ValueError, TypeError) as exc:
                error = repr(exc)
            invalid.append(dict(value=value, rejected=error is not None, error=error))
        metadata['invalid_batch_sizes'] = invalid
        if torch.cuda.device_count() > 1:
            other_gpu = next(index for index in range(torch.cuda.device_count())
                             if index != args.gpu_id)
            error = None
            try:
                flow.flow_imb_memory_pipeline(4, model, t_val=0.,
                    reverse_operator_batch_size=2,
                    **dict(common, gpu_ids=(args.gpu_id, other_gpu)))
            except (ValueError, TypeError) as exc:
                error = repr(exc)
            metadata['multiple_gpu_rejection'] = dict(tested=True,
                rejected=error is not None, error=error)
        else:
            metadata['multiple_gpu_rejection'] = dict(tested=False,
                reason='only one CUDA device is visible')
        metadata['completed'] = True
        metadata['passed'] = all(row['passed'] for row in metadata['cases']) \
            and metadata['control_instrumentation']['passed'] \
            and all(row['rejected'] for row in invalid) \
            and (not metadata['multiple_gpu_rejection']['tested']
                 or metadata['multiple_gpu_rejection']['rejected'])
        if not metadata['passed']:
            raise AssertionError('reverse operator batch validation failed; inspect validation.json')
    except BaseException as exc:
        failure = exc
        metadata.update(error=repr(exc), error_type=type(exc).__name__, traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        metadata['elapsed_s'] = time.perf_counter() - started
        metadata['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'validation.json', metadata)
        print('RESULT ' + json.dumps(safe_json({key: metadata.get(key)
            for key in ('completed', 'passed', 'elapsed_s', 'error')})), flush=True)
    if failure is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

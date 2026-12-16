"""Numerically validate original single-GPU operator batching on small lattices.

These short-grid comparisons test batching and instrumentation, not convergence
or the numerical accuracy of a complete n=49 experiment. No smaller lattice is
substituted for an n=49 measurement. Failures and cleanup checks are saved.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_converged_run import Instrumentation, safe_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--sizes', type=int, nargs='+', default=[4, 9])
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--compare-rtol', type=float, default=5e-5)
    parser.add_argument('--compare-atol', type=float, default=5e-6)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'validation.json').exists():
        parser.error('refusing to overwrite an existing validation')
    started = time.perf_counter()
    metadata = dict(started_at=datetime.now(timezone.utc).isoformat(), config=vars(args),
        scope='small-n numerical equivalence, odd-n CDW normalization and exception cleanup',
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
            raise RuntimeError('CUDA is required; validation does not use a CPU fallback')
        torch.set_num_threads(1)
        torch.cuda.set_device(args.gpu_id)
        torch.cuda.init()
        source = Path(flow.__file__).resolve()
        expected = ROOT / 'code/core/diag_routines/spinless_fermion copy.py'
        if source != expected.resolve():
            raise RuntimeError('validation imported a different source file')
        metadata['source_sha256'] = {str(path.relative_to(ROOT)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in (
                source, Path(__file__).resolve(),
                ROOT / 'test_memory_pipeline/scripts/profile_converged_run.py',
                ROOT / 'code/core/checkpoint_compression.py')}
        metadata['versions'] = {name: importlib.metadata.version(name) for name in (
            'torch', 'torchdiffeq', 'numpy')}
        metadata['gpu'] = dict(logical_id=args.gpu_id,
            name=torch.cuda.get_device_name(args.gpu_id),
            total_memory_bytes=torch.cuda.get_device_properties(args.gpu_id).total_memory)
        grid = np.array([0., .01, .02, .04], dtype=np.float64)
        metadata['grid'] = grid.tolist()
        metadata['solver'] = dict(method='dopri5', rtol=1e-6, atol=1e-6,
            ode_error_control='hamiltonian', automatic_joint_retry=False)
        common = dict(dl_list=grid, cutoff=1e-12, gpu_ids=(args.gpu_id,),
            ckpt_step=2, checkpoint_compression='dense', solver='dopri5',
            rtol=1e-6, atol=1e-6, check_operator_finite=True, check_backward_h=False,
            diagnostics=True, return_operators=True, retry_joint_on_failure=False)

        def workers():
            prefixes = ('memory-flow-', 'checkpoint-', 'forward-flow', 'physical-time')
            return {thread.ident: thread.name for thread in threading.enumerate()
                    if thread.name.startswith(prefixes)}

        def invoke(n, t_val, batch_size, *, instrumentation=False):
            model = dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42)
            tracker = None
            state = dict(phase='forward')
            observed_events = []

            def progress(record):
                observed_events.append(record)
                if 'batch_index' in record:
                    state['batch_index'] = record['batch_index']
                state['phase'] = record.get('phase', state['phase'])

            if instrumentation:
                tracker = Instrumentation(flow, codec, torch, queue.Queue(), state, 16)
                tracker.install()
            before = workers()
            torch.cuda.synchronize(args.gpu_id)
            call_started = time.perf_counter()
            try:
                result = flow.flow_imb_memory_pipeline(n, model, t_val=t_val,
                    operator_batch_size=batch_size, progress_callback=progress, **common)
                torch.cuda.synchronize(args.gpu_id)
                wall = time.perf_counter() - call_started
                report = tracker.report() if tracker is not None else None
            finally:
                if tracker is not None:
                    tracker.restore()
            after = workers()
            unexpected = {key: name for key, name in after.items() if key not in before}
            if unexpected:
                raise AssertionError(f'pipeline leaked worker threads: {unexpected}')
            return result, dict(wall_s=wall, no_worker_leaks=True,
                batch_event_count=len(observed_events),
                batch_start_count=sum(row.get('phase') == 'operator_batch_start' for row in observed_events),
                batch_complete_count=sum(row.get('phase') == 'operator_batch_complete' for row in observed_events),
                instrumentation=report)

        def compare(actual, expected):
            comparisons = {}
            pairs = {key: (actual[key], expected[key]) for key in (
                'H0_diag', 'Hint', 'Density', 'Imbalance')}
            pairs.update({'operators.' + key: (actual['operators'][key], expected['operators'][key])
                          for key in ('forward2', 'forward4', 'backward2', 'backward4')})
            for key, (a, b) in pairs.items():
                a, b = np.asarray(a), np.asarray(b)
                passed = a.shape == b.shape and bool(np.allclose(
                    a, b, rtol=args.compare_rtol, atol=args.compare_atol, equal_nan=False))
                comparisons[key] = dict(shape=list(a.shape), reference_shape=list(b.shape),
                    max_abs_error=float(np.max(np.abs(a - b))) if a.shape == b.shape else None,
                    allclose=passed)
            return comparisons

        def append_case(row):
            metadata['cases'].append(row)
            write_json(output / 'validation.json', metadata)
            print('VALIDATION ' + json.dumps(safe_json(row)), flush=True)

        for n in args.sizes:
            if int(round(n ** .5)) ** 2 != n:
                raise ValueError('each size must be a square for the two-dimensional model')
            for t_val in (0., 10.):
                baseline, baseline_meta = invoke(n, t_val, None)
                for batch_size in args.batch_sizes:
                    actual, actual_meta = invoke(n, t_val, batch_size)
                    comparisons = compare(actual, baseline)
                    identity = None
                    if t_val == 0.:
                        expected_density = (np.arange(n) % 2 == 0).astype(float)
                        expected_imbalance = 2. * ((n + 1) // 2) / n
                        density_error = float(np.max(np.abs(actual['Density'] - expected_density)))
                        imbalance_error = abs(float(actual['Imbalance']) - expected_imbalance)
                        identity = dict(expected_imbalance=expected_imbalance,
                            observed_imbalance=float(actual['Imbalance']),
                            density_max_abs_error=density_error,
                            imbalance_abs_error=imbalance_error,
                            passed=density_error <= 2e-5 and imbalance_error <= 2e-5)
                    records = actual.get('operator_batch_records', [])
                    ranges = [row['operator_site_range'] for row in records]
                    expected_ranges = [[lo, min(n, lo + batch_size)] for lo in range(0, n, batch_size)]
                    # A batch covering every site is allowed to retain the
                    # original direct path without emitting batch records.
                    ranges_passed = (ranges == expected_ranges if batch_size < n
                                     else not records or ranges == expected_ranges)
                    row = dict(n=n, t_val=t_val, batch_size=batch_size,
                        comparisons=comparisons, t0_identity=identity,
                        operator_ranges=ranges, expected_operator_ranges=expected_ranges,
                        ranges_passed=ranges_passed, baseline=baseline_meta, batched=actual_meta,
                        passed=all(value['allclose'] for value in comparisons.values())
                            and ranges_passed and (identity is None or identity['passed']))
                    append_case(row)
                del baseline

        # A small, warmed comparison measures instrumentation's local impact.
        # Its wall-time ratio must not be extrapolated to an n=49 run.
        n = max(args.sizes)
        batch_size = min(4, n)
        off, off_meta = invoke(n, 10., batch_size, instrumentation=False)
        on, on_meta = invoke(n, 10., batch_size, instrumentation=True)
        comparisons = compare(on, off)
        full_stage_rows = on_meta['instrumentation'].get('compute_stage_totals', [])
        coverage_checks = {}
        for stage in ('forward_joint', 'recompute_h', 'backward_joint'):
            h_count = sum(row['count'] for row in full_stage_rows
                if row['stage'] == stage and row['function'] == '_h_rhs')
            o_count = sum(row['count'] for row in full_stage_rows
                if row['stage'] == stage and row['function'] == '_operator_rhs')
            ode_count = sum(row['count'] for row in full_stage_rows
                if row['stage'] == stage and row['function'] == 'ode_solve')
            expected_o = on['nfe'][stage] * (2 if stage == 'backward_joint' else 1)
            if stage == 'recompute_h':
                expected_o = 0
            coverage_checks[stage] = dict(h_rhs_calls=h_count, expected_h_rhs_calls=on['nfe'][stage],
                o_rhs_calls=o_count, expected_o_rhs_calls=expected_o,
                ode_calls=ode_count, expected_ode_calls=on['ode_solves'][stage],
                passed=h_count == on['nfe'][stage] and o_count == expected_o
                    and ode_count == on['ode_solves'][stage])
        full_coverage = (all(row['passed'] for row in coverage_checks.values())
            and all(row['incomplete'] == 0 for row in full_stage_rows)
            and bool(full_stage_rows))
        bulk_rows = on_meta['instrumentation'].get('bulk_transfers', [])
        bulk_checks = {}
        for function, direction in (('tensor_cpu_d2h', 'D2H'), ('numpy_tensor_h2d', 'H2D')):
            values = [row for row in bulk_rows if row['function'] == function]
            bulk_checks[direction] = dict(count=sum(row['count'] for row in values),
                bytes=sum(row['bytes'] for row in values),
                incomplete=sum(row['incomplete'] for row in values),
                passed=bool(values) and sum(row['count'] for row in values) > 0
                    and sum(row['bytes'] for row in values) > 0
                    and all(row['incomplete'] == 0 and row['failed_function_calls'] == 0
                            and row['calls_with_payload'] == row['count'] for row in values))
        metadata['control_instrumentation'] = dict(n=n, t_val=10., batch_size=batch_size,
            off_wall_s=off_meta['wall_s'], on_wall_s=on_meta['wall_s'],
            observed_wall_ratio=on_meta['wall_s'] / off_meta['wall_s'],
            scope='one warmed small-grid pair; GPU scheduling/cache noise is included; not a large-run overhead estimate',
            comparisons=comparisons, instrumentation=on_meta['instrumentation'],
            full_stage_coverage=coverage_checks, all_gpu_intervals_complete=all(
                row['incomplete'] == 0 for row in full_stage_rows),
            bulk_transfer_checks=bulk_checks,
            passed=all(value['allclose'] for value in comparisons.values()) and full_coverage
                and all(row['passed'] for row in bulk_checks.values()))
        del on, off

        invalid = []
        model = dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42)
        for value in (0, -1, 1.5, True):
            error = None
            try:
                flow.flow_imb_memory_pipeline(4, model, t_val=0.,
                    operator_batch_size=value, **common)
            except (TypeError, ValueError) as exc:
                error = repr(exc)
            invalid.append(dict(value=value, rejected=error is not None, error=error))
        metadata['invalid_batch_sizes'] = invalid

        before = workers()
        injected = False

        def fail_physical(*unused_args, **unused_kwargs):
            raise RuntimeError('intentional single-GPU batch cleanup validation')

        try:
            with patch.object(flow, '_time_evolve_memory_batch_real', fail_physical):
                flow.flow_imb_memory_pipeline(4, model, t_val=10.,
                    operator_batch_size=2, **common)
        except RuntimeError as exc:
            injected = 'intentional single-GPU batch cleanup validation' in str(exc)
        torch.cuda.synchronize(args.gpu_id)
        leaked = {key: name for key, name in workers().items() if key not in before}
        # Successful reuse after the injected failure checks state restoration.
        _, recovery = invoke(4, 10., 2)
        metadata['cleanup'] = dict(injected_error_propagated=injected,
            leaked_worker_threads=leaked, successful_recovery=recovery['no_worker_leaks'],
            passed=injected and not leaked and recovery['no_worker_leaks'])
        metadata['completed'] = True
        metadata['passed'] = (all(row['passed'] for row in metadata['cases'])
            and metadata['control_instrumentation']['passed']
            and all(row['rejected'] for row in invalid) and metadata['cleanup']['passed'])
        if not metadata['passed']:
            raise AssertionError('single-GPU batch validation failed; inspect validation.json')
    except BaseException as exc:
        failure = exc
        metadata.update(error=repr(exc), error_type=type(exc).__name__, traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        metadata['elapsed_s'] = time.perf_counter() - started
        metadata['finished_at'] = datetime.now(timezone.utc).isoformat()
        write_json(output / 'validation.json', metadata)
        print('RESULT ' + json.dumps(safe_json({key: metadata.get(key) for key in (
            'completed', 'passed', 'elapsed_s', 'error')})), flush=True)
    if failure is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

"""Run pure-H convergence probes, then measure at their exact optimal spacing.

Each case uses an isolated process. No O, physical-time evolution, or inverse
flow is run. The logarithmic reference grid is extended until H2 converges;
there is no experiment limit on flow time, sampling steps, or checkpoint k.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]

BASELINE_DESCRIPTION = ('B0 = Q * 4 * (n**2 + n**4) bytes: derived dense H2/H4 '
                        'trajectory payload, not an allocated full trajectory or GPU allocator peak')


def initialization_parameters(n, model='random', linear_span=3.):
    """Describe one controlled initialization without importing numerical libraries."""
    if model not in ('random', 'linear_fixed_span'):
        raise ValueError('model must be random or linear_fixed_span')
    if not math.isfinite(linear_span) or linear_span <= 0:
        raise ValueError('linear-span must be finite and positive')
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError('n must be a positive integer')
    if model == 'random':
        return dict(model=model, d=1., initialization=dict(
            rule='NumPy RandomState(seed).uniform(-d, d, n)',
            distribution='uniform', bounds=[-1., 1.], seed=42))
    d = linear_span / (n - 1) if n > 1 else 0.
    return dict(model=model, linear_span=linear_span, d=d, initialization=dict(
        rule='onsite[i] = i * W / (n - 1) for n > 1; onsite[0] = 0 for n = 1',
        indexing='i = x + L*y; n = L**2', target_span=linear_span,
        d=d, actual_span=(n - 1) * d, seed_used=False))


def initial_onsite(case, np):
    """Keep the old random realization exact; construct explicit linear onsite values."""
    model = case.get('model', 'random')
    if model == 'random':
        return np.random.RandomState(case['seed']).uniform(-case['d'], case['d'], case['n'])
    parameters = initialization_parameters(case['n'], model, case.get('linear_span', 3.))
    if case['d'] != parameters['d']:
        raise ValueError('linear case d does not match W / (n - 1)')
    return np.arange(case['n'], dtype=np.float64) * parameters['d']


def verify_onsite_identity(case, actual_sha256):
    """Reject a changed initial Hamiltonian before an expensive measurement starts."""
    expected = case.get('expected_onsite_sha256')
    if expected is not None and actual_sha256 != expected:
        raise ValueError('initial onsite hash differs from converged probe')
    return expected is not None


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def environment():
    env = dict(os.environ)
    for key in list(env):
        if key.startswith('PYFLOW_'):
            del env[key]
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                'NUMBA_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                'BLIS_NUM_THREADS', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
        env[key] = '1'
    env.update(CUDA_VISIBLE_DEVICES='0', JAX_PLATFORMS='cpu', JAX_PLATFORM_NAME='cpu',
               JAX_ENABLE_X64='false', PYTHONUNBUFFERED='1',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    return env


class Cancelled(Exception):
    pass


def cancellation_handler(signum, frame):
    raise Cancelled(f'received signal {signum}')


class MemorySampler:
    def __init__(self, torch, device, directory, state):
        import psutil
        self.torch, self.device, self.directory, self.state = torch, device, directory, state
        self.process = psutil.Process()
        self.stop = threading.Event()
        self.errors = []
        self.rss_peak = 0
        self.thread = None

    def start(self):
        def sample():
            keys = ('timestamp', 'phase', 'step', 'rss_bytes', 'allocated_bytes',
                    'reserved_bytes', 'peak_allocated_bytes', 'peak_reserved_bytes')
            with (self.directory / 'memory_samples.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                while True:
                    try:
                        rss = self.process.memory_info().rss
                        self.rss_peak = max(self.rss_peak, rss)
                        row = dict(timestamp=now(), phase=self.state.get('phase'),
                                   step=self.state.get('step'), rss_bytes=rss)
                        for field, method in (
                            ('allocated_bytes', 'memory_allocated'),
                            ('reserved_bytes', 'memory_reserved'),
                            ('peak_allocated_bytes', 'max_memory_allocated'),
                            ('peak_reserved_bytes', 'max_memory_reserved')):
                            row[field] = (getattr(self.torch.cuda, method)(self.device)
                                          if self.device.type == 'cuda' else None)
                        writer.writerow(row)
                        stream.flush()
                    except Exception as exc:
                        self.errors.append(repr(exc))
                    if self.stop.wait(1.):
                        return
        self.thread = threading.Thread(target=sample, daemon=True, name='h-only-memory-sampler')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=5)


def verify_frozen_sources():
    manifest = ROOT.parent / 'manifest.sha256'
    if not manifest.exists():
        return {'frozen_manifest_present': False}
    count = 0
    for raw in manifest.read_text().splitlines():
        if not raw.strip():
            continue
        digest, relative = raw.split(maxsplit=1)
        relative = relative.lstrip('*')
        if relative.startswith('sources/'):
            relative = relative[len('sources/'):]
        candidate = (ROOT / relative).resolve()
        if ROOT.resolve() not in candidate.parents:
            raise ValueError('source manifest path escapes frozen sources')
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
            raise ValueError('frozen source mismatch: ' + relative)
        count += 1
    return dict(frozen_manifest_present=True, verified_source_files=count,
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())


def worker(case_path):
    case = json.loads(Path(case_path).read_text())
    out = Path(case['output'])
    state = dict(phase='initializing', step=0)
    metadata = dict(n=case['n'], phase=case['phase'], state='initializing',
                    started_at=now(), pid=os.getpid(), config=case,
                    hostname=platform.node(), python=sys.executable,
                    scope='pure H2/H4; no operators or inverse flow')
    save(out / 'config.json', metadata)
    save(out / 'status.json', metadata)
    sampler = None
    result = None
    checks = None
    started = time.perf_counter()
    signal.signal(signal.SIGTERM, cancellation_handler)
    signal.signal(signal.SIGINT, cancellation_handler)
    try:
        metadata['source_verification'] = verify_frozen_sources()
        sys.path.insert(0, str(ROOT / 'code'))
        import numpy as np
        import torch
        import torchdiffeq
        from core.h_only_convergence import run_h_only_convergence, measure_h_only
        from h_only_peak_analysis import optimal_peak_record

        device = torch.device(case['device'])
        if device.type != 'cuda' or not torch.cuda.is_available():
            raise RuntimeError('formal H-only experiments require CUDA; no CPU fallback')
        torch.set_num_threads(1)
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        onsite = initial_onsite(case, np)
        onsite_sha256 = hashlib.sha256(onsite.tobytes()).hexdigest()
        verified_onsite = verify_onsite_identity(case, onsite_sha256)
        model = {key: case[key] for key in ('dim', 'd', 'J', 'delta', 'seed')}
        model.update(dis_type=('linear' if case.get('model') == 'linear_fixed_span' else 'random'),
                     onsite=onsite.tolist())
        initialization = dict(case.get('initialization', {}), model=case.get('model', 'random'),
                              onsite_dtype=str(onsite.dtype),
                              onsite_min=float(onsite.min()), onsite_max=float(onsite.max()),
                              actual_span=float(onsite.max() - onsite.min()))
        props = torch.cuda.get_device_properties(device)
        metadata.update(state='running', model=model,
                        onsite_sha256=onsite_sha256, initialization=initialization,
                        versions=dict(torch=torch.__version__, torchdiffeq=torchdiffeq.__version__,
                                      numpy=np.__version__),
                        gpu=dict(name=props.name, total_memory_bytes=props.total_memory,
                                 uuid=str(getattr(props, 'uuid', 'unknown'))))
        save(out / 'config.json', metadata)
        sampler = MemorySampler(torch, device, out, state)
        sampler.start()
        trajectory_digest = hashlib.sha256()
        fields = ('phase', 'step', 'l', 'dl', 'h2_offdiag_max', 'h4_offdiag_max',
                  'h2_max_abs', 'h4_max_abs', 'h2_rms', 'h4_rms', 'h2_fro_norm',
                  'h4_fro_norm', 'h2_finite', 'h4_finite', 'nfe', 'ode_solves', 'elapsed_s')
        with (out / 'progress.jsonl').open('w') as events, \
                (out / 'trajectory_metrics.csv').open('w', newline='') as scalar_stream:
            csv_writer = csv.DictWriter(scalar_stream, fieldnames=fields, extrasaction='ignore')
            csv_writer.writeheader()

            def progress(record):
                if Path(case['cancel_path']).exists():
                    raise Cancelled('experiment CANCEL file exists')
                state.update(record)
                event = dict(record, timestamp=now())
                events.write(json.dumps(event, allow_nan=False) + '\n')
                events.flush()
                if record['phase'] in ('initial', 'step'):
                    csv_writer.writerow(record)
                    scalar_stream.flush()
                    trajectory_digest.update(np.float64(record['l']).tobytes())
                if record['phase'] != 'step' or record['step'] % 40 == 0:
                    save(out / 'progress.json', event)
                    save(out / 'status.json', dict(n=case['n'], phase=case['phase'],
                         state='running', pid=os.getpid(), updated_at=now(), latest=event))

            common = dict(device=device, cutoff=case['cutoff'], rtol=case['rtol'],
                          atol=case['atol'], grid_start=case['grid_start'],
                          grid_reference_end=case['grid_reference_end'],
                          grid_reference_points=case['grid_reference_points'],
                          progress_callback=progress, return_final_h=True)
            if case['phase'] == 'probe':
                result = run_h_only_convergence(case['n'], model, **common)
            else:
                result = measure_h_only(case['n'], model,
                    checkpoint_interval=case['checkpoint_interval'],
                    expected_steps=case['expected_steps'], replay_longest=True, **common)
        final_h = result.pop('final_h')
        final_path = out / 'final_h.npz'
        np.savez_compressed(final_path, **final_h)
        metadata['final_h'] = dict(path=final_path.name,
                                  sha256=hashlib.sha256(final_path.read_bytes()).hexdigest(),
                                  shapes={key: list(value.shape) for key, value in final_h.items()})
        del final_h
        torch.cuda.synchronize(device)
        peak = optimal_peak_record(case['n'], result['steps_evolved'])
        checks = dict(h2_converged=result['H2_offdiag_max'] <= case['cutoff'],
                      no_operators=result['operator_count'] == 0,
                      h4_finite=bool(result['h4_finite']),
                      h2_finite=bool(result['h2_finite']))
        if case['phase'] == 'measure':
            if verified_onsite:
                checks['same_initial_onsite_as_probe'] = True
            checks['same_steps_as_probe'] = result['steps_evolved'] == case['expected_steps']
            checks['same_grid_as_probe'] = trajectory_digest.hexdigest() == case['expected_grid_sha256']
            checks['optimal_dense_peak_payload'] = (result['first_layer_peak_payload_bytes']
                                                     == peak['single_segment_peak_bytes'])
            checks['replay_boundary_consistent'] = (result['steps_evolved'] == 0 or
                result['replay'].get('boundary_consistency_passed') is True)
        if not all(checks.values()):
            raise AssertionError(f'formal case checks failed: {checks}')
        sampler.close()
        record = dict(metadata, state='converged', finished_at=now(), result=result,
                      first_test_optimal_peak=peak, validation=checks,
                      comparison_baseline=dict(kind='derived_dense_trajectory_payload',
                          description=BASELINE_DESCRIPTION,
                          bytes=peak['full_dense_bytes'], actual_allocation=False),
                      actual_grid_sha256=trajectory_digest.hexdigest(),
                      wall_s=time.perf_counter() - started,
                      measured_memory=dict(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                           cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                                           process_rss_sample_peak_bytes=sampler.rss_peak,
                                           sample_errors=sampler.errors),
                      interpretation='H payload peak model and CUDA allocator peak are distinct metrics; '
                                     'H4 residual is recorded, not a convergence condition.')
        save(out / 'result.json', record)
        save(out / 'status.json', dict(n=case['n'], phase=case['phase'], state='converged',
                                      pid=os.getpid(), finished_at=now()))
        return 0
    except BaseException as exc:
        failure = dict(metadata, state='cancelled' if isinstance(exc, Cancelled) else 'failed',
                       finished_at=now(), error=repr(exc), traceback=traceback.format_exc(),
                       last_accepted_or_reported_state=state, wall_s=time.perf_counter() - started)
        if result is not None:
            # Keep numeric/codec evidence even when an acceptance check fails.
            failure['result'] = {key: value for key, value in result.items() if key != 'final_h'}
            failure['validation'] = checks
        save(out / 'result.json', failure)
        save(out / 'status.json', failure)
        print(failure['traceback'], flush=True)
        return 130 if isinstance(exc, Cancelled) else 1
    finally:
        if sampler:
            sampler.close()


def summarize(output, sizes):
    from h_only_peak_analysis import aggregate
    documents = []
    phase_documents = {}
    for phase in ('probe', 'measure'):
        rows = []
        for n in sizes:
            path = output / phase / f'n{n}' / 'result.json'
            rows.append(json.loads(path.read_text()) if path.exists()
                        else dict(n=n, phase=phase, state='pending'))
        phase_documents[phase] = rows
        if phase == 'probe':
            documents = rows
    save(output / 'summary.json', dict(updated_at=now(), comparison_baseline=BASELINE_DESCRIPTION,
                                      probes=aggregate(documents),
                                      phases=phase_documents))
    fields = ('n', 'phase', 'state', 'model', 'd', 'target_span', 'actual_span',
              'baseline_kind', 'Q', 'm', 'k', 'H2_offdiag_max', 'H4_offdiag_max',
              'flow_time', 'checkpoint_dense_bytes', 'checkpoint_encoded_bytes',
              'single_segment_bytes', 'full_trajectory_dense_bytes', 'first_layer_peak_bytes',
              'first_layer_saving', 'second_layer_conditional_saving',
              'total_persistent_saving', 'compressed_plus_one_segment_bytes',
              'compressed_peak_saving', 'cuda_peak_allocated_bytes')
    with (output / 'first_test_data.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for phase, documents in phase_documents.items():
            for doc in documents:
                row = dict(n=doc['n'], phase=phase, state=doc['state'])
                config, initialization = doc.get('config', {}), doc.get('initialization', {})
                row.update(model=config.get('model', 'random' if config else None), d=config.get('d'),
                           target_span=config.get('linear_span'),
                           actual_span=initialization.get('actual_span'),
                           baseline_kind='derived_dense_trajectory_payload')
                if doc['state'] == 'converged':
                    r = doc['result']
                    m, n = r['steps_evolved'], doc['n']
                    from math import isqrt
                    q, a = m + 1, 4 * (n*n + n**4)
                    k = isqrt(q) if m else None
                    K = (m + k - 1)//k + 1 if m else 1
                    S = k + int(m % k == 0) if m else 0
                    row.update(Q=q, m=m, k=k, H2_offdiag_max=r['H2_offdiag_max'],
                               H4_offdiag_max=r['H4_offdiag_max'], flow_time=r['flow_time_reached'],
                               checkpoint_dense_bytes=K*a, single_segment_bytes=S*a,
                               full_trajectory_dense_bytes=q*a, first_layer_peak_bytes=(K+S)*a,
                               first_layer_saving=1-(K+S)/q,
                               checkpoint_encoded_bytes=r.get('checkpoint_cpu_bytes'),
                               cuda_peak_allocated_bytes=doc['measured_memory']['cuda_peak_allocated_bytes'])
                    if phase == 'measure':
                        encoded = r['checkpoint_cpu_bytes']
                        replay_bytes = r['replay'].get('retained_payload_bytes', 0)
                        row.update(second_layer_conditional_saving=1-encoded/(K*a),
                                   total_persistent_saving=1-encoded/(q*a),
                                   compressed_plus_one_segment_bytes=encoded+replay_bytes,
                                   compressed_peak_saving=1-(encoded+replay_bytes)/(q*a))
                writer.writerow(row)


def suite(args):
    selected_model = getattr(args, 'model', 'random')
    linear_span = getattr(args, 'linear_span', 3.)
    case_initializations = {n: initialization_parameters(n, selected_model, linear_span)
                            for n in args.n_values}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'suite_status.json'
    if status_path.exists():
        raise ValueError('refusing to overwrite an existing suite')
    status = dict(state='running', started_at=now(), pid=os.getpid(),
                  n_values=args.n_values, stages=[], configuration=dict(
                      model=selected_model, dim=2,
                      d=1. if selected_model == 'random' else 'W / (n - 1); n=1: 0',
                      linear_span=linear_span if selected_model == 'linear_fixed_span' else None,
                      initialization_by_n={str(n): value for n, value in case_initializations.items()},
                      comparison_baseline=BASELINE_DESCRIPTION,
                      J=1., delta=.1, seed=42,
                      h2_cutoff=1e-3, h4_cutoff=None, rtol=1e-6, atol=1e-6,
                      time_cap=None, total_step_cap=None, checkpoint_interval_cap=None,
                      ode_max_step=None, phase_order=['all_probes', 'all_optimal_measurements']))
    save(status_path, status)
    failures = []
    process = None
    signal.signal(signal.SIGTERM, cancellation_handler)
    signal.signal(signal.SIGINT, cancellation_handler)
    try:
        for phase in ('probe', 'measure'):
            for n in args.n_values:
                if (output.parent / 'CANCEL').exists():
                    raise Cancelled('experiment CANCEL file exists')
                probe = None
                if phase == 'measure':
                    probe_path = output / 'probe' / f'n{n}' / 'result.json'
                    probe = json.loads(probe_path.read_text())
                    if probe['state'] != 'converged':
                        blocked = dict(phase=phase, n=n, state='blocked_by_probe_failure',
                                       reason='A valid converged probe is required to choose exact k.')
                        status['stages'].append(blocked)
                        save(output / phase / f'n{n}' / 'result.json', blocked)
                        save(output / phase / f'n{n}' / 'status.json', blocked)
                        save(status_path, status)
                        summarize(output, args.n_values)
                        continue
                out = output / phase / f'n{n}'
                out.mkdir(parents=True)
                case = dict(n=n, phase=phase, output=str(out), device=args.device,
                            dim=2, d=1., J=1., delta=.1, seed=42, cutoff=1e-3,
                            rtol=1e-6, atol=1e-6, grid_start=1e-3,
                            grid_reference_end=1000., grid_reference_points=10000,
                            cancel_path=str(output.parent / 'CANCEL'))
                case.update(case_initializations[n])
                if probe:
                    from math import isqrt
                    m = probe['result']['steps_evolved']
                    case.update(checkpoint_interval=isqrt(m+1) if m else 1,
                                expected_steps=m, expected_grid_sha256=probe['actual_grid_sha256'])
                    if probe.get('onsite_sha256') is not None:
                        case['expected_onsite_sha256'] = probe['onsite_sha256']
                save(out / 'case.json', case)
                stage = dict(n=n, phase=phase, state='running', started_at=now(), directory=str(out))
                status['stages'].append(stage)
                command = [sys.executable, str(Path(__file__).resolve()), '--case', str(out / 'case.json')]
                with (out / 'worker.log').open('w') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT)
                    stage['pid'] = process.pid
                    status.update(active_pid=process.pid, active_n=n, active_phase=phase, updated_at=now())
                    save(status_path, status)
                    code = process.wait()
                if not (out / 'result.json').exists():
                    missing = dict(n=n, phase=phase, state='failed', exit_code=code,
                                   error='Worker exited without a result; inspect worker.log',
                                   finished_at=now())
                    save(out / 'result.json', missing)
                    save(out / 'status.json', missing)
                    code = code or 1
                stage.update(state='completed' if code == 0 else 'failed', exit_code=code, finished_at=now())
                status.update(active_pid=None, updated_at=now())
                if code:
                    failures.append(dict(n=n, phase=phase, exit_code=code))
                save(status_path, status)
                summarize(output, args.n_values)
                if code == 130:
                    raise Cancelled('case cancelled')
        status.update(state='completed' if not failures else 'completed_with_failures',
                      finished_at=now(), failures=failures)
        save(status_path, status)
        summarize(output, args.n_values)
        return 0 if not failures else 1
    except BaseException as exc:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        status.update(state='cancelled' if isinstance(exc, Cancelled) else 'failed',
                      finished_at=now(), error=repr(exc), traceback=traceback.format_exc())
        save(status_path, status)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--n-values', nargs='+', type=int, default=[1,4,9,16,25,36,49])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--model', choices=('random', 'linear_fixed_span'), default='random')
    parser.add_argument('--linear-span', type=float, default=3.,
                        help='fixed endpoint onsite difference W for linear_fixed_span; must be > 0')
    parser.add_argument('--case', type=Path)
    args = parser.parse_args()
    if args.case:
        return worker(args.case)
    if args.output is None:
        parser.error('--output is required for a suite')
    if not math.isfinite(args.linear_span) or args.linear_span <= 0:
        parser.error('linear-span must be finite and positive')
    if not args.n_values or len(set(args.n_values)) != len(args.n_values):
        parser.error('n-values must be a nonempty unique list')
    from math import isqrt
    if any(n < 1 or isqrt(n)**2 != n for n in args.n_values):
        parser.error('n-values must be square 2D sizes')
    return suite(args)


if __name__ == '__main__':
    raise SystemExit(main())

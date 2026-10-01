"""Long GPU scheduling experiments using saved CPU-case inputs, never CPU flow.

The supervisor runs cases sequentially in isolated subprocesses. Progress is
written throughout each flow; full per-segment data is retained for analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def summarize_rows(rows, gpu_ids, h_rank):
    """Device intervals; no subtraction of host timestamps from device times."""
    if not rows:
        return dict(segment_count=0)
    r_work = sum(r['h_gpu_cycle_s'] for r in rows)
    r_gap = sum(r['r_between_segments_gpu_s'] for r in rows)
    exposed = sum(r.get('checkpoint_exposed_wait_gpu_s', 0.0) for r in rows)
    remote = []
    for rank, gpu_id in enumerate(gpu_ids):
        if rank == h_rank:
            continue
        compute = sum(r['consumer_gpu_compute_s'][rank] for r in rows)
        between = sum(r['consumer_gpu_between_segments_gpu_s'][rank] for r in rows)
        dependency = sum(r['consumer_gpu_data_wait_s'][rank] for r in rows)
        remote.append(dict(gpu_id=gpu_id, compute_interval_s=compute,
            between_segments_s=between, dependency_wait_s=dependency,
            gap_fraction=(between + dependency) / max(compute + between + dependency, 1e-12)))
    return dict(segment_count=len(rows), first_index=rows[0]['index'], last_index=rows[-1]['index'],
        reverse_start_l=rows[0]['reverse_start_l'], reverse_end_l=rows[-1]['reverse_end_l'],
        r_cycle_s=r_work, r_between_segments_s=r_gap,
        r_gap_fraction=r_gap / max(r_gap + r_work, 1e-12),
        r_checkpoint_exposed_wait_s=exposed,
        r_checkpoint_not_ready_count=sum(r['checkpoint_ready_before_recompute'] is False for r in rows),
        r_checkpoint_host_wait_s=sum(r['checkpoint_prefetch_host_wait_s'] for r in rows),
        r_credit_host_wait_s=sum(r['producer_credit_wait_s'] for r in rows),
        r_migration_gate_host_wait_s=sum(r.get('producer_scheduling_wait_s', 0.0) for r in rows),
        r_post_h_gap_s=sum(r['r_post_h_gpu_gap_s'] for r in rows),
        batch_layouts=[list(counts) for counts in sorted({tuple(r['operator_batch_sizes']) for r in rows})],
        remote=remote)


def summarize(result):
    rows = result['reverse_segment_records']
    total = len(rows)
    # Explicitly separate startup/drain. The middle is an analysis window,
    # not a claim that nonuniform ODE costs have become stationary.
    trim = min(max(4, math.ceil(total * 0.1)), total // 3)
    middle = rows[trim:total - trim] if trim else rows
    rendezvous = result['telemetry']['rebalance_rendezvous']
    affected = set()
    for event in rendezvous:
        affected.update(range(event['requested_after'] + 1, event['boundary'] + 2))
    clean = [r for r in middle if r['index'] not in affected]
    gpu_ids, rank = result['reverse_operator_gpu_ids'], result['reverse_h_recompute_gpu_rank']
    return dict(
        definitions=dict(trim_segments_each_end=trim,
            middle='central segment window; inspect subwindows for changing ODE workload',
            without_migration='middle excluding requested_after+1 through boundary+1; attribution mask only',
            compute='CUDA event interval, may include host submission gaps; not SM utilization',
            dependency_wait='waiting after task submission; does not isolate D2D bandwidth'),
        startup=summarize_rows(rows[:trim], gpu_ids, rank),
        middle=summarize_rows(middle, gpu_ids, rank),
        middle_without_migration=summarize_rows(clean, gpu_ids, rank),
        drain=summarize_rows(rows[total-trim:] if trim else [], gpu_ids, rank),
        windows=[summarize_rows(middle[i:i+8], gpu_ids, rank)
                 for i in range(0, len(middle), 8)],
        migration_count=len(rendezvous),
        migrations_applied=sum(bool(event['moved']) for event in rendezvous),
        slot_changes=result['telemetry']['segment_slot_changes'],
        final_batches=result['reverse_batch_sizes'])


class ProgressWriter:
    """Host-only callback enqueues immutable records; I/O is off the flow path."""
    def __init__(self, path, name):
        self.path, self.name = Path(path), name
        self.inbox = queue.SimpleQueue()
        self.error = None
        self.thread = threading.Thread(target=self._run, name='long-run-progress', daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __call__(self, record):
        self.inbox.put(record)

    def _run(self):
        try:
            with (self.path / 'progress.jsonl').open('w', buffering=1) as handle:
                while True:
                    record = self.inbox.get()
                    if record is None:
                        break
                    item = dict(record, case=self.name, recorded_at=time.time())
                    handle.write(json.dumps(item, allow_nan=False) + '\n')
                    write_json(self.path / 'status.json', dict(state='running', pid=os.getpid(), **item))
                    if item['phase'] == 'reverse':
                        print(f"[{self.name}] reverse {item['completed_segments']}/{item['total_segments']} "
                              f"elapsed={item['elapsed_s']:.1f}s slots={item['active_slots']} "
                              f"batch={item['record']['operator_batch_sizes']}", flush=True)
                    else:
                        print(f"[{self.name}] {item['phase']} step={item['step']} "
                              f"l={item['flow_time']:.5g} H2_off={item['h2_offdiag_max']:.3g} "
                              f"elapsed={item['elapsed_s']:.1f}s", flush=True)
        except Exception:
            self.error = traceback.format_exc()

    def __exit__(self, *_):
        self.inbox.put(None)
        self.thread.join()
        if self.error:
            raise RuntimeError(self.error)


def find_source(n, disorder):
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError('n must be a 2D square')
    candidates = sorted((ROOT / 'test_imb/datas/cpu_0/dim_2' / f'L_{side}' /
        f'dis_type_{disorder}').glob('dis_1/J_1/delta_0.1/seed_42/lmax_1000/qmax_10000/cutoff_0.001/*.json'))
    if not candidates:
        raise ValueError(f'No saved CPU parameter case for n={n}, {disorder}')
    return candidates[-1]


def load_parameters(n, disorder, reference_size=None):
    """Use an exact saved case, or explicitly scale a reference's lattice size.

    Never synthesize CPU timing data. A scaled case has no saved CPU baseline.
    """
    if n < 1 or math.isqrt(n)**2 != n:
        raise ValueError('n must be a positive 2D square')
    try:
        source = find_source(n, disorder)
        mode = 'saved_case'
    except ValueError:
        if reference_size is None:
            raise
        source = find_source(reference_size, disorder)
        mode = 'scaled_reference'
    saved = json.loads(source.read_text())
    config = dict(saved['config'])
    config['L'] = math.isqrt(n)
    provenance = dict(parameter_mode=mode, parameter_source=str(source),
        parameter_reference_n=int(saved['branch_0']['n']),
        saved_cpu_source=str(source) if mode == 'saved_case' else None)
    return config, float(saved['branch_0'].get('t_val', 0.0)), provenance


def worker(args):
    # Environment is selected by the launcher, not reconstructed here.
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import numpy as np
    import torch
    import importlib
    sys.path.insert(0, str(ROOT / 'code'))
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    torch.set_num_threads(1)
    ids = tuple(int(v) for v in args.gpu_ids.split(','))
    if not torch.cuda.is_available() or any(v < 0 or v >= torch.cuda.device_count() for v in ids):
        raise ValueError('requested GPU IDs are unavailable')
    config, saved_time, provenance = load_parameters(
        args.n, args.disorder, args.parameter_reference_size)
    t_val = saved_time if args.t_val is None else args.t_val
    grid = np.logspace(-3, np.log10(float(config['lmax'])), int(config['qmax']))
    if args.max_grid_points is not None:
        grid = grid[:args.max_grid_points]
    if args.disorder != 'linear':
        # Use the original initialized arrays for the exact same random sample.
        # This is initialization only; the CPU never integrates a flow.
        from models.models import hamiltonian
        os.environ['PYFLOW_SEED'] = str(config['seed'])
        ham = hamiltonian('spinless fermion', args.disorder, intr=True)
        ham.build(args.n, int(config['dim']), float(config['dis']), float(config['J']),
                  x=0.0, delta=float(config['delta']))
    else:
        ham = dict(dim=config['dim'], dis_type=config['dis_type'], d=config['dis'],
                   J=config['J'], delta=config['delta'], seed=config['seed'], x=0.0)
    parameters = dict(n=args.n, gpu_ids=list(ids), **provenance,
        model=dict(config), grid_mode='exact_saved_positive_log_grid',
        grid_points=len(grid), grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        t_val=t_val, ckpt_step=args.ckpt_step, initial_slots=args.slots,
        adaptive_scheduling=not args.no_adaptive, adaptive_window=args.adaptive_window,
        solver='dopri5', rtol=1e-6, atol=1e-6, compression='auto',
        flow_source_sha256=hashlib.sha256(Path(flow.__file__).read_bytes()).hexdigest(),
        scheduling_source_sha256=hashlib.sha256(
            (ROOT/'code/core/memory_pipeline_scheduling.py').read_bytes()).hexdigest(),
        compression_source_sha256=hashlib.sha256(
            (ROOT/'code/core/checkpoint_compression.py').read_bytes()).hexdigest(),
        python=sys.executable, torch_version=torch.__version__,
        started_at=time.time(), cpu_flow_executed=False)
    outdir = args.output.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'result.json').exists() or (outdir / 'progress.jsonl').exists():
        raise ValueError(f'refusing to overwrite existing run {outdir}')
    write_json(outdir / 'config.json', parameters)
    write_json(outdir / 'status.json', dict(state='starting', pid=os.getpid(), **parameters))
    for dev in ids:
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
    started = time.perf_counter()
    try:
        with ProgressWriter(outdir, outdir.name) as progress:
            result = flow.flow_imb_memory_pipeline(args.n, ham, grid, len(grid), config['cutoff'],
                gpu_ids=ids, t_val=t_val, ckpt_step=args.ckpt_step,
                segment_slots=args.slots, max_segment_slots=8,
                adaptive_window=args.adaptive_window, adaptive_scheduling=not args.no_adaptive,
                rtol=1e-6, atol=1e-6, checkpoint_compression='auto',
                diagnostics=False, return_operators=False, progress_callback=progress)
        scalar_fields = ('elapsed_s', 'steps_evolved', 'converged', 'flow_time_reached',
            'H2_offdiag_max', 'H4_offdiag_max', 'timing', 'transfers', 'telemetry',
            'nfe', 'ode_solves', 'checkpoint_count', 'checkpoint_cpu_bytes',
            'checkpoint_writer_metrics',
            'checkpoint_formats', 'segment_slots_initial', 'segment_slots',
            'reverse_batch_sizes', 'reverse_batch_site_ids', 'reverse_operator_gpu_ids',
            'reverse_h_recompute_gpu_rank', 'reverse_h_recompute_gpu_id',
            'reverse_operator_rebalance_history', 'reverse_segment_records',
            'reverse_operator_scheduling_policy',
            'peak_allocated_bytes', 'initialization_metadata', 'gpu_topology')
        outputs_finite = all(np.isfinite(np.asarray(result[key])).all()
                             for key in ('Density', 'H0_diag', 'Hint', 'Imbalance'))
        numeric = dict(imbalance=float(result['Imbalance']) if np.isfinite(result['Imbalance']) else None,
            density=[float(v) if np.isfinite(v) else None for v in result['Density']],
            outputs_finite=bool(outputs_finite))
        report = dict(config=parameters, wall_s=time.perf_counter() - started,
            result={key: result[key] for key in scalar_fields}, outputs=numeric,
            summary=summarize(result))
        write_json(outdir / 'result.json', report)
        write_json(outdir / 'status.json', dict(state='complete', pid=os.getpid(),
            wall_s=report['wall_s'], converged=result['converged'], outputs_finite=bool(outputs_finite),
            reverse_wall_s=result['timing']['backward_pipeline_s'], completed_at=time.time()))
        print(json.dumps(dict(complete=str(outdir), wall_s=report['wall_s'],
            reverse_s=result['timing']['backward_pipeline_s'], summary=report['summary']), indent=2), flush=True)
    except Exception:
        peaks = {}
        for dev in ids:
            try:
                peaks[str(dev)] = int(torch.cuda.max_memory_allocated(dev))
            except Exception:
                pass
        write_json(outdir / 'status.json', dict(state='failed', pid=os.getpid(),
            elapsed_s=time.perf_counter() - started, error=traceback.format_exc(),
            peak_allocated_bytes=peaks, failed_at=time.time()))
        raise


def gpu_snapshot(gpu_ids):
    """Best-effort device context for long-run slowdowns; never gates the worker."""
    snapshot = dict(timestamp=time.time())
    queries = dict(
        devices=['--id', gpu_ids,
            '--query-gpu=index,uuid,utilization.gpu,utilization.memory,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu'],
        processes=['--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory'])
    for key, query in queries.items():
        try:
            result = subprocess.run(['nvidia-smi', *query, '--format=csv'],
                capture_output=True, text=True, timeout=4, check=False)
            snapshot[key] = result.stdout.splitlines()
            if result.returncode:
                snapshot[key+'_error'] = result.stderr.strip()
        except (OSError, subprocess.TimeoutExpired) as exc:
            snapshot[key+'_error'] = str(exc)
    return snapshot


def supervise(args):
    outdir = args.output.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'suite_status.json').exists():
        raise ValueError(f'refusing to overwrite existing suite {outdir}')
    cases = [int(v) for v in args.sizes.split(',')]
    plan = [dict(n=n, name=f'n{n}_{len(args.gpu_ids.split(","))}gpu_slots{args.slots}') for n in cases]
    status = dict(state='running', supervisor_pid=os.getpid(), started_at=time.time(),
                  plan=plan, completed=[], active=None)
    write_json(outdir / 'suite_status.json', status)
    for item in plan:
        target = outdir / item['name']
        target.mkdir()
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', '--n', str(item['n']),
               '--gpu-ids', args.gpu_ids, '--slots', str(args.slots),
               '--ckpt-step', str(args.ckpt_step), '--adaptive-window', str(args.adaptive_window),
               '--disorder', args.disorder, '--output', str(target)]
        if args.no_adaptive:
            cmd.append('--no-adaptive')
        if args.parameter_reference_size is not None:
            cmd.extend(['--parameter-reference-size', str(args.parameter_reference_size)])
        if args.t_val is not None:
            cmd.extend(['--t-val', str(args.t_val)])
        if args.max_grid_points is not None:
            cmd.extend(['--max-grid-points', str(args.max_grid_points)])
        with (target / 'run.log').open('w') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            status['active'] = dict(**item, pid=process.pid, started_at=time.time())
            write_json(outdir / 'suite_status.json', status)
            print(f'START {item["name"]} pid={process.pid}', flush=True)
            while process.poll() is None:
                status['heartbeat_at'] = time.time()
                status_path = target / 'status.json'
                if status_path.exists():
                    status['active']['progress'] = json.loads(status_path.read_text())
                write_json(outdir / 'suite_status.json', status)
                with (target / 'gpu_metrics.jsonl').open('a') as metrics:
                    metrics.write(json.dumps(gpu_snapshot(args.gpu_ids))+'\n')
                time.sleep(15)
        status['completed'].append(dict(**item, returncode=process.returncode, completed_at=time.time()))
        status['active'] = None
        write_json(outdir / 'suite_status.json', status)
        print(f'FINISH {item["name"]} returncode={process.returncode}', flush=True)
        if process.returncode:
            status['state'] = 'failed'
            write_json(outdir / 'suite_status.json', status)
            return 1
    status.update(state='complete', completed_at=time.time())
    write_json(outdir / 'suite_status.json', status)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sizes', default='25,36')
    parser.add_argument('--gpu-ids', default='0,1,2,3')
    parser.add_argument('--slots', type=int, default=2)
    parser.add_argument('--ckpt-step', type=int, default=80)
    parser.add_argument('--adaptive-window', type=int, default=4)
    parser.add_argument('--disorder', choices=('linear', 'random'), default='linear')
    parser.add_argument('--parameter-reference-size', type=int,
                        help='when no saved case exists, inherit this size\'s parameters and change only L')
    parser.add_argument('--t-val', type=float)
    parser.add_argument('--no-adaptive', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--n', type=int, default=25, help=argparse.SUPPRESS)
    parser.add_argument('--max-grid-points', type=int, help='validation only: truncate the saved grid')
    args = parser.parse_args()
    if args.slots < 1 or args.slots > 8 or args.ckpt_step < 1 or args.adaptive_window < 2:
        parser.error('require slots 1..8, positive ckpt-step, adaptive-window >= 2')
    if args.max_grid_points is not None and args.max_grid_points < 2:
        parser.error('max-grid-points must be >= 2')
    if args.worker:
        worker(args)
        return 0
    return supervise(args)


if __name__ == '__main__':
    raise SystemExit(main())

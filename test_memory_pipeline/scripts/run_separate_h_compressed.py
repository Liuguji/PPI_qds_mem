"""Run the separate-H, compressed, all-site forward baseline on one CUDA GPU.

Each case is a fresh process. No reverse evolution, operator batching,
trajectory replay, automatic retry, or numerical fallback is performed.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def frozen_sources():
    files = sorted((ROOT / 'code').rglob('*.py')) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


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
               JAX_ENABLE_X64='false', PYFLOW_FLOAT32='1', PYTHONUNBUFFERED='1',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    return env


def serialize(value, np, arrays, key='result'):
    if isinstance(value, np.ndarray):
        arrays[key] = value
        return dict(npz_key=key, shape=list(value.shape), dtype=str(value.dtype),
                    sha256=hashlib.sha256(value.tobytes()).hexdigest())
    if isinstance(value, dict):
        return {str(k): serialize(v, np, arrays, key + '/' + str(k)) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serialize(v, np, arrays, key + '/' + str(i)) for i, v in enumerate(value)]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Sampler:
    def __init__(self, torch, directory, state, interval):
        import psutil
        self.torch, self.directory, self.state = torch, directory, state
        self.process = psutil.Process()
        self.interval, self.started = interval, time.perf_counter()
        self.stop = threading.Event()
        self.thread = None
        self.rss_peak = 0
        self.errors = []
        self.fields = ('timestamp', 'elapsed_s', 'phase', 'step', 'site',
                       'process_rss_bytes', 'allocated_bytes', 'reserved_bytes',
                       'peak_allocated_bytes', 'peak_reserved_bytes')

    def sample(self, writer, stream):
        row = dict(timestamp=now(), elapsed_s=time.perf_counter() - self.started,
                   phase=self.state.get('phase'), step=self.state.get('step'),
                   site=self.state.get('site'), process_rss_bytes=self.process.memory_info().rss,
                   allocated_bytes=self.torch.cuda.memory_allocated(0),
                   reserved_bytes=self.torch.cuda.memory_reserved(0),
                   peak_allocated_bytes=self.torch.cuda.max_memory_allocated(0),
                   peak_reserved_bytes=self.torch.cuda.max_memory_reserved(0))
        self.rss_peak = max(self.rss_peak, row['process_rss_bytes'])
        writer.writerow(row)
        stream.flush()

    def start(self):
        def loop():
            with (self.directory / 'memory_samples.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=self.fields)
                writer.writeheader()
                while True:
                    try:
                        self.sample(writer, stream)
                    except Exception as exc:
                        self.errors.append(repr(exc))
                    if self.stop.wait(self.interval):
                        break
        self.thread = threading.Thread(target=loop, daemon=True, name='separate-forward-sampler')
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=10)


def worker(case_path):
    config = json.loads(Path(case_path).read_text())
    output = Path(config['output'])
    state = dict(phase='initializing', step=0)
    metadata = dict(started_at=now(), status='initializing', completed=False,
                    config=config, host=platform.node(), python=sys.executable,
                    source_sha256=frozen_sources(),
                    measurement_scope='all-site forward only, separate fixed-left H/O; checkpoint finish included',
                    limitations=[
                        'One measurement per case unless repeats explicitly requested; no inferred full-run times.',
                        'O uses its own error controller; joint H-only timings are not a pure scheduling comparison.',
                        'Fine-grained host submit times are not synchronized device service times.',
                        'Periodic RSS/allocator samples can miss transients; native CUDA peaks are also saved.',
                        'Historical joint runs may use different instrumentation and host load.'])
    save(output / 'config.json', metadata)
    sampler, torch = None, None
    started = time.perf_counter()

    def progress(record):
        state.update(record)
        event = dict(record, timestamp=now(), worker_elapsed_s=time.perf_counter() - started)
        with (output / 'progress.jsonl').open('a') as stream:
            stream.write(json.dumps(event, allow_nan=False) + '\n')
        save(output / 'progress.json', event)
        print(json.dumps(event), flush=True)

    try:
        sys.path.insert(0, str(ROOT / 'code'))
        import numpy as np
        import torch
        import torchdiffeq
        from core.separate_h_compressed import run_separate_h_compressed
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for the formal baseline')
        torch.set_num_threads(1)
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision('highest')
        torch.cuda.reset_peak_memory_stats(0)
        props = torch.cuda.get_device_properties(0)
        metadata.update(versions=dict(torch=torch.__version__, torchdiffeq=torchdiffeq.__version__,
                                      numpy=np.__version__),
                        gpu=dict(name=props.name, total_memory_bytes=props.total_memory,
                                 uuid=str(getattr(props, 'uuid', 'unknown'))),
                        status='running', pid=os.getpid())
        save(output / 'config.json', metadata)
        sampler = Sampler(torch, output, state, config['sample_interval'])
        sampler.start()
        grid = np.concatenate(([0.0], np.logspace(-3, np.log10(config['lmax']),
                                                  config['grid_points'] - 1)))
        metadata['grid_sha256'] = hashlib.sha256(grid.tobytes()).hexdigest()
        result = run_separate_h_compressed(
            config['n'], dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42), grid,
            device='cuda:0', cutoff=config['cutoff'], rtol=config['rtol'], atol=config['atol'],
            ckpt_step=config['ckpt_step'], checkpoint_compression='auto',
            compression_device='auto', compression_queue_size=2, async_checkpoint_d2h=True,
            check_operator_finite=True, progress_interval=40, progress_callback=progress)
        n, steps = config['n'], result['steps_evolved']
        checks = dict(converged=result['converged'] is True,
                      all_sites=result['operator_count'] == n,
                      exact_site_coverage=result['site_steps'] == [steps] * n,
                      h_once_per_interval=result['ode_solves']['hamiltonian'] == steps,
                      independent_o_solves=result['ode_solves']['operator_forward'] == n * steps,
                      no_trajectory_replay=result['forward_trajectory_decode_count'] == 0
                          and result['hamiltonian_recomputations'] == 0,
                      expected_checkpoints=result['checkpoint_steps'] == sorted(set(
                          [0, steps] + list(range(config['ckpt_step'], steps + 1, config['ckpt_step'])))),
                      compressed_cpu_storage=result['checkpoint_cpu_bytes'] > 0
                          and result['checkpoint_gpu_bytes'] == 0
                          and result['checkpoint_compression'] == 'auto')
        arrays = {}
        metadata['result'] = serialize(result, np, arrays)
        np.savez(output / 'arrays.npz', **arrays)
        metadata['checks'] = checks
        if not all(checks.values()):
            raise RuntimeError('Formal acceptance failed: ' + str(checks))
        metadata.update(status='forward_converged_completed', completed=True)
    except BaseException as exc:
        metadata.update(status='failed', completed=False, error=repr(exc),
                        failure_stage=state.copy(), traceback=traceback.format_exc(),
                        is_cuda_oom=(torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError))
                            or 'cuda out of memory' in str(exc).lower())
        traceback.print_exc()
    finally:
        if sampler:
            sampler.close()
            metadata.update(process_rss_sample_peak_bytes=sampler.rss_peak,
                            sampler_errors=sampler.errors)
        if torch is not None and torch.cuda.is_available():
            try:
                metadata['gpu_memory'] = dict(
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
            except Exception as exc:
                metadata['gpu_memory_error'] = repr(exc)
        metadata.update(finished_at=now(), worker_elapsed_s=time.perf_counter() - started)
        save(output / 'result.json', metadata)
    return 0 if metadata['completed'] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--n-values', type=int, nargs='+', default=[9, 16, 25, 36, 49])
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--grid-points', type=int, default=10000)
    parser.add_argument('--lmax', type=float, default=1000.)
    parser.add_argument('--cutoff', type=float, default=1e-3)
    parser.add_argument('--rtol', type=float, default=1e-6)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--ckpt-step', type=int, default=40)
    parser.add_argument('--sample-interval', type=float, default=.5)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.output is None:
        parser.error('--output is required')
    if (args.repeats < 1 or args.grid_points < 2 or args.ckpt_step < 1
            or args.sample_interval <= 0 or any(n < 1 or int(n**.5)**2 != n for n in args.n_values)):
        parser.error('invalid size, grid, repeat count, checkpoint interval or sample interval')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    expected_sources = frozen_sources()
    status = dict(status='running', started_at=now(), pid=os.getpid(),
                  config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  source_sha256=expected_sources, cases=[])
    save(output / 'suite_status.json', status)
    for n in args.n_values:
        for repeat in range(1, args.repeats + 1):
            if (output / 'CANCEL').exists():
                status.update(status='cancelled', finished_at=now())
                save(output / 'suite_status.json', status)
                return 1
            if frozen_sources() != expected_sources:
                raise RuntimeError('Sources changed during the experiment')
            directory = output / ('n%d_run%d' % (n, repeat))
            directory.mkdir()
            case = dict(n=n, repeat=repeat, output=str(directory),
                        **{k: getattr(args, k) for k in ('grid_points', 'lmax', 'cutoff', 'rtol',
                                                        'atol', 'ckpt_step', 'sample_interval')})
            save(directory / 'case.json', case)
            command = [sys.executable, str(Path(__file__).resolve()), '--worker', str(directory / 'case.json')]
            record = dict(n=n, repeat=repeat, directory=str(directory), command=command, started_at=now())
            status['cases'].append(record)
            with (directory / 'worker.log').open('w') as log:
                process = subprocess.Popen(command, cwd=ROOT, env=environment(),
                                           stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                record['pid'] = process.pid
                status.update(active_n=n, active_pid=process.pid)
                save(output / 'suite_status.json', status)
                code = process.wait()
            record.update(exit_code=code, finished_at=now())
            result_path = directory / 'result.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            record.update(completed=result.get('completed', False),
                          timing=result.get('result', {}).get('timing'),
                          gpu_memory=result.get('gpu_memory'), error=result.get('error'))
            status.update(active_pid=None)
            save(output / 'suite_status.json', status)
            if code or not record['completed']:
                status.update(status='failed', finished_at=now())
                save(output / 'suite_status.json', status)
                return 1
    status.update(status='completed', finished_at=now())
    save(output / 'suite_status.json', status)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

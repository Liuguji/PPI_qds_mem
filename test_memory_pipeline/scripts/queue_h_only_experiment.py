#!/usr/bin/env python3
"""Wait for a previous experiment and idle GPUs before running a frozen H suite.

The controller uses only the standard library and nvidia-smi. It never imports
CUDA libraries or signals predecessor processes. Run it in a new experiment
directory containing sources/ and a sha256sum-format manifest.sha256.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import signal
import subprocess
import sys
import time
import traceback


TERMINAL = frozenset({'completed', 'failed', 'cancelled'})
HISTORICAL_PIDS = frozenset({45024, 45169})
REQUIRED_SOURCES = frozenset({
    'test_memory_pipeline/scripts/queue_h_only_experiment.py',
    'test_memory_pipeline/scripts/test_h_only_convergence.py',
    'test_memory_pipeline/scripts/run_h_only_experiment.py',
})


class Cancelled(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def read_object(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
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
               JAX_ENABLE_X64='false', PYFLOW_FLOAT32='1', PYTHONUNBUFFERED='1',
               XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    return env


def manifest_entries(raw):
    """Accept sha256sum output, with paths relative to sources/ or ROOT."""
    entries = {}
    for line in raw.decode('utf-8').splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r'([0-9a-fA-F]{64}) [ *](.+)', line)
        if not match:
            raise ValueError('Invalid manifest.sha256 line')
        digest, name = match.groups()
        if name.startswith('sources/'):
            name = name[len('sources/'):]
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or
                not relative.parts or '\\' in name or str(relative) != name):
            raise ValueError(f'Unsafe manifest path: {name!r}')
        if name in entries:
            raise ValueError(f'Duplicate manifest path: {name}')
        entries[name] = digest.lower()
    missing = REQUIRED_SOURCES - entries.keys()
    if missing:
        raise ValueError(f'Manifest omits required scripts: {sorted(missing)}')
    return entries


def verify_sources(root, original_manifest):
    raw = (root / 'manifest.sha256').read_bytes()
    if raw != original_manifest:
        raise RuntimeError('Frozen manifest.sha256 changed after controller startup')
    entries = manifest_entries(raw)
    sources = (root / 'sources').resolve(strict=True)
    for name, expected in entries.items():
        path = sources / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise RuntimeError(f'Frozen source is missing or symlinked: {name}')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Frozen source hash mismatch: {name}')
    return len(entries)


def predecessor_pids(status):
    """Include every recorded stage PID, including the known historical driver."""
    pids = set(HISTORICAL_PIDS)

    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ('pid', 'active_pid') and item is not None:
                    if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
                        raise ValueError(f'Invalid predecessor {key}: {item!r}')
                    pids.add(item)
                elif isinstance(item, (dict, list)):
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(status)
    if not isinstance(status.get('pid'), int) or not isinstance(status.get('stages'), list):
        raise ValueError('Predecessor status must contain its driver pid and stages')
    return sorted(pids)


def inspect_predecessor_pid(pid, predecessor_root, proc_root=Path('/proc')):
    """Recognize zombies and PID reuse without sending a signal to any process."""
    directory = proc_root / str(pid)
    try:
        stat = (directory / 'stat').read_text()
    except FileNotFoundError:
        return dict(pid=pid, state='absent', live=False)
    # comm can contain spaces and parentheses; the final ')' ends that field.
    fields = stat[stat.rfind(')') + 2:].split()
    if len(fields) < 20:
        raise ValueError(f'Cannot parse /proc/{pid}/stat')
    state, start_ticks = fields[0], int(fields[19])
    if state in ('Z', 'X', 'x'):
        return dict(pid=pid, state='zombie_or_dead', live=False, start_ticks=start_ticks)
    try:
        command = (directory / 'cmdline').read_bytes().replace(b'\x00', b' ').decode(
            'utf-8', errors='replace')
        cwd = str((directory / 'cwd').resolve(strict=True))
        current_stat = (directory / 'stat').read_text()
    except FileNotFoundError:
        if not directory.exists():
            return dict(pid=pid, state='exited_during_check', live=False)
        raise RuntimeError(f'Cannot identify still-existing predecessor PID {pid}')
    current_fields = current_stat[current_stat.rfind(')') + 2:].split()
    if len(current_fields) < 20 or int(current_fields[19]) != start_ticks:
        raise RuntimeError(f'PID {pid} changed during inspection; retry required')
    root = str(predecessor_root)
    belongs = root in command or cwd == root or cwd.startswith(root + '/')
    return dict(pid=pid, state='predecessor_alive' if belongs else 'pid_reused',
                live=belongs, start_ticks=start_ticks)


def gpu_processes():
    """Query all compute processes, including PIDs outside this PID namespace."""
    completed = subprocess.run(
        ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=15, check=False)
    if completed.returncode or completed.stderr.strip():
        raise RuntimeError('nvidia-smi query failed: ' +
                           (completed.stderr or completed.stdout).strip()[:1000])
    processes = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(',')]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1].startswith('GPU-'):
            raise RuntimeError(f'Unrecognized nvidia-smi result: {line[:200]!r}')
        processes.append(dict(pid=int(fields[0]), gpu_uuid=fields[1]))
    return processes


def readiness(predecessor_root, proc_root=Path('/proc'), gpu_query=gpu_processes):
    """Fail closed: every observation must succeed before declaring readiness."""
    try:
        if not proc_root.is_dir():
            raise RuntimeError(f'Process filesystem is unavailable: {proc_root}')
        predecessor_root = Path(predecessor_root)
        previous, records, protocol = predecessor_records(predecessor_root)
        state = previous.get('status')
        pids = sorted({pid for record in records for pid in predecessor_pids(record)})
        inspected = [inspect_predecessor_pid(pid, predecessor_root, proc_root) for pid in pids]
        evidence = dict(predecessor_status=state, predecessor_processes=inspected,
                        predecessor_protocol=protocol)
        if state not in TERMINAL:
            return False, dict(evidence, reason='predecessor_not_terminal')
        if any(item['live'] for item in inspected):
            return False, dict(evidence, reason='predecessor_process_still_alive')
        processes = gpu_query()
        evidence['gpu_compute_processes'] = processes
        if processes:
            return False, dict(evidence, reason='gpu_busy')
        return True, dict(evidence, reason='predecessor_finished_and_gpus_idle')
    except Exception as exc:
        return False, dict(reason='inspection_error', error=f'{type(exc).__name__}: {exc}')


def predecessor_records(root):
    """Read either predecessor protocol, rejecting contradictory completion data."""
    experiment_path = root / 'experiment_status.json'
    queue_path, finished_path = root / 'queue_status.json', root / 'queue_finished.json'
    records = []
    queue = None
    if queue_path.exists() or finished_path.exists():
        # A finished record alone cannot establish the latest queue state.
        queue = read_object(queue_path)
        records.append(queue)
        state = queue.get('status')
        if finished_path.exists():
            finished = read_object(finished_path)
            if (state not in TERMINAL or finished.get('status') != state or
                    finished.get('pid') != queue.get('pid')):
                raise ValueError('Predecessor queue status and completion records disagree')
            records.append(finished)
        elif state in TERMINAL:
            raise ValueError('Terminal predecessor queue lacks queue_finished.json')
    if experiment_path.exists():
        experiment = read_object(experiment_path)
        if queue is not None and (experiment.get('status') != queue.get('status') or
                                  experiment.get('pid') != queue.get('pid')):
            raise ValueError('Predecessor experiment and queue status protocols disagree')
        records.append(experiment)
        previous = queue if queue is not None else experiment
        protocol = 'queue_and_experiment' if queue is not None else 'experiment'
    elif queue is not None:
        previous, protocol = queue, 'queue'
    else:
        raise FileNotFoundError('No supported predecessor status file in ' + str(root))
    return previous, records, protocol


class Controller:
    def __init__(self, args):
        self.root = args.root.resolve()
        self.predecessor = args.predecessor_root.resolve()
        self.python = str(args.python)
        self.poll_seconds = args.poll_seconds
        self.model = getattr(args, 'model', 'random')
        self.linear_span = getattr(args, 'linear_span', 3.0)
        self.cancel_requested = False
        self.child = None
        self.child_token = None
        self.state = dict(status='waiting', pid=os.getpid(), started_at=now(),
                          predecessor_root=str(self.predecessor), stages=[], active_pid=None,
                          poll_seconds=self.poll_seconds, model=self.model,
                          linear_span=self.linear_span)
        self.manifest = (self.root / 'manifest.sha256').read_bytes()
        manifest_entries(self.manifest)
        self.state['manifest_sha256'] = hashlib.sha256(self.manifest).hexdigest()
        self.last_reason = None

    def save(self, **values):
        self.state.update(values, updated_at=now())
        atomic_json(self.root / 'queue_status.json', self.state)

    def check_cancelled(self):
        if self.cancel_requested or (self.root / 'CANCEL').exists():
            raise Cancelled('Queue cancellation requested')

    def wait_ready(self, next_stage):
        while True:
            self.check_cancelled()
            ready, evidence = readiness(self.predecessor)
            self.save(status='waiting', stage='waiting_for_predecessor_and_gpu',
                      next_stage=next_stage, readiness=evidence)
            reason = evidence['reason']
            if reason != self.last_reason:
                print(json.dumps(dict(at=now(), next_stage=next_stage, reason=reason)), flush=True)
                self.last_reason = reason
            if ready:
                return
            # Short sleeps make local CANCEL/signals responsive without polling
            # the old experiment or GPU more often than the configured interval.
            until = time.monotonic() + self.poll_seconds
            while time.monotonic() < until:
                self.check_cancelled()
                time.sleep(min(1.0, max(0.0, until - time.monotonic())))

    def stop_own_child(self):
        """Signal only the new session created for this controller's child."""
        process = self.child
        if process is None:
            return

        def owned_group_alive():
            # A live unreaped leader guarantees the PGID cannot have been reused.
            if process.poll() is None:
                return os.getpgid(process.pid) == process.pid
            # After its leader exits, descendants can still occupy its session.
            # Require an inherited unpredictable token before signalling that PGID.
            proc = Path('/proc')
            if not proc.is_dir():
                return False
            found = False
            token = f'PPI_H_ONLY_QUEUE_TOKEN={self.child_token}'.encode()
            for directory in proc.iterdir():
                if not directory.name.isdigit():
                    continue
                try:
                    stat = (directory / 'stat').read_text()
                    fields = stat[stat.rfind(')') + 2:].split()
                    if len(fields) < 4 or fields[0] in ('Z', 'X', 'x'):
                        continue
                    if int(fields[2]) != process.pid or int(fields[3]) != process.pid:
                        continue
                    environ = (directory / 'environ').read_bytes().split(b'\x00')
                    if token not in environ:
                        raise RuntimeError('Refusing to signal a process group with an unknown member')
                    found = True
                except FileNotFoundError:
                    continue
            return found

        if owned_group_alive():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            until = time.monotonic() + 10
            while owned_group_alive() and time.monotonic() < until:
                time.sleep(0.2)
            if owned_group_alive():
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        process.wait(timeout=10)
        self.child = None
        self.child_token = None

    def run_stage(self, name, command, validation_output=None):
        while True:
            self.wait_ready(name)
            count = verify_sources(self.root, self.manifest)
            self.check_cancelled()
            # Recheck after hashing and immediately before the child can touch CUDA.
            ready, evidence = readiness(self.predecessor)
            if ready:
                break
        self.check_cancelled()
        stage = dict(name=name, command=command, started_at=now(), verified_sources=count)
        self.state['stages'].append(stage)
        self.save(status='running', stage=name, next_stage=None, readiness=evidence)
        start = time.monotonic()
        try:
            with (self.root / f'{name}.log').open('w', encoding='utf-8') as stream:
                self.child_token = secrets.token_hex(24)
                child_env = environment()
                child_env['PPI_H_ONLY_QUEUE_TOKEN'] = self.child_token
                self.child = subprocess.Popen(command, cwd=self.root / 'sources', env=child_env,
                                              stdin=subprocess.DEVNULL, stdout=stream,
                                              stderr=subprocess.STDOUT, start_new_session=True)
                stage['pid'] = self.child.pid
                self.save(active_pid=self.child.pid)
                while self.child.poll() is None:
                    self.check_cancelled()
                    time.sleep(1.0)
                code = self.child.returncode
                self.check_cancelled()
                self.stop_own_child()  # Also clean up a surviving child-group descendant.
            self.check_cancelled()
            stage.update(exit_code=code, finished_at=now(), elapsed_s=time.monotonic() - start)
            self.save(active_pid=None)
            if code != 0:
                raise RuntimeError(f'{name} failed with exit code {code}; see {name}.log')
            if validation_output is not None:
                report = read_object(validation_output)
                if report.get('passed') is not True:
                    raise RuntimeError(f'{name} did not report passed=true')
                stage['validation_passed'] = True
                self.save()
        except BaseException:
            self.stop_own_child()
            stage.update(finished_at=now(), elapsed_s=time.monotonic() - start)
            self.save(active_pid=None)
            raise

    def run(self):
        def request_cancel(_signum, _frame):
            self.cancel_requested = True

        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, request_cancel)
        try:
            self.save()
            test = str(self.root / 'sources/test_memory_pipeline/scripts/test_h_only_convergence.py')
            runner = str(self.root / 'sources/test_memory_pipeline/scripts/run_h_only_experiment.py')
            for name, device in [('validation_cpu', 'cpu'), ('validation_cuda', 'cuda:0')]:
                output = self.root / f'{name}.json'
                self.run_stage(name, [self.python, test, '--device', device, '--output', str(output)],
                               validation_output=output)
            self.run_stage('h_only_suite', [self.python, runner, '--output', str(self.root / 'results'),
                           '--n-values', '1', '4', '9', '16', '25', '36', '49', '--device', 'cuda:0',
                           '--model', self.model, '--linear-span', str(self.linear_span)])
            self.save(status='completed', stage='finished', finished_at=now(), active_pid=None)
            code = 0
        except Cancelled as exc:
            self.stop_own_child()
            self.save(status='cancelled', stage='finished', finished_at=now(),
                      active_pid=None, error=str(exc))
            code = 130
        except BaseException as exc:
            self.stop_own_child()
            self.save(status='failed', stage='finished', finished_at=now(), active_pid=None,
                      error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            code = 1
        atomic_json(self.root / 'queue_finished.json', self.state)
        print(json.dumps(dict(status=self.state['status'], root=str(self.root))), flush=True)
        return code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--predecessor-root', type=Path,
                        default=Path('results/ppi_separate_h_compressed'))
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--poll-seconds', type=float, default=60.0)
    parser.add_argument('--model', choices=('random', 'linear_fixed_span'), default='random')
    parser.add_argument('--linear-span', type=float, default=3.0)
    args = parser.parse_args(argv)
    if not args.poll_seconds >= 1 or args.poll_seconds == float('inf'):
        parser.error('--poll-seconds must be finite and at least 1')
    if not math.isfinite(args.linear_span) or args.linear_span <= 0:
        parser.error('--linear-span must be finite and positive')
    args.root, args.predecessor_root = args.root.resolve(), args.predecessor_root.resolve()
    if (args.root == args.predecessor_root or args.root in args.predecessor_root.parents or
            args.predecessor_root in args.root.parents):
        parser.error('New root and predecessor root must be separate directories')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('Another controller already holds this experiment lock', file=sys.stderr)
            return 3
        if (args.root / 'queue_finished.json').exists():
            finished = read_object(args.root / 'queue_finished.json')
            print(json.dumps(dict(status=finished.get('status'), already_finished=True)), flush=True)
            return 0 if finished.get('status') == 'completed' else 1
        if (args.root / 'CANCEL').exists():
            state = dict(status='cancelled', stage='finished', pid=os.getpid(),
                         finished_at=now(), active_pid=None, error='Queue cancellation requested')
            atomic_json(args.root / 'queue_status.json', state)
            atomic_json(args.root / 'queue_finished.json', state)
            return 130
        status_path = args.root / 'queue_status.json'
        if status_path.exists() and read_object(status_path).get('stages'):
            print('Existing stage history requires inspection; refusing automatic rerun', file=sys.stderr)
            return 4
        try:
            return Controller(args).run()
        except Exception as exc:
            state = dict(status='failed', stage='initialization', pid=os.getpid(), finished_at=now(),
                         error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
            atomic_json(status_path, state)
            atomic_json(args.root / 'queue_finished.json', state)
            return 1


if __name__ == '__main__':
    raise SystemExit(main())

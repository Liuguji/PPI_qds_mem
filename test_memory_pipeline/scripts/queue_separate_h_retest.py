#!/usr/bin/env python3
"""Queue one frozen n=16 baseline repeat after an existing queued experiment.

No CUDA library is imported by this controller. The predecessor must finish
successfully, exit, and leave all visible GPUs idle. A failed/cancelled
predecessor remains on hold. CANCEL and signals cancel waiting; after launch
they are recorded but the owned experiment is allowed to finish, without
signalling other processes. GPU compute-process observations qualify whether
the repeat can be treated as an uncontaminated measurement.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time
import traceback


def now():
    return datetime.now(timezone.utc).isoformat()


def read_object(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def verify_sources(root, original_manifest):
    root = Path(root)
    raw = (root / 'manifest.json').read_bytes()
    if raw != original_manifest:
        raise RuntimeError('Frozen manifest changed after queue startup')
    entries = json.loads(raw)['source_sha256']
    required = {'code/core/separate_h_compressed.py',
                'test_memory_pipeline/scripts/run_separate_h_compressed.py'}
    if not isinstance(entries, dict) or not required <= entries.keys():
        raise ValueError('Source manifest omits required baseline files')
    sources = (root / 'sources').resolve(strict=True)
    for name, expected in entries.items():
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name
                or str(relative) != name):
            raise ValueError('Unsafe source manifest path: ' + name)
        path = sources / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise RuntimeError('Missing or symlinked frozen source: ' + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen source hash mismatch: ' + name)
    return len(entries)


def predecessor_pids(value):
    pids = set()

    def collect(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key in ('pid', 'active_pid') and child is not None:
                    if type(child) is not int or child <= 0:
                        raise ValueError('Invalid predecessor PID')
                    pids.add(child)
                elif isinstance(child, (dict, list)):
                    collect(child)
        elif isinstance(item, list):
            for child in item:
                collect(child)

    collect(value)
    if type(value.get('pid')) is not int or not isinstance(value.get('stages'), list):
        raise ValueError('Missing predecessor driver PID or stage history')
    return sorted(pids)


def inspect_predecessor_pid(pid, predecessor_root, proc_root=Path('/proc')):
    directory = Path(proc_root) / str(pid)
    try:
        stat = (directory / 'stat').read_text()
    except FileNotFoundError:
        return dict(pid=pid, state='absent', live=False)
    fields = stat[stat.rfind(')') + 2:].split()
    if len(fields) < 20:
        raise ValueError('Cannot parse predecessor process identity')
    start_ticks = int(fields[19])
    if fields[0] in ('Z', 'X', 'x'):
        return dict(pid=pid, state='zombie_or_dead', live=False, start_ticks=start_ticks)
    try:
        command = (directory / 'cmdline').read_bytes().replace(b'\x00', b' ').decode(errors='replace')
        cwd = str((directory / 'cwd').resolve(strict=True))
        second = (directory / 'stat').read_text()
    except FileNotFoundError:
        if not directory.exists():
            return dict(pid=pid, state='exited_during_check', live=False)
        raise RuntimeError('Cannot identify an existing predecessor process')
    second_fields = second[second.rfind(')') + 2:].split()
    if len(second_fields) < 20 or int(second_fields[19]) != start_ticks:
        raise RuntimeError('Process identity changed during inspection')
    root = str(Path(predecessor_root))
    belongs = root in command or cwd == root or cwd.startswith(root + '/')
    return dict(pid=pid, state='predecessor_alive' if belongs else 'pid_reused',
                live=belongs, start_ticks=start_ticks)


def gpu_processes():
    result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, timeout=15)
    if result.returncode or result.stderr.strip():
        raise RuntimeError('GPU process query failed: ' + (result.stderr or result.stdout)[:1000])
    processes = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(',')]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1].startswith('GPU-'):
            raise RuntimeError('Unrecognized GPU process record: ' + line[:200])
        processes.append(dict(pid=int(fields[0]), gpu_uuid=fields[1]))
    return processes


def readiness(predecessor_root, proc_root=Path('/proc'), gpu_query=gpu_processes):
    try:
        root = Path(predecessor_root)
        if not Path(proc_root).is_dir():
            raise RuntimeError('Process filesystem unavailable')
        status = read_object(root / 'queue_status.json')
        state = status.get('status')
        evidence = dict(predecessor_status=state, needs_attention=False)
        if state in ('failed', 'cancelled'):
            return False, dict(evidence, reason='predecessor_' + state, needs_attention=True)
        if state != 'completed':
            return False, dict(evidence, reason='predecessor_not_completed')
        finished = read_object(root / 'queue_finished.json')
        if finished.get('status') != 'completed' or finished.get('pid') != status.get('pid'):
            raise RuntimeError('Predecessor completion records disagree')
        pids = set(predecessor_pids(status)) | set(predecessor_pids(finished))
        inspected = [inspect_predecessor_pid(pid, root, proc_root) for pid in sorted(pids)]
        evidence['predecessor_processes'] = inspected
        if any(record['live'] for record in inspected):
            return False, dict(evidence, reason='predecessor_process_still_alive')
        processes = gpu_query()
        evidence['gpu_compute_processes'] = processes
        if processes:
            return False, dict(evidence, reason='gpu_busy')
        return True, dict(evidence, reason='predecessor_completed_and_gpu_idle')
    except Exception as exc:
        return False, dict(reason='inspection_error', needs_attention=True,
                           error=type(exc).__name__ + ': ' + str(exc))


class Controller:
    def __init__(self, args):
        self.root, self.predecessor = args.root.resolve(), args.predecessor_root.resolve()
        self.python, self.poll_seconds = str(args.python), args.poll_seconds
        self.manifest = (self.root / 'manifest.json').read_bytes()
        self.cancel_requested = False
        self.state = dict(status='waiting', stage='waiting_for_predecessor_and_gpu',
                          pid=os.getpid(), started_at=now(), active_pid=None, stages=[],
                          predecessor_root=str(self.predecessor), requested_n=16,
                          poll_seconds=self.poll_seconds, contaminated=False,
                          gpu_monitor_error_count=0, gpu_observation_count=0,
                          clean_retest=False,
                          cancellation_policy='cancel waiting; an already launched test finishes without signals')

    def save(self, **fields):
        self.state.update(fields, updated_at=now())
        atomic_json(self.root / 'queue_status.json', self.state)

    def waiting_cancelled(self):
        return self.cancel_requested or (self.root / 'CANCEL').exists()

    def wait_ready(self):
        idle_observations = 0
        while True:
            if self.waiting_cancelled():
                self.save(status='cancelled', stage='finished', finished_at=now())
                return False
            ready, evidence = readiness(self.predecessor)
            idle_observations = idle_observations + 1 if ready else 0
            self.save(readiness=evidence, needs_attention=evidence.get('needs_attention', False),
                      consecutive_idle_observations=idle_observations)
            if idle_observations >= 2:
                return True
            until = time.monotonic() + self.poll_seconds
            while time.monotonic() < until:
                if self.waiting_cancelled():
                    break
                time.sleep(min(1., max(0., until - time.monotonic())))

    def observe_gpu(self):
        record = dict(timestamp=now())
        try:
            records = gpu_processes()
            record['processes'] = records
            self.state['gpu_observation_count'] += 1
            identities = {(item['pid'], item['gpu_uuid']) for item in records}
            if len(identities) >= 2:
                self.state['contaminated'] = True
                self.state.setdefault('first_concurrent_observation', record)
        except Exception as exc:
            record['error'] = repr(exc)
            self.state['gpu_monitor_error_count'] += 1
        with (self.root / 'gpu_process_observations.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        self.save()

    def run(self):
        def cancel(signum, frame):
            self.cancel_requested = True
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, cancel)
        child = None
        try:
            self.save()
            while True:
                if not self.wait_ready():
                    return 130
                count = verify_sources(self.root, self.manifest)
                ready, evidence = readiness(self.predecessor)
                if ready and not self.waiting_cancelled():
                    break
            runner = self.root / 'sources/test_memory_pipeline/scripts/run_separate_h_compressed.py'
            spec = importlib.util.spec_from_file_location('frozen_separate_runner', runner)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            command = [self.python, str(runner), '--n-values', '16', '--repeats', '1',
                       '--ckpt-step', '40', '--output', str(self.root / 'results')]
            stage = dict(name='n16_baseline_retest', command=command, started_at=now(),
                         verified_sources=count)
            self.state['stages'].append(stage)
            self.save(status='running', stage='n16_baseline_retest', needs_attention=False,
                      readiness=evidence)
            with (self.root / 'retest.log').open('w') as log:
                child = subprocess.Popen(command, cwd=self.root / 'sources', env=module.environment(),
                                         stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                stage['pid'] = child.pid
                self.save(active_pid=child.pid)
                while child.poll() is None:
                    if self.waiting_cancelled():
                        self.save(cancellation_requested_after_launch=True)
                    self.observe_gpu()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                code = child.returncode
            self.observe_gpu()
            stage.update(exit_code=code, finished_at=now())
            if code:
                raise RuntimeError('n16 retest runner failed: exit ' + str(code))
            suite = read_object(self.root / 'results/suite_status.json')
            result = read_object(self.root / 'results/n16_run1/result.json')
            checks = result.get('checks', {})
            if (suite.get('status') != 'completed' or result.get('completed') is not True
                    or not checks or not all(checks.values())):
                raise RuntimeError('Retest did not pass formal completion checks')
            clean = (not self.state['contaminated']
                     and self.state['gpu_monitor_error_count'] == 0
                     and self.state['gpu_observation_count'] > 0)
            self.save(status='completed', stage='finished', active_pid=None, finished_at=now(),
                      clean_retest=clean, numerical_measurement_completed=True,
                      forward_seconds=result['result']['timing']['forward_separate_s'],
                      cleanliness_scope='10-second compute-process sampling; brief interference may be missed')
            return 0
        except BaseException as exc:
            # Do not leave a live owned worker falsely reported as terminal.
            if child is not None and child.poll() is None:
                self.save(status='running', stage='controller_error_child_still_running',
                          active_pid=child.pid, needs_attention=True, error=repr(exc))
                child.wait()
            self.save(status='failed', stage='finished', active_pid=None, finished_at=now(),
                      clean_retest=False, error=repr(exc), traceback=traceback.format_exc())
            return 1
        finally:
            if self.state.get('status') in ('completed', 'failed', 'cancelled'):
                atomic_json(self.root / 'queue_finished.json', self.state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--predecessor-root', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--poll-seconds', type=float, default=60.)
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds < 1:
        parser.error('--poll-seconds must be finite and >=1')
    args.root, args.predecessor_root = args.root.resolve(), args.predecessor_root.resolve()
    if (args.root == args.predecessor_root or args.root in args.predecessor_root.parents
            or args.predecessor_root in args.root.parents):
        parser.error('Retest and predecessor roots must be separate')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('An existing retest controller holds this queue lock', file=sys.stderr)
            return 3
        if (args.root / 'queue_finished.json').exists():
            record = read_object(args.root / 'queue_finished.json')
            print(json.dumps(dict(already_finished=True, status=record.get('status'))))
            return 0 if record.get('status') == 'completed' else 1
        status_path = args.root / 'queue_status.json'
        if status_path.exists() and read_object(status_path).get('stages'):
            print('Existing stage history requires inspection; refusing automatic rerun', file=sys.stderr)
            return 4
        return Controller(args).run()


if __name__ == '__main__':
    raise SystemExit(main())

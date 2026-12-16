#!/usr/bin/env python3
"""Queue a frozen full-GPU trajectory sweep after the n=16 retest.

This controller imports no scientific runtime. It waits for successful,
consistent predecessor completion, process exit, and two idle-GPU observations.
The child sweep handles per-integrator fail-fast capacity measurements. Its
completed_with_failures outcome is valid queue completion, not a controller
failure. Cancellation stops waiting; once launched, the owned sweep is allowed
to finish without this controller signalling any GPU process.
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
import re
import signal
import subprocess
import sys
import time
import traceback


SIZES = (9, 16, 25, 36)
SOLVERS = ('dopri5', 'rk4')
REQUIRED = frozenset({
    'code/core/full_gpu_trajectory.py',
    'test_memory_pipeline/scripts/run_full_gpu_trajectory_sweep.py',
    'test_memory_pipeline/scripts/queue_full_gpu_trajectory.py',
    'test_memory_pipeline/scripts/queue_separate_h_retest.py',
})


def now():
    return datetime.now(timezone.utc).isoformat()


def read_object(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected JSON object: ' + str(path))
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name('.' + path.name + '.' + str(os.getpid()) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def verify_sources(root, original_manifest):
    root = Path(root)
    raw = (root / 'manifest.json').read_bytes()
    if raw != original_manifest:
        raise RuntimeError('Frozen manifest changed after controller startup')
    document = json.loads(raw)
    entries = document.get('source_sha256')
    if not isinstance(entries, dict) or not REQUIRED <= entries.keys():
        raise ValueError('Frozen manifest omits required full-GPU queue sources')
    sources = (root / 'sources').resolve(strict=True)
    for name, expected in entries.items():
        if not isinstance(name, str) or not isinstance(expected, str):
            raise ValueError('Invalid frozen source manifest entry')
        relative = PurePosixPath(name)
        if (relative.is_absolute() or '..' in relative.parts or '\\' in name
                or str(relative) != name or not relative.parts
                or not re.fullmatch(r'[0-9a-f]{64}', expected)):
            raise ValueError('Unsafe or malformed frozen source: ' + name)
        path = sources / name
        if path.resolve(strict=True) != path or not path.is_file():
            raise RuntimeError('Missing or symlinked frozen source: ' + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError('Frozen source hash mismatch: ' + name)
    return len(entries)


def load_helper(root):
    path = root / 'sources/test_memory_pipeline/scripts/queue_separate_h_retest.py'
    spec = importlib.util.spec_from_file_location('frozen_full_gpu_queue_readiness', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot load frozen predecessor-readiness helper')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_finished_suite(root, exit_code):
    """Accept measured capacity boundaries only after both solver sweeps finish."""
    results = Path(root) / 'results'
    suite = read_object(results / 'suite_status.json')
    summary = read_object(results / 'summary.json')
    suite_state = suite.get('status')
    if suite_state not in ('completed', 'completed_with_failures'):
        raise RuntimeError('Sweep is not terminal: ' + str(suite_state))
    if summary.get('status') != suite_state:
        raise RuntimeError('Sweep and summary completion states disagree')
    config = suite.get('config', {})
    if config.get('solvers') != list(SOLVERS) or config.get('n_values') != list(SIZES):
        raise RuntimeError('Sweep configuration differs from the queued 2x4 experiment')
    cases = suite.get('cases')
    if not isinstance(cases, list) or len(cases) != len(SOLVERS) * len(SIZES):
        raise RuntimeError('Sweep has missing or extra cases')
    indexed = {}
    for case in cases:
        if not isinstance(case, dict):
            raise RuntimeError('Invalid case record')
        key = (case.get('solver'), case.get('n'))
        if key in indexed:
            raise RuntimeError('Duplicate sweep case: ' + str(key))
        indexed[key] = case
    expected = {(solver, n) for solver in SOLVERS for n in SIZES}
    if set(indexed) != expected:
        raise RuntimeError('Sweep case coverage differs from the queued matrix')
    integrators = summary.get('integrators')
    if not isinstance(integrators, dict) or set(integrators) != set(SOLVERS):
        raise RuntimeError('Summary does not contain both integrator outcomes')
    failed_count = 0
    for solver in SOLVERS:
        first_failure = None
        successes = []
        for n in SIZES:
            case = indexed[solver, n]
            state = case.get('status')
            if first_failure is None and state == 'completed' and case.get('completed') is True:
                successes.append(n)
            elif first_failure is None and state == 'failed' and case.get('completed') is False:
                first_failure = n
                failed_count += 1
            elif (first_failure is not None and state == 'skipped_after_failure'
                  and case.get('completed') is False and case.get('skipped_after_n') == first_failure):
                pass
            else:
                raise RuntimeError('Incomplete or invalid fail-fast case: ' + str((solver, n, state)))
        expected_max = max(successes, default=None)
        row = integrators[solver]
        if row.get('max_successful_n') != expected_max:
            raise RuntimeError('Summary maximum successful n disagrees with sweep cases')
        reported_failure = row.get('first_failure')
        if (first_failure is None and reported_failure is not None) or (
                first_failure is not None and (
                    not isinstance(reported_failure, dict) or reported_failure.get('n') != first_failure)):
            raise RuntimeError('Summary first failure disagrees with sweep cases')
    expected_state = 'completed_with_failures' if failed_count else 'completed'
    expected_code = 1 if failed_count else 0
    if suite_state != expected_state or exit_code != expected_code:
        raise RuntimeError('Sweep exit code and measured failure outcome disagree')
    return dict(sweep_status=suite_state, case_count=len(cases),
                failed_integrator_count=failed_count, integrators=integrators,
                summary_path=str(results / 'summary.json'),
                cases_csv_path=str(results / 'cases.csv'))


class Controller:
    def __init__(self, args):
        self.root = args.root.resolve()
        self.predecessor = args.predecessor_root.resolve()
        self.python = str(args.python)
        self.poll_seconds = args.poll_seconds
        self.manifest = (self.root / 'manifest.json').read_bytes()
        count = verify_sources(self.root, self.manifest)
        self.helper = load_helper(self.root)
        self.cancel_requested = False
        self.child = None
        self.state = dict(
            status='waiting', stage='waiting_for_predecessor_and_gpu', pid=os.getpid(),
            started_at=now(), active_pid=None, stages=[], predecessor_root=str(self.predecessor),
            requested_n_values=list(SIZES), requested_solvers=list(SOLVERS),
            source_sha256=json.loads(self.manifest)['source_sha256'],
            manifest_sha256=hashlib.sha256(self.manifest).hexdigest(), verified_source_files=count,
            poll_seconds=self.poll_seconds, needs_attention=False,
            cancellation_policy='cancel waiting; an already launched sweep finishes without controller signals')

    def save(self, **fields):
        self.state.update(fields, updated_at=now())
        atomic_json(self.root / 'queue_status.json', self.state)

    def cancelled(self):
        return self.cancel_requested or (self.root / 'CANCEL').exists()

    def wait_ready(self):
        idle_count = 0
        while True:
            if self.cancelled():
                self.save(status='cancelled', stage='finished', finished_at=now())
                return False
            ready, evidence = self.helper.readiness(self.predecessor)
            idle_count = idle_count + 1 if ready else 0
            self.save(status='waiting', stage='waiting_for_predecessor_and_gpu', readiness=evidence,
                      needs_attention=evidence.get('needs_attention', False),
                      consecutive_idle_observations=idle_count)
            if idle_count >= 2:
                return True
            until = time.monotonic() + self.poll_seconds
            while time.monotonic() < until:
                if self.cancelled():
                    break
                time.sleep(min(1., max(0., until - time.monotonic())))

    def run(self):
        def request_cancel(signum, frame):
            self.cancel_requested = True
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, request_cancel)
        try:
            self.save()
            while True:
                if not self.wait_ready():
                    return 130
                count = verify_sources(self.root, self.manifest)
                ready, evidence = self.helper.readiness(self.predecessor)
                if ready and not self.cancelled():
                    break
            runner = self.root / 'sources/test_memory_pipeline/scripts/run_full_gpu_trajectory_sweep.py'
            command = [self.python, str(runner), '--n-values', *map(str, SIZES),
                       '--solvers', *SOLVERS, '--gpu-id', '0', '--output', str(self.root / 'results')]
            stage = dict(name='full_gpu_trajectory_sweep', command=command, started_at=now(),
                         verified_sources=count)
            self.state['stages'].append(stage)
            self.save(status='running', stage=stage['name'], needs_attention=False, readiness=evidence)
            with (self.root / 'sweep.log').open('w', encoding='utf-8') as log:
                self.child = subprocess.Popen(command, cwd=self.root / 'sources',
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
                stage['pid'] = self.child.pid
                self.save(active_pid=self.child.pid)
                while self.child.poll() is None:
                    if self.cancelled():
                        self.save(cancellation_requested_after_launch=True)
                    try:
                        self.child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
                code = self.child.returncode
            stage.update(exit_code=code, finished_at=now())
            measured = validate_finished_suite(self.root, code)
            self.save(status='completed', stage='finished', active_pid=None, finished_at=now(),
                      measurement=measured, sweep_exit_code=code,
                      capacity_failures_are_recorded_outcomes=True)
            return 0
        except BaseException as exc:
            # Keep predecessor and all unrelated GPU processes untouched. If
            # our own child is still alive, wait before publishing a terminal
            # state, so a later dependent job cannot overlap that work.
            if self.child is not None and self.child.poll() is None:
                self.save(status='running', stage='controller_error_child_still_running',
                          active_pid=self.child.pid, needs_attention=True, error=repr(exc))
                self.child.wait()
            self.save(status='failed', stage='finished', active_pid=None, finished_at=now(),
                      needs_attention=True, error=repr(exc), traceback=traceback.format_exc())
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
        parser.error('--poll-seconds must be finite and >= 1')
    args.root, args.predecessor_root = args.root.resolve(), args.predecessor_root.resolve()
    if (args.root == args.predecessor_root or args.root in args.predecessor_root.parents
            or args.predecessor_root in args.root.parents):
        parser.error('Queue and predecessor roots must be separate')
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'queue.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('An existing full-GPU queue controller holds this lock', file=sys.stderr)
            return 3
        finished_path = args.root / 'queue_finished.json'
        if finished_path.exists():
            record = read_object(finished_path)
            print(json.dumps(dict(already_finished=True, status=record.get('status'))))
            return 0 if record.get('status') == 'completed' else 1
        status_path = args.root / 'queue_status.json'
        if status_path.exists() and read_object(status_path).get('stages'):
            print('Existing stage history requires inspection; automatic rerun is disabled', file=sys.stderr)
            return 4
        return Controller(args).run()


if __name__ == '__main__':
    raise SystemExit(main())

"""Read-only queue protocol and command tests; no CUDA or remote execution."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).with_name('queue_h_only_experiment.py')
SPEC = importlib.util.spec_from_file_location('h_only_queue', SOURCE)
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


class QueueReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='h-only-queue-')
        self.base = Path(self.temporary.name)
        self.root, self.proc = self.base / 'predecessor', self.base / 'proc'
        self.root.mkdir()
        self.proc.mkdir()

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, name, status='completed', pid=12001, stages=None):
        record = dict(status=status, pid=pid, active_pid=None,
                      stages=[] if stages is None else stages)
        (self.root / name).write_text(json.dumps(record))
        return record

    def ready(self, processes=()):
        return queue.readiness(self.root, proc_root=self.proc,
                               gpu_query=lambda: list(processes))

    def test_legacy_experiment_completion_still_works(self):
        self.write('experiment_status.json')
        ready, evidence = self.ready()
        self.assertTrue(ready)
        self.assertEqual(evidence['predecessor_protocol'], 'experiment')

    def test_queue_all_terminal_states_are_allowed_after_exit(self):
        for state in queue.TERMINAL:
            with self.subTest(state=state):
                self.write('queue_status.json', state)
                self.write('queue_finished.json', state)
                ready, evidence = self.ready()
                self.assertTrue(ready)
                self.assertEqual(evidence['predecessor_status'], state)

    def test_running_queue_without_completion_waits(self):
        self.write('queue_status.json', 'running')
        ready, evidence = self.ready()
        self.assertFalse(ready)
        self.assertEqual(evidence['reason'], 'predecessor_not_terminal')

    def test_terminal_queue_requires_finished_record(self):
        self.write('queue_status.json')
        ready, evidence = self.ready()
        self.assertFalse(ready)
        self.assertEqual(evidence['reason'], 'inspection_error')
        self.assertIn('lacks queue_finished', evidence['error'])

    def test_orphan_finished_record_is_not_ready(self):
        self.write('queue_finished.json')
        self.assertFalse(self.ready()[0])

    def test_disagreeing_queue_records_are_not_ready(self):
        for state, pid in [('failed', 12001), ('completed', 12002)]:
            with self.subTest(state=state, pid=pid):
                self.write('queue_status.json')
                self.write('queue_finished.json', state, pid)
                ready, evidence = self.ready()
                self.assertFalse(ready)
                self.assertIn('records disagree', evidence['error'])

    def test_finished_record_cannot_override_running_status(self):
        self.write('queue_status.json', 'running')
        self.write('queue_finished.json')
        self.assertFalse(self.ready()[0])

    def test_both_protocols_must_agree(self):
        self.write('queue_status.json')
        self.write('queue_finished.json')
        self.write('experiment_status.json')
        self.assertTrue(self.ready()[0])
        for state, pid in [('failed', 12001), ('completed', 12002)]:
            with self.subTest(state=state, pid=pid):
                self.write('experiment_status.json', state, pid)
                ready, evidence = self.ready()
                self.assertFalse(ready)
                self.assertIn('protocols disagree', evidence['error'])

    def test_gpu_compute_process_blocks_all_protocols(self):
        self.write('queue_status.json')
        self.write('queue_finished.json')
        ready, evidence = self.ready([dict(pid=8888, gpu_uuid='GPU-test')])
        self.assertFalse(ready)
        self.assertEqual(evidence['reason'], 'gpu_busy')

    def test_gpu_query_failure_fails_closed(self):
        self.write('experiment_status.json')
        def failed_query():
            raise RuntimeError('device query unavailable')
        ready, evidence = queue.readiness(self.root, self.proc, failed_query)
        self.assertFalse(ready)
        self.assertEqual(evidence['reason'], 'inspection_error')

    def test_pids_from_both_completion_records_are_inspected(self):
        self.write('queue_status.json', stages=[dict(pid=12002)])
        self.write('queue_finished.json', stages=[dict(pid=12003)])
        def inspect(pid, *_args):
            return dict(pid=pid, live=pid == 12003)
        with patch.object(queue, 'inspect_predecessor_pid', side_effect=inspect):
            ready, evidence = self.ready()
        self.assertFalse(ready)
        self.assertEqual(evidence['reason'], 'predecessor_process_still_alive')
        self.assertTrue({12001, 12002, 12003} <=
                        {item['pid'] for item in evidence['predecessor_processes']})

    def test_no_status_or_invalid_pid_fails_closed(self):
        self.assertFalse(self.ready()[0])
        self.write('experiment_status.json', pid=True)
        self.assertFalse(self.ready()[0])


class QueueCommandTests(unittest.TestCase):
    def test_model_parameters_reach_only_the_suite_command(self):
        with tempfile.TemporaryDirectory(prefix='h-only-command-') as temporary:
            root = Path(temporary) / 'suite'
            root.mkdir()
            (root / 'manifest.sha256').write_text(''.join(
                '0' * 64 + '  ' + name + '\n' for name in sorted(queue.REQUIRED_SOURCES)))
            args = argparse.Namespace(root=root, predecessor_root=Path(temporary) / 'previous',
                                      python=Path('/runtime/python'), poll_seconds=60.,
                                      model='linear_fixed_span', linear_span=3.)
            controller = queue.Controller(args)
            calls = []
            with patch.object(controller, 'run_stage', side_effect=lambda *a, **k: calls.append((a,k))), \
                    patch.object(queue.signal, 'signal'), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(controller.run(), 0)
            self.assertEqual([call[0][0] for call in calls],
                             ['validation_cpu', 'validation_cuda', 'h_only_suite'])
            for call in calls[:2]:
                self.assertNotIn('--model', call[0][1])
            command = calls[-1][0][1]
            self.assertEqual(command[command.index('--model') + 1], 'linear_fixed_span')
            self.assertEqual(command[command.index('--linear-span') + 1], '3.0')
            self.assertEqual(controller.state['model'], 'linear_fixed_span')
            self.assertEqual(controller.state['linear_span'], 3.)

    def test_invalid_spans_are_rejected_before_startup(self):
        for value in ('0', '-1', 'nan', 'inf', '-inf'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    queue.main(['--root', '/unused', '--linear-span=' + value])
                self.assertEqual(raised.exception.code, 2)

    def test_default_random_parameters_preserve_existing_cli(self):
        with tempfile.TemporaryDirectory(prefix='h-only-cli-') as temporary:
            root = Path(temporary) / 'suite'
            with patch.object(queue, 'Controller') as factory:
                factory.return_value.run.return_value = 0
                self.assertEqual(queue.main(['--root', str(root)]), 0)
                args = factory.call_args.args[0]
            self.assertEqual(args.model, 'random')
            self.assertEqual(args.linear_span, 3.)


if __name__ == '__main__':
    unittest.main()

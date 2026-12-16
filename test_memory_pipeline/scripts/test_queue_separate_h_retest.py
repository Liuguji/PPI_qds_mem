"""Standard-library checks for the retest queue's dependency and idle gate."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name('queue_separate_h_retest.py')
SPEC = importlib.util.spec_from_file_location('queue_separate_h_retest_under_test', SCRIPT)
queue = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(queue)


class ReadinessTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ppi-retest-queue-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.predecessor = self.root / 'predecessor'
        self.predecessor.mkdir()
        self.proc = self.root / 'proc'
        self.proc.mkdir()
        self.state = dict(status='completed', pid=101, active_pid=None, stages=[],
                          started_at='2026-10-27T09:00:00+00:00',
                          finished_at='2026-10-27T10:00:00+00:00')
        self.write_state()

    def write_state(self, *, marker=True):
        (self.predecessor / 'queue_status.json').write_text(json.dumps(self.state))
        finished = self.predecessor / 'queue_finished.json'
        if marker:
            finished.write_text(json.dumps(self.state))
        elif finished.exists():
            finished.unlink()

    def fake_process(self, pid, *, belongs=True, state='S', start_ticks=1000):
        directory = self.proc / str(pid)
        directory.mkdir()
        fields = [state, '1', str(pid), str(pid)] + ['0'] * 15 + [str(start_ticks)]
        (directory / 'stat').write_text(f'{pid} (python worker) ' + ' '.join(fields) + '\n')
        cwd = self.predecessor if belongs else self.root / 'unrelated'
        cwd.mkdir(exist_ok=True)
        (directory / 'cwd').symlink_to(cwd, target_is_directory=True)
        command = str(cwd / 'run.py')
        (directory / 'cmdline').write_bytes(b'python\0' + command.encode() + b'\0')

    def readiness(self, processes=()):
        return queue.readiness(self.predecessor, proc_root=self.proc,
                               gpu_query=lambda: list(processes))

    def assert_waiting(self, processes=()):
        ready, evidence = self.readiness(processes)
        self.assertFalse(ready, evidence)
        self.assertTrue(evidence.get('reason'), evidence)
        return evidence

    def test_completed_predecessor_exited_and_gpu_idle(self):
        ready, evidence = self.readiness()
        self.assertTrue(ready, evidence)

    def test_waiting_predecessor_never_queries_gpu(self):
        self.state.update(status='waiting', finished_at=None)
        self.write_state(marker=False)
        def forbidden_query():
            self.fail('GPU gate reached before predecessor completed')
        ready, evidence = queue.readiness(self.predecessor, proc_root=self.proc,
                                         gpu_query=forbidden_query)
        self.assertFalse(ready, evidence)

    def test_failed_or_cancelled_predecessor_requires_attention(self):
        for status in ('failed', 'cancelled'):
            with self.subTest(status=status):
                self.state['status'] = status
                self.write_state()
                evidence = self.assert_waiting()
                self.assertTrue(evidence.get('needs_attention'), evidence)

    def test_missing_or_invalid_status_fails_closed(self):
        path = self.predecessor / 'queue_status.json'
        path.unlink()
        self.assert_waiting()
        path.write_text('{not valid JSON')
        self.assert_waiting()

    def test_success_without_terminal_marker_cannot_start(self):
        self.write_state(marker=False)
        self.assert_waiting()

    def test_disagreeing_terminal_records_cannot_start(self):
        finished = dict(self.state, status='failed')
        (self.predecessor / 'queue_finished.json').write_text(json.dumps(finished))
        self.assert_waiting()

    def test_driver_still_alive_cannot_start(self):
        self.fake_process(101)
        self.assert_waiting()

    def test_stage_worker_still_alive_cannot_start(self):
        self.state['stages'] = [dict(name='formal', pid=202)]
        self.write_state()
        self.fake_process(202)
        self.assert_waiting()

    def test_reused_pid_from_unrelated_job_does_not_block_dependency(self):
        self.fake_process(101, belongs=False)
        ready, evidence = self.readiness()
        self.assertTrue(ready, evidence)

    def test_zombie_predecessor_no_longer_owns_gpu_work(self):
        self.fake_process(101, state='Z')
        ready, evidence = self.readiness()
        self.assertTrue(ready, evidence)

    def test_busy_gpu_waits_even_after_predecessor_success(self):
        self.assert_waiting([dict(pid=999, gpu_uuid='GPU-test')])

    def test_gpu_query_failure_fails_closed(self):
        def failing_query():
            raise RuntimeError('nvidia-smi unavailable')
        ready, evidence = queue.readiness(self.predecessor, proc_root=self.proc,
                                         gpu_query=failing_query)
        self.assertFalse(ready, evidence)
        self.assertTrue(evidence.get('reason'), evidence)

    def test_unavailable_process_filesystem_fails_closed(self):
        ready, evidence = queue.readiness(self.predecessor, proc_root=self.root / 'missing-proc',
                                         gpu_query=lambda: [])
        self.assertFalse(ready, evidence)


class FrozenSourcesTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ppi-retest-manifest-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        names = {'code/core/separate_h_compressed.py',
                 'test_memory_pipeline/scripts/run_separate_h_compressed.py',
                 'test_memory_pipeline/scripts/queue_separate_h_retest.py'}
        names.update(getattr(queue, 'REQUIRED_SOURCES', ()))
        self.hashes = {}
        for name in sorted(names):
            path = self.root / 'sources' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# frozen fixture\n')
            self.hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.manifest = dict(source_sha256=self.hashes)
        self.raw = json.dumps(self.manifest).encode()
        (self.root / 'manifest.json').write_bytes(self.raw)

    def test_frozen_sources_verify(self):
        queue.verify_sources(self.root, self.raw)

    def test_source_mutation_is_rejected(self):
        target = self.root / 'sources' / next(iter(self.hashes))
        target.write_text('# changed after validation\n')
        with self.assertRaises((RuntimeError, ValueError)):
            queue.verify_sources(self.root, self.raw)

    def test_manifest_replacement_is_rejected(self):
        (self.root / 'manifest.json').write_bytes(self.raw + b'\n')
        with self.assertRaises((RuntimeError, ValueError)):
            queue.verify_sources(self.root, self.raw)

    def test_manifest_cannot_escape_sources(self):
        malformed = dict(self.manifest)
        malformed['source_sha256'] = dict(self.hashes, **{'../outside.py': '0' * 64})
        raw = json.dumps(malformed).encode()
        (self.root / 'manifest.json').write_bytes(raw)
        with self.assertRaises((RuntimeError, ValueError)):
            queue.verify_sources(self.root, raw)


class QueueOwnershipTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ppi-retest-ownership-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.retest = self.root / 'retest'
        self.retest.mkdir()
        self.predecessor = self.root / 'predecessor'
        self.predecessor.mkdir()

    def command(self):
        return [sys.executable, str(SCRIPT), '--root', str(self.retest),
                '--predecessor-root', str(self.predecessor), '--poll-seconds', '1']

    def test_second_controller_cannot_take_owned_queue(self):
        import fcntl
        with (self.retest / 'queue.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = subprocess.run(self.command(), capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertFalse((self.retest / 'queue_status.json').exists())

    def test_finished_queue_is_not_started_again(self):
        finished = self.retest / 'queue_finished.json'
        contents = json.dumps(dict(status='completed', stages=[dict(pid=123)]))
        finished.write_text(contents)
        result = subprocess.run(self.command(), capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(json.loads(result.stdout)['already_finished'])
        self.assertEqual(finished.read_text(), contents)
        self.assertFalse((self.retest / 'queue_status.json').exists())


if __name__ == '__main__':
    unittest.main()

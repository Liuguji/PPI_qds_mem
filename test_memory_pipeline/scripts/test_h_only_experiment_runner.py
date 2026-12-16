"""Exercise real suite orchestration with fake workers and no CUDA imports."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import run_h_only_experiment as runner


def read(path):
    return json.loads(Path(path).read_text())


class FakeWorkerFactory:
    """Implement only the subprocess boundary; suite creates every case itself."""
    def __init__(self, steps, outcomes=None):
        self.steps = steps
        self.outcomes = outcomes or {}
        self.cases = []

    def __call__(self, command, **kwargs):
        case = read(command[command.index('--case') + 1])
        self.cases.append(case)
        outcome, exit_code = self.outcomes.get((case['phase'], case['n']), ('converged', 0))
        directory = Path(case['output'])
        document = None
        if outcome == 'converged':
            m = self.steps[case['n']]
            grid_hash = hashlib.sha256(f'actual-grid-{case["n"]}-{m}'.encode()).hexdigest()
            onsite_hash = hashlib.sha256(json.dumps(
                [case.get('model', 'random'), case['n'], case['d'], case['seed']]).encode()).hexdigest()
            document = dict(n=case['n'], phase=case['phase'], state='converged',
                actual_grid_sha256=grid_hash, onsite_sha256=onsite_hash,
                result=dict(steps_evolved=m, trajectory_points_Q=m + 1,
                            H2_offdiag_max=1e-4, H4_offdiag_max=.01,
                            flow_time_reached=2.5, h2_converged=True),
                measured_memory=dict(cuda_peak_allocated_bytes=1024))
            if case['phase'] == 'measure':
                # Synthetic payload values only satisfy the result protocol;
                # these tests exercise orchestration, not compression math.
                document['result'].update(checkpoint_cpu_bytes=4,
                    replay={'retained_payload_bytes': 0 if m == 0 else 8})
        elif outcome != 'missing':
            document = dict(n=case['n'], phase=case['phase'], state=outcome,
                            error='simulated worker failure')

        def wait(timeout=None):
            if document is not None:
                runner.save(directory / 'result.json', document)
            return exit_code

        return SimpleNamespace(pid=10000 + len(self.cases), wait=wait,
                               poll=lambda: exit_code)


class SuiteTests(unittest.TestCase):
    def run_suite(self, output, sizes, factory, **options):
        args = SimpleNamespace(output=output, n_values=sizes, device='cuda:0', **options)
        with patch.object(runner.subprocess, 'Popen', side_effect=factory), \
                patch.object(runner.signal, 'signal'), \
                patch.object(runner, 'environment', return_value={}):
            return runner.suite(args)

    def test_failed_probe_blocks_only_its_measurement_and_is_not_pending(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'
            factory = FakeWorkerFactory({4: 20, 9: 8}, {('probe', 4): ('failed', 1)})
            self.assertEqual(self.run_suite(output, [4, 9], factory), 1)
            self.assertEqual([(c['phase'], c['n']) for c in factory.cases],
                             [('probe', 4), ('probe', 9), ('measure', 9)])
            blocked = read(output / 'measure/n4/result.json')
            self.assertEqual(blocked['state'], 'blocked_by_probe_failure')
            self.assertFalse((output / 'measure/n4/case.json').exists())
            self.assertEqual(read(output / 'measure/n9/result.json')['state'], 'converged')
            self.assertEqual(read(output / 'suite_status.json')['state'], 'completed_with_failures')
            summary = read(output / 'summary.json')
            self.assertEqual([r['state'] for r in summary['phases']['measure']],
                             ['blocked_by_probe_failure', 'converged'])
            self.assertEqual(summary['probes']['model_count'], 1)
            with (output / 'first_test_data.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            blocked_row = next(r for r in rows if r['phase'] == 'measure' and r['n'] == '4')
            self.assertEqual(blocked_row['state'], 'blocked_by_probe_failure')
            self.assertEqual(blocked_row['first_layer_peak_bytes'], '')

    def test_missing_worker_result_is_failed_even_after_zero_exit(self):
        for exit_code in (0, 7):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'results'
                factory = FakeWorkerFactory({4: 20, 9: 8},
                    {('probe', 4): ('missing', exit_code)})
                self.assertEqual(self.run_suite(output, [4, 9], factory), 1)
                failed = read(output / 'probe/n4/result.json')
                self.assertEqual(failed['state'], 'failed')
                self.assertIn('without a result', failed['error'])
                self.assertEqual(read(output / 'probe/n4/status.json')['state'], 'failed')
                self.assertEqual(read(output / 'measure/n4/result.json')['state'],
                                 'blocked_by_probe_failure')
                self.assertEqual(read(output / 'measure/n9/result.json')['state'], 'converged')

    def test_actual_probe_Q_sets_uncapped_spacing_and_comparability_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'
            factory = FakeWorkerFactory({1: 0, 4: 8, 9: 99_999_999})
            self.assertEqual(self.run_suite(output, [1, 4, 9], factory), 0)
            self.assertEqual([c['phase'] for c in factory.cases], ['probe'] * 3 + ['measure'] * 3)
            measure_cases = {c['n']: c for c in factory.cases if c['phase'] == 'measure'}
            for n, k in ((1, 1), (4, 3), (9, 10_000)):
                case = measure_cases[n]
                probe = read(output / 'probe' / f'n{n}' / 'result.json')
                self.assertEqual(case['checkpoint_interval'], k)
                self.assertEqual(case['expected_steps'], probe['result']['steps_evolved'])
                self.assertEqual(case['expected_grid_sha256'], probe['actual_grid_sha256'])
                self.assertEqual(case['expected_onsite_sha256'], probe['onsite_sha256'])
            # Q=9 distinguishes isqrt(m+1)=3 from the incorrect isqrt(m)=2.
            summary = read(output / 'summary.json')
            self.assertEqual([r['optimal_k'] for r in summary['probes']['rows']], [None, 3, 10_000])
            self.assertEqual(summary['probes']['model_count'], 3)
            self.assertEqual(read(output / 'suite_status.json')['state'], 'completed')

    def test_linear_fixed_span_cases_preserve_shared_controls_and_actual_optimal_k(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'
            sizes = [1, 4, 9, 49]
            factory = FakeWorkerFactory({1: 0, 4: 99, 9: 399, 49: 9999})
            self.assertEqual(self.run_suite(output, sizes, factory,
                model='linear_fixed_span', linear_span=3.), 0)
            self.assertEqual([c['phase'] for c in factory.cases], ['probe'] * 4 + ['measure'] * 4)
            expected_d = {1: 0., 4: 1., 9: .375, 49: .0625}
            for case in factory.cases:
                n = case['n']
                self.assertEqual(case['model'], 'linear_fixed_span')
                self.assertEqual(case['linear_span'], 3.)
                self.assertEqual(case['d'], expected_d[n])
                self.assertEqual(case['initialization']['actual_span'], 0. if n == 1 else 3.)
                self.assertEqual((case['dim'], case['J'], case['delta'], case['seed']), (2, 1., .1, 42))
                self.assertEqual((case['rtol'], case['atol'], case['cutoff']), (1e-6, 1e-6, 1e-3))
                self.assertEqual(case['grid_reference_points'], 10000)
                if case['phase'] == 'measure':
                    self.assertEqual(case['checkpoint_interval'], {1: 1, 4: 10, 9: 20, 49: 100}[n])
                    probe = read(output / 'probe' / f'n{n}' / 'result.json')
                    self.assertEqual(case['expected_onsite_sha256'], probe['onsite_sha256'])
            config = read(output / 'suite_status.json')['configuration']
            self.assertEqual(config['linear_span'], 3.)
            self.assertIsNone(config['time_cap'])
            self.assertIsNone(config['total_step_cap'])
            self.assertIsNone(config['checkpoint_interval_cap'])
            self.assertIsNone(config['ode_max_step'])
            self.assertIn('derived dense', config['comparison_baseline'])

    def test_default_model_still_emits_original_random_parameters(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'results'
            factory = FakeWorkerFactory({4: 20})
            self.assertEqual(self.run_suite(output, [4], factory), 0)
            for case in factory.cases:
                self.assertEqual((case['model'], case['d'], case['seed']), ('random', 1., 42))
                self.assertNotIn('linear_span', case)
            self.assertEqual(read(output / 'suite_status.json')['configuration']['model'], 'random')

    def test_invalid_linear_span_fails_before_creating_suite_or_starting_workers(self):
        for span in (0., -1., float('nan'), float('inf'), -float('inf')):
            with self.subTest(span=span), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'results'
                factory = Mock()
                with self.assertRaisesRegex(ValueError, 'finite and positive'):
                    self.run_suite(output, [4], factory, model='linear_fixed_span', linear_span=span)
                factory.assert_not_called()
                self.assertFalse(output.exists())

    def test_suite_cancellation_terminates_and_waits_for_its_worker(self):
        for needs_kill in (False, True):
            with self.subTest(needs_kill=needs_kill), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'results'
                process = Mock(pid=1234)
                process.poll.return_value = None
                process.wait.side_effect = ([runner.Cancelled('test SIGTERM'),
                                             subprocess.TimeoutExpired('fake-worker', 15), -9]
                                            if needs_kill else
                                            [runner.Cancelled('test SIGTERM'), 130])
                args = SimpleNamespace(output=output, n_values=[4, 9], device='cuda:0')
                with patch.object(runner.subprocess, 'Popen', return_value=process) as popen, \
                        patch.object(runner.signal, 'signal') as register, \
                        patch.object(runner, 'environment', return_value={}):
                    with self.assertRaises(runner.Cancelled):
                        runner.suite(args)
                popen.assert_called_once()
                process.terminate.assert_called_once_with()
                self.assertIn(call(timeout=15), process.wait.call_args_list)
                if needs_kill:
                    process.kill.assert_called_once_with()
                    self.assertIn(call(timeout=5), process.wait.call_args_list)
                else:
                    process.kill.assert_not_called()
                register.assert_has_calls([call(signal.SIGTERM, runner.cancellation_handler),
                                           call(signal.SIGINT, runner.cancellation_handler)])
                self.assertEqual(read(output / 'suite_status.json')['state'], 'cancelled')


class WorkerStartupTests(unittest.TestCase):
    def test_initial_onsite_preserves_old_random_sequence_call(self):
        generator = Mock()
        fake_numpy = SimpleNamespace(random=SimpleNamespace(RandomState=Mock(return_value=generator)))
        case = dict(n=9, d=1., seed=42)
        self.assertIs(runner.initial_onsite(case, fake_numpy), generator.uniform.return_value)
        fake_numpy.random.RandomState.assert_called_once_with(42)
        generator.uniform.assert_called_once_with(-1., 1., 9)
        case['model'] = 'random'
        self.assertIs(runner.initial_onsite(case, fake_numpy), generator.uniform.return_value)

    def test_linear_onsite_has_fixed_endpoints_and_linear_spacing(self):
        class Array(list):
            def __mul__(self, scalar):
                return [value * scalar for value in self]
        fake_numpy = SimpleNamespace(float64='float64',
            arange=Mock(side_effect=lambda n, dtype: Array(range(n))))
        for n, expected_d in ((1, 0.), (4, 1.), (9, .375), (49, .0625)):
            with self.subTest(n=n):
                case = dict(n=n, **runner.initialization_parameters(n, 'linear_fixed_span', 3.))
                onsite = runner.initial_onsite(case, fake_numpy)
                self.assertEqual(onsite[0], 0.)
                self.assertEqual(onsite[-1], 0. if n == 1 else 3.)
                self.assertEqual(len(onsite), n)
                self.assertTrue(all(b - a == expected_d for a, b in zip(onsite, onsite[1:])))
                fake_numpy.arange.assert_called_with(n, dtype='float64')
        case['d'] = 1.
        with self.assertRaisesRegex(ValueError, 'does not match'):
            runner.initial_onsite(case, fake_numpy)

    def test_measurement_rejects_changed_onsite_hash_but_accepts_legacy_case(self):
        case = dict(expected_onsite_sha256='probe-hash')
        self.assertTrue(runner.verify_onsite_identity(case, 'probe-hash'))
        with self.assertRaisesRegex(ValueError, 'differs from converged probe'):
            runner.verify_onsite_identity(case, 'changed-hash')
        self.assertFalse(runner.verify_onsite_identity({}, 'legacy-hash'))

    def test_source_verification_failure_is_saved_before_cuda_imports(self):
        for error, expected_state, expected_code in (
            (ValueError('frozen source mismatch'), 'failed', 1),
            (runner.Cancelled('startup cancelled'), 'cancelled', 130),
        ):
            with self.subTest(state=expected_state), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                case_path = directory / 'case.json'
                runner.save(case_path, dict(n=4, phase='probe', output=str(directory)))
                with patch.object(runner, 'verify_frozen_sources', side_effect=error), \
                        patch.object(runner.signal, 'signal'), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(runner.worker(case_path), expected_code)
                result = read(directory / 'result.json')
                self.assertEqual(result['state'], expected_state)
                self.assertIn(str(error), result['error'])
                self.assertEqual(read(directory / 'status.json')['state'], expected_state)
        self.assertFalse(issubclass(runner.Cancelled, RuntimeError))

    def test_frozen_manifest_accepts_original_and_rejects_changed_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / 'sources'
            source.mkdir()
            path = source / 'example.py'
            path.write_text('original source\n')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            (base / 'manifest.sha256').write_text(digest + '  sources/example.py\n')
            with patch.object(runner, 'ROOT', source):
                verified = runner.verify_frozen_sources()
                self.assertTrue(verified['frozen_manifest_present'])
                self.assertEqual(verified['verified_source_files'], 1)
                path.write_text('changed source\n')
                with self.assertRaisesRegex(ValueError, 'frozen source mismatch'):
                    runner.verify_frozen_sources()


if __name__ == '__main__':
    unittest.main()

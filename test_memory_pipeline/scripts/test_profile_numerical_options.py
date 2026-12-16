"""Exercise the real profiling CLI and its native-call boundary without CUDA."""
from contextlib import redirect_stderr
import importlib.util
import io
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, sentinel


SCRIPT = Path(__file__).with_name('profile_converged_run.py')
SPEC = importlib.util.spec_from_file_location('profile_numerical_options', SCRIPT)
profiler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profiler)


class ProfileNumericalOptionsTests(unittest.TestCase):
    def invoke(self, options):
        args = profiler.parse_args(['--output', '/unused-profile-output', *options])
        native = Mock(return_value=sentinel.result)
        result = profiler.run_pipeline(SimpleNamespace(flow_imb_memory_pipeline=native),
            args, sentinel.model, sentinel.grid, sentinel.gpus, sentinel.progress)
        self.assertIs(result, sentinel.result)
        self.assertEqual(native.call_count, 1)
        self.assertIs(native.call_args.args[1], sentinel.model)
        self.assertIs(native.call_args.kwargs['dl_list'], sentinel.grid)
        self.assertIs(native.call_args.kwargs['gpu_ids'], sentinel.gpus)
        self.assertIs(native.call_args.kwargs['progress_callback'], sentinel.progress)
        return native.call_args.kwargs

    def test_default_invocation_preserves_existing_numerical_policy(self):
        options = self.invoke([])
        self.assertEqual(options['ode_error_control'], 'hamiltonian')
        self.assertIsNone(options['reverse_max_step'])
        self.assertFalse(options['check_backward_h'])
        self.assertFalse(options['check_rhs_finite'])
        self.assertEqual((options['rtol'], options['atol']), (1e-6, 1e-6))
        self.assertEqual(options['cutoff'], 1e-3)
        self.assertFalse(options['retry_joint_on_failure'])

    def test_explicit_stability_controls_reach_native_pipeline(self):
        options = self.invoke(['--dis-type', 'random', '--reverse-max-step', '0.025',
            '--check-backward-h', '--check-rhs-finite',
            '--ode-error-control', 'joint', '--cutoff', '1e-4'])
        self.assertEqual(options['reverse_max_step'], 0.025)
        self.assertTrue(options['check_backward_h'])
        self.assertTrue(options['check_rhs_finite'])
        self.assertEqual(options['ode_error_control'], 'joint')
        self.assertEqual(options['cutoff'], 1e-4)
        self.assertTrue(options['check_operator_finite'])

    def test_invalid_reverse_limits_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'must-not-be-created'
            for value in ('0', '-0.1', 'nan', 'inf', '-inf'):
                with self.subTest(value=value), redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        profiler.parse_args(['--output', str(output),
                            '--reverse-max-step=' + value])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn('reverse max step must be finite and positive', stderr.getvalue())
                    self.assertFalse(output.exists())

    def test_help_works_without_site_packages_or_scientific_runtime(self):
        result = subprocess.run([sys.executable, '-S', str(SCRIPT), '--help'],
            capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        for option in ('--reverse-max-step', '--check-backward-h',
                       '--check-rhs-finite', '--ode-error-control'):
            self.assertIn(option, result.stdout)

    def test_snapshot_resume_passes_no_model_or_replacement_grid(self):
        args = profiler.parse_args(['--output', '/unused', '--resume-forward-from', '/saved',
                                    '--reverse-operator-batch-size', '2'])
        native = Mock()
        profiler.run_pipeline(SimpleNamespace(flow_imb_memory_pipeline=native), args,
                              sentinel.model, sentinel.grid, sentinel.gpus, sentinel.progress)
        self.assertIsNone(native.call_args.args[1])
        self.assertIsNone(native.call_args.kwargs['dl_list'])
        self.assertEqual(native.call_args.kwargs['resume_forward_from'], Path('/saved'))
        self.assertEqual(native.call_args.kwargs['reverse_operator_batch_size'], 2)

    def test_snapshot_only_requires_save_and_disallows_whole_pipeline_batches(self):
        with redirect_stderr(io.StringIO()):
            for options in (['--forward-only'],
                            ['--resume-forward-from', '/saved', '--probe'],
                            ['--save-forward-to', '/saved', '--operator-batch-size', '2'],
                            ['--save-forward-to', '/a', '--resume-forward-from', '/b']):
                with self.subTest(options=options), self.assertRaises(SystemExit):
                    profiler.parse_args(['--output', '/unused', *options])
        options = self.invoke(['--save-forward-to', '/new-snapshot', '--forward-only'])
        self.assertTrue(options['forward_only'])
        self.assertEqual(options['save_forward_to'], Path('/new-snapshot'))

    def test_resume_omits_unrequested_cli_defaults(self):
        args = profiler.parse_args(['--output', '/unused', '--resume-forward-from', '/saved',
                                    '--require-snapshot-reference'])
        native = Mock()
        profiler.run_pipeline(SimpleNamespace(flow_imb_memory_pipeline=native), args,
                              sentinel.model, sentinel.grid, sentinel.gpus, sentinel.progress)
        for option in ('rtol', 'atol', 'ode_error_control', 'reverse_max_step', 'ckpt_step',
                       'checkpoint_compression', 'solver', 'reverse_operator_batch_size',
                       'segment_slots', 'max_segment_slots', 't_val', 'check_backward_h'):
            self.assertNotIn(option, native.call_args.kwargs)
        self.assertEqual(native.call_args.kwargs['snapshot_mode'], 'equivalent')
        self.assertTrue(native.call_args.kwargs['require_snapshot_reference'])

    def test_experiment_keeps_explicit_numerical_changes(self):
        args = profiler.parse_args(['--output', '/unused', '--resume-forward-from', '/saved',
                                    '--snapshot-mode', 'experiment', '--rtol', '1e-8',
                                    '--ode-error-control', 'joint', '--t-val', '10'])
        native = Mock()
        profiler.run_pipeline(SimpleNamespace(flow_imb_memory_pipeline=native), args,
                              sentinel.model, sentinel.grid, sentinel.gpus, sentinel.progress)
        self.assertEqual(native.call_args.kwargs['rtol'], 1e-8)
        self.assertEqual(native.call_args.kwargs['ode_error_control'], 'joint')
        self.assertEqual(native.call_args.kwargs['t_val'], 10.)

    def test_existing_run_is_rejected_before_scientific_imports(self):
        with tempfile.TemporaryDirectory() as temporary:
            saved = Path(temporary) / 'result.json'
            saved.write_text('{"previous": true}\n')
            result = subprocess.run([sys.executable, '-S', str(SCRIPT),
                '--output', temporary], capture_output=True, text=True, check=False)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn('refusing to overwrite an existing profile run', result.stderr)
            self.assertEqual(saved.read_text(), '{"previous": true}\n')


if __name__ == '__main__':
    unittest.main()

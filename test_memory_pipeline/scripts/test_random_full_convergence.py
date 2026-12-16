"""Real CPU ODE regressions for the unlimited complete random-flow path.

Requires the scientific PyFlow environment (PyTorch/JAX/torchdiffeq 0.2.5).
These test numerical integration, disk integrity and failure snapshots; they
do not stand in for interacting exact-diagonalization or long CUDA tests.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code'))
from core import random_full_convergence as core


class RandomFullConvergenceTests(unittest.TestCase):
    def test_float64_dense_roundtrip_keeps_precision_and_anchor_bytes(self):
        h2 = np.array([[-.25, 1.], [1., .9]], np.float64)
        h4 = np.zeros((2,) * 4, np.float64)
        h4[0, 0, 1, 1] = h4[1, 1, 0, 0] = .05
        with tempfile.TemporaryDirectory() as directory:
            result = core.run_random_full_convergence(2,
                dict(H2_spinless=h2, H4_spinless=h4), device='cpu',
                output_dir=Path(directory)/'run', checkpoint_interval=5,
                t_val=0., dtype='float64', checkpoint_compression='dense',
                rtol=1e-10, atol=1e-10, return_operators=True,
                grid_start=1e-3, grid_reference_end=.1, grid_reference_points=32)
            self.assertEqual(result['dtype'], 'float64')
            self.assertEqual(result['initial_h']['H2'].dtype, np.dtype('float64'))
            self.assertEqual(result['operators']['backward2'].dtype, np.dtype('complex128'))
            np.testing.assert_array_equal(result['initial_h']['H2'], h2)
            expected = np.zeros((2, 2, 2), np.float64)
            expected[np.arange(2), np.arange(2), np.arange(2)] = 1.
            np.testing.assert_allclose(result['operators']['backward2'], expected,
                                       rtol=1e-7, atol=1e-7)
            with np.load(Path(directory)/'run/checkpoints/h_000000000000.npz') as checkpoint:
                self.assertEqual(checkpoint['tensor_0'].dtype, np.dtype('float64'))
                np.testing.assert_array_equal(checkpoint['tensor_0'], h2)

    def test_float64_requires_lossless_checkpoints_and_explicit_precision(self):
        with tempfile.TemporaryDirectory() as directory:
            for kwargs in ({'dtype':'float16'}, {'dtype':'float64'}):
                with self.assertRaises(ValueError):
                    core.run_random_full_convergence(1, {}, device='cpu',
                        output_dir=Path(directory)/'unused',checkpoint_interval=1,**kwargs)
            self.assertFalse((Path(directory)/'unused').exists())

    def test_internal_adaptive_count_limit_is_removed_without_changing_decay(self):
        torch_runtime, ode, _ = core._runtime()
        times = torch_runtime.tensor([0., 1.], dtype=torch_runtime.float64)
        initial = torch_runtime.ones(2, dtype=torch_runtime.float32)
        # Upstream dopri5 rejects a zero max_num_steps. The new audited solver
        # ignores that count, while retaining exactly the adaptive equation.
        solution = ode.odeint(lambda t, y: -y, initial, times,
            method='dopri5_unlimited', rtol=1e-6, atol=1e-6,
            options={'max_num_steps': 0})
        torch.testing.assert_close(solution[-1], initial * np.exp(-1.),
                                   atol=3e-6, rtol=3e-6)

    def test_initially_converged_n1_completes_all_stages(self):
        model = dict(H2_spinless=np.array([[-.25]], np.float32),
                     H4_spinless=np.zeros((1,) * 4, np.float32))
        with tempfile.TemporaryDirectory() as directory:
            result = core.run_random_full_convergence(1, model, device='cpu',
                output_dir=Path(directory) / 'run', checkpoint_interval=1,
                checkpoint_compression='dense', return_operators=True)
            self.assertEqual(result['steps_evolved'], 0)
            self.assertEqual(result['reverse_intervals_completed'], 0)
            self.assertEqual(result['checkpoint_count'], 1)
            self.assertTrue(result['full_pipeline_completed'])
            np.testing.assert_array_equal(result['Density'], [1.])
            self.assertEqual(result['Imbalance'], 2.)  # Preserve original n1 convention.

    def test_extended_grid_interacting_two_site_roundtrip_and_disk_hash(self):
        h2 = np.array([[-.25, 1.], [1., .9]], np.float32)
        h4 = np.zeros((2,) * 4, np.float32)
        h4[0, 0, 1, 1] = h4[1, 1, 0, 0] = .05
        model = dict(H2_spinless=h2, H4_spinless=h4)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            result = core.run_random_full_convergence(2, model, device='cpu',
                output_dir=output, checkpoint_interval=5, t_val=0.,
                grid_start=1e-5, grid_reference_end=.01, grid_reference_points=64,
                checkpoint_compression='dense', return_operators=True)
            self.assertGreater(result['flow_time_reached'], .01)
            self.assertGreater(result['steps_evolved'], 63)
            self.assertLessEqual(result['H2_offdiag_max'], 1e-3)
            self.assertEqual(result['reverse_intervals_completed'], result['steps_evolved'])
            self.assertGreater(result['reverse_micro_intervals_completed'],
                               result['reverse_intervals_completed'])
            self.assertTrue(result['backward_h_check_passed'])
            np.testing.assert_allclose(result['Density'], [1., 0.], atol=5e-4)
            expected = np.zeros((2, 2, 2), np.float32)
            expected[0, 0, 0] = expected[1, 1, 1] = 1.
            np.testing.assert_allclose(result['operators']['backward2'], expected, atol=5e-4)
            np.testing.assert_allclose(result['operators']['backward4'], 0., atol=5e-4)
            np.testing.assert_array_equal(result['initial_h']['H2'], h2)
            manifest = [json.loads(line) for line in
                (output / 'checkpoints/manifest.jsonl').read_text().splitlines()]
            self.assertEqual(manifest[0]['step'], 0)
            self.assertEqual(manifest[-1]['step'], result['steps_evolved'])
            disk = core.DiskCheckpoints.__new__(core.DiskCheckpoints)
            disk.directory, disk.torch = output / 'checkpoints', torch
            restored = disk.load(manifest[0], torch.device('cpu'))
            torch.testing.assert_close(restored[0], torch.from_numpy(h2), rtol=0, atol=0)
            checkpoint = disk.directory / manifest[0]['file']
            content = bytearray(checkpoint.read_bytes())
            content[-1] ^= 1
            checkpoint.write_bytes(content)
            with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
                disk.load(manifest[0], torch.device('cpu'))

    def test_nonfinite_rhs_names_component_and_preserves_finite_input(self):
        _, _, flow = core._runtime()
        model = dict(H2_spinless=np.array([[0., 1.], [1., .5]], np.float32),
                     H4_spinless=np.zeros((2,) * 4, np.float32))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with patch.object(flow, '_con22_torch', return_value=torch.full((2, 2), float('nan'))):
                with self.assertRaisesRegex(RuntimeError, 'Nonfinite derivative H2'):
                    core.run_random_full_convergence(2, model, device='cpu',
                        output_dir=output, checkpoint_interval=1,
                        checkpoint_compression='dense')
            context = json.loads((output / 'failure_context.json').read_text())
            self.assertEqual(context['stage'], 'forward_joint')
            with np.load(output / 'failure_last_finite_input.npz') as arrays:
                self.assertTrue(all(np.isfinite(arrays[key]).all() for key in arrays.files))


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()

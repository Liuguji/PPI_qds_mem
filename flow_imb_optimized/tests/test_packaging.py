"""Check that configuration is lightweight and the directory runs on its own."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

PACKAGE = Path(__file__).resolve().parents[1]


class PackagingTests(unittest.TestCase):
    def test_config_cli_without_site_packages_or_torch(self):
        for arguments, expected in (([], ('axis_tail_k', 'lowmem')),
                                    (['--optimizations', 'off'], ('reference', 'standard'))):
            result = subprocess.run([sys.executable, '-S', '-m', 'flow_imb_optimized', *arguments],
                cwd=PACKAGE.parent, text=True, capture_output=True, check=True)
            config = json.loads(result.stdout)
            self.assertFalse(config['will_run'])
            self.assertEqual((config['rhs_backend'], config['ode_backend']), expected)

    def test_removed_backend_rejected_without_torch(self):
        for backend in ('fused', 'structured_eta'):
            with self.subTest(backend=backend):
                result = subprocess.run([sys.executable, '-S', '-m', 'flow_imb_optimized',
                                         '--rhs-backend', backend],
                    cwd=PACKAGE.parent, text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('invalid choice', result.stderr)
                self.assertNotIn('ModuleNotFoundError', result.stderr)


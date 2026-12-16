"""Check a standalone directory before loading Torch in the parent process.

Some restricted macOS runners cannot initialize Intel OpenMP in a child after
Torch has already loaded it in the parent. Keep this launcher dependency free.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PACKAGE = Path(__file__).resolve().parent


def check_standalone():
    with tempfile.TemporaryDirectory(prefix='flow-optimized-standalone-') as directory:
        shutil.copytree(PACKAGE, Path(directory)/PACKAGE.name,
                        ignore=shutil.ignore_patterns('__pycache__', 'validation'))
        script = '''
import json, sys, torch
from flow_imb_optimized import OptimizationOptions, solve_interval
from flow_imb_optimized.rhs_kernels import get_kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch
n, b = 3, 2
torch.manual_seed(20261105)
state = tuple(torch.randn(shape)*.01 for shape in
((n,n),(n,)*4,(b,n,n),(b,)+(n,)*4,(b,n,n),(b,)+(n,)*4))
ex, no = _ex_helper_torch(n,'cpu'), _no_helper_torch(n,'cpu')
out = solve_interval(lambda t,y:get_kernels('axis_tail')[1](y,ex,no),state,.01)
assert len(out) == 6 and all(bool(torch.isfinite(v).all()) for v in out)
assert not any(key == 'core' or key.startswith(('flow_imb_memory_study','code.core')) for key in sys.modules)
print(json.dumps({'components':len(out), 'standalone':True}))
'''
        environment = dict(os.environ, PYTHONPATH='')
        result = subprocess.run([sys.executable, '-c', script], cwd=directory, env=environment,
                                text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        assert json.loads(result.stdout) == dict(components=6, standalone=True)
        return json.loads(result.stdout)

if __name__ == "__main__":
    print(json.dumps(check_standalone()))

"""Run CPU regressions only. Does not start a full forward/reverse pipeline."""
from pathlib import Path
import sys

import unittest
from verify_standalone import check_standalone


def main():
    package = Path(__file__).resolve().parent
    # Run in a fresh child before loading the parent's OpenMP runtime on macOS.
    print(f'Standalone directory: {check_standalone()}', flush=True)
    # Import dependencies before exposing the repository's unrelated code/ package.
    import torch
    sys.path.insert(0, str(package.parent))
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.discover(str(package/'tests'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return not result.wasSuccessful()


if __name__ == '__main__':
    sys.exit(main())

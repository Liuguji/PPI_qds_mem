"""Compatibility entry point; current validation lives in test_memory_pipeline."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).resolve().parents[2] /
                      'test_memory_pipeline/scripts/smoke_test.py'), run_name='__main__')

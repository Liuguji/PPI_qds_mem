"""Compare the full n25 k=40 baseline to the same-device dense encoding run."""
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    reference = root.parents[1] / 'dense_host_blocks_20261203' / 'full_baseline'
    dense = root / 'dense_k40'
    results = [json.loads((folder / 'result.json').read_text()) for folder in (reference, dense)]
    baseline, candidate = results
    assert baseline['settings']['checkpoint_compression'] == 'auto'
    assert candidate['settings'] == dict(baseline['settings'], checkpoint_compression='dense')
    for field in ('visible', 'torch', 'ode_solves', 'work_segments', 'steps_evolved', 'flow_time_reached',
                  'H2_offdiag_max', 'checkpoint_count', 'converged'):
        assert baseline[field] == candidate[field], field
    assert candidate['converged'] and candidate['steps_evolved'] == 6177
    assert candidate['checkpoint_cpu_bytes'] == candidate['checkpoint_count'] * 4 * (25**4 + 25**2)
    with np.load(reference / 'arrays.npz') as old, np.load(dense / 'arrays.npz') as new:
        assert old.files == new.files
        diff = {k: float(np.max(np.abs(old[k].astype('float64') - new[k]))) for k in old.files}
    assert diff['dl_list'] == 0 and max(diff.values()) <= 1e-6
    summary = dict(settings_delta={'checkpoint_compression': ['auto', 'dense']},
                   max_abs=diff, rows={})
    for format_name, row in zip(('auto', 'dense'), results):
        summary['rows'][format_name] = {k: row[k] for k in (
            'wall_s', 'timing', 'nfe', 'checkpoint_count', 'checkpoint_cpu_bytes', 'pinned_staging_bytes',
            'peak_allocated_bytes', 'peak_reserved_bytes', 'h2d_exposed_s', 'ode_solves')}
    (root / 'k40_format_comparison.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()

"""Compare same-device pairs and verify all fine-grid solves reached the same endpoint."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(folder, prefix):
    runs = [folder/f'{prefix}_{mode}' for mode in ('baseline', 'blocks')]
    base, blocks = [json.loads((path/'result.json').read_text()) for path in runs]
    for field in ('steps_evolved', 'flow_time_reached', 'converged', 'H2_offdiag_max', 'work_segments', 'visible'):
        assert base[field] == blocks[field]
    assert base['settings'] == blocks['settings']
    assert base['ode_solves']['recompute_h'] == base['steps_evolved'] - base['work_segments']
    for stage in ('forward_joint', 'backward_joint'):
        assert base['ode_solves'][stage] == blocks['ode_solves'][stage] == base['steps_evolved']
    with np.load(runs[0]/'arrays.npz') as first, np.load(runs[1]/'arrays.npz') as second:
        assert np.array_equal(first['dl_list'], second['dl_list'])
        differences = {name: float(np.max(np.abs(first[name].astype('float64') - second[name])))
                       for name in first.files}
    return dict(
        intervals=base['steps_evolved'], converged=base['converged'], segments=base['work_segments'],
        abs_max=differences,
        wall_speedup=base['timing']['total_s']/blocks['timing']['total_s'],
        wall_saved_s=base['timing']['total_s'] - blocks['timing']['total_s'],
        baseline=base, blocks=blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('prefix', choices=('smoke', 'full'))
    args = parser.parse_args()
    row = compare(args.folder, args.prefix)
    (args.folder/f'{args.prefix}_comparison.json').write_text(json.dumps(row, indent=2, allow_nan=False) + '\n')
    print('Speedup', row['wall_speedup'], 'max absolute differences', row['abs_max'])


if __name__ == '__main__':
    main()

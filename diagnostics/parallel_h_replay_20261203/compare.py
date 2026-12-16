"""Verify on-disk paired results, separately reporting grouped and production timings."""
import argparse
import json
from pathlib import Path

import numpy as np


def max_abs(first, second):
    with np.load(first / 'arrays.npz') as a, np.load(second / 'arrays.npz') as b:
        assert set(a.files) == set(b.files)
        assert np.array_equal(a['dl_list'], b['dl_list'])
        return {k: float(np.max(np.abs(a[k].astype(np.float64) - b[k]))) for k in a.files}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('serial', type=Path)
    cli.add_argument('batched', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--production', type=Path)
    args = cli.parse_args()
    folders = dict(serial=args.serial, batched=args.batched)
    if args.production:
        folders['production'] = args.production
    common = ('checkpoint_cpu_bytes', 'checkpoint_count', 'nfe', 'ode_solves', 'flow_time_reached', 'converged')
    metrics = (*common, 'timing', 'peak_allocated_bytes', 'pinned_staging_bytes')
    rows = {}
    for name, folder in folders.items():
        data = json.loads((folder / 'result.json').read_text())
        rows[name] = {k: data[k] for k in metrics}
        if name != 'production':
            rows[name].update({k: data[k] for k in ('stats', 'work_segments', 'group', 'wall_s')})
    for key in common:
        assert all(row[key] == rows['serial'][key] for row in rows.values()), key
    assert rows['serial']['group'] == rows['batched']['group']
    assert rows['serial']['work_segments'] == rows['batched']['work_segments']
    assert rows['batched']['stats']['discarded_trial_rhs'] == 0
    delta = {name:max_abs(folder, args.batched) for name, folder in folders.items() if name != 'batched'}
    if args.production:
        delta['serial_vs_production'] = max_abs(args.serial, args.production)
    assert all(d['Density'] < 1e-5 and d['Imbalance'] < 1e-5 for d in delta.values())
    args.output.write_text(json.dumps(dict(rows=rows, max_abs_vs_batched=delta), indent=2) + '\n')
    print({k: v['timing']['total_s'] for k,v in rows.items()}, delta, flush=True)


if __name__ == '__main__':
    main()

"""Check matched dense k=1 trajectories across one, two and three GPUs."""
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def main():
    root = Path(__file__).resolve().parent
    cases = {
        'one': [root / 'multi/raw/single_dense1'],
        'two': [root / 'multi/raw/hold_dense1'],
        'three': [root / 'three/hold_0_rep0', root / 'three/hold_0_rep1'],
    }
    output = {}
    with np.load(cases['one'][0].with_suffix('.npz')) as ref:
        for name, files in cases.items():
            rows = [json.loads(f.with_suffix('.json').read_text()) for f in files]
            differences = []
            for f, row in zip(files, rows):
                assert row['intervals'] == 400 and row['case'] == 'dense1'
                assert row['checkpoint_count'] == 401 and row['ode_solves']['recompute_h'] == 0
                if 'active_trial_graph_ranks' in row:
                    assert not any(row['active_trial_graph_ranks'].values())
                with np.load(f.with_suffix('.npz')) as values:
                    assert set(values.files) == set(ref.files)
                    assert np.array_equal(values['dl_list'], ref['dl_list'])
                    delta = {k: float(np.max(np.abs(ref[k].astype('float64') - values[k])))
                             for k in ref.files}
                    assert max(delta.values()) < 1e-5
                    differences.append(delta)
            output[name] = {
                'shards': rows[0]['forward_batch_sizes'],
                # The original two-card runner bound physical 0 and 1 externally.
                'physical_gpus': rows[0].get('physical_gpu_ids', [0, 1]),
                'wall_samples_s': [row['wall_s'] for row in rows],
                'median_wall_s': median(row['wall_s'] for row in rows),
                'mean_cpu_cores': mean(row['cpu_cores_avg'] for row in rows),
                'mean_gpu_busy_pct': [mean(row['gpu_sample_means'][i][0] for row in rows)
                                      for i in range(rows[0]['ranks'])],
                'max_abs_vs_one': differences,
            }
    (root / 'three/cross_card.json').write_text(json.dumps(output, indent=2) + '\n')


if __name__ == '__main__':
    main()

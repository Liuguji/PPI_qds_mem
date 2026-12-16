"""Time format selection with a host-side nnz, and time the shared GPU prepass."""
import csv
import json
from pathlib import Path
from statistics import median
from timeit import repeat

import torch
from benchmark import COO, codec, setup_runtime, timed, window_snapshots

N = 64**4
H2_BYTES = 64**2 * 4
RESULTS = Path('results')


def pick(z):
    coo = min(8*z, 16_388 + 6*z)
    bitmap = N//8 + 4*z
    dense = 4*N
    if bitmap < min(coo, dense):
        return 'bitmap'
    return 'coo' if coo <= dense else 'dense'


@torch.no_grad()
def main():
    setup_runtime()
    assert torch.cuda.device_count() == 1
    counts = []
    for name in ('baseline','linear','random','quasiperiodic'):
        with (RESULTS/(name + '.csv')).open() as f:
            for row in csv.DictReader(f):
                z = int(row['nnz'])
                winner = pick(z)
                candidates = {key:int(row[key+'_bytes']) for key in ('bitmap','coo','dense')}
                assert candidates[winner] == min(candidates.values())
                assert N//8 + 4*z + H2_BYTES == candidates['bitmap']
                counts.append(z)
    def all_choices():
        for z in counts:
            pick(z)
    samples = repeat(all_choices, number=1000, repeat=9)
    report = dict(n=64, checked_rows=len(counts), host_full_choice_us=median(samples)*1e6/(1000*len(counts)),
                  gpu=torch.cuda.get_device_name(), shared_gpu_ms={})
    for step, _, h4 in window_snapshots('quasiperiodic'):
        if step in (1280, 3480, 5120):
            def mask_and_host_count():
                mask = codec._build_coo_keep_mask(h4, COO)
                return int(mask.sum())
            for _ in range(5):
                mask_and_host_count()
            samples = [timed(mask_and_host_count)[1] for _ in range(40)]
            report['shared_gpu_ms'][step] = median(samples)
        if step == 5120:
            break
    print(json.dumps(report, indent=2), flush=True)
    (RESULTS/'choice_profile.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()

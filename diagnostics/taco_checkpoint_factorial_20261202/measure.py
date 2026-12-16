"""Cross the checkpoint index layout with the rSVD probing policy on one archived workload."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import torch


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(snapshots, layout, phase, device):
    from flow_imb_optimized.checkpoint_compression import (
        CompressionOptions, PhaseCompressionState, decode_checkpoint, encode_checkpoint,
    )

    options = CompressionOptions(coo_encoding=layout, phase_aware=phase)
    state = PhaseCompressionState() if phase else None
    rows = []
    with torch.no_grad():
        for step, h2_host, h4_host in snapshots:
            h2, h4 = h2_host.to(device), h4_host.to(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            packet = encode_checkpoint(h2, h4, step, options, state=state)
            torch.cuda.synchronize(device)
            encoded = time.perf_counter()
            decoded_h2, decoded_h4 = decode_checkpoint(packet)
            torch.cuda.synchronize(device)
            decoded = time.perf_counter()
            if not torch.equal(decoded_h2, h2):
                raise ValueError(f'H2 differs at step {step}')
            error = (h4 - decoded_h4).abs()
            scaled = float((error / (options.atol + options.rtol * h4.abs())).max())
            if not 0 <= scaled <= 1:
                raise ValueError(f'Invalid reconstructed H4 at step {step}: {scaled}')
            tried = any(c.get('method') == 'rsvd' and c.get('evaluated') for c in packet.candidates)
            rows.append(dict(step=step, size=packet.nbytes, kind=packet.kind, rsvd_tried=tried,
                             encode_s=encoded-start, decode_s=decoded-encoded, max_scaled=scaled))
            del packet, decoded_h2, decoded_h4, error, h2, h4
    return dict(layout=layout, phase=phase, rows=rows, encode_s=sum(r['encode_s'] for r in rows),
                decode_s=sum(r['decode_s'] for r in rows), payload=sum(r['size'] for r in rows),
                formats=dict(Counter(r['kind'] for r in rows)), probes=sum(r['rsvd_tried'] for r in rows),
                max_scaled=max(r['max_scaled'] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    drivers = project / 'diagnostics'
    sys.path[:0] = [str(project), str(drivers/'ppt_eval_20261202'), str(drivers/'sampling_compression_validation_20261125')]
    from common import BASE_HAMILTONIAN, setup_runtime
    from run_validation import collect_h_trajectory

    outdir = args.output or Path(tempfile.mkdtemp(prefix='taco-checkpoint-pair-'))
    outdir.mkdir(exist_ok=True, parents=True)
    dest = outdir/'results.json'
    if dest.exists():
        raise FileExistsError(dest)
    device = setup_runtime()
    order = [('flat', False), ('flat', True), ('sliced', False), ('sliced', True)]
    # Williams order balances measurement position and first-order carryover.
    orders = [(0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)]
    print('Capturing H, output directory', outdir, flush=True)
    trajectory = collect_h_trajectory(49, BASE_HAMILTONIAN, ckpt_step=40, device=str(device))
    snapshots = trajectory['snapshots']
    if trajectory['steps_evolved'] != 6352 or len(snapshots) != 160:
        raise RuntimeError('Trajectory length differs from archive')
    for layout, phase in order:
        measure(snapshots[:3], layout, phase, device)
    records = []
    for rnd, indices in enumerate(orders, 1):
        for idx in indices:
            x = measure(snapshots, *order[idx], device)
            print(rnd, order[idx], x['encode_s'], x['payload'], flush=True)
            records.append(dict(round=rnd, **x))
    summary = []
    for layout, phase in order:
        group = [r for r in records if (r['layout'], r['phase']) == (layout, phase)]
        for key in ('payload', 'formats', 'probes'):
            if not all(r[key] == group[0][key] for r in group):
                raise ValueError(f'Inconsistent {key}')
        summary.append(dict(layout=layout, phase=phase, payload=group[0]['payload'], probes=group[0]['probes'],
                            formats=group[0]['formats'], median_encode_s=statistics.median(r['encode_s'] for r in group),
                            median_decode_s=statistics.median(r['decode_s'] for r in group),
                            encode_s_by_round=[r['encode_s'] for r in group], max_scaled=max(r['max_scaled'] for r in group)))
    paths = list((project/'flow_imb_optimized').glob('**/*.py')) + [drivers/'sampling_compression_validation_20261125/run_validation.py', drivers/'ppt_eval_20261202/common.py']
    payload = dict(n=49, steps=trajectory['steps_evolved'], checkpoint_count=len(snapshots), k=40,
                   hamiltonian=BASE_HAMILTONIAN, gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
                   tf32=torch.backends.cuda.matmul.allow_tf32, hashes={str(p.relative_to(project)):file_hash(p) for p in paths},
                   summary=summary, runs=records)
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    print('RESULT', dest, flush=True)


if __name__ == '__main__':
    main()

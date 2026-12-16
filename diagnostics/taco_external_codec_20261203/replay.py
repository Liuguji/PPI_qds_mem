"""Replay one reconstructed dense snapshot on the optimizations frozen at preparation."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from flow_imb_optimized.forward_snapshot import ForwardSnapshot
from flow_imb_optimized.pipeline import flow_imb_memory_pipeline


def replay(snapshot_dir, output):
    snap = ForwardSnapshot(snapshot_dir)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = flow_imb_memory_pipeline(snap.n, None, gpu_ids='0', t_val=10.,
                                   resume_forward_from=str(snapshot_dir),
                                   snapshot_mode='experiment', require_snapshot_reference=False)
    torch.cuda.synchronize()
    duration = time.perf_counter() - start
    density = np.asarray(out['Density'], np.float64)
    assert np.isfinite(density).all() and np.isfinite(float(out['Imbalance']))
    record = dict(density=density.tolist(), imbalance=float(out['Imbalance']),
                  steps=int(out['steps_evolved']), wall_s=duration, nfe=out['nfe'],
                  timing=out['timing'], elapsed_s=float(out['elapsed_s']),
                  termination=out['flow_termination_reason'], converged=bool(out['converged']),
                  cutoff=float(out['h2_cutoff']), h2_offdiag=float(out['H2_offdiag_max']),
                  h4_offdiag=float(out['H4_offdiag_max']),
                  gpu=os.environ['CUDA_VISIBLE_DEVICES'], gpu_model=torch.cuda.get_device_name(0),
                  grid_endpoint=float(out['flow_time_reached']),
                  frozen_config=snap.metadata['run_config'], source_sha256=snap.manifest['source_sha256'])
    output.write_text(json.dumps(record, indent=2, allow_nan=False))
    print(f'{output} {duration:.2f} s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    replay(args.snapshot, args.output)

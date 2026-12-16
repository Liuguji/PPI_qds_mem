"""Run one predeclared single-GPU candidate on the unchanged fine-grid solver."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', choices=['k1_group40', 'k2_batch8', 'k2_batch2', 'k40_auto', 'k40_dense'])
    parser.add_argument('intervals', type=int)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--blocks', type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    root = args.root.resolve()
    diag = root/'diagnostics/parallel_h_replay_20261203'
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(diag/'batched'))
    from flow_imb_optimized import pipeline
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    conf = json.loads((root/'n25/config.json').read_text())
    settings = dict(conf['settings'], checkpoint_prefetch_ahead=1, checkpoint_prefetch_slots=2)
    tag = args.candidate
    k = 1 if tag == 'k1_group40' else 2 if tag.startswith('k2') else 40
    stats = dict(batched_solves=0, scalar_solves=0, discarded_trial_rhs=0)
    if k == 1:
        module_at('blocks', args.blocks).install_archive(pipeline)
    elif k == 2:
        module_at('grouped', diag/'grouped.py').install(pipeline, int(tag[-1]), 'batched', stats)
        settings.update(ckpt_step=2, checkpoint_compression='dense')
    elif tag == 'k40_dense':
        settings.update(checkpoint_compression='dense')
    warm_grid = np.arange(50, dtype=np.float64)/2048
    pipeline.flow_imb_memory_pipeline(25, conf['model'], **dict(settings, dl_list=warm_grid))
    for key in stats:
        stats[key] = 0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    epoch = time.time()
    cpu = time.process_time()
    start = time.perf_counter()
    r = pipeline.flow_imb_memory_pipeline(25, conf['model'], **settings, qmax=args.intervals + 1)
    torch.cuda.synchronize()
    wall = time.perf_counter()-start
    epoch_end = time.time()
    cpu_used = time.process_time()-cpu
    m = args.intervals
    nc = 1 + (m+k-1)//k
    assert r['steps_evolved']==m
    assert r['ode_solves']==dict(forward_joint=m, backward_joint=m, recompute_h=m+1-nc)
    if tag != 'k40_auto':
        assert r['checkpoint_cpu_bytes']==nc*4*(25**2+25**4)
    names = ('Density','Imbalance','dl_list','Hint','H0_diag')
    arrays = {name:np.asarray(r[name]) for name in names}
    assert all(np.isfinite(a).all() for a in arrays.values())
    out = args.destination
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/'arrays.npz', **arrays)
    keys = ('checkpoint_cpu_bytes','pinned_staging_bytes','gpu_staging_bytes','checkpoint_d2h_bytes',
            'transfers','nfe','ode_solves','timing','converged','flow_time_reached','steps_evolved')
    row = {key:r[key] for key in keys}
    row.update(wall_s=wall, interval_start_epoch=epoch, interval_end_epoch=epoch_end, process_cpu_s=cpu_used, k=k, candidate=tag, archive_frames=nc, stats=stats,
               segments=len(r['reverse_segment_records']), gpu_peak_allocated=torch.cuda.max_memory_allocated(),
               gpu_peak_reserved=torch.cuda.max_memory_reserved(), process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (out/'result.json').write_text(json.dumps(row, indent=2)+'\n')
    print(tag, m, wall, flush=True)


if __name__=='__main__':
    main()

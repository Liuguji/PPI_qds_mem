"""Single-card k=2 experiment: same anchors and transfer groups, alternative H solvers."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def reconstruct(anchors, start, end, points, terminal, grid, masks, scalar, seeds, derivatives,
                counts, nfe, policy, rtol, atol, stats):
    key = ('recompute_h', str(anchors[0].device))
    width = end - start
    segment = tuple(a.new_empty((points, *a.shape[1:])) for a in anchors)
    for dest, src in zip(segment, anchors):
        dest[:width:2].copy_(src)
    if terminal is not None:
        for dest, src in zip(segment, terminal):
            dest[-1].copy_(src)

    left = range(start, end - 1, 2)
    steps = [grid[j + 1] - grid[j] for j in left]
    # A reverse sweep visits independent even anchors in decreasing mesh order.
    # A full accepted DOPRI trial proposes at least its accepted length for
    # the next trial. Decreasing deltas then clip that proposal at each endpoint.
    can_batch = (policy == 'batched' and len(steps) >= 2 and start != 0 and key in seeds
                 and steps[-1] <= float(seeds[key])
                 and all(a <= b for a, b in zip(steps, steps[1:])))
    if can_batch:
        from batched_h import trial
        dt = torch.tensor(steps, device=anchors[0].device, dtype=torch.float64)
        next2, next4, ratios = trial(anchors[0][:len(steps)], anchors[1][:len(steps)],
                                     dt, *masks, rtol=rtol, atol=atol)
        # A failed or near-threshold speculative group re-enters the unmodified
        # scalar controller with the seed that preceded the group.
        if bool((torch.isfinite(ratios) & (ratios < 0.99)).all()):
            for dest, src in zip(segment, (next2, next4)):
                dest[1:width:2].copy_(src)
            counts['recompute_h'] += len(steps)
            nfe['recompute_h'] += 7 * len(steps)
            # The smallest index is the last lane in the serial replay order.
            # Match the DOPRI5 accepted-step update (safety .9, growth 1..10).
            # A zero ratio produces infinite reciprocal growth, capped at ten.
            growth = (0.9 * ratios[0].double().pow(-0.2)).clamp(1.0, 10.0)
            seeds[key] = dt[0] * growth
            stats['batched_solves'] += len(steps)
            return segment
        stats['discarded_trial_rhs'] += 7 * len(steps)

    for i in reversed(range(len(steps))):
        derivatives.pop(key, None)
        values = scalar(tuple(a[i] for a in anchors), steps[i])
        for dest, value in zip(segment, values):
            dest[2*i+1].copy_(value)
    derivatives.pop(key, None)
    stats['scalar_solves'] += len(steps)
    return segment


def install(pipeline, group, policy, stats):
    source = Path(pipeline.__file__).read_bytes()
    assert hashlib.sha256(source).hexdigest() == '5bbdb23f7e9ed8af92ac4e981baffdf777ed0938abd53e5fd0ad88ae10f1f21e'
    source = source.decode()

    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)

    replace('    segment_plans = []', '''    assert all(c == 1 for c in replay_counts)
    assert ckpt_step == 2 and len(reverse_devices) == 1 and prefetch
    archive = checkpoints
    checkpoints = [c for c in archive if c.step % (2 * diagnostic_group) == 0 or c.step == final_step]
    segment_plans = []''')
    replace('        checkpoint = checkpoints[segments[pos]]', '''        plan = segment_plans[pos]
        start, end = plan['start'], plan['end']
        records = archive[start // 2:(end + 1) // 2]
        assert [c.step for c in records] == list(range(start, end, 2))
        checkpoint = records[0].with_tensors(torch.stack(ts) for ts in zip(*(c.tensors for c in records)))''')
    begin = source.index('                            h2, h4 = decode_checkpoint(slot[\'gpu\'])')
    finish = source.index('                        done.record(stream_h)', begin)
    source = source[:begin] + '''                            anchors = slot['gpu'].tensors
                        else:
                            raise AssertionError('prefetch is required')
                        begin = torch.cuda.Event(enable_timing=True)
                        done = torch.cuda.Event(enable_timing=True)
                        begin.record(stream_h)
                        recompute_nfe_before = nfe['recompute_h']
                        segment_h = diagnostic_reconstruct(anchors, start, end, plan['points'],
                            (H2, H4) if plan['first'] else None, replay_grid, reverse_masks[h_rank],
                            lambda state, delta: _solve(_recompute_rhs, state, delta, 'recompute_h'),
                            previous_first_steps, previous_derivatives, solves, nfe,
                            diagnostic_policy, rtol, atol, diagnostic_stats)
''' + source[finish:]
    replace("'recompute_intervals': max(0, plan['end'] - plan['start'] - 1)", "'recompute_intervals': (end - start) // 2")
    replace("'checkpoint_bytes': int(checkpoints[checkpoint_idx].nbytes)", "'checkpoint_bytes': int(slot['gpu'].nbytes)")
    replace("'checkpoint_count': len(checkpoints)", "'checkpoint_count': len(archive)")
    replace("'checkpoint_cpu_bytes': sum(c.nbytes for c in checkpoints)", "'checkpoint_cpu_bytes': sum(c.nbytes for c in archive)")
    pipeline.diagnostic_group = group
    pipeline.diagnostic_policy = policy
    pipeline.diagnostic_reconstruct = reconstruct
    pipeline.diagnostic_stats = stats
    exec(compile(source, pipeline.__file__, 'exec'), pipeline.__dict__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--policy', choices=('serial', 'batched'), required=True)
    parser.add_argument('--group', default=4, type=int)
    parser.add_argument('--intervals', type=int, required=True)
    args = parser.parse_args()
    assert args.group >= 1 and torch.cuda.device_count() == 1
    sys.path.insert(0, str(args.root.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'batched'))
    from flow_imb_optimized import pipeline
    config = json.loads((args.root/'n25/config.json').read_text())
    stats = dict(batched_solves=0, scalar_solves=0, discarded_trial_rhs=0)
    install(pipeline, args.group, args.policy, stats)
    settings = dict(config['settings'], ckpt_step=2, checkpoint_compression='dense',
                    checkpoint_prefetch_ahead=1, checkpoint_prefetch_slots=2)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    n = config['n']
    warm_grid = np.arange(6 * args.group + 2, dtype=np.float64) / 2048
    pipeline.flow_imb_memory_pipeline(n, config['model'], **dict(settings, dl_list=warm_grid))
    for key in stats:
        stats[key] = 0
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = pipeline.flow_imb_memory_pipeline(n, config['model'], **settings, qmax=args.intervals + 1)
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    count = args.intervals
    assert result['steps_evolved'] == count
    assert result['ode_solves'] == dict(forward_joint=count, backward_joint=count, recompute_h=count//2)
    assert stats['scalar_solves'] + stats['batched_solves'] == count//2
    args.output.mkdir(parents=True, exist_ok=False)
    arrays = {k: np.asarray(result[k]) for k in ('Density','Imbalance','dl_list','Hint','H0_diag')}
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez_compressed(args.output/'arrays.npz', **arrays)
    keys = ('checkpoint_count','checkpoint_cpu_bytes','pinned_staging_bytes','ode_solves',
            'nfe','timing','converged','flow_time_reached','steps_evolved')
    row = {k:result[k] for k in keys}
    assert row['checkpoint_cpu_bytes'] == row['checkpoint_count'] * 4*(n**2+n**4)
    row.update(wall_s=wall, stats=stats, group=args.group, policy=args.policy,
               work_segments=len(result['reverse_segment_records']),
               peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (args.output/'result.json').write_text(json.dumps(row, indent=2)+'\n')
    print(row, flush=True)


if __name__ == '__main__':
    main()

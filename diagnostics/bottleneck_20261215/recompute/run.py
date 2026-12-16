"""Pair two real compressed checkpoint segments inside the n=49 four-GPU solve.

Runs the existing run49.py harness in a fresh process.  The in-memory diagnostic
patch changes only the reverse H producer.  All original O queues, per-device
credits, ETA dispatch, consumers and completion events remain in use.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
import time
from types import SimpleNamespace


def pair_plans(plans, k):
    """Return reverse-ordered batches. Keep cold start, short tail and H0 separate."""
    def complete(p):
        return not p['first'] and p['start'] > 0 and p['end'] - p['start'] == k
    i = 0
    while i < len(plans):
        pair = (i + 1 < len(plans) and complete(plans[i]) and complete(plans[i + 1])
                and plans[i]['start'] == plans[i + 1]['end'])
        size = 2 if pair else 1
        yield list(range(i, i + size))
        i += size


def lane(ctx, task, stream, seed):
    """Rebuild an entire segment with the production solver and independent FSAL."""
    torch = ctx.torch
    with torch.no_grad(), torch.cuda.device(ctx.device), torch.cuda.stream(stream):
        def stamp():
            event = torch.cuda.Event(enable_timing=True)
            event.record(stream)
            return event

        slot, plan = task.slot, task.plan
        ready = bool(slot['ready'].query())
        prep = stamp()
        stream.wait_event(slot['ready'])
        copied = stamp()
        initial = ctx.decode(slot['gpu'])
        begin = stamp()
        segment = tuple(x.new_empty((plan['points'], *x.shape)) for x in initial)
        for x, dest in zip(initial, segment):
            dest[0].copy_(x)
        calls = 0

        def rhs(t, state):
            nonlocal calls
            if ctx.stop.is_set():
                raise RuntimeError('paired H replay cancelled')
            calls += 1
            return ctx.h_rhs(*state, *ctx.masks)[2:]

        phase = 'recompute_h'
        key = (phase, str(ctx.device))
        steps = {} if seed is None else {key: seed}
        counts, hits = {phase: 0}, {phase: 0}
        solve = ctx.factory(**ctx.options, previous_first_steps=steps,
                            previous_derivatives={}, solves=counts, derivative_cache_hits=hits)
        state = initial
        for mesh in range(plan['start'], plan['end'] - 1):
            dt = ctx.grid[mesh + 1] - ctx.grid[mesh]
            state = solve(rhs, state, dt, phase)
            for value, dest in zip(state, segment):
                dest[mesh + 1 - plan['start']].copy_(value)
        if plan['first']:
            for value, dest in zip(ctx.terminal, segment):
                dest[-1].copy_(value)
        done = stamp()
        return SimpleNamespace(segment=segment, prep=prep, copied=copied, begin=begin,
                               done=done, ready=ready, seed=steps.get(key),
                               nfe=calls, solves=counts[phase], hits=hits[phase])


def replay(ctx, mode, report, audit):
    """Reserve both credits before building a pair, then publish in original FIFO order."""
    torch = ctx.torch
    seed = None
    parallel = mode == 'parallel'
    with torch.cuda.device(ctx.device), ThreadPoolExecutor(max_workers=1, thread_name_prefix='h-pair') as pool:
        side = torch.cuda.Stream(device=ctx.device) if parallel else None
        if side is not None:
            side.wait_stream(ctx.stream)
        try:
            for indices in pair_plans(ctx.plans, ctx.k):
                tasks = []
                for pos in indices:
                    acquired, waited = ctx.acquire()
                    if not acquired:
                        return
                    started = time.perf_counter()
                    slot, wait_prefetch = ctx.take(pos)
                    tasks.append(SimpleNamespace(pos=pos, slot=slot, credit_wait=waited,
                                  started=started, wait_prefetch=wait_prefetch, plan=ctx.plans[pos]))
                t0 = time.perf_counter()
                discarded = 0
                paired = len(tasks) == 2
                if paired and parallel:
                    # In reverse segment order, the preceding H solve normally proposes
                    # a length greater than this next segment's first interval.  A
                    # deliberately longer proposal clips at exactly the same step_t.
                    idx = tasks[1].plan['start']
                    delta = float(ctx.grid[idx + 1] - ctx.grid[idx])
                    future = pool.submit(lane, ctx, tasks[1], side, 2.0 * delta)
                primary = lane(ctx, tasks[0], ctx.stream, seed)
                results = [primary]
                if paired and parallel:
                    second = future.result()
                    del future
                    # Validate the speculative decision using the actual preceding
                    # controller output. Equality takes the conservative fallback.
                    with torch.cuda.stream(ctx.stream):
                        can_keep = primary.seed is not None and float(primary.seed) > delta
                    if not can_keep:
                        discarded = second.nfe
                        second.done.synchronize()
                        del second
                        second = lane(ctx, tasks[1], ctx.stream, primary.seed)
                    else:
                        ctx.stream.wait_event(second.done)
                        second.seed.record_stream(ctx.stream)
                    results.append(second)
                    del second
                elif paired:
                    results.append(lane(ctx, tasks[1], ctx.stream, primary.seed))
                submitted = time.perf_counter()
                seed = results[-1].seed
                row = dict(indices=indices, anchors=[t.plan['start'] for t in tasks],
                           submitted_s=submitted - t0, discarded_nfe=discarded,
                           nfe=[r.nfe for r in results],
                           events=[(r.begin, r.done) for r in results])
                report.append(row)
                if audit and paired:
                    # Deliberately expensive correctness-only run. Do not use its
                    # time for a performance comparison.
                    ref = lane(ctx, tasks[1], ctx.stream, primary.seed)
                    ref.done.synchronize()
                    row['bitwise_second_vs_serial'] = all(
                        torch.equal(x, y) for x, y in zip(ref.segment, results[1].segment))
                    row['step_equal'] = float(ref.seed) == float(seed)
                    if not (row['bitwise_second_vs_serial'] and row['step_equal']
                            and ref.nfe == results[1].nfe):
                        raise AssertionError('Parallel H does not match serial H')
                    del ref
                for task, result in zip(tasks, results):
                    task.slot['consumed'] = result.done
                    yield task, result
                del primary, results, tasks, result, task
        finally:
            if side is not None:
                pool.shutdown(wait=True)
                side.synchronize()


# Only the original producer's per-segment reconstruction block is replaced.
# Its publication and completion code below the splice runs unchanged.
INJECTION = '''                if not (reverse_eta_broadcast and overlap_h and prefetch
                        and checkpoint_prefetch_ahead >= 1 and checkpoint_slot_count >= 2
                        and segment_slots >= 2 and not detached_h and not check_backward_h
                        and optimization_settings.preallocate_replay and ckpt_step == 40
                        and device_h == reverse_devices[0] == forward_owner_device
                        and all(c == 1 for c in replay_counts)):
                    raise RuntimeError('Expected production 49-site four-card K40 replay')
                ctx = _pair_context(torch=torch, device=device_h, stream=h_streams[0],
                    take=_take_prefetched, acquire=_acquire_segment_slot, plans=segment_plans,
                    grid=replay_grid, masks=reverse_masks[0], k=ckpt_step, stop=stop,
                    h_rhs=_h_rhs, factory=_make_interval_solver, options=interval_options,
                    decode=decode_checkpoint, terminal=(H2,H4))
                torch.cuda.set_device(device_h)
                transfer_stats['final_anchor_d2d_bytes'] = 0
                for task, result in _pair_replay(ctx):
                    pos = task.pos
                    checkpoint_idx = segments[pos]
                    h_rank, producer_device = 0, device_h
                    plan = segment_plans[pos]
                    start = checkpoints[checkpoint_idx].step
                    end = checkpoints[checkpoint_idx + 1].step
                    replay_times = replay_grid[plan['reverse_left']:plan['reverse_right'] + 1]
                    credit_elapsed = task.credit_wait
                    if credit_elapsed > 1e-5:
                        with telemetry_lock:
                            telemetry['producer_credit_waits'] += 1
                            telemetry['producer_credit_wait_s'] += credit_elapsed
                    producer_started = recompute_started = task.started
                    compute_lock_wait_s = 0.0
                    prefetch_wait_s = task.wait_prefetch
                    checkpoint_ready = result.ready
                    prepare_begin, checkpoint_on_compute = result.prep, result.copied
                    begin, done = result.begin, result.done
                    segment_h, result.segment = result.segment, None
                    recompute_nfe_before = nfe['recompute_h']
                    nfe['recompute_h'] += result.nfe
                    solves['recompute_h'] += result.solves
                    derivative_cache_hits['recompute_h'] += result.hits
                    recompute_events.append((begin, done))
'''


def patch_impl(source):
    start = source.index('                for pos, checkpoint_idx in enumerate(segments):',
                         source.index('    def _producer():'))
    end = source.index('                    # H has been submitted, not host-synchronized.', start)
    return source[:start] + INJECTION + source[end:]


class Experiment:
    def __init__(self, options):
        self.options = options
        self.rows = []

    def install(self, torch):
        if self.options.mode == 'base':
            return
        import inspect
        from flow_imb_optimized import pipeline
        code = patch_impl(inspect.getsource(pipeline._flow_imb_memory_pipeline_impl))
        env = dict(vars(pipeline), _pair_context=SimpleNamespace,
                   _pair_replay=lambda ctx: replay(ctx, self.options.mode, self.rows,
                                                 self.options.audit))
        exec(compile(code, pipeline.__file__, 'exec'), env)
        pipeline._flow_imb_memory_pipeline_impl = env['flow_imb_memory_pipeline']

    def finish(self, out, result, bench):
        segments = result['reverse_segment_records']
        for row in self.rows:
            events = row.pop('events')
            zero = events[0][0]
            spans = [(zero.elapsed_time(a), zero.elapsed_time(b)) for a, b in events]
            row['gpu_envelope_s'] = (max(b for a, b in spans) - min(a for a, b in spans)) / 1000
            row['gpu_sum_s'] = sum(b - a for a, b in spans) / 1000
        if self.options.mode != 'base':
            assert [i for row in self.rows for i in row['indices']] == list(range(len(segments)))
            assert sum(sum(row['nfe']) for row in self.rows) == result['nfe']['recompute_h']
        keys = ['index', 'start_step', 'end_step', 'recompute_intervals', 'recompute_nfe',
                'h_recompute_gpu_s', 'recompute_submit_wall_s', 'producer_credit_wait_s',
                'checkpoint_exposed_wait_gpu_s', 'eta_plan_and_dispatch_wall_s',
                'consumer_gpu_between_segments_gpu_s', 'consumer_gpu_data_wait_s']
        data = dict(mode=self.options.mode, slots=self.options.slots, audit=self.options.audit,
                    paired_groups=sum(len(row['indices']) == 2 for row in self.rows),
                    discarded_rhs=sum(row['discarded_nfe'] for row in self.rows),
                    h_total_gpu_envelope_s=(sum(row['gpu_envelope_s'] for row in self.rows)
                                            if self.rows else result['timing']['h_recompute_gpu_s']),
                    groups=self.rows,
                    segments=[{key: row[key] for key in keys} for row in segments])
        bench.write_json(out/'recompute.json', data)
        print('H groups', data['paired_groups'], 'discarded RHS', data['discarded_rhs'],
              'H envelopes', data['h_total_gpu_envelope_s'], flush=True)


def wrap_runner(text):
    def insert(old, extra):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError('Expected December 14 run49.py')
        text = text.replace(old, extra + '\n' + old)
    insert('    if args.intervals is not None:', '''    if cards != 4:
        raise ValueError('This comparison requires four GPUs')
    settings.update(segment_slots=experiment.options.slots, max_segment_slots=experiment.options.slots)''')
    insert('    bench.write_json(out/"config.json", cfg)', '''    cfg.update(diagnostic=options_dict)''')
    insert('    samples = []', '''    experiment.install(torch)''')
    insert('    if not all(checks.values()):', '''    experiment.finish(out, result, bench)''')
    return text


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--mode', choices=['base', 'serial', 'parallel'], required=True)
    parser.add_argument('--slots', type=int, choices=(2, 3, 4), default=3)
    parser.add_argument('--runner', type=Path)
    parser.add_argument('--audit', action='store_true')
    options, passthrough = parser.parse_known_args()
    here = Path(__file__).resolve()
    if options.runner is None:
        candidates = [here.with_name('run49.py'), here.parents[2]/'single_eta_20261214/run49.py',
                      Path(passthrough[0])/'diagnostics/single_eta_20261214/run49.py']
        options.runner = next(p for p in candidates if p.is_file())
    runner = options.runner.resolve()
    experiment = Experiment(options)
    options_dict = dict(mode=options.mode, slots=options.slots, audit=options.audit,
                        sha256=hashlib.sha256(here.read_bytes()).hexdigest())
    sys.argv = [str(runner)] + passthrough
    exec(compile(wrap_runner(runner.read_text()), str(runner), 'exec'),
         dict(__file__=str(runner), __name__='__main__',
              experiment=experiment, options_dict=options_dict))


if __name__ == '__main__':
    main()

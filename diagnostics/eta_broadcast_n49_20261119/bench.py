"""Paired four-GPU reverse-window test; does not alter the production pipeline."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'shared_stages_single_gpu_20261111'))
sys.path.append(str(HERE.parent.parent))
import prototype as shared
from flow_imb_optimized import ode_lowmem as ode, rhs_kernels as kernels
from flow_imb_optimized.torch_flow import _ex_helper_torch, _no_helper_torch

DEVICES = tuple(torch.device('cuda', rank) for rank in range(4))
N = 49
TOL = 1e-6


def inputs(points, grid_end):
    pipeline = importlib.import_module('flow_imb_optimized.pipeline')
    original = ode.solve_endpoint
    initial = [None] * len(DEVICES)
    anchors, deltas = [], []

    def capture(rhs, state, times, **kwargs):
        if isinstance(state, tuple) and len(state) == 6:
            rank = state[0].device.index
            if initial[rank] is None:
                initial[rank] = tuple(value.cpu() for value in state[2:])
            if rank == 0:
                anchors.append(tuple(value.cpu() for value in state[:2]))
                deltas.append(float(times[1]))
                if len(anchors) == 1 or len(anchors) == points - 1:
                    print(f'Captured reverse anchor {len(anchors)}/{points - 1}', flush=True)
        return original(rhs, state, times, **kwargs)

    ode.solve_endpoint = capture
    try:
        pipeline.flow_imb_memory_pipeline(
            n=N, hamiltonian=dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42),
            dl_list=np.linspace(0., grid_end, points), t_val=10., cutoff=0.,
            ckpt_step=points - 1, gpu_ids='0,1,2,3', rtol=TOL, atol=TOL,
            checkpoint_compression='dense', adaptive_checkpoint=False,
            adaptive_scheduling=False, segment_slots=1, prefetch=False,
            check_operator_finite=True, retry_joint_on_failure=False,
        )
    finally:
        ode.solve_endpoint = original
    if len(anchors) != points - 1 or any(state is None for state in initial):
        raise RuntimeError('Did not capture the full reverse window on four ranks')
    if sum(state[0].shape[0] for state in initial) != N:
        raise RuntimeError('Reverse sharding does not cover all sites')
    return tuple(torch.stack(parts) for parts in zip(*anchors)), deltas, initial


def ship(values, send, receive, ready, copies):
    with torch.cuda.stream(send), torch.cuda.stream(receive):
        send.wait_event(ready)
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        begin.record(receive)
        result = tuple(value.to(receive.device, non_blocking=True) for value in values)
        end.record(receive)
    for value in values:
        value.record_stream(send)
    copies.append((begin, end))
    return result, end


def await_payload(values, ready, stream, remote):
    stream.wait_event(ready)
    if remote:
        for value in values:
            value.record_stream(stream)


def finite(state):
    if not all(bool(torch.isfinite(value).all()) for value in state):
        raise RuntimeError('Nonfinite reverse operator state')


def pack(plan):
    used = [0] + [index for attempt in plan.attempts for index in attempt['stages']]
    values = tuple(torch.stack([plan.calls[index]['eta'][part] for index in used])
                   for part in range(2))
    weights = torch.cat([weight for attempt in plan.attempts for weight in attempt['weights']])
    return (*values, weights), tuple(attempt['accepted'] for attempt in plan.attempts)


def unpack(payload, decisions):
    eta2, eta4, weights = payload
    columns = (1, 2, 3, 4, 5, 6)
    groups = weights.split(columns * len(decisions))
    return SimpleNamespace(
        calls=[dict(eta=parts) for parts in zip(eta2.unbind(), eta4.unbind())],
        attempts=[dict(stages=range(1 + 6 * index, 7 + 6 * index),
                       weights=groups[6 * index:6 * (index + 1)], accepted=accepted)
                  for index, accepted in enumerate(decisions)],
    )


def trial(mode, cpu_anchors, deltas, initial, depth):
    for device in DEVICES:
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    states = [tuple(value.to(device) for value in state)
              for device, state in zip(DEVICES, initial)]
    anchors = tuple(value[:len(deltas)].to(DEVICES[0]).contiguous() for value in cpu_anchors)
    masks = [(_ex_helper_torch(N, device), _no_helper_torch(N, device)) for device in DEVICES]
    compute = [torch.cuda.Stream(device) for device in DEVICES]
    receive = [torch.cuda.Stream(device) for device in DEVICES]
    producer, send = (torch.cuda.Stream(DEVICES[0]) for _ in range(2))
    for device in DEVICES:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    copies = [[] for _ in DEVICES]
    rank_nfe = [[] for _ in DEVICES]
    h_nfe, attempts, copy_bytes = [], [], 0

    @torch.no_grad()
    def joint(rank, payload, ready):
        stream = compute[rank]
        with torch.cuda.stream(stream):
            await_payload(payload, ready, stream, rank != 0)
            first_step = None
            for delta, h_state in zip(deltas, zip(*payload)):
                result, meta, nfe = shared.solve(
                    (*h_state, *states[rank]), *masks[rank], delta=delta, first_step=first_step)
                states[rank], first_step = result[2:], meta['last_dt']
                rank_nfe[rank].append(nfe)
                finite(states[rank])
            stream.synchronize()

    @torch.no_grad()
    def replay(rank, payload, ready, decisions):
        stream = compute[rank]
        with torch.cuda.stream(stream):
            await_payload(payload, ready, stream, rank != 0)
            states[rank], nfe = shared.replay(states[rank], unpack(payload, decisions), masks[rank][1])
            rank_nfe[rank].append(nfe)
            finite(states[rank])
            stream.synchronize()

    def fanout(pools, work, payload, ready, *args):
        batch = [pools[0].submit(work, 0, payload, ready, *args)]
        for rank in range(1, len(DEVICES)):
            local, received = ship(payload, send, receive[rank], ready, copies[rank])
            batch.append(pools[rank].submit(work, rank, local, received, *args))
        return batch, (len(DEVICES) - 1) * sum(value.nbytes for value in payload)

    with ExitStack() as stack:
        pools = [stack.enter_context(ThreadPoolExecutor(max_workers=1)) for _ in DEVICES]
        for pool in pools:
            pool.submit(lambda: None).result()
        pending = deque()
        started = perf_counter()
        if mode == 'h':
            work, copy_bytes = fanout(pools, joint, anchors, producer.record_event())
            pending.append(work)
        else:
            first_step = None
            with torch.cuda.stream(producer):
                for delta, state in zip(deltas, zip(*anchors)):
                    plan = shared.Recorder(detailed=False)
                    _, meta, nfe = shared.solve(state, *masks[0], delta=delta,
                                                first_step=first_step, recorder=plan, h_only=True)
                    first_step = meta['last_dt']
                    payload, decisions = pack(plan)
                    if not decisions or any(type(value) is not bool for value in decisions):
                        raise RuntimeError('Incomplete producer RK plan')
                    h_nfe.append(nfe)
                    attempts.append([len(decisions), decisions.count(False)])
                    work, size = fanout(pools, replay, payload, producer.record_event(), decisions)
                    pending.append(work)
                    copy_bytes += size
                    del plan, payload
                    if len(pending) >= depth:
                        for task in pending.popleft():
                            task.result()
        for work in pending:
            for task in work:
                task.result()
        elapsed = perf_counter() - started
    stats = dict(mode=mode, wall_s=elapsed, d2d_bytes=copy_bytes, local_rhs_nfe=rank_nfe,
                 h_rhs_nfe=h_nfe or rank_nfe[0], attempts=attempts,
                 d2d_event_ms=[sum(begin.elapsed_time(end) for begin, end in events)
                               for events in copies],
                 peak_allocated_bytes=[torch.cuda.max_memory_allocated(device) for device in DEVICES],
                 peak_reserved_bytes=[torch.cuda.max_memory_reserved(device) for device in DEVICES])
    return stats, [[value.cpu() for value in state] for state in states]


def compare(control, candidate):
    worst_abs, worst_rel, bitwise = 0., 0., True
    for left_state, right_state in zip(control, candidate):
        for left, right in zip(left_state, right_state):
            identical = torch.equal(left.contiguous().view(torch.int32),
                                    right.contiguous().view(torch.int32))
            bitwise &= identical
            if not identical:
                torch.testing.assert_close(left, right, atol=TOL, rtol=TOL)
                diff = left - right
                worst_abs = max(worst_abs, float(diff.abs().max()))
                norm = torch.linalg.vector_norm(left).item()
                worst_rel = max(worst_rel, torch.linalg.vector_norm(diff).item() / max(norm, 1e-30))
    return dict(bitwise=bitwise, max_abs=worst_abs, max_relative_l2=worst_rel)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pairs', type=int, default=3)
    parser.add_argument('--points', type=int, default=9)
    parser.add_argument('--grid-end', type=float, default=.004)
    parser.add_argument('--depth', type=int, default=2)
    args = parser.parse_args()
    if args.points < 3 or not 0 < args.grid_end or args.depth < 1 or args.pairs < 1:
        parser.error('Need at least three grid points, positive grid end, queue depth and pair count')
    if torch.cuda.device_count() != len(DEVICES) or not all(
        torch.cuda.can_device_access_peer(0, rank) for rank in range(1, len(DEVICES))
    ):
        raise RuntimeError('Four visible GPUs with producer-to-consumer P2P access are required')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.output.mkdir(exist_ok=False)
    print('Capturing real reverse inputs from the production pipeline', flush=True)
    anchors, deltas, initial = inputs(args.points, args.grid_end)
    result = dict(n=N, points=args.points, grid_end=args.grid_end, t_val=10., depth=args.depth,
                  batch=[state[0].shape[0] for state in initial], torch=torch.__version__,
                  gpu=[torch.cuda.get_device_name(device) for device in DEVICES], pairs=[],
                  source_sha256={source.name: hashlib.sha256(source.read_bytes()).hexdigest()
                                 for source in (Path(__file__), Path(shared.__file__), Path(ode.__file__),
                                                Path(kernels.__file__), Path(ode.__file__).with_name('pipeline.py'))})
    print('Warming both reverse paths', flush=True)
    for mode in ('h', 'eta'):
        trial(mode, anchors, deltas[:2], initial, args.depth)
    for index in range(args.pairs):
        metrics, outputs = {}, {}
        for mode in (('h', 'eta') if index % 2 == 0 else ('eta', 'h')):
            metrics[mode], outputs[mode] = trial(mode, anchors, deltas, initial, args.depth)
            print(f'pair {index + 1} {mode}: {metrics[mode]["wall_s"]:.3f} s', flush=True)
        eta_h_nfe = metrics['eta']['h_rhs_nfe']
        expected_o_nfe = [1 + 6 * count for count, _ in metrics['eta']['attempts']]
        if (any(values != eta_h_nfe for values in metrics['h']['local_rhs_nfe']) or
                any(values != expected_o_nfe for values in metrics['eta']['local_rhs_nfe'])):
            raise RuntimeError('Reverse RHS counts disagree with producer RK plan')
        metrics['operator_validation'] = compare(outputs['h'], outputs['eta'])
        result['pairs'].append(metrics)
        (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
        del outputs


if __name__ == '__main__':
    main()

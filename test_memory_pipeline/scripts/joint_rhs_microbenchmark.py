"""Time one real H+all-O RHS, separate from a multi-stage ODE step."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=49)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error('warmup >= 0 and repeats >= 1 are required')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    sys.path.insert(0, str(ROOT / 'code'))
    import numpy as np
    import torch
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu_id)
    captured = {}

    class CapturedRHS(Exception):
        pass

    def capture(rhs, state, *unused_args, **unused_kwargs):
        phase = 'forward' if len(state) == 4 else 'reverse'
        cells = dict(zip(rhs.__code__.co_freevars, rhs.__closure__))
        captured[phase] = dict(rhs=rhs,
            state=tuple(value.detach().clone() for value in state),
            h_rhs=cells['_h_rhs'].cell_contents,
            o_rhs=cells['_operator_rhs'].cell_contents,
            ex=cells['ex'].cell_contents, no=cells['no'].cell_contents)
        if phase == 'reverse':
            raise CapturedRHS()
        # Factory extraction only: do not perform or accept any ODE solution.
        # The identity placeholder allows the original reverse RHS factory to
        # be reached; it is never reported as a simulated physical result.
        return tuple(torch.stack((value, value)) for value in state)

    original_ode = flow.torch_odeint
    flow.torch_odeint = capture
    model = dict(dim=2, dis_type='linear', d=1., J=1., delta=.1, seed=42)
    try:
        flow.flow_imb_memory_pipeline(args.n, model, np.array([0., 1e-5]),
            cutoff=1e-3, t_val=10., gpu_ids=(args.gpu_id,),
            checkpoint_compression='dense', retry_joint_on_failure=False)
    except Exception as exc:
        cause = exc
        while cause is not None and not isinstance(cause, CapturedRHS):
            cause = cause.__cause__
        if cause is None or set(captured) != {'forward', 'reverse'}:
            raise
    finally:
        flow.torch_odeint = original_ode
    gc.collect()
    torch.cuda.synchronize(args.gpu_id)
    rows, stage_rows, results = [], [], {}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def statistics(values):
        a = np.asarray(values, dtype=float)
        return dict(count=len(a), mean_ms=float(a.mean()), median_ms=float(np.median(a)),
                    p95_ms=float(np.percentile(a, 95)), min_ms=float(a.min()), max_ms=float(a.max()))

    with torch.no_grad():
        for phase, item in captured.items():
            rhs, state = item['rhs'], item['state']
            for _ in range(args.warmup):
                values = rhs(0., state)
            torch.cuda.synchronize(args.gpu_id)
            for repeat in range(args.repeats):
                started = time.perf_counter()
                events[0].record()
                values = rhs(0., state)
                events[1].record()
                events[1].synchronize()
                rows.append(dict(phase=phase, repeat=repeat,
                    gpu_ms=events[0].elapsed_time(events[1]),
                    host_sync_ms=(time.perf_counter() - started) * 1000))
            reference = values
            equivalent = True
            for repeat in range(args.repeats):
                h2, h4 = state[:2]
                events[0].record()
                eta2, eta4, dh2, dh4 = item['h_rhs'](h2, h4, item['ex'], item['no'])
                events[1].record()
                dr = item['o_rhs'](eta2, eta4, state[2], state[3], item['no'])
                events[2].record()
                if phase == 'reverse':
                    di = item['o_rhs'](eta2, eta4, state[4], state[5], item['no'])
                    split = tuple(-value for value in (dh2, dh4, *dr, *di))
                else:
                    split = (dh2, dh4, *dr)
                events[3].record()
                events[3].synchronize()
                if repeat == 0:
                    equivalent = all(torch.equal(a, b) for a, b in zip(reference, split))
                stage_rows.append(dict(phase=phase, repeat=repeat,
                    h_gpu_ms=events[0].elapsed_time(events[1]),
                    all_O_real_gpu_ms=events[1].elapsed_time(events[2]),
                    O_imag_and_reverse_sign_gpu_ms=events[2].elapsed_time(events[3]),
                    split_total_gpu_ms=events[0].elapsed_time(events[3])))
            assert equivalent, 'Split timing differs from the real original RHS'
            results[phase] = dict(operator_count=int(state[2].shape[0]),
                input_shapes=[list(value.shape) for value in state],
                gpu=statistics([row['gpu_ms'] for row in rows if row['phase'] == phase]),
                host_sync=statistics([row['host_sync_ms'] for row in rows if row['phase'] == phase]),
                breakdown={key: statistics([row[key] for row in stage_rows if row['phase'] == phase])
                    for key in ('h_gpu_ms', 'all_O_real_gpu_ms', 'O_imag_and_reverse_sign_gpu_ms', 'split_total_gpu_ms')},
                split_bitwise_equal=equivalent)
            del values, reference, split, dr
            if phase == 'reverse':
                del di
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), host=platform.node(),
        python=sys.executable, torch=torch.__version__, numpy=np.__version__,
        gpu=torch.cuda.get_device_name(args.gpu_id), n=args.n, model=model,
        dtype='float32', warmup=args.warmup, repeats=args.repeats,
        source_file=str(Path(flow.__file__).resolve()),
        source_sha256=hashlib.sha256(Path(flow.__file__).read_bytes()).hexdigest(),
        rhs_sources={phase: inspect.getsource(item['rhs']) for phase, item in captured.items()},
        results=results,
        scope='one original RHS for H plus every operator; no ODE integration, compression or transfer in timing',
        state_note='factory extraction uses identity placeholder, never accepted as a solution; H is initial H(l=0), all 49 O present; reverse O is original t=10 formula on this startup state, not a converged-basis simulation',
        timing_note='CUDA event intervals include on-stream work and possible host launch gaps; host_sync includes final synchronization; split and whole repeats are independent')
    (output / 'result.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for name, data in [('whole_calls.csv', rows), ('stage_calls.csv', stage_rows)]:
        with (output / name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    lines = ['# n=49：H 与全部 O 一次联合求导耗时', '',
        f'设备：{metadata["gpu"]}；float32；二维 7×7、linear、d=J=1、delta=0.1。', '',
        f'直接调用实际 pipeline 的联合 RHS 闭包。全部49个算符同时求导，未分批；预热{args.warmup}次，再测{args.repeats}次。', '',
        '| 一次联合 RHS | GPU平均 ms | GPU中位数 ms | GPU P95 ms | host+同步平均 ms |', '|---|---:|---:|---:|---:|']
    for phase, item in results.items():
        label = '正向 H+全部49个实数 O' if phase == 'forward' else '反向 H+全部49个 O 实部/虚部'
        lines.append(f'| {label} | {item["gpu"]["mean_ms"]:.6f} | {item["gpu"]["median_ms"]:.6f} | {item["gpu"]["p95_ms"]:.6f} | {item["host_sync"]["mean_ms"]:.6f} |')
    lines += ['', '| 拆分均值 ms | H（含η） | 全部 O 实部 | O虚部及反向取负 |', '|---|---:|---:|---:|']
    for phase, item in results.items():
        b = item['breakdown']
        lines.append(f'| {phase} | {b["h_gpu_ms"]["mean_ms"]:.6f} | {b["all_O_real_gpu_ms"]["mean_ms"]:.6f} | {b["O_imag_and_reverse_sign_gpu_ms"]["mean_ms"]:.6f} |')
    lines += ['', '**这是一轮求导，不是推进一个完整 Δl 积分步。** dopri5推进会多次调用RHS并进行阶段组合，不能把本表直接当一次完整积分的耗时。', '',
        '输入为初始H的固定状态。为捕获真实闭包，初始化阶段使用identity占位到达反向工厂，未执行或接受物理解；数值分拆输出与原RHS逐项bitwise一致。正反向表是两个独立输入口径，不能视为完整流过程的稳态平均。', '',
        '一轮联合RHS可放进40GB；原版OOM来自完整dopri5同时保留多轮导数和组合张量。计时不含压缩、CPU/GPU传输。CUDA event含流内执行与可能的主机提交间隙。', '',
        '[原始结果](result.json) · [联合求导逐次数据](whole_calls.csv) · [拆分逐次数据](stage_calls.csv)', '']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps(results, indent=2), flush=True)


if __name__ == '__main__':
    main()

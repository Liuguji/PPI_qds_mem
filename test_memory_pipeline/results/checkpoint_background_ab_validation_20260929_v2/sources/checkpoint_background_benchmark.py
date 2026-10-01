"""Frozen-source forward ABBA comparison and one full n=49 GPU run.

The reference is the asynchronous writer immediately BEFORE continuous drain,
not CPU branch 0 or synchronous D2H. No numerical policy is changed. The
supervisor saves progress, hardware snapshots and an automatically refreshed
Markdown analysis; it does not require an interactive terminal to stay open.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(os.environ.get('PPI_BENCHMARK_REPO', Path(__file__).resolve().parents[2]))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def helpers(root):
    sys.path.insert(0, str(root / 'sources/helpers'))
    import reverse_long_run as longrun
    import analyze_reverse_long_run as analysis
    import compare_adaptive_long_runs as comparison
    longrun.ROOT = analysis.ROOT = ROOT
    return longrun, analysis, comparison


def prepare(root, before, max_points):
    if root.exists():
        raise ValueError(f'refusing to overwrite {root}')
    if not before.is_file():
        raise ValueError('the exact pre-change writer snapshot is required')
    root.mkdir(parents=True)
    sources = root / 'sources'
    # Freeze numerical and scheduling code before launching any case.
    for path in (ROOT / 'code').rglob('*.py'):
        # Avoid a sibling package named "code", which would shadow Python's
        # stdlib code module when this frozen launcher imports torch/pdb.
        target = sources / 'project_code' / path.relative_to(ROOT / 'code')
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    shutil.copy2(before, sources / 'checkpoint_before.py')
    (sources / 'helpers').mkdir()
    for name in ('reverse_long_run.py', 'analyze_reverse_long_run.py',
                 'compare_adaptive_long_runs.py'):
        shutil.copy2(ROOT / 'test_memory_pipeline/scripts' / name, sources / 'helpers' / name)
    shutil.copy2(Path(__file__), sources / 'checkpoint_background_benchmark.py')
    longrun, _, _ = helpers(root)
    cases = []
    for size in (25, 49):
        config, t_val, provenance = longrun.load_parameters(size, 'linear')
        cases.append(dict(n=size, model=config, t_val=t_val, **provenance))
    manifest = dict(created_at=time.time(), gpu_ids=[0, 1, 2, 3], ckpt_step=80,
                    rtol=1e-6, atol=1e-6, solver='dopri5', queue_capacity=2,
                    max_grid_points=max_points, validation_only=max_points is not None,
                    cases=cases, sources={str(p.relative_to(sources)): digest(p)
                        for p in sources.rglob('*.py')})
    write_json(root / 'manifest.json', manifest)
    return manifest


class ForwardComplete(Exception):
    """Exit only after the real forward loop has finished and drained its writer."""


def worker(root, name, variant, n, full):
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')
    import importlib
    import numpy as np
    import torch
    from unittest.mock import patch

    manifest = json.loads((root / 'manifest.json').read_text())
    sources = root / 'sources'
    for relative, expected in manifest['sources'].items():
        if digest(sources / relative) != expected:
            raise ValueError(f'frozen source changed: {relative}')
    sys.path.insert(0, str(sources / 'project_code'))
    flow = importlib.import_module('core.diag_routines.spinless_fermion copy')
    codec = importlib.import_module('core.checkpoint_compression')
    if variant == 'before':
        spec = importlib.util.spec_from_file_location('checkpoint_before', sources / 'checkpoint_before.py')
        reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = reference
        spec.loader.exec_module(reference)
        writer_class = reference.CheckpointWriter
    else:
        writer_class = codec.CheckpointWriter
    longrun, _, _ = helpers(root)
    torch.set_num_threads(1)
    if torch.cuda.device_count() < 4:
        raise RuntimeError('this controlled comparison requires four available GPUs')
    target = root / name
    case = next(row for row in manifest['cases'] if row['n'] == n)
    model = case['model']
    grid = np.logspace(-3, np.log10(float(model['lmax'])), int(model['qmax']))
    if manifest['max_grid_points'] is not None:
        grid = grid[:manifest['max_grid_points']]
    config = dict(**case, gpu_ids=manifest['gpu_ids'], variant=variant, full_flow=full,
                  grid_points=len(grid), grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
                  ckpt_step=80, solver='dopri5', rtol=1e-6, atol=1e-6, compression='auto',
                  flow_source_sha256=digest(Path(flow.__file__)),
                  compression_source_sha256=digest(sources / 'checkpoint_before.py') if variant == 'before'
                      else digest(sources / 'project_code/core/checkpoint_compression.py'),
                  python=sys.executable, started_at=time.time(), cpu_flow_executed=False,
                  validation_only=manifest['validation_only'])
    write_json(target / 'config.json', config)
    write_json(target / 'status.json', dict(state='warming_up', pid=os.getpid(), **config))
    writers = []

    class MeasuredWriter(writer_class):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.measure_lock = threading.Lock()
            self.accepted = {}
            self.add_seconds = []
            self.finished_times = {}
            self.finish_seconds = 0.0
            writers.append(self)

        def add(self, step, *args):
            start = time.perf_counter()
            with self.measure_lock:
                self.accepted[int(step)] = start
            result = super().add(step, *args)
            with self.measure_lock:
                self.add_seconds.append(time.perf_counter() - start)
            return result

        def _finish_transfer(self):
            step = self.pending[0][0].step
            result = super()._finish_transfer()
            with self.measure_lock:
                self.finished_times[step] = time.perf_counter()
            return result

        def finish(self):
            start = time.perf_counter()
            result = super().finish()
            self.finish_seconds += time.perf_counter() - start
            return result

        def telemetry(self):
            if hasattr(super(), 'telemetry'):
                return super().telemetry()
            return dict(policy='before_background_drain', queue_capacity=self.queue_size)

    ham = dict(dim=model['dim'], dis_type=model['dis_type'], d=model['dis'],
               J=model['J'], delta=model['delta'], seed=model['seed'], x=0.0)
    common = dict(n=n, hamiltonian=ham, cutoff=model['cutoff'], gpu_ids=manifest['gpu_ids'],
                  t_val=case['t_val'], ckpt_step=80, segment_slots=2, adaptive_window=4,
                  solver='dopri5', rtol=1e-6, atol=1e-6, checkpoint_compression='auto')
    def stop_forward(event):
        if event['phase'] == 'forward_complete':
            raise ForwardComplete()

    with patch.object(codec, 'CheckpointWriter', MeasuredWriter):
        # Warm the actual model/batch shapes without running any reverse work.
        try:
            flow.flow_imb_memory_pipeline(**common, dl_list=grid[:min(9, len(grid))],
                                          progress_callback=stop_forward)
        except ForwardComplete:
            pass
        writers.clear()
        gc.collect()
        for device in manifest['gpu_ids']:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        write_json(target / 'status.json', dict(state='running', pid=os.getpid(), n=n, variant=variant))
        final_forward = {}
        try:
            with longrun.ProgressWriter(target / 'progress.jsonl', name) as progress:
                def callback(event):
                    progress(event)
                    if event['phase'] == 'forward_complete':
                        final_forward.update(event)
                        if not full:
                            raise ForwardComplete()
                result = None
                try:
                    result = flow.flow_imb_memory_pipeline(**common, dl_list=grid,
                                                          progress_callback=callback)
                except ForwardComplete:
                    if full:
                        raise
            for device in manifest['gpu_ids']:
                torch.cuda.synchronize(device)
            wall_s = time.perf_counter() - started
            writer, = writers
            metrics = writer.telemetry()
            if variant == 'after':
                pipeline = writer.background_pipeline
                writer.finished_times = {row['step']: pipeline.started + row['completed_s']
                                         for row in metrics['checkpoints']}
            residence = [writer.finished_times[s] - t for s, t in writer.accepted.items()]
            payload_hash = hashlib.sha256()
            for packet in writer.records:
                payload_hash.update(f'{packet.step}:{packet.kind}:'.encode())
                for tensor in packet.tensors:
                    payload_hash.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
                    payload_hash.update(tensor.numpy().tobytes())
            detail = dict(checkpoint_count=len(writer.records),
                          checkpoint_payload_sha256=payload_hash.hexdigest(),
                          add_wall_s=sum(writer.add_seconds),
                          add_p95_s=float(np.percentile(writer.add_seconds, 95)),
                          finish_drain_s=writer.finish_seconds,
                          residence_mean_s=mean(residence), residence_p95_s=float(np.percentile(residence, 95)),
                          encode_wall_sum_s=writer.encode_s,
                          d2h_gpu_sum_s=sum(a.elapsed_time(b)/1000 for a,b in writer.events),
                          snapshot_gpu_peak_bytes=writer.snapshot_gpu_peak_bytes,
                          pinned_peak_bytes=writer.pinned_peak_bytes, metrics=metrics)
            report = dict(config=config, wall_s=wall_s, forward=final_forward, writer=detail,
                          peak_allocated_bytes={str(d): torch.cuda.max_memory_allocated(d)
                                                for d in manifest['gpu_ids']})
            if result is not None:
                fields = ('elapsed_s','steps_evolved','converged','flow_time_reached',
                          'H2_offdiag_max','H4_offdiag_max','timing','transfers','telemetry','nfe','ode_solves',
                          'checkpoint_count','checkpoint_cpu_bytes','checkpoint_formats','checkpoint_writer_metrics',
                          'segment_slots_initial','segment_slots','reverse_batch_sizes','reverse_batch_site_ids',
                          'reverse_operator_gpu_ids','reverse_h_recompute_gpu_rank','reverse_h_recompute_gpu_id',
                          'reverse_operator_rebalance_history','reverse_segment_records',
                          'reverse_operator_scheduling_policy','peak_allocated_bytes','initialization_metadata','gpu_topology')
                report['result'] = {key:result[key] for key in fields}
                report['outputs'] = dict(imbalance=float(result['Imbalance']), density=result['Density'].tolist(),
                    outputs_finite=all(np.isfinite(np.asarray(result[k])).all().item()
                                       for k in ('Density','Imbalance','H0_diag','Hint')))
                report['summary'] = longrun.summarize(result)
            write_json(target / 'result.json', report)
            write_json(target / 'status.json', dict(state='complete',pid=os.getpid(),wall_s=wall_s,
                converged=final_forward['converged'],completed_at=time.time()))
        except BaseException:
            write_json(target / 'status.json', dict(state='failed',pid=os.getpid(),
                       error=traceback.format_exc(),failed_at=time.time()))
            raise


def analyze(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    suite = json.loads((root / 'suite_status.json').read_text())
    output = root / 'analysis'
    output.mkdir(exist_ok=True)
    lines = ['# 正向采样点后台回传：对照实验与优化筛选', '',
             f"状态：{suite['state']}；只执行 GPU 模拟，实验范围 n≤49。", '',
             '修改前后均使用异步 pinned D2H，仅替换采样点 writer。代码已冻结，数值方程、',
             '网格、采样间隔、压缩策略、GPU 分配规则相同。A/B/B/A 顺序，每种各两次。',
             'n=25 运行完整正向至 H2 收敛后停止；n=49 新版本运行完整正反向。', '']
    if manifest['validation_only']:
        lines += ['**这是截断网格的脚本验证，不能用于正式性能结论。**', '']
    measured = []
    for entry in suite['completed']:
        path = root / entry['name'] / 'result.json'
        if path.exists():
            measured.append((entry, json.loads(path.read_text())))
    forward = [(e,d) for e,d in measured if not e['full']]
    lines += ['## 1. 新改动的直接对照', '',
              '| 运行 | 正向调用总时间 s | 采样 add 累计 s | 收尾 s | 采样点平均转存延迟 s | GPU 快照峰值 MiB |',
              '|---|---:|---:|---:|---:|---:|']
    for entry,data in forward:
        w=data['writer']
        lines.append(f"| {entry['name']} | {data['wall_s']:.3f} | {w['add_wall_s']:.4f} | "
                     f"{w['finish_drain_s']:.4f} | {w['residence_mean_s']:.4f} | "
                     f"{w['snapshot_gpu_peak_bytes']/2**20:.3f} |")
    comparison = None
    if len(forward) == 4:
        before=[d for e,d in forward if e['variant']=='before']
        after=[d for e,d in forward if e['variant']=='after']
        comparable = (len({d['writer']['checkpoint_payload_sha256'] for _,d in forward}) == 1 and
                      len({d['config']['grid_sha256'] for _,d in forward}) == 1 and
                      len({d['forward']['step'] for _,d in forward}) == 1)
        a,b=mean(d['wall_s'] for d in before),mean(d['wall_s'] for d in after)
        comparison=dict(same_checkpoint_payloads_grid_steps=comparable,before_mean_s=a,after_mean_s=b,
                        observed_change_pct=100*(b/a-1),before_range_s=[min(d['wall_s'] for d in before),max(d['wall_s'] for d in before)],
                        after_range_s=[min(d['wall_s'] for d in after),max(d['wall_s'] for d in after)])
        lines += ['', f"采样点载荷、网格和停止步数一致：**{comparable}**。",
                  f"修改前均值 {a:.3f} s，修改后 {b:.3f} s，观察差值 {comparison['observed_change_pct']:+.2f}%。",
                  f"前两次范围 {comparison['before_range_s']}；后两次范围 {comparison['after_range_s']}。",
                  '每种仅两次，不给出显著性或确定加速结论。延迟缩短与端到端加速分别判断；',
                  'add 耗时包含快照、提交及等待，后台编码/D2H 时间不可简单从正向总时间扣除。']
    else:
        lines += ['', '直接对照尚未全部完成，不提前宣称加速。']
    full_entries=[(e,d) for e,d in measured if e['full']]
    full_analysis = None
    historical_path=ROOT/'test_memory_pipeline/results/reverse_scale_20260928_full/n49_4gpu_slots2/result.json'
    if historical_path.exists():
        longrun,audit,monitor=helpers(root)
        old,old_detail=audit.audit_case(historical_path)
        data=full_entries[-1][1] if full_entries else old
        selected=(root/full_entries[-1][0]['name']/'result.json') if full_entries else historical_path
        data,detail=audit.audit_case(selected)
        rows=data['result']['reverse_segment_records']
        trim=data['summary']['definitions']['trim_segments_each_end']
        middle=rows[trim:-trim] if trim else rows
        r=data['result']; m=detail['middle']
        mon=monitor.monitor_middle(selected,trim)
        times=dict(r_cycle=mean(x['h_gpu_cycle_s'] for x in middle),
                   h_recompute=mean(x['h_recompute_gpu_s'] for x in middle),
                   decode=mean(x['checkpoint_decode_gpu_s'] for x in middle),
                   operators=[mean(x['consumer_gpu_compute_s'][i] for x in middle) for i in range(4)])
        full_analysis=dict(source=str(selected),audit=detail,monitor=mon,middle_mean_s=times)
        label='本轮新版本' if full_entries else '修改前历史长测（本轮新长测未完成）'
        lines += ['', f'## 2. n=49 全流程：{label}', '',
                  f"正向 {r['timing']['forward_joint_s']:.3f} s；反向 {r['timing']['backward_pipeline_s']:.3f} s；总时间 {data['wall_s']:.3f} s。",
                  f"中间窗口每段：R 完整工作 {times['r_cycle']:.3f} s，其中 H 重算 {times['h_recompute']:.3f} s、解压 {times['decode']:.6f} s；",
                  f"各卡算符时间 {[round(x,3) for x in times['operators']]} s，分配 {m['batch_layouts']}。",
                  f"R 段间空隙 {m['r_between_segments_s']:.3f} s，主机等待段额度 {m['r_credit_host_wait_s']:.3f} s；两者不能相加。",
                  f"普通 GPU 段间/依赖等待比例 {[round(x['gap_fraction']*100,5) for x in m['remote']]}%。",
                  f"采样点使用前未就绪次数 {m['r_checkpoint_not_ready_count']}；暴露依赖累计 {m['r_checkpoint_exposed_wait_s']:.6f} s。",
                  f"监控设备忙碌率中位数 {[v['utilization_pct']['median'] for v in mon['devices'].values()]}%；它不是 SM 占用率或每进程归因。",
                  '', '## 3. 只保留有收益依据的后续方向', '',
                  '- 优先定位算符联合 ODE 内部耗时：普通卡工作已连续，主要成本位于段内计算；先用有界 profiler 区分收缩、积分器中间张量和主机提交，再选择具体改动。',
                  '- n=25 历史设备忙碌率较低，需要单独确认 CPU 提交/同步及小 kernel 成本；不能把 n=49 的结论直接套用到较小规模。']
        starvation=max((x['gap_fraction'] for x in m['remote']),default=0)
        if starvation < .001 and m['r_checkpoint_not_ready_count']==0:
            lines += ['- 暂不扩大 H2D/轨迹缓存或改链式 D2D：当前消费者几乎不等数据，增加缓存不会加速其 ODE；R 的额度等待主要限制超前生产。']
        else:
            lines += ['- 若消费者缺数据仍明显，先按记录区分生产不足和传输延迟，再决定是否调整缓冲；不把全部等待视为可消除。']
        lines += ['- 正向队列只有出现明显前台槽等待/后台积压时才做容量自适应；后台及时转存本身不证明继续加槽有收益。',
                  '- 全卡已近似均衡时，不为消除单张卡的小空隙增加迁移频率；整数算符分配需比较最慢卡周期。']
        if full_entries:
            lines += ['', f"相对历史 n=49 总时间观察变化 {100*(data['wall_s']/old['wall_s']-1):+.2f}%；",
                      '这是跨时间单次长测，硬件/主机波动和调度分配可能不同，不能全部归因于正向 writer 改动。']
    lines += ['', '## 数据与统计边界', '',
              '各 case 保存 result.json、progress.jsonl、gpu_metrics.jsonl 和源码哈希；',
              'sources/ 保存本轮代码。CPU 参数来自既有 test_imb 案例，未重新执行 CPU baseline。',
              '功能回归已完成：6 项后台生命周期/多卡对照测试和 15 项原压缩测试。',
              '性能报告随每个长测结束自动刷新；尚未完成时只给出已存在数据的结论。', '']
    (output/'REPORT.md').write_text('\n'.join(lines))
    write_json(output/'analysis.json',dict(state=suite['state'],comparison=comparison,full=full_analysis))


def supervise(root, before, max_points):
    manifest=prepare(root,before,max_points)
    longrun,_,_=helpers(root)
    plan=[dict(name=f'n25_forward_{i+1}_{variant}',variant=variant,n=25,full=False)
          for i,variant in enumerate(('before','after','after','before'))]
    plan.append(dict(name='n49_full_after',variant='after',n=49,full=True))
    status=dict(state='running',supervisor_pid=os.getpid(),started_at=time.time(),plan=plan,completed=[],active=None)
    write_json(root/'suite_status.json',status)
    analyze(root)
    env=dict(os.environ,PPI_BENCHMARK_REPO=str(ROOT))
    for item in plan:
        target=root/item['name']; target.mkdir()
        command=[sys.executable,'-u',str(root/'sources/checkpoint_background_benchmark.py'),
                 '--worker','--output',str(root),'--case',item['name'],'--variant',item['variant'],'--n',str(item['n'])]
        if item['full']:
            command.append('--full')
        with (target/'run.log').open('w') as log:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            status['active']=dict(**item,pid=process.pid)
            write_json(root/'suite_status.json',status)
            print(f"START {item['name']} pid={process.pid}",flush=True)
            while process.poll() is None:
                status['heartbeat_at']=time.time()
                write_json(root/'suite_status.json',status)
                with (target/'gpu_metrics.jsonl').open('a') as metrics:
                    metrics.write(json.dumps(longrun.gpu_snapshot('0,1,2,3'))+'\n')
                time.sleep(15 if max_points is None else 2)
        status['completed'].append(dict(**item,returncode=process.returncode,completed_at=time.time()))
        status['active']=None
        if process.returncode:
            status['state']='failed'
        write_json(root/'suite_status.json',status)
        analyze(root)
        print(f"FINISH {item['name']} returncode={process.returncode}",flush=True)
        if process.returncode:
            return 1
    status.update(state='complete',completed_at=time.time())
    write_json(root/'suite_status.json',status)
    analyze(root)
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--before-file',type=Path,default=Path('/tmp/checkpoint_compression_before_20260929.py'))
    parser.add_argument('--max-grid-points',type=int,help='harness validation only; not a performance result')
    parser.add_argument('--analyze',action='store_true')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--case',help=argparse.SUPPRESS)
    parser.add_argument('--variant',choices=('before','after'),help=argparse.SUPPRESS)
    parser.add_argument('--n',type=int,help=argparse.SUPPRESS)
    parser.add_argument('--full',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    root=args.output.resolve()
    if args.analyze:
        analyze(root)
    elif args.worker:
        worker(root,args.case,args.variant,args.n,args.full)
    else:
        return supervise(root,args.before_file,args.max_grid_points)
    return 0


if __name__=='__main__':
    raise SystemExit(main())

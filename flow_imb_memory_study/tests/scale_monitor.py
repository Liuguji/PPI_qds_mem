"""运行较大格点密集流网格，并按秒记录 NVIDIA GPU 与本进程资源。"""
# 中文学习导航：本脚本围绕真实流水线采集资源与进度，不改变积分方程或求解容差。
# 阅读主线：main 准备实验 → 三个后台线程分别采样/记进度/报心跳 → finally 汇总并绘图。
# 设备数据来自 nvidia-smi，CPU/RSS 来自当前 Python 进程；两者监控范围不同。
# t_val=0 时额外记录算符往返与 CDW 密度误差；记录误差不代表脚本自动执行阈值验收。
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import queue
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import psutil
import torch
from flow_imb_memory_study import flow_imb_memory_pipeline

# CSV 的前三部分依次是本地时间/阶段、整卡 GPU 指标、当前进程 CPU/常驻内存指标。
# utilization.memory 是内存控制器忙碌比例，不是显存占用百分比；显存占用看 memory_used_mib。
FIELDS = ['elapsed_s', 'phase', 'gpu_index', 'timestamp', 'gpu_util_pct',
          'memory_controller_util_pct', 'memory_used_mib', 'memory_total_mib',
          'power_w', 'temperature_c', 'sm_clock_mhz', 'memory_clock_mhz', 'pstate',
          'process_cpu_pct', 'process_rss_mib']
# 查询字段顺序必须与 FIELDS[2:13] 一致，monitor_reader 按位置映射每秒输出。
QUERY = ('index,timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,'
         'power.draw,temperature.gpu,clocks.sm,clocks.mem,pstate')


# 函数作用：先完整写入临时文件，再替换目标，降低读到半份 JSON 的概率。
def write_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


# 函数作用：按正向、反向和全部活跃阶段统计均值/范围/分位数，排除 idle/finished 样本。
def gpu_summary(rows):
    result = {}
    groups = {'all_active': [r for r in rows if r['phase'] in ('forward', 'reverse')]}
    groups.update({phase: [r for r in rows if r['phase'] == phase]
                   for phase in ('forward', 'reverse')})
    for phase, values in groups.items():
        item = {'samples': len(values)}
        for key in ('gpu_util_pct', 'memory_controller_util_pct', 'memory_used_mib',
                    'power_w', 'temperature_c', 'sm_clock_mhz',
                    'process_cpu_pct', 'process_rss_mib'):
            # 某些驱动指标可能返回 N/A 等文本，只对实际数值样本计算统计量。
            # 这里是采样值的算术统计，不是按连续时间加权的积分或硬件 occupancy 指标。
            numbers = [r[key] for r in values if isinstance(r.get(key), (int, float))]
            if numbers:
                item[key] = dict(mean=float(np.mean(numbers)), min=min(numbers), max=max(numbers),
                                 p50=float(np.percentile(numbers, 50)),
                                 p95=float(np.percentile(numbers, 95)))
        result[phase] = item
    return result


# 函数作用：绘制整卡利用率、显存、功耗、温度随时间的曲线，并标出正向完成时刻。
# 绘图只是补充展示；没有 matplotlib 或没有活跃采样时，仍保留原始 CSV/JSON。
def plot(output, rows, boundary):
    try:
        import matplotlib
        # 无界面后端适合 lab 远程运行；直接输出可查看的 PNG 和可缩放的 SVG。
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return 'matplotlib unavailable; raw CSV is retained'
    active = [r for r in rows if r['phase'] in ('forward', 'reverse')]
    if not active:
        return 'no active samples'
    times = [r['elapsed_s'] for r in active]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(times, [r['gpu_util_pct'] for r in active], label='GPU utilization (%)')
    axes[0].plot(times, [r['memory_controller_util_pct'] for r in active],
                 label='Memory controller utilization (%)', alpha=.7)
    axes[0].set_ylim(0, 105)
    axes[0].set_ylabel('Utilization (%)')
    # nvidia-smi 返回 MiB，图中除以 1024 转为 GiB；这是整卡占用，不仅是本进程张量。
    axes[1].plot(times, [r['memory_used_mib'] / 1024 for r in active], color='#8b5cf6')
    axes[1].set_ylabel('Device memory (GiB)')
    axes[2].plot(times, [r['power_w'] for r in active], color='#ef4444')
    axes[2].set_ylabel('Power (W)')
    axes[3].plot(times, [r['temperature_c'] for r in active], color='#f59e0b')
    axes[3].set_ylabel('Temperature (C)')
    axes[3].set_xlabel('Elapsed time (s)')
    for ax in axes:
        ax.grid(alpha=.2)
        if boundary is not None:
            ax.axvline(boundary, color='#64748b', linestyle='--', label='Forward completed')
    axes[0].legend(loc='best')
    fig.suptitle('30-site memory pipeline: 1-second NVIDIA GPU samples')
    fig.tight_layout()
    fig.savefig(output / 'gpu_monitor.png', dpi=160)
    fig.savefig(output / 'gpu_monitor.svg')
    plt.close(fig)
    return 'gpu_monitor.png and gpu_monitor.svg'


# 函数作用：运行可配置规模实验并在成功/异常时收尾监控，保存可追溯的参数与结果。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=30)
    # grid-points/lmax 决定外层流时间 l 网格；t-val 决定物理时间，不是采样间隔。
    parser.add_argument('--grid-points', type=int, default=2001)
    parser.add_argument('--lmax', type=float, default=10.0)
    parser.add_argument('--d', type=float, default=1.0)
    parser.add_argument('--J', type=float, default=1.0)
    parser.add_argument('--delta', type=float, default=0.1)
    parser.add_argument('--cutoff', type=float, default=1e-5)
    parser.add_argument('--rtol', type=float, default=1e-6)
    parser.add_argument('--atol', type=float, default=1e-6)
    parser.add_argument('--t-val', type=float, default=0.0)
    parser.add_argument('--ckpt-step', type=int, default=40)
    # 压缩选择只改变 H 检查点表示；活跃积分仍使用稠密张量，尤其 O4 随 n^5 增长。
    parser.add_argument('--compression', choices=['dense', 'coo', 'auto', 'rsvd'], default='auto')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    torch.set_num_threads(1)
    torch.cuda.set_device(args.gpu_id)
    torch.cuda.init()
    config = vars(args).copy()
    config['output'] = str(output)
    config.update(dim=1, dis_type='linear', grid='uniform', solver='dopri5',
                  ode_error_control='hamiltonian', check_operator_finite=True,
                  check_backward_h=False, diagnostics=True, seed=42)
    # 记录运行配置、依赖版本、GPU 名称和模块哈希，方便将监控曲线对应到具体实现。
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in sorted((ROOT / 'flow_imb_memory_study').glob('*.py'))}
    metadata = dict(timestamp=datetime.now(timezone.utc).isoformat(), host=platform.node(),
                    python=sys.executable, python_version=platform.python_version(),
                    torch=torch.__version__, numpy=np.__version__,
                    gpu_name=torch.cuda.get_device_name(args.gpu_id), config=config,
                    source_sha256=sources, monitor_interval_s=1,
                    monitor_scope='whole device; GPU utilization is not SM/warp occupancy')
    write_json(output / 'config.json', metadata)
    # 流水线回调只入队，磁盘写入交给日志线程；监控/心跳线程读取共享的最新阶段与样本。
    events = queue.Queue()
    stop = threading.Event()
    state = dict(phase='idle', latest_sample=None, progress=None, forward_boundary=None)
    rows = []
    started = time.perf_counter()
    process = psutil.Process()
    # 首次调用建立 CPU 时间基准，后面的采样才表示相邻调用间的进程 CPU 使用率。
    process.cpu_percent()
    monitor_errors = (output / 'monitor_stderr.log').open('w')
    # 独立 nvidia-smi 进程每秒输出一行；stdout 由 reader 持续消费，stderr 单独落盘。
    monitor = subprocess.Popen([
        'nvidia-smi', '-i', str(args.gpu_id), '--query-gpu=' + QUERY,
        '--format=csv,noheader,nounits', '--loop-ms=1000'],
        stdout=subprocess.PIPE, stderr=monitor_errors, text=True, bufsize=1)

    # 读取设备采样，附上当前阶段和本进程资源；每行立即 flush，长任务中也能查看 CSV。
    def monitor_reader():
        with (output / 'gpu_monitor.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for raw in monitor.stdout:
                values = [v.strip() for v in next(csv.reader([raw]))]
                # 跳过字段数量异常的行，避免错位数据被错误解释为另一个 GPU 指标。
                if len(values) != 11:
                    continue
                item = dict(elapsed_s=time.perf_counter() - started, phase=state['phase'])
                for key, value in zip(FIELDS[2:13], values):
                    try:
                        item[key] = float(value)
                    except ValueError:
                        item[key] = value
                item['process_cpu_pct'] = process.cpu_percent()
                item['process_rss_mib'] = process.memory_info().rss / 2**20
                rows.append(item)
                state['latest_sample'] = item
                writer.writerow(item)
                file.flush()

    # 消费流水线进度回调，写 JSONL 并识别正向完成事件；None 是结束哨兵，不是进度记录。
    def progress_logger():
        with (output / 'progress.jsonl').open('w') as file:
            while True:
                record = events.get()
                if record is None:
                    break
                record['monitor_elapsed_s'] = time.perf_counter() - started
                file.write(json.dumps(record) + '\n')
                file.flush()
                state['progress'] = record
                # 阶段边界按日志线程收到事件的时刻标注，因此适合分段观察而非精确 kernel 计时。
                if record['phase'] == 'forward_complete':
                    state['phase'] = 'reverse'
                    state['forward_boundary'] = record['monitor_elapsed_s']
                brief = {key: value for key, value in record.items() if key != 'record'}
                print('PROGRESS ' + json.dumps(brief), flush=True)

    # 每 30 秒打印最近一次采样，即使长时间没有新进度事件，也可判断任务是否仍在运行。
    # Event.wait 可被 stop.set 立即唤醒，结束时不必等待完整心跳间隔。
    def heartbeat():
        while not stop.wait(30):
            sample = state['latest_sample'] or {}
            brief = {key: sample.get(key) for key in ('elapsed_s', 'gpu_util_pct',
                      'memory_used_mib', 'power_w', 'temperature_c', 'process_cpu_pct')}
            brief['phase'] = state['phase']
            print('HEARTBEAT ' + json.dumps(brief), flush=True)

    threads = [threading.Thread(target=monitor_reader, name='gpu-monitor'),
               threading.Thread(target=progress_logger, name='progress-log'),
               threading.Thread(target=heartbeat, name='run-heartbeat')]
    for thread in threads:
        thread.start()
    result = None
    failure = None
    try:
        print('CONFIG ' + json.dumps(config), flush=True)
        # 显式均匀流网格与固定 seed 保证参数可复现；外层步长不等于 dopri5 内部自适应步长。
        grid = np.linspace(0.0, args.lmax, args.grid_points, dtype=np.float64)
        model = dict(dim=1, dis_type='linear', d=args.d, J=args.J, delta=args.delta, seed=42)
        torch.cuda.reset_peak_memory_stats(args.gpu_id)
        state['phase'] = 'forward'
        call_started = time.perf_counter()
        result = flow_imb_memory_pipeline(
            args.n, model, grid, len(grid), args.cutoff, t_val=args.t_val,
            gpu_ids=(args.gpu_id,), ckpt_step=args.ckpt_step, rtol=args.rtol, atol=args.atol,
            checkpoint_compression=args.compression, check_operator_finite=True,
            diagnostics=True, progress_callback=events.put,
        )
        # CUDA 操作异步提交，先同步再停止 wall_s 计时，避免只测到主机提交工作的耗时。
        torch.cuda.synchronize(args.gpu_id)
        metadata['wall_s'] = time.perf_counter() - call_started
        # 汇总保留密度和诊断，将 NumPy 值转为 JSON 类型；大 H2/H4 数组不写入结果摘要。
        density = result.pop('Density')
        result.pop('H0_diag')
        result.pop('Hint')
        result['Density'] = density.tolist()
        result['dl_list'] = result['dl_list'].tolist()
        result['LIOM Interactions'] = result['LIOM Interactions'].tolist()
        result['Imbalance'] = float(result['Imbalance'])
        metadata['completed'] = True
        metadata['result'] = result
        # t=0 时理论上恢复偶数格点占据的 CDW 初态；三个误差分别观察标量、密度和完整算符。
        if args.t_val == 0:
            expected = (np.arange(args.n) % 2 == 0).astype(float)
            metadata['roundtrip'] = dict(
                imbalance_abs_error=abs(result['Imbalance'] - 1.0),
                density_max_abs_error=float(np.max(np.abs(density - expected))),
                operator_max_abs_error=result['diagnostics']['operator_roundtrip_max_abs'])
    # 包括中断在内的失败都先写入 metadata，再进入 finally 释放监控进程和线程。
    except BaseException as exc:
        failure = exc
        metadata.update(completed=False, error=repr(exc), traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        state['phase'] = 'finished'
        metadata['elapsed_s'] = time.perf_counter() - started
        # reserved 是 PyTorch 缓存分配器保留的峰值字节，不等于活跃张量或 nvidia-smi 整卡占用。
        metadata['torch_peak_reserved_bytes'] = torch.cuda.max_memory_reserved(args.gpu_id)
        # 分别通知心跳、进度日志和 nvidia-smi 退出，再等待 reader 收到 EOF 完成 CSV 写入。
        stop.set()
        events.put(None)
        monitor.terminate()
        try:
            monitor.wait(timeout=5)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()
        for thread in threads:
            thread.join(timeout=5)
        monitor_errors.close()
        metadata['gpu_monitor_summary'] = gpu_summary(rows)
        metadata['monitor_samples'] = len(rows)
        # 绘图前先落盘数值结果，绘图完成后再补充产物路径，避免展示环节掩盖实验结果。
        write_json(output / 'result.json', metadata)
        metadata['plot'] = plot(output, rows, state['forward_boundary'])
        write_json(output / 'result.json', metadata)
        brief = {key: metadata.get(key) for key in ('completed', 'wall_s', 'roundtrip',
                 'gpu_monitor_summary', 'monitor_samples', 'plot', 'error')}
        print('RESULT ' + json.dumps(brief), flush=True)
    # 已保存失败记录后仍返回非零退出码，方便外部脚本区分“有日志”与“计算成功”。
    if failure is not None:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

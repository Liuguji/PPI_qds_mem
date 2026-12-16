"""在 lab 运行学习包验证，保存环境、源码哈希、命令、退出码和完整日志。"""
# 中文学习导航：这个文件是验证任务的调度入口，本身不实现流方程或张量计算。
# 执行主线：记录环境与源码 → 逐项运行静态/CPU/GPU 检查 → 每项保存日志和退出码。
# 子进程均使用当前 sys.executable，避免检查脚本之间误用不同的 Python/依赖环境。
# 验证范围是四格点、短流网格、单 GPU 的正确性检查，不等同于性能或多 GPU 基准测试。
import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

STUDY = Path(__file__).resolve().parents[1]


# 函数作用：顺序执行一组可复现的实验室检查，任一步失败就保留记录并以非零退出码结束。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=STUDY / 'validation_results/lab_20261013')
    parser.add_argument('--gpu-ids', default='0')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 复制环境后仅限制子进程的 CPU 线程数，避免 NumPy/BLAS/Numba 同时展开导致资源争用。
    environment = dict(os.environ)
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMBA_NUM_THREADS'):
        environment[key] = '1'
    # 依赖版本、CUDA 设备与源码 SHA256 一起构成运行证据，便于区分代码变化和环境变化。
    packages = {name: importlib.import_module(name).__version__
                for name in ('numpy', 'torch', 'torchdiffeq', 'scipy', 'psutil')}
    torch = importlib.import_module('torch')
    summary = dict(
        timestamp=datetime.now(timezone.utc).isoformat(), host=platform.node(),
        directory=str(STUDY.parent), python=sys.executable, packages=packages,
        cuda_available=torch.cuda.is_available(), cuda_device_count=torch.cuda.device_count(),
        gpu_names=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        source_sha256={str(path.relative_to(STUDY)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sorted(STUDY.rglob('*.py'))}, runs={}, passed=False,
        scope='n=4 short-grid single-GPU validation; not a performance or multi-GPU benchmark')
    # 先写 passed=False；即使后续某项中断，也不会留下“全套验证通过”的错误标记。
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    # 从便宜的提取/快照一致性检查开始，再做 CPU 检查、GPU 烟雾测试和参数字典建模演示。
    # 这些命令使用各自脚本的既定验收条件；本入口负责收集结果，不修改它们的阈值。
    commands = [
        ('extractor_check', [str(STUDY / 'tools/extract.py'), '--check']),
        ('snapshot_check', [str(STUDY / 'tools/verify_snapshot.py')]),
        ('cpu_checks', [str(STUDY / 'verify_extraction.py'), '--runtime']),
        ('gpu_smoke', [str(STUDY / 'tests/gpu_smoke.py'), '--gpu-ids', args.gpu_ids,
                       '--output', str(output / 'gpu_result.json')]),
        ('gpu_parameter_demo', ['-m', STUDY.name, '--run', '--gpu-ids', args.gpu_ids]),
    ]
    for name, arguments in commands:
        # -u 关闭 Python 输出缓冲，异常或超时前的日志更容易完整保留下来。
        command = [sys.executable, '-u', *arguments]
        print(f'RUN {name}', flush=True)
        started = time.perf_counter()
        log_path = output / (name + '.log')
        try:
            # stdout/stderr 合并到同一文件，保持报错与进度的相对顺序；工作目录固定为项目根。
            with log_path.open('w') as log:
                process = subprocess.run(command, cwd=STUDY.parent, env=environment,
                                         stdout=log, stderr=subprocess.STDOUT, timeout=180)
            returncode = process.returncode
        # 超时统一记为 124，便于和普通测试断言失败区分；仍走下面相同的结果落盘流程。
        except subprocess.TimeoutExpired:
            returncode = 124
        # 每完成一个子任务就更新汇总，而不是等所有任务结束，失败时仍可追溯已完成检查。
        summary['runs'][name] = dict(command=command, returncode=returncode,
            elapsed_s=time.perf_counter() - started, log=log_path.name)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(f'EXIT {name}: {returncode}', flush=True)
        # 非零退出码时在终端显示日志尾部，完整日志仍保留在输出目录供定位问题。
        if returncode:
            print(log_path.read_text()[-12000:], flush=True)
            raise SystemExit(returncode)
    # 只有整个 commands 列表全部成功退出，才把总状态改为通过。
    summary['passed'] = True
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()

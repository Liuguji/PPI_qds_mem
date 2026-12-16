"""Record every external-grid H/O endpoint of the actual single-GPU pipeline.

Run from the project root with the configured CUDA Python interpreter:
    python flow_imb_memory_study/tests/matrix_trace.py --output <directory>

Instrumentation is confined to this process and adds CPU copies/synchronizations.
This is an educational numerical test, not a performance benchmark.
"""
# 中文学习导航：本脚本在真实流水线的求解器调用边界录制 H/O，再输出数组、逐系数表和查看器。
# 阅读主线：Recorder 识别正向/重放/反向求解 → main 做独立验证 → write_outputs 组织学习产物。
# H2/H4 是二次/四次系数张量；O2/O4 的第一维 s 是原始格点密度算符编号。
# 记录 CPU 副本会引入同步和传输；外层网格端点记录不包含 dopri5 内部的自适应试探节点。
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from flow_imb_memory_study.tests.gpu_smoke import scipy_reference

flow = importlib.import_module('flow_imb_memory_study.pipeline')


# 函数作用：脱离自动求导并生成独立的 CPU 数组副本，防止后续 GPU 运算覆盖已录制的状态。
def host(value):
    return value.detach().cpu().numpy().copy()


# 类作用：暂时包装现有 ODE 与物理时间函数，观察输入/输出而不替换积分算法或 RHS。
class Recorder:
    """Wrap the existing ODE boundary; do not replace RHS or solver logic."""

    # 保存原函数以便包装器继续调用；forward 按外层步编号索引，方便重放与回程逐点对照。
    def __init__(self, grid):
        self.grid = grid
        self.frames = []
        self.replays = []
        self.forward = {}
        self.forward_step = 0
        self.backward_step = len(grid) - 1
        self.odeint = flow.torch_odeint
        self.physical = flow._time_evolve_memory_batch_real

    # 统一一帧的数据布局：正向四块实张量补零虚部，反向六块状态保留显式实部/虚部。
    # O2r[s,i,j] 和 O4r[s,i,j,k,m] 与同形状的 O2i/O4i 共同表示复数算符。
    def frame(self, phase, step, state, **extra):
        values = [host(v) for v in state]
        h2, h4, o2r, o4r = values[:4]
        o2i, o4i = values[4:] if len(values) == 6 else (
            np.zeros_like(o2r), np.zeros_like(o4r))
        row = dict(phase=phase, step=step, l=float(self.grid[step]),
                   H2=h2, H4=h4, O2r=o2r, O4r=o4r, O2i=o2i, O4i=o4i,
                   **extra)
        self.frames.append(row)
        return row

    # 根据 RHS 的来源区分三个阶段；只取 solution 中最后的时间点，保持原返回值不变。
    # 这套识别依赖流水线内部函数名，若 RHS 重命名，未知分支会显式失败而非漏记。
    def solve(self, rhs, state, times, **kwargs):
        name = rhs.__qualname__
        if '_forward_rhs_factory' in name:
            # 首次求解前另存 l=0 初态，随后每次联合 H+O 求解增加一个外层端点。
            if not self.forward:
                row = self.frame('forward', 0, state)
                self.forward[0] = row
            solution = self.odeint(rhs, state, times, **kwargs)
            self.forward_step += 1
            row = self.frame('forward', self.forward_step, tuple(v[-1] for v in solution))
            self.forward[self.forward_step] = row
        elif '_backward_rhs_factory' in name:
            # 保存输入 H 右端锚点和积分得到的左端 H：二者属于不同流时间，不能混为一帧 H。
            right = [host(v) for v in state[:2]]
            solution = self.odeint(rhs, state, times, **kwargs)
            self.backward_step -= 1
            # Integrated H is a diagnostic: the real pipeline discards it and
            # re-anchors the next interval from the replay/saved H trajectory.
            self.frame('backward', self.backward_step, tuple(v[-1] for v in solution),
                       H2_right_anchor=right[0], H4_right_anchor=right[1])
        elif '_recompute_rhs' in name:
            # 重放只含 H2/H4。用已录制 H2 找到对应起点，再核对局部区间长度。
            # 这是固定四格点短轨迹的测试定位办法，不是面向任意简并 H 的通用索引协议。
            start = [host(v) for v in state]
            step = min(self.forward, key=lambda k: np.max(np.abs(self.forward[k]['H2'] - start[0])))
            assert np.max(np.abs(self.forward[step]['H2'] - start[0])) < 3e-5
            assert abs(float(times[-1]) - (self.grid[step + 1] - self.grid[step])) < 1e-12
            solution = self.odeint(rhs, state, times, **kwargs)
            end = [host(v[-1]) for v in solution]
            self.replays.append(dict(start_step=step, end_step=step + 1,
                                     H2_start=start[0], H4_start=start[1],
                                     H2=end[0], H4=end[1]))
        else:
            raise AssertionError(f'Unexpected RHS: {name}')
        return solution

    # 物理时间阶段保持 H 在正向终点，仅记录 t_val 演化后的 O 实部/虚部。
    def evolve(self, o2, o4, h2, h4, t_val):
        result = self.physical(o2, o4, h2, h4, t_val)
        self.frame('physical', self.forward_step, (h2, h4, *result), t=float(t_val))
        return result


# 函数作用：递归把 NumPy 数组/标量转成 JSON 可编码的列表/普通标量，保留容器层次。
def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    return value


# 函数作用：同一份轨迹同时写入 NPZ、JSON、CSV 和自包含 HTML，便于数值复查与逐步阅读。
def write_outputs(output, recorder, summary):
    output.mkdir(parents=True, exist_ok=True)
    arrays = {}
    keys = ('H2', 'H4', 'O2r', 'O4r', 'O2i', 'O4i')
    # 每阶段数组新增最前面的“记录帧”轴；l 和 step 指明该帧对应的流时间和外层网格编号。
    for phase in ('forward', 'physical', 'backward'):
        rows = [r for r in recorder.frames if r['phase'] == phase]
        arrays[f'{phase}_l'] = np.array([r['l'] for r in rows])
        arrays[f'{phase}_step'] = np.array([r['step'] for r in rows])
        for key in keys:
            arrays[f'{phase}_{key}'] = np.stack([r[key] for r in rows])
        if phase == 'backward':
            for key in ('H2_right_anchor', 'H4_right_anchor'):
                arrays[f'{phase}_{key}'] = np.stack([r[key] for r in rows])
    # H 重放属于独立事件序列，不混进 O 的三阶段轨迹；每条同时保存起点与终点。
    arrays['replay_start_step'] = np.array([r['start_step'] for r in recorder.replays])
    arrays['replay_end_step'] = np.array([r['end_step'] for r in recorder.replays])
    for key in ('H2_start', 'H4_start', 'H2', 'H4'):
        arrays[f'replay_{key}'] = np.stack([r[key] for r in recorder.replays])
    np.savez_compressed(output / 'trace.npz', **arrays)
    payload = dict(summary=summary, frames=recorder.frames, replays=recorder.replays)
    # allow_nan=False 禁止写出非标准 JSON 的 NaN/Infinity，让数值异常在导出时可见。
    serialized = json.dumps(json_value(payload), ensure_ascii=False, allow_nan=False)
    (output / 'trace.json').write_text(serialized, encoding='utf-8')
    (output / 'summary.json').write_text(
        json.dumps(json_value(summary), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    # CSV is lossless in index coverage: no coefficient is removed by a threshold.
    # CSV 一行一个系数：H 没有 site 列；二次项没有 k,m 指标，用空字段对齐表头。
    # 这里遍历完整指标集合，零系数也保留，适合检查是否因显示阈值而“看不见”某项。
    with (output / 'coefficients.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('frame', 'phase', 'l', 'tensor', 'site', 'i', 'j', 'k', 'm', 'real', 'imag'))
        for frame_id, row in enumerate(recorder.frames):
            for name in ('H2', 'H4', 'O2', 'O4'):
                real = row[name] if name.startswith('H') else row[name + 'r']
                imag = np.zeros_like(real) if name.startswith('H') else row[name + 'i']
                for index in np.ndindex(real.shape):
                    site, indices = ('', index) if name.startswith('H') else (index[0], index[1:])
                    writer.writerow((frame_id, row['phase'], row['l'], name, site,
                                     *indices, *([''] * (4 - len(indices))),
                                     float(real[index]), float(imag[index])))
    # 把数据直接嵌入模板，生成的查看器无需服务端或网络读取就能切换阶段、格点和切片。
    template = Path(__file__).with_name('matrix_trace_viewer.html').read_text(encoding='utf-8')
    (output / 'matrix_trace.html').write_text(template.replace('__TRACE_DATA__', serialized), encoding='utf-8')
    write_report(output, recorder, summary)


# 函数作用：为 Markdown 报告生成便于阅读的定点数组文本；完整精度数据仍在 NPZ/JSON 中。
def matrix_text(values):
    return np.array2string(values, precision=7, suppress_small=True, max_line_width=110)


# 函数作用：把固定四格点实验的参数、验收指标与四个关键状态整理为配套中文阅读报告。
# 报告中的固定数字对应 main 的固定实验配置；修改实验时也应同步审视这些解释文本。
def write_report(output, recorder, summary):
    rows = recorder.frames
    initial = rows[0]
    forward = [r for r in rows if r['phase'] == 'forward'][-1]
    physical = [r for r in rows if r['phase'] == 'physical'][0]
    backward = rows[-1]
    lines = [
        '# 四格点 H/O 变化记录', '',
        '本次实际调用 `pipeline.flow_imb_memory_pipeline`，只在测试进程包装 ODE 求解器和物理时间函数，',
        '复制每个外层流网格端点的状态；没有修改计算模块。记录引入同步与传输，耗时不能用于性能比较。', '',
        '## 参数与表示', '',
        '- 四格点一维开链；格点编号为 0、1、2、3。显式 onsite=[0,1,2,3]，J=0.2，delta=0.1。',
        '- 初始 H4[i,i,j,j]=delta/2=0.05（相邻格点的两个方向）；遵循现有模型约定。',
        '- l=0～1，共 21 点，间隔 0.05；t=0.3；单 GPU、float32、dopri5、H-only 控制、rtol=2e-7、atol=2e-8。',
        '- 每 5 个区间存一个 dense H 检查点；关闭自适应调度与检查点调整，启用反向 H 和有限值检查。',
        '- H2: (4,4)，H4: (4,4,4,4)；O2: (4,4,4)，O4: (4,4,4,4,4)。O 第一维 s 表示原始格点密度算符。',
        '- 四次项用 M[4*i+j,4*k+m]=T[i,j,k,m] 展成 16×16，完全保留 256 个系数；O4 先选择 s。',
        '- 该展开是系数张量的索引重排，不是 16 维多体 Hilbert 空间中的算符矩阵，也不能按普通矩阵对角线判断 H4 对角化。',
        '- H4 的“对角”掩码是 [i,i,j,j] 与 [i,j,j,i]。热图可选择实部、虚部、绝对值、相对前一显示状态的变化；颜色范围在阶段内固定。', '',
        '## 怎么看', '',
        '打开 [matrix_trace.html](matrix_trace.html)：选择阶段和格点 s，再拖动步数。二次项直接列完整数值；',
        '四次项既有 16×16 总览，也能固定 i、j 看 4×4 的 T[i,j,:,:] 切片；点选色块可读原始指标和数值。',
        '选择“变化量”后，“前一状态”按照计算顺序定义：正向从 l=0 到 1，反向从 l=1 到 0；',
        '物理时间阶段相对正向终点。反向起点与物理演化后相同。', '',
        '## 数值检查', '',
        f"- 执行环境：{summary['environment']['hostname']} / {summary['environment']['gpu']} / Python {summary['environment']['python']}。",
        f"- H2 最大非对角项：{summary['initial_h2_offdiag']:.7g} → {summary['result']['H2_offdiag_max']:.7g}。",
        f"- H4 最大非对角项：0 → {summary['result']['H4_offdiag_max']:.7g}。H4 中间会生成新的非对角系数，不要求单调下降。",
        f"- 终点 converged={summary['result']['converged']}，原因 {summary['result']['flow_termination_reason']}；本短流程用于观察变化，未达到 cutoff=1e-12。",
        f"- t=0.3：Density={summary['result']['Density']}，Imbalance={summary['result']['Imbalance']:.9g}。",
        f"- t=0：完整 O2/O4 往返最大绝对误差 {summary['zero_roundtrip_max_abs']:.7g}；I(0)={summary['zero_imbalance']:.9g}。",
        f"- 记录开启/关闭后的最终结果最大差 {summary['trace_vs_plain_max_abs']:.7g}。",
        f"- H 重放对正向记录的最大绝对差 {summary['replay_vs_forward_max_abs']:.7g}。",
        '- 独立 NumPy 缩并 + SciPy float64 DOP853 对照：', '',
        '| 输出 | 最大绝对差 |', '|---|---:|',
        *[f'| {k} | {v:.7g} |' for k, v in summary['reference_max_abs'].items()], '',
        '上述全数组对照按 atol=3e-5、rtol=5e-5 验收；t=0 往返误差阈值为 3e-5，均通过。', '',
        '## 四个关键状态的完整 H2 与格点 0 的 O2', '',
    ]
    # 用同一个原始格点 s=0 横向比较各阶段，避免把算符编号与矩阵行列编号混淆。
    for label, row in [('初态 l=0', initial), ('正向终点 l=1', forward),
                       ('物理时间 t=0.3 后（仍在 l=1 的基）', physical),
                       ('反向终点 l=0', backward)]:
        lines += [f'### {label}', '', 'H2:', '', '```text', matrix_text(row['H2']), '```', '',
                  'O2[s=0] 实部:', '', '```text', matrix_text(row['O2r'][0]), '```', '',
                  'O2[s=0] 虚部:', '', '```text', matrix_text(row['O2i'][0]), '```', '']
    lines += [
        '## H 与 O 在三个阶段的含义', '',
        '正向流每次求导都用当前 H 重新构建 eta，然后推进 H2/H4 和全部四个 O2/O4。',
        '初始 O2[s,s,s]=1、O4=0；正向流使局部密度算符产生非局域二次系数和四次系数。', '',
        '物理时间阶段固定正向终点 H，调用项目的截断时间演化公式改变 O；四次项产生虚部。',
        '现有公式的二次项使用 cos 约定，O2 虚部保持为零。本测试保留该行为；SciPy 对照验证的是同一截断公式，而非完整多体精确演化。', '',
        '反向阶段从右端 H 锚点联合积分 H 和 O 的实部/虚部，导数取负。积分出的左端 H 仅作诊断后丢弃；',
        '下一步从保存/重放的 H 重新锚定。查看器默认展示同一 l 的正向/重放参考 H；切换“反向积分 H（丢弃）”可看实际积分端点。',
        '流水线最终返回的 H 始终是正向终点 H，不是回程的 H(l=0)。', '',
        'H 重放记录另存于 trace.npz 的 replay_* 数组，查看器也可逐次检查；',
        '重放段按从右到左的顺序处理，但每段内部 H 从左检查点正向补齐。', '',
        '## 文件', '',
        '- matrix_trace.html：自包含查看器，无需网络；逐阶段、逐步、逐格点查看矩阵/切片/变化量。',
        '- trace.npz：完整 float32 数组、每个节点的 l/step、反向右端 H 锚点与实际积分 H、重放起止状态。',
        '- trace.json：同一完整轨迹的通用可读表示；summary.json：参数、环境、验证结果、源码 SHA256。',
        '- coefficients.csv：每个 H/O 系数一行，包含阶段、l、格点 s、张量指标和实部/虚部，不删去零项。',
        '- run.log：实际运行日志。', '',
        '记录的是外层网格的求解端点，不是 dopri5 的全部内部试探节点，也不是 Euler 逐步相加。',
        '可重跑脚本：tests/matrix_trace.py；查看器模板：tests/matrix_trace_viewer.html。', '',
    ]
    (output / '矩阵变化记录.md').write_text('\n'.join(lines), encoding='utf-8')


# 函数作用：执行固定单卡短轨迹，确认录制无数值干扰并通过参考解/往返/重放检查后才导出。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('The actual pipeline requires CUDA; use the configured lab interpreter.')
    torch.set_num_threads(1)
    grid = np.linspace(0.0, 1.0, 21)
    model = dict(dim=1, dis_type='linear', d=1., J=.2, delta=.1, onsite=[0., 1., 2., 3.])
    # 固定检查点与调度配置，便于将 20 个流区间和每条重放记录一一对应。
    # 不要求短轨迹达到截止阈值；检验的是当前截断方程在该有限流区间上的一致性。
    common = dict(n=4, hamiltonian=model, dl_list=grid, cutoff=1e-12,
                  ckpt_step=5, gpu_ids='0', rtol=2e-7, atol=2e-8,
                  checkpoint_compression='dense', compression_device='cpu',
                  adaptive_scheduling=False, adaptive_checkpoint=False,
                  diagnostics=True, return_operators=True, check_operator_finite=True,
                  check_backward_h=True, retry_joint_on_failure=False)
    recorder = Recorder(grid)
    # patch 仅在 with 范围内生效；后面的 plain/zero 调用自动恢复未包装的计算函数。
    with patch.object(flow, 'torch_odeint', recorder.solve), patch.object(
            flow, '_time_evolve_memory_batch_real', recorder.evolve):
        result = flow.flow_imb_memory_pipeline(**common, t_val=.3)
    assert result['steps_evolved'] == 20
    assert recorder.forward_step == 20 and recorder.backward_step == 0
    # 42 帧 = 21 个正向状态 + 1 个物理时间状态 + 20 个反向端点。
    # 4 段各有 5 个区间；已保存的右检查点无需重算，所以每段只重放 4 步，共 16 次。
    assert len(recorder.frames) == 42 and len(recorder.replays) == 16
    plain = flow.flow_imb_memory_pipeline(**common, t_val=.3)
    zero = flow.flow_imb_memory_pipeline(**common, t_val=0.)
    initial = recorder.forward[0]
    ham = SimpleNamespace(H2_spinless=initial['H2'].astype(np.float64),
                          H4_spinless=initial['H4'].astype(np.float64))
    reference = scipy_reference(ham, grid, .3)
    errors, plain_errors = {}, []
    # 同时比较独立 SciPy 参考和未录制的流水线：前者验证方程实现，后者排查录制副作用。
    for key in ('H0_diag', 'Hint', 'forward2', 'forward4', 'backward2', 'backward4'):
        actual = result[key] if key in result else result['operators'][key]
        untraced = plain[key] if key in plain else plain['operators'][key]
        np.testing.assert_allclose(actual, reference[key], atol=3e-5, rtol=5e-5)
        errors[key] = float(np.max(np.abs(actual - reference[key])))
        plain_errors.append(float(np.max(np.abs(actual - untraced))))
    assert max(plain_errors) < 3e-5
    # t=0 控制组应还原所有局部算符，并恢复偶数格点占据的 CDW 初态 [1,0,1,0]。
    zero_error = float(zero['diagnostics']['operator_roundtrip_max_abs'])
    assert zero_error < 3e-5
    np.testing.assert_allclose(zero['Density'], [1, 0, 1, 0], atol=3e-5)
    np.testing.assert_allclose(zero['Imbalance'], 1., atol=3e-5)
    for row in recorder.frames:
        for key in ('H2', 'H4', 'O2r', 'O4r', 'O2i', 'O4i'):
            assert np.isfinite(row[key]).all(), (row['phase'], row['step'], key)
    # 重放误差必须按同一流时间的正向 H 比较，不能拿反向积分后即被丢弃的 H 作基准。
    replay_error = max(float(np.max(np.abs(row[key] - recorder.forward[row['end_step']][key])))
                       for row in recorder.replays for key in ('H2', 'H4'))
    assert replay_error < 3e-5
    # 记录终点应与公开返回的 O 完全相同；此处要求逐元素相等，而不是仅满足近似容差。
    for phase, frame, keys in [('forward', recorder.forward[20], ('forward2', 'forward4')),
                               ('backward', recorder.frames[-1], ('backward2', 'backward4'))]:
        for rank, key in zip((2, 4), keys):
            np.testing.assert_array_equal(frame[f'O{rank}r'] + 1j * frame[f'O{rank}i'], result['operators'][key])
    # 保存环境、完整配置和源码哈希，使导出的图表能追溯到实际运行版本。
    source_files = [p for p in (ROOT / 'flow_imb_memory_study').glob('*.py') if not p.name.startswith('.')]
    source_files += [Path(__file__), Path(__file__).with_name('matrix_trace_viewer.html')]
    summary = dict(
        config=dict(n=4, model=model, grid=grid.tolist(), t_val=.3, zero_control_t=0.,
                    cutoff=1e-12, rtol=2e-7, atol=2e-8, ckpt_step=5,
                    solver='dopri5', dtype='float32', ode_error_control='hamiltonian',
                    checkpoint_compression='dense', gpu_ids=[0]),
        environment=dict(hostname=platform.node(), python=platform.python_version(),
                         executable=sys.executable, torch=torch.__version__, numpy=np.__version__,
                         gpu=torch.cuda.get_device_name(0)),
        result={k: json_value(result[k]) for k in ('Density', 'Imbalance', 'H2_offdiag_max',
                  'H4_offdiag_max', 'converged', 'flow_termination_reason', 'checkpoint_steps',
                  'ode_solves', 'diagnostics')},
        frame_count=len(recorder.frames), replay_solve_count=len(recorder.replays),
        initial_h2_offdiag=float(np.max(np.abs(initial['H2'] - np.diag(np.diag(initial['H2']))))),
        zero_roundtrip_max_abs=zero_error, zero_imbalance=float(zero['Imbalance']),
        trace_vs_plain_max_abs=max(plain_errors), replay_vs_forward_max_abs=replay_error,
        reference_max_abs=errors, verification='passed',
        source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files})
    write_outputs(args.output, recorder, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'PASS: full matrices and report saved to {args.output}', flush=True)


if __name__ == '__main__':
    main()

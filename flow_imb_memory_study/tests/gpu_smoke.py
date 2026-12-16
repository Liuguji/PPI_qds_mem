# 改编自原 smoke test：导入学习包，并适配独立 CUDA 初始化及单卡本地算符的异常包装。
"""Small CUDA validation against an independent float64 SciPy joint ODE."""
# 中文学习导航：先构造四格点小模型，再比较实际 CUDA 流水线与独立 SciPy 参考。
# 阅读主线：make_hamiltonian → scipy_reference → main 中的数值、存储、调度和异常测试。
# l 是改变表示基的流时间；t_val 是物理演化时间。参考解检验的是相同截断方程与时间公式。
# 这里只跑短流网格，旨在检查正确性和资源清理；不能用它推断大系统精度或吞吐性能。
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

# 这些环境设置属于测试进程准备；后续快照检查只要求流水线调用不再改变环境。
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(key, '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.integrate import solve_ivp

flow = importlib.import_module('flow_imb_memory_study.pipeline')


# 函数作用：用固定随机种子生成可重复的实对称 H2 与最近邻密度相互作用 H4。
# H2[i,j] 有两个格点指标；H4[i,j,k,m] 有四个指标，不是多体 Hilbert 空间矩阵。
def make_hamiltonian(n=4):
    rng = np.random.default_rng(42)
    h2 = np.diag(np.linspace(-1.5, 2.0, n))
    hopping = rng.normal(scale=0.2, size=(n, n))
    h2 += (hopping + hopping.T) / 2
    h4 = np.zeros((n, n, n, n))
    for i in range(n - 1):
        h4[i, i, i + 1, i + 1] = 0.1
        h4[i + 1, i + 1, i, i] = 0.1
    return SimpleNamespace(H2_spinless=h2, H4_spinless=h4, dis_type='random')


# 函数作用：独立实现 NumPy 缩并，并用 float64 DOP853 求出 H/O 的参考终点。
# 不调用流水线的缩并或 RHS，避免两份实现共享同一个错误而仍然相互吻合。
def scipy_reference(ham, grid, t_val):
    """Independent contractions + solver; real/imaginary flow is integrated together."""
    n = len(ham.H2_spinless)
    # H2/H4 分别有 2/4 个长度为 n 的轴；O2/O4 多出格点算符轴 s，元素数为 n^3/n^5。
    # SciPy 接口接收一维状态，因此记录每块张量的长度和切片偏移以便无损打包。
    shapes = ((n, n), (n,) * 4, (n,) * 3, (n,) * 5)
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0] + sizes)
    # ex 选出四次项中的两类对角指标；no 去掉同一产生/湮灭指标重复的系数。
    ex, no = np.zeros((n,) * 4), np.ones((n,) * 4)
    for i in range(n):
        for j in range(n):
            ex[i, i, j, j] = ex[i, j, j, i] = 1
        no[i, :, i, :] = 0
        no[:, i, :, i] = 0

    # 四次项 a 与二次项 b 的截断对易缩并：四个指标分别受 b 作用，符号取自对易子。
    def c42(a, b):
        return (np.einsum('abcd,df->abcf', a, b)
                - np.einsum('abcd,ec->abed', a, b)
                + np.einsum('abcd,bf->afcd', a, b)
                - np.einsum('abcd,ea->ebcd', a, b)) * no

    # 按固定顺序展平张量；复数反向状态也使用同一布局，不另行改变方程。
    def pack(values):
        return np.concatenate([v.reshape(-1) for v in values])

    # 用 shapes/offsets 还原视图，让 RHS 可以继续按 H2、H4、O2、O4 运算。
    def unpack(y):
        return [y[offsets[i]:offsets[i + 1]].reshape(s) for i, s in enumerate(shapes)]

    # 联合 RHS：先由当前 H 的对角/非对角部分构造 eta，再同时推进 H 和每个 O[s]。
    def derivative(values):
        h2, h4, o2, o4 = values
        hd2, hd4 = np.diag(np.diag(h2)), ex * h4
        v2, v4 = h2 - hd2, h4 - hd4
        e2 = hd2 @ v2 - v2 @ hd2
        e4 = c42(hd4, v2) - c42(v4, hd2)
        return [e2 @ h2 - h2 @ e2, c42(e4, h2) - c42(h4, e2),
                np.array([e2 @ a - a @ e2 for a in o2]),
                np.array([c42(e4, a) - c42(b, e2) for a, b in zip(o2, o4)])]

    # O2[s,s,s]=1 表示第 s 个局部密度算符；其余二次系数和所有四次系数初始为零。
    initial2 = np.zeros((n,) * 3)
    initial2[np.arange(n), np.arange(n), np.arange(n)] = 1
    y0 = pack((ham.H2_spinless, ham.H4_spinless, initial2, np.zeros((n,) * 5)))
    # 参考求解器在整个短区间自行选内部步长，不复用 CUDA 流水线的外层分段策略。
    sol = solve_ivp(lambda l, y: pack(derivative(unpack(y))), (grid[0], grid[-1]), y0,
                    method='DOP853', rtol=1e-11, atol=1e-12)
    assert sol.success
    h2, h4, f2, f4 = unpack(sol.y[:, -1])
    # Established dyn_exact convention, independently implemented in NumPy.
    # 固定正向终点 H 后做物理时间演化：二次项遵循项目的 cos 约定，四次项可产生虚部。
    energies = np.diag(h2)
    de = energies[:, None] - energies[None, :]
    de4 = (energies[:, None, None, None] + energies[None, None, :, None]
           - energies[None, :, None, None] - energies[None, None, None, :])
    e2 = f2.astype(complex) * np.cos(de * t_val)
    e4 = f4.astype(complex) * np.exp(-1j * de4 * t_val)
    hint = np.einsum('iikk->ik', h4)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # 能级差接近零时直接取连续极限，避免除以零和抵消误差。
            factor = ((1 - np.exp(-1j * de[i, j] * t_val)) / de[i, j] / 2
                      if abs(de[i, j]) >= 1e-12 else 1j * t_val / 2)
            for k in range(n):
                e4[:, i, j, k, k] += -1j * (hint[i, k] - hint[j, k]) * f2[:, i, j] * factor
                e4[:, k, k, i, j] += -1j * (hint[i, k] - hint[j, k]) * f2[:, i, j] * factor
    # Short-interval full reverse reference; float64 avoids appreciable instability.
    # SciPy 通过递减的积分区间反向推进同一 RHS；这与流水线局部正区间中取负 RHS 对应。
    # 这里整体反向积分 H，仅作为短区间参考；实际流水线逐步用已存/重放 H 重新锚定。
    back = solve_ivp(lambda l, y: pack(derivative(unpack(y))), (grid[-1], grid[0]),
                     pack((h2, h4, e2, e4)), method='DOP853', rtol=1e-11, atol=1e-12)
    assert back.success
    b2, b4 = unpack(back.y[:, -1])[2:]
    return dict(H0_diag=h2, Hint=h4, forward2=f2, forward4=f4, backward2=b2, backward4=b4)


# 函数作用：组织小规模 CUDA 验收，覆盖数值一致性、检查点计量、边界输入与线程异常传播。
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpu-ids', default='0,1')
    ap.add_argument('--qmax', type=int, default=8)
    ap.add_argument('--ckpt-step', type=int, default=3)
    ap.add_argument('--t-val', type=float, default=0.3)
    ap.add_argument('--output')
    args = ap.parse_args()
    ids = tuple(int(x) for x in args.gpu_ids.split(','))
    if len(ids) < 1 or not torch.cuda.is_available():
        ap.error('use at least one available CUDA GPU')
    if args.qmax < 3 or args.ckpt_step < 1:
        ap.error('qmax >= 3 and ckpt-step >= 1 are required')
    ham = make_hamiltonian()
    grid = np.linspace(0.0, 0.3, args.qmax)
    # 独立包不会提前初始化 CUDA；PyTorch 首次初始化会设置
    # CUDA_MODULE_LOADING。完成库初始化后再检查流水线自身的环境副作用。
    torch.cuda.init()
    env_before = dict(os.environ)
    tf32_before = torch.backends.cuda.matmul.allow_tf32
    device_before = torch.cuda.current_device()
    ham_before = dict(vars(ham))
    # 强制 dense 检查点使字节数可精确计算；启用完整算符返回以逐系数比较参考解。
    common = dict(n=4, hamiltonian=ham, dl_list=grid, qmax=len(grid), cutoff=1e-12,
                  ckpt_step=args.ckpt_step, gpu_ids=ids, diagnostics=True,
                  checkpoint_compression='dense', check_backward_h=True,
                  return_operators=True, rtol=2e-7, atol=2e-8)
    records = []

    # 每个案例都先执行这些公共不变量，再由调用处检查该案例特有的物理或调度性质。
    def run(name, **kwargs):
        config = {**common, **kwargs}
        # 禁止回退调用旧 flow_imb，确保检验的确实是独立内存流水线。
        with patch.object(flow, 'flow_imb', side_effect=AssertionError('called production flow_imb'), create=True):
            out = flow.flow_imb_memory_pipeline(**config)
        assert out['checkpoint_storage'] == 'cpu'
        assert out['backward_h_check_passed']
        assert out['h_step_roundtrip_max_scaled'] <= 100.0
        assert out['checkpoint_gpu_bytes'] == 0
        # 每个检查点只保存 float32 的 H2/H4：元素数为 4^2+4^4，每元素占 4 字节。
        # D2H 为正向保存；H2D 为反向读取，最后一个终点 H 已在设备端，因此少传一次。
        assert out['checkpoint_cpu_bytes'] == out['checkpoint_count'] * (4**2 + 4**4) * 4
        assert out['checkpoint_d2h_bytes'] == out['checkpoint_count'] * (4**2 + 4**4) * 4
        assert out['checkpoint_steps'][0] == 0
        assert out['checkpoint_steps'][-1] == out['steps_evolved']
        assert out['transfers']['h2d_bytes'] == (out['checkpoint_count'] - 1) * (4**2 + 4**4) * 4
        assert out['transfers']['d2h_bytes'] == out['checkpoint_d2h_bytes']
        # 将各 GPU 的算符格点编号合并排序后必须恰好是 0..3，防止重分配时遗漏或重复。
        site_ids = np.concatenate([np.asarray(x, dtype=np.int64)
                                   for x in out['reverse_batch_site_ids']])
        np.testing.assert_array_equal(np.sort(site_ids), np.arange(4))
        # 每对相邻检查点形成一个重放段；生产者重算 H，消费者用该段推进反向 O。
        telemetry = out['telemetry']
        expected_segments = max(0, out['checkpoint_count'] - 1)
        assert telemetry['segment_count'] == expected_segments
        assert telemetry['producer_completed'] == expected_segments
        assert telemetry['consumer_completed'] == expected_segments
        assert telemetry['segment_slots_initial'] >= 1
        assert telemetry['segment_slots_final'] <= telemetry['segment_slots_max']
        assert len(telemetry['segment_slot_changes']) <= expected_segments
        # 返回时后台线程应已结束；环境、TF32 开关、当前 GPU 和模型属性集合应保持原样。
        # 属性集合检查不等于逐元素检查输入数组，数值正确性由后续独立参考比较补充。
        assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
        assert dict(os.environ) == env_before, dict(
            added=sorted(set(os.environ) - set(env_before)),
            removed=sorted(set(env_before) - set(os.environ)),
            changed=sorted(key for key in set(os.environ) & set(env_before)
                           if os.environ[key] != env_before[key]))
        assert torch.backends.cuda.matmul.allow_tf32 == tf32_before
        assert torch.cuda.current_device() == device_before
        assert vars(ham).keys() == ham_before.keys()
        records.append(dict(name=name, imbalance=float(out['Imbalance']),
                            diagnostics=out['diagnostics'], elapsed_s=out['elapsed_s'],
                            checkpoint_steps=out['checkpoint_steps'], ode_solves=out['ode_solves']))
        return out

    # t=0 不发生物理演化，正向换基再反向换基应恢复原局部算符和初始 CDW 不平衡度 1。
    zero = run('roundtrip', t_val=0.0)
    assert zero['diagnostics']['operator_roundtrip_max_abs'] < 3e-5
    assert zero['diagnostics']['h_step_roundtrip_max_abs'] < 3e-5
    np.testing.assert_allclose(zero['Imbalance'], 1.0, atol=3e-5)
    # 统计 ODE 调用次数以检查检查点端点是否被复用，而不只看最终数值是否一致。
    expected_solves = (args.qmax - 1) * len(zero['forward_gpu_ids'])
    assert zero['ode_solves']['forward_joint'] == expected_solves
    assert zero['ode_solves']['recompute_h'] == zero['replay_steps'] - zero['checkpoint_count'] + 1
    assert zero['ode_solves']['backward_joint'] >= zero['replay_steps']
    # 多卡特有约束：采样负责人按负载选取，反向分配及动态迁移都必须守恒总算符数。
    if len(zero['forward_gpu_ids']) > 1:
        widths = zero['forward_batch_sizes']
        min_width = min(widths)
        least_loaded_ids = [gpu for gpu, width in zip(zero['forward_gpu_ids'], widths)
                            if width == min_width]
        assert zero['forward_sampling_owner'] == min(least_loaded_ids)
        assert len(zero['reverse_batch_site_ids']) == len(zero['reverse_operator_gpu_ids'])
        h_rank = zero['reverse_operator_gpu_ids'].index(zero['reverse_h_recompute_gpu_id'])
        assert zero['reverse_h_recompute_gpu_rank'] == h_rank
        assert zero['reverse_h_gpu_operator_count'] == zero['reverse_batch_sizes'][h_rank]
        assert zero['reverse_h_gpu_handles_operators'] == (zero['reverse_h_gpu_operator_count'] > 0)
        assert sum(zero['reverse_batch_sizes']) == 4
        for rebalance in zero['reverse_operator_rebalance_history']:
            assert sum(rebalance['counts_before']) == 4
            assert sum(rebalance.get('counts_after', rebalance['target_counts'])) == 4
    # 非零 t 检查复数算符；误差同时检查 H 和正/反向 O 的完整数组，而非只比较标量 I(t)。
    out = run('complex_time', t_val=args.t_val)
    ref = scipy_reference(ham, grid, args.t_val)
    errors = {}
    for key, expected in ref.items():
        actual = out.get(key, out['operators'].get(key))
        errors[key] = float(np.max(np.abs(actual - expected)))
        np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=3e-5)
    if args.t_val != 0:
        assert np.max(np.abs(out['operators']['backward4'].imag)) > 1e-6

    # Storage schedule and number of devices must not change physics.
    # 逐项改变拷贝、检查点间隔、设备数或求解器，其终点应仍落在同一数值容差内。
    for name, overrides in [
        ('synchronous_copy', dict(prefetch=False)),
        ('synchronous_checkpoint_d2h', dict(async_checkpoint_d2h=False)),
        ('one_step_checkpoints', dict(ckpt_step=1)),
        ('one_segment', dict(ckpt_step=args.qmax + 2)),
        ('single_gpu', dict(gpu_ids=(ids[-1],))),
        ('fixed_rk4', dict(solver='rk4', substeps=8)),
    ]:
        variant = run(name, t_val=args.t_val, **overrides)
        for key in ('backward2', 'backward4'):
            np.testing.assert_allclose(variant['operators'][key], out['operators'][key], rtol=5e-5, atol=3e-5)

    # Already-diagonal input must bypass the empty reverse pipeline safely.
    # 空反向流程有两种来源：初态已收敛，或 qmax=1 根本没有可推进区间；二者状态不同。
    diagonal = SimpleNamespace(H2_spinless=np.diag(np.arange(4)), H4_spinless=np.zeros((4,) * 4))
    trivial = run('already_diagonal', hamiltonian=diagonal, t_val=0.0)
    assert trivial['converged'] and trivial['steps_evolved'] == 0
    assert trivial['diagnostics']['operator_roundtrip_max_abs'] == 0
    assert trivial['checkpoint_count'] == 1
    limited = run('zero_intervals', qmax=1, t_val=0.0)
    assert limited['steps_evolved'] == 0 and not limited['converged']
    # replay_max_points 是重建轨迹的保护上限，超过限制应显式失败，不能悄悄分配大缓冲。
    try:
        flow.flow_imb_memory_pipeline(**common, replay_max_points=2)
    except ValueError as exc:
        assert 'Reconstructed segment needs' in str(exc)
    else:
        raise AssertionError('reconstructed trajectory limit was ignored')

    # Exceptions in the producer must reach the caller and leave no hung thread.
    kernels = importlib.import_module('flow_imb_memory_study.rhs_kernels')
    original_eta = kernels.build_eta_optimized

    # 只在 H 重算线程注入异常，验证主调用能收到 cause，且等待队列不会让线程永久阻塞。
    def injected_failure(*args, **kwargs):
        if threading.current_thread().name == 'memory-flow-recompute':
            raise ValueError('injected recompute error')
        return original_eta(*args, **kwargs)

    with patch.object(kernels, 'build_eta_optimized', side_effect=injected_failure):
        try:
            flow.flow_imb_memory_pipeline(**common)
        except RuntimeError as exc:
            assert isinstance(exc.__cause__, ValueError)
        else:
            raise AssertionError('worker error was not propagated')
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
    # A consumer failure must cancel the producer even when its queue is full.
    real_odeint = flow.torch_odeint

    # 反向闭包具有 calls 计数器；不再依赖优化前固定的六分量状态布局。
    def consumer_failure(rhs, state, *args, **kwargs):
        if hasattr(rhs, 'calls'):
            raise ValueError('injected backward error')
        return real_odeint(rhs, state, *args, **kwargs)

    with patch.object(flow, 'torch_odeint', side_effect=consumer_failure):
        try:
            flow.flow_imb_memory_pipeline(**common)
        except ValueError as exc:
            assert 'injected backward error' in str(exc)
        except RuntimeError as exc:
            # 单卡时 H 重算线程同时处理本卡算符，按生产者路径包装异常。
            assert isinstance(exc.__cause__, ValueError)
            assert 'injected backward error' in str(exc.__cause__)
        else:
            raise AssertionError('consumer error was not propagated')
    assert not any(t.name == 'memory-flow-recompute' for t in threading.enumerate())
    # 仅所有断言和异常清理检查通过后才生成 passed 报告，便于总验证脚本按退出码验收。
    report = dict(passed=True, gpu_ids=ids, scipy_max_absolute_errors=errors, cases=records,
                  worker_error_propagation=True, consumer_error_propagation=True,
                  replay_memory_limit=True)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

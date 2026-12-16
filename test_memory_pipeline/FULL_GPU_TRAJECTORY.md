# 单卡 GPU 全轨迹容量测试

本实验测试单张 A100 40GB 在不压缩、不分批的情况下，能否完成 n=9、16、25、36
的正向、物理时间演化、反向及观测量计算。分别使用 `dopri5` 和 `rk4`，每个规模由
独立子进程执行。

**当前状态：仅创建脚本并做静态检查，尚未执行数值对照或 GPU 实验。**

## 数据与计算口径

- 所有实际经过的外层流网格端点 H2/H4 以 FP32 稠密张量保存在 GPU，包含初始点；
  整条 H 轨迹保留到完整流程结束，不转存 CPU、不进行检查点采样或编码。
- 只保存 H 的历史；全部 n 个算符只保留当前状态，每次联合演化，不进行算符分批。
- 正向和反向继续使用动态 H+O 方程；反向读取已保存的 H 右端点，不补算缺失轨迹。
- 按实际端点增长存储，不预分配未使用的全部网格空间，也不将整条轨迹再次 stack。
- “6000/7000 步”指外层流网格区间，对应 6001/7001 个 H 端点，不是积分器内部子步。
- 各 n 的实际收敛步数可不同；提前收敛后进入后续流程，不人为延长到指定点数。

单个 H 端点载荷为 `4 × (n²+n⁴)` bytes。仅 H 轨迹的预算如下，未包含算符、
积分器中间量、掩码、运行库与分配器开销：

| n | 6001 个端点 / GiB | 7001 个端点 / GiB |
|---:|---:|---:|
| 9 | 0.148 | 0.173 |
| 16 | 1.471 | 1.716 |
| 25 | 8.747 | 10.204 |
| 36 | 37.578 | 43.839 |

n=36 的 7001 个 H 端点本体已超过目标卡容量；6001 点时仍须为算符和求解器留出显存，
是否能推进至该位置以实测为准。预算不能代替完整运行结论。

## 执行顺序与失败处理

默认先运行 `dopri5` 的 n=9、16、25、36，再运行 `rk4` 的相同规模。某个积分器首次
出现 OOM、数值失败、未收敛、超时或子进程异常退出后：

1. 保存该案例结果、失败阶段、最后进度及已取得的显存数据。
2. 将该积分器剩余较大规模记录为跳过。
3. 从 n=9 开始测试下一个积分器。

用户取消时停止整套任务。源码变更也会终止整套任务，避免混用代码版本。每个案例
启动前验证父进程保存的全部 `code/` Python 源码与 runner 哈希。

## 参数与命令

入口：`test_memory_pipeline/scripts/run_full_gpu_trajectory_sweep.py`。
以下命令只供之后手动使用，本次未执行。

先只生成计划，不启动任何 worker：

```bash
python test_memory_pipeline/scripts/run_full_gpu_trajectory_sweep.py \
  --output /tmp/full_gpu_trajectory_plan --plan-only
```

正式执行使用另一个尚不存在的输出目录：

```bash
python test_memory_pipeline/scripts/run_full_gpu_trajectory_sweep.py \
  --n-values 9 16 25 36 --solvers dopri5 rk4 --gpu-id 0 \
  --grid-points 10000 --lmin 1e-3 --lmax 1000 --cutoff 1e-3 \
  --rtol 1e-6 --atol 1e-6 --rk4-substeps 32 --t-val 10 \
  --case-timeout-s 86400 --sample-interval 0.5 \
  --output /tmp/full_gpu_trajectory_run
```

上述参数即默认设置；`--output` 必填。仅支持 `dopri5`、`rk4`，可调整二者顺序。
单案例默认限时 86400 秒。输出目录必须不存在，不支持从旧目录续跑或覆盖结果。

`dopri5` 使用 H-only 稳定 RMS 误差控制，同时检查全部算符是否有限。`rk4` 在每个
外层区间固定执行 `--rk4-substeps` 指定的子步数；其步长不受 rtol/atol 控制。
脚本不在失败后自动切换误差控制、增加子步数或改成分批。

默认要求 GPU 名称包含 A100，报告总显存在 38–42 GiB 范围内；常见 A100 40GB
实际报告约 39.38 GiB。`--gpu-id` 写入 worker 的 `CUDA_VISIBLE_DEVICES`，按 CUDA 的
设备选择规则指定 GPU，worker 内统一使用 `cuda:0`；硬件 UUID 会记录到结果中。
如使用 `--allow-other-gpu` 在其他硬件运行，结果将明确标为非目标硬件，不能作为
A100 40GB 的容量结论。

## 输出与最大规模统计

套件目录保存 `suite_status.json`、`summary.json` 和 `cases.csv`。每个案例保存：

- `case.json`、`config.json`：输入、硬件、环境、源码版本等信息。
- `progress.json`、`progress.jsonl`：最新状态与进度事件。
- `memory_samples.csv`：运行过程中的显存与轨迹载荷。
- `worker.log`、`result.json`：运行日志、完成状态或失败原因。
- 成功时的 `arrays.npz`：最终 H、Density 等末态数组，不导出整条 H 轨迹。

每个积分器分别汇总：

| 字段 | 含义 |
|---|---|
| `max_successful_n` | 完整流程成功的最大已验证 n |
| `max_forward_completed_n` | 已完成正向的最大 n，可能随后在其他阶段失败 |
| `successful_maxima` | 仅成功案例中的最大轨迹点数、载荷及显存峰值等数据 |
| `all_attempts_maxima` | 全部已尝试案例中的最大值，包含失败案例已记录的数据 |
| `first_failure` | 该积分器第一次失败的规模、阶段和原因 |

成功要求子进程正常退出、完整流程完成、达到收敛条件且数值有限。未收敛、数值失败、
超时与 OOM 分别标记；单个积分器停止后跳过的规模不能推断为已测失败。

显存分别报告 allocated、reserved 和硬件可用量。周期采样可能漏掉瞬时峰值；
整次运行的分配器原生高水位作为显存峰值主指标，`sampled_phase_maxima` 仅表示各阶段
的采样最大值。H 轨迹有效字节数不等于整个进程的显存占用，各项独立最大值也不代表同时发生。
崩溃或强制终止时，若只能从最后一次采样恢复峰值，`peak_scope` 会注明这是已观察到的下界；
无法取得的显存指标写为 null，不推断为零。
`observables_s` 和总计时包含最终末态数组的 CPU 导出；不导出完整 H 历史。

**功能完成不等同于精度认证。** 正式解释两个积分器的容量差异前，还需完成小规模
参考对照，并通过更严格容差或更多 RK4 子步检查最终结果的稳定性。

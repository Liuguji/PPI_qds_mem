# 正向快照与反向一致性验证

接口同时支持原项目与 `flow_imb_memory_study`。默认恢复模式为 `equivalent`：
恢复保存时的参数，校验代码、运行环境、设备和数据，并与连续运行的完整结果逐系数比较。
这里验证的是**恢复计算与连续计算的一致性**，不代替截断流方程本身的物理精度检验。

## 推荐流程

首次保留原测试命令的模型、网格、容差和 GPU 参数，追加：

```bash
--save-forward-to /root/experiments/n49_forward_cache
```

为建立完整对照，首次让正常的“正向 → 物理时间 → 反向”流程完成，**不加 `--forward-only`**。
它会保存正向终点、反向入口指纹，以及连续计算最终的全部算符系数。
多 GPU 一致性验证应在这次连续计算中加 `--no-adaptive-scheduling`，固定格点分区；Python 对应
`adaptive_scheduling=False`。按实测时间迁移算符的策略无法保证两次运行走相同分区。

之后省去正向，使用同一份缓存和新的结果目录：

```bash
python test_memory_pipeline/scripts/profile_converged_run.py \
  --n 49 --gpu-ids 0 \
  --resume-forward-from /root/experiments/n49_forward_cache \
  --require-snapshot-reference \
  --output /root/experiments/n49_reverse_validation_01
```

示例假定首次也是 n=49、GPU 0。使用实际保存时的格点数、GPU 数量和顺序。
省略 rtol/atol、误差控制、物理时间、反向批量等参数会自动沿用缓存中的设置，
CLI 的默认值不会覆盖它们。显式传入不同设置时，默认等价模式拒绝执行。
模型、正向停止条件和流网格固定，不会被新的参数悄悄改写。

### 连续反向仍然失败时

正向快照在物理时间演化前提交；六分量反向入口指纹在第一步反向 ODE 前提交。
后续反向即使失败，这两项也保留。可以去掉 `--require-snapshot-reference` 直接恢复调试，
日志会报告入口是否逐位一致；没有完整连续参考时，结果不会被标记为“最终结果一致性已验证”。
`--forward-only` 仍可只保存正向，但它同样不能提供连续反向的完整参考。

## 验收内容

1. **文件与状态。** `.npy` 无损保存；数组和清单分别有 SHA256；恢复原 dtype、shape、stride。
   每次加载拥有独立存储，不修改磁盘快照。逐卡保留 H 副本、格点分区、采样负责人及原始编码的 H 检查点。
2. **计算条件。** 沿用保存时的容差、误差控制、求解器、后端、反向步长、批量和调度等。
   校验源码、Python/NumPy/PyTorch/torchdiffeq 版本、TF32、autocast、确定性设置及设备顺序。
3. **反向入口。** 对 H2/H4、O2/O4 实部、O2/O4 虚部六分量计算内容指纹，要求与连续运行逐位相同。
   入口不一致时，等价模式在反向 ODE 开始前停止。
4. **最终结果。** 按物理格点对齐，比较**所有**算符实虚系数，同时比较最终 H2/H4、密度与不平衡度。
   默认逐元素验收 `|actual-reference| <= 1e-6 + 1e-6*|reference|`；另外独立报告是否逐位相同。
   结果不通过会抛出 `SnapshotEquivalenceError`，完整差异在异常的 `report` 和实验输出 JSON 中。

主要字段：

```python
result['forward_skipped']                       # True
result['nfe']['forward_joint']                  # 0
result['ode_solves']['forward_joint']           # 0
result['snapshot_equivalence']['equivalence_certified']  # 正式一致性验收是否通过
result['snapshot_equivalence']['bitwise']       # 最终全部比较对象是否逐位相同
result['snapshot_equivalence']['max_abs']       # 最大系数绝对差
result['snapshot_equivalence']['configuration']['reverse_entry']['bitwise_match']
```

没有完整参考、物理时间不同或采用实验模式时，不会得到等价认证。
可以在 Python 中设置 `snapshot_compare_atol=0., snapshot_compare_rtol=0.` 要求数值精确相等，
仍需查看 `bitwise` 判断字节级一致（包括正负零）。

## Python 接口

```python
from flow_imb_memory_study import flow_imb_memory_pipeline

# config 保留原模型、网格和求解设置；多 GPU 使用 adaptive_scheduling=False。
baseline = flow_imb_memory_pipeline(
    **config,
    save_forward_to='/root/experiments/forward_cache',
)

# 后续省略数值参数，自动沿用保存时的配置。
result = flow_imb_memory_pipeline(
    n=config['n'],
    hamiltonian=None,
    resume_forward_from='/root/experiments/forward_cache',
    require_snapshot_reference=True,
)
assert result['snapshot_equivalence']['equivalence_certified']
```

缓存保存于正向结束、物理时间演化之前。每个外层流区间本来就重新创建 ODE 求解器，
因此不需要保存正向求解器的内部 Runge–Kutta 工作区；恢复后的反向入口与原流程采用相同的重启边界。
H 检查点之间仍按原算法重放局部 H；若首次 `ckpt_step=1`，则省去未保存外层端点的 H 重算，
代价是增加存储。反向微步内部仍动态积分 H，不冻结生成元。

## 优化实验

如需主动修改反向容差、批量、后端或代码，使用 `--snapshot-mode experiment`，Python 为
`snapshot_mode='experiment'`。例如：

```bash
python test_memory_pipeline/scripts/profile_converged_run.py \
  --n 49 --gpu-ids 0 \
  --resume-forward-from /root/experiments/n49_forward_cache \
  --snapshot-mode experiment --reverse-operator-batch-size 2 \
  --output /root/experiments/n49_reverse_optimization_01
```

实验模式记录配置/源码/环境差异；存在相同物理时间的连续参考时仍比较全部系数，
`verified` 表示数值对照是否通过，但不会标记 `equivalence_certified=True`。
改变 rtol/atol 也会影响 H 重放，不能解释为只改变 O 的误差控制。
修改正向算法、模型、停止条件或流网格后，要新建快照和完整参考，才能验收该新版本的全流程。
缓存不会因为反向实验而变成新正向算法的结果。

`rhs_backend` / `ode_backend` 属于学习版。原项目继续使用已有 RHS/求解器，并支持
`reverse_operator_batch_size`。重复整个正向流程的 `operator_batch_size` 与快照模式不兼容。
保存/恢复模式不自动 joint 重试，避免隐式重跑正向或混合验收条件。

## 存储与计时

快照版本为 2。版本 1 缺少完整配置和清单校验，需重新保存，不能直接作为正式一致性参考。
目录一经提交不覆盖；同一缓存可重复读取。完整参考额外保存全部反向算符系数，不只保存观测量。
大数组按张量/格点顺序读写与比较，不把多卡算符集中到一张 GPU。

`timing.backward_pipeline_s` 是反向流水线时间；`timing.snapshot_reference_io_s` 单独记录最终参考的
保存/比较耗时。总调用还包括快照读取、物理时间演化、入口核对与参考 I/O。
比较性能时不要把总调用时间直接当作反向计算时间。

## 验证范围

详细实测数据见 `flow_imb_memory_study/validation_results/snapshot_equivalence_20261104/`。
两种本地环境分别使用 PyTorch 2.5.1（与服务器同版）和 2.8.0，torchdiffeq 均为 0.2.5。
CPU 测试仅将 CUDA 设备、传输、事件适配到 CPU，实际执行原项目/学习版的求解器、生产者、消费者、
H 重放与数值内核；它不验证真实 CUDA 流、显存分配器或 GPU 浮点内核。

覆盖 t=0/0.3/10、H-only/joint、dopri5/lowmem/RK4、不同检查点格式、反向批量、提前结束、
空区间、零相互作用和 H2 达到阈值后完整反向。短区间另对照独立 SciPy float64 方程实现。
同时检查损坏数据、非连续 stride、各卡不同 H 副本、负责人、反向入口异常和密度不变的系数错误。

```bash
python flow_imb_memory_study/tests/test_snapshot_equivalence.py --output /tmp/snapshot_equivalence.json
python flow_imb_memory_study/tests/test_forward_snapshot.py
python test_memory_pipeline/scripts/test_profile_numerical_options.py
```

前一个测试在 CUDA 可用时还会执行真实单卡矩阵、多卡负责人检查及原项目反向批量检查；
无 CUDA 时明确跳过。当前服务器操作仍按用户要求暂停，尚未给出服务器 CUDA/大规模的通过结论。

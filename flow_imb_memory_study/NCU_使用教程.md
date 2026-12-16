# Nsight Compute（ncu）使用教程：看清一个 kernel 内部为什么慢

> 新版（A100，2026-11-10 实测）的数据解读教程：
> NSYS_NCU_数据解读教程_20261110.md（历史归档）。
> 本文件保留为 GUI 操作入门。

nsys 回答"时间花在哪些 kernel"，**ncu 回答"这个 kernel 内部为什么慢"**。
两者配合：先用 nsys 找到热点，再用 ncu 深挖那一个 kernel。

- 采集机：`cuda-ubuntu`（RTX 5070 Ti，16 GB，sm_120）
- ncu 路径：`~/.local/opt/nsight-compute-2026.3.1/ncu`（2026.3.1）
- 采集脚本：`flow_imb_memory_study/tools/ncu_bench.py`
- 报告格式：`.ncu-repz`（zstd 压缩），用 ncu 或 Nsight Compute GUI 打开

## 1. ncu 和 nsys 的分工

| 你问的问题 | 用哪个 |
|---|---|
| 这次运行一共跑了哪些 kernel，各占多少时间 | nsys |
| 两个 kernel 之间的空隙是不是启动开销 | nsys |
| 这个 kernel 是 DRAM 瓶颈、计算瓶颈还是延迟瓶颈 | **ncu** |
| 访存是不是合并的、L1/L2 命中多少 | **ncu** |
| occupancy 为什么上不去、寄存器有没有溢出 | **ncu** |
| 改了一版 kernel，具体哪项指标变好了 | **ncu** |

**重要区别**：ncu 为了读性能计数器会**串行化并重放 kernel**（本项目
`_four_body` 重放了 20 遍），所以 ncu 报告里的 Duration **不能**当作
端到端耗时，只能用来做同类 kernel 之间的**比例对比**。真实耗时看 nsys。

## 2. 采集：先选 kernel，再选指标

ncu 默认会profile进程里**所有** kernel，在 PyTorch 里会抓到几千个。
必须用 `-k` + `--launch-count` 限定：

```bash
# 只看 Triton 融合 kernel
ncu -k regex:_four_body --launch-skip 2 --launch-count 1 \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --section Occupancy --section WarpStateStats --section SchedulerStats \
    -o ncu_triton_four_body \
    ~/.venvs/ppi/bin/python tools/ncu_bench.py \
    --case fused --n 49 --batch 17 --warmup 2 --calls 1
```

| 参数 | 作用 |
|---|---|
| `-k regex:_four_body` | 只抓名字匹配的 kernel；cuBLAS 用 `regex:sgemm`，逐元用 `regex:elementwise` |
| `--launch-skip 2` | 跳过前 2 次匹配（热身/JIT），抓第 3 次 |
| `--launch-count 1` | 只抓 1 次，报告小、速度快 |
| `--section ...` | 只跑需要的指标组，比 `--set full` 快很多 |
| `-o name` | 输出 `name.ncu-repz` |
| `--force-overwrite` | 覆盖同名报告 |

**指标组怎么选**（初学者记住这五个就够）：

| section | 看什么 |
|---|---|
| `SpeedOfLight` | 最重要。DRAM 吞吐%、SM 吞吐%、Duration |
| `MemoryWorkloadAnalysis` | 实际带宽 GB/s、L1/L2 命中率、spill |
| `Occupancy` | 实际/理论 occupancy、寄存器限制 |
| `WarpStateStats` | warp 卡在哪个原因（访存延迟、依赖、barrier…） |
| `SchedulerStats` | 每周期发射多少 warp、有多少 warp 可发射 |

`--set full` 覆盖最全但极慢；`--set basic` 只有粗略数据，适合自查。

## 3. 怎么看：三种典型形态

拿到 `SpeedOfLight` 两个百分比（DRAM%、SM%），就能先分三类：

| 形态 | DRAM% | SM% | 含义 | 下一步 |
|---|---|---|---|---|
| **带宽瓶颈** | 高（>70%） | 低 | 已经打满显存 | 减少数据搬运（融合、降精度、复用） |
| **计算瓶颈** | 低 | 高（>70%） | 打满浮点/整数单元 | 用 tensor core（`tl.dot`）、降精度 |
| **延迟瓶颈** | **低** | **低/中** | 没打满任何单元，warp 在等 | 加并行度、改善访存、提高 ILP |

本项目实测（n=49, b=17，同一进程、同一 GPU）：

| kernel | Duration | DRAM% | SM% | L1/TEX% | 判定 |
|---|---:|---:|---:|---:|---|
| Triton `_four_body` | 41.73 ms | **6.58%** | 65% | 65% | **延迟瓶颈**（DRAM 几乎空转） |
| cuBLAS `magma_sgemmEx` | 1.55 ms | 84.95% | 41.5% | 49.5% | 带宽瓶颈，接近最优 |
| 逐元 `a*b` | 1.46 ms | 89.69% | 2.07% | 12.1% | 纯带宽，已打满 |

**这就是最直观的教学样本**：同样是处理 `b·n⁴` 规模的数据，逐元乘法
1.46 ms 就把 DRAM 打满到 89.7%；而 `_four_body` 用了 41.73 ms，DRAM 只有
6.58%——它不是被带宽限制，而是每个线程都在做低效的标量访存和累加，
warp 长期处于等待状态。

再看调度器：

```text
SchedulerStats:
  One or More Eligible      37.05%
  Issued Warp Per Scheduler 0.37     ← 每 2.7 个周期才发射一条指令
  No Eligible               62.95%   ← 62.95% 的时间没有 warp 可发射
  Active Warps Per Scheduler 8.96
  Eligible Warps Per Scheduler 1.23  ← 8.96 个活跃 warp 里只有 1.23 个就绪
```

**活跃 warp 很多但就绪的很少** = 典型的延迟受限（等内存/等依赖）。
如果这时去加 `BLOCK` 或调 occupancy，收益有限；正确做法是改数据布局、
把标量循环换成向量化/分块，让 `tl.dot` 走 tensor core。

## 4. GUI 使用方法

打开 `/Applications/NVIDIA Nsight Compute.app`，`File → Open` 选 `.ncu-repz`。

界面四块：

```
┌──────────────────────────────────────────────────────┐
│ ① Details：按 section 展开的指标（就是命令行那些）      │
├──────────────────────────────────────────────────────┤
│ ② Source：SASS/PTX 逐行热力（每行指令的采样命中）      │
├──────────────────────────────────────────────────────┤
│ ③ Chart：Roofline / 吞吐量柱状图                      │
├──────────────────────────────────────────────────────┤
│ ④ Session/Rules：自动给出的优化建议（OPT 条目）        │
└──────────────────────────────────────────────────────┘
```

**四步读法：**

1. **Details → GPU Speed Of Light**：先看 DRAM% 和 SM%，判断属于上面哪一类；
2. **Details → Memory Workload Analysis**：看 `Mem Busy`、`L1/TEX Hit Rate`、
   `L2 Hit Rate`、`Memory Throughput (GB/s)`，确认是"没访问"还是"访问低效"；
3. **Details → Scheduler / Warp State**：看 `No Eligible`、`Eligible Warps`，
   以及 warp 卡在 `Long Scoreboard`（等全局内存）还是 `Wait`（等依赖）；
4. **Source 页**：按 `Sampling Data` 排序，看是哪几行 SASS 在 stall；
   这是定位"具体哪条 load 慢"的唯一方法。

**对比两个版本（写 kernel 时最有用）**：
`Window → Compare Reports`，左边选基线（比如 cuBLAS 那份），右边选你的新
kernel，可以直接看每个指标变化了多少百分比。

## 5. 常用命令模板

```bash
NCU=~/.local/opt/nsight-compute-2026.3.1/ncu
PY=~/.venvs/ppi/bin/python
cd ~/ppi_nsys

# ① Triton 融合 kernel
$NCU -k regex:_four_body --launch-skip 2 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis \
     --section Occupancy --section WarpStateStats --section SchedulerStats \
     --force-overwrite -o ncu_triton_four_body \
     $PY flow_imb_memory_study/tools/ncu_bench.py --case fused --n 49 --batch 17

# ② cuBLAS 基线
$NCU -k regex:sgemm --launch-skip 10 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
     --force-overwrite -o ncu_axis_sgemm \
     $PY flow_imb_memory_study/tools/ncu_bench.py --case axis_tail --n 49 --batch 17

# ③ 纯带宽参考
$NCU -k regex:elementwise --launch-skip 2 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy \
     --force-overwrite -o ncu_elementwise \
     $PY flow_imb_memory_study/tools/ncu_bench.py --case elementwise --n 49 --batch 17

# ④ 不打开 GUI，直接看文字版
$NCU --import ncu_triton_four_body.ncu-repz --page details

# ⑤ 导出 CSV
$NCU --import ncu_triton_four_body.ncu-repz --page raw --csv > metrics.csv
```

## 6. 新手最容易踩的坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 没加 `-k` | 报告几十 GB、跑几小时 | 永远先用 `-k regex:名字` 限定 |
| 把 ncu 的 Duration 当真实耗时 | 和 nsys 对不上 | ncu 会重放并锁时钟，只看比例 |
| `--set full` | 一个 kernel 要十几分钟 | 先 `--section SpeedOfLight`，需要再补 |
| 抓到了热身/JIT kernel | 指标很差或名字是 `_four_body` 的首次编译 | `--launch-skip` 跳过前几次 |
| L2 被前一次调用预热 | Hit Rate 虚高（本报告 L2 97%） | 需要干净数据时加 `--cache-control all` |
| 时钟波动 | 同一 kernel 两次差 20% | 加 `--clock-control base`（默认）或多次取中位数 |
| 权限不足 | `ERR_NVGPUCTRPERM` | 需要 root 或驱动放开 profiling 权限（本机已可用） |
| 多进程 | 抓不到子进程 kernel | 加 `--target-processes all`（torch.compile 场景常需要） |

## 7. 本项目的学习路径

建议按这个顺序练，每一步都有明确产出：

1. **先认瓶颈类型**：对 `_four_body` 跑 `SpeedOfLight`，能说出它是延迟瓶颈；
2. **再学读访存**：跑 `MemoryWorkloadAnalysis`，理解为什么 DRAM 6.58% 但
   L1/TEX 65%（答案：访问密集但高度不合并/低效，数据在 cache 里打转）；
3. **学看调度**：`SchedulerStats` 的 `No Eligible` 与 `Eligible Warps`，
   理解"warp 多 ≠ 有活干"；
4. **学看源码**：Source 页找 stall 最多的 SASS 行，对应到 Triton 里
   `for p in range(N)` 的那几条 load；
5. **做对照实验**：把你的新 kernel 和 `ncu_axis_sgemm` 用 Compare Reports
   比较，要求 DRAM% 明显上升、Duration 明显下降。

完成 1~3 步，就已经能独立判断"这个 kernel 值不值得继续优化"了。

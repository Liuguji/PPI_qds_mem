# RK 阶段求和融合（stage_reduce）

日期：2026-11-10。A100-SXM4-40GB、PyTorch 2.5.1+cu124、Triton 3.1.0、FP32、TF32 关闭。

## 1. 问题

`ode_lowmem._rk_step` 每个 stage 都用两步构造状态：

```python
value = torch.matmul(weights, k[:i+1])   # 写一份整状态临时量
value.add_(y0)                           # 读回来再加 base
```

n=49、b=49 时一份状态列是 2.127 GiB。六个 stage 合计搬运 45 列（96 GiB），
而算术只需要 33 列：被浪费的是中间临时量的“写一次 + 读一次”，每 stage 两列。

实测这一段占一个反向区间的 **17.8%**（113.5 ms），吞吐 906 GB/s，而同样大小的
纯拷贝是 1319 GB/s。拆开看 `add_` 已经打满（1365 GB/s），**慢的是 `matmul`**：
`torch.matmul(1-D, 2-D)` 走 cuBLAS gemv，m = i+1、n = 5.7 亿，只有 746 GB/s。

## 2. kernel

`kernels/stage_reduce.py` 的一个 `_stage_sum_kernel`：

```python
@triton.jit
def _stage_sum_kernel(K, BASE, OUT, W, ROWS: tl.constexpr,
                      NVEC: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < NVEC
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(ROWS):
        w = tl.load(W + r)
        row = tl.full((), r, tl.int64) * NVEC
        acc = acc + w * tl.load(K + row + offs, mask=mask, other=0.0)
    base = tl.load(BASE + offs, mask=mask, other=0.0)
    tl.store(OUT + offs, base + acc, mask=mask)
```

- 每个 program 负责 1024 个连续元素，按 r 递增累加，最后加 base。
- **行偏移必须用 64 位**：生产规模下第 6 行偏移是 3.43e9，超过 int32；写成
  `r * NVEC` 会静默回绕成负偏移（第一版就是这样报 illegal memory access 的）。
- `NVEC` 作为 `constexpr` 参与编译，因此每个 (rows, state) 组合一份 JIT，
  每个形状首次调用约 1 s，共 6 份。
- BLOCK 512–1024、2–8 warps 之间无差别（1392–1403 GB/s），取 1024/4。

## 3. 逐位一致的适用边界

cuBLAS 的 gemv 对 r 递增用 FMA 链累加，`add_(y0)` 随后执行；kernel 对每个元素
复现同一顺序，因此**在 cuBLAS 使用其流式 gemv 的尺寸上逐位相同**。

实测分界（`stage_sum` 对 `matmul + add_`，rows 1..6 全比）：

| 状态元素数 | 逐位相同 | 说明 |
|---:|---|---|
| 540 / 4096 | 否（rows 5,6 / 2..6） | cuBLAS 选到另一套小尺寸 kernel，约简顺序不同 |
| 65536 及以上 | 是 | 流式 gemv |

因此 `available_for` 加了 `MIN_ELEMENTS = 1 << 20`（4 MB）的下限：更小的状态
本来也不是带宽瓶颈，融合没有收益，直接走原路径。`MAX_ROWS = 6`，只覆盖步进本身；
dense-output 插值的 7 行路径保留 PyTorch 实现（生产默认 `skip_unused_interpolation`
不会走到）。

已在 n=30/b=8、n=36/b=17、n=49/b=49 三档、正向与反向、rows 1..6 全部验证逐位相同。

## 4. 收益

| 场景 | 基线 | 融合 | 变化 |
|---|---:|---:|---:|
| 阶段求和（n=49,b=49） | 113.5 ms / 906 GB/s | 53.3 ms / 1415 GB/s | −53% |
| 反向区间 | 633.3 ms | 574.3 ms | −9.3% |
| 正向区间 | 323.4 ms | 297.0 ms | −8.2% |
| 正向 8 区间（生产入口） | 285.8 ms/区间 | 259.5 ms/区间 | −9.2% |

整程 n=49 完整流程（linear, dim=2, J=1, delta=0.1, t=10, cutoff=1e-3, 单卡）：

```text
11-07 基线            6527.92 s
11-10（端点导数复用）  6031.90 s
11-10 + 本 kernel      5494.26 s    1.1881×，相对上一版 1.0978×，−8.9%
```

分阶段相对上一版：正向 1859.15 → 1690.40 s（−168.8 s），反向联合
4060.07 → 3688.31 s（−371.8 s），H 重算 111.54 → 114.21 s（不变，状态仅 23 MB）。
7 个物理数组逐位相同，全部标量相等，三个 NFE 与上一版一致，峰值 allocated 31.911 GiB 持平。

## 5. 回退与端口

| 条件 | 行为 |
|---|---|
| CUDA + Triton + FP32 + 连续 + rows ≤ 6 + 状态 ≥ 1 MiB | kernel |
| CPU / 非 FP32 / 非连续 / rows > 6 / 小状态 / 无 Triton / sm_70 以下 | 原 `matmul + add_` |
| `QDS_STAGE_SUM=0` | 强制原路径 |
| kernel 启动失败 | 进程内永久回退；目标缓冲每次新分配，失败即丢弃，不会二次累加 |

`available_for` 与 `stage_sum` 都只读输入；输出 `torch.empty_like(base)`，与
`matmul` 结果的所有权契约一致，调用方无需改动。

## 6. 回归

- `tests/test_stage_sum.py`：CPU 回退与逐位、布局/ dtype/行数/尺寸拒绝、
  环境开关、失败永久回退、rows 1..6 的三档形状逐位、`_rk_step` 开关前后逐位、
  以及 `QDS_STAGE_SUM_BIG=1` 下的生产形状用例。
- 完整回归 86 项通过（含 8192 种 solver 开关组合、两种布局的 `_weighted` 对照）。
- `diagnostics/stage_sum_20261110/preflight_stage_sum.py`：n=49、b=49 的 8 个正向
  区间与 1 个反向区间 A/B，要求接受/拒绝轨迹、NFE 与端点全部相同；
  n=4 流水线的 7 个输出数组与 4 组算符系数差为 0。

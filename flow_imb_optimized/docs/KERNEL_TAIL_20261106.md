# 自写 kernel 第二步：尾部 t6/t7 融合

日期：2026-11-06（Asia/Shanghai）。范围：`flow_imb_optimized`，新增可选后端
`rhs_backend='axis_tail_k'`。该后端自 2026-11-06 起为**默认**；无 Triton 时自动回退到 `axis_tail`。

> **2026-11-15 更新**：本文的 t7 写法在 SM 12.0（RTX 5070 Ti，Triton 3.4）上被 ptxas 溢出成
> 1394 个 spill，n=49/b=49 从 A100 的 6.17 ms 退化到 145.37 ms。当天实现并验证了一版分块
> 写法（同形状 6.48 ms），**随后决定回撤**：生产在 A100，改动只在 SM 12.0 生效，收益为 0。
> 实现以 patch 留档，记录见 [KERNEL_T7_TILED_20261115.md](KERNEL_T7_TILED_20261115.md)。
> 注意该记录里的两条结论：旧写法在 Triton ≥ 3.4 下换架构也会 spill（sm_80 报 7840 字节），
> A100 升级 Triton 前必须重测；A100 上 t7 按屋顶线仍可能有 1.8–2.6× 空间。
> 本节记录的 A100 数据与默认路径均不受影响。

## 1. 结论

- t6/t7 融合 kernel 已实现，并把反对称掩码折进 t7 epilogue。
- A100 `n=49,b=49`：operator **40.57→35.64 ms（1.138×）**，
  六分量反向 RHS **82.65→73.09 ms（1.131×）**。
- 与 `axis_tail` **逐位相同**（`max_abs = 0`），不是"容差内接近"。
- 回归 **64/64** 通过（新增 12 项 tail kernel 测试）。
- 这是目前唯一稳定超过 10% 的自制 kernel 收益。

## 2. 为什么选 t6/t7

`operator_axis_tail` 的四个 `O4×eta2` 模态积中，t6/t7 收缩的指标落在
`(c,d)` 平面之外，`baddbmm` 只能把它们切成大量小矩阵：

| 项 | 收缩指标 | baddbmm 批次 | 实测 |
|---|---|---:|---:|
| t4 | d | `b·n³`（一次 addmm） | 2.48 ms |
| t5 | c | `b·n²` | 3.86 ms |
| **t6** | b | `b·n` | **4.92 ms** |
| **t7** | a | `b` | **6.17 ms** |
| 掩码 | — | — | 2.46 ms |

t6/t7 合计 11.1 ms，掩码 2.5 ms。批次越"扁"，每个矩阵越小（`n×n`），
调度开销占比越高。

## 3. kernel 设计

固定一个指标后，t6/t7 都是同一个 GEMM：

```text
out[i, :] += alpha * sum_p W[i, p] * o4[p, :]
```

其中 `i` 是输出模态，`:` 是展平的 `(c,d)` 平面（长度 `n²`）。

| | 固定 | `W` | `alpha` | `o4` 的 p 步长 | 输出行步长 |
|---|---|---|---:|---:|---:|
| t6 | a | `eta2.T` | −1 | `n²` | `n²` |
| t7 | b | `eta2` | +1 | `n³` | `n³` |

关键点：**把 `(c,d)` 当成一条长度为 `n²` 的长 N 轴**，用 `tl.dot` 一次算完，
而不是像 `baddbmm` 那样拆成 `n` 或 `n²` 个小批次。

* 网格：`(ceil(n²/BLOCK_CD), n, batch)`
* `tl.dot` 使用 `input_precision='ieee'`，保持 FP32 全精度，关闭 TF32
* `n=49` 不是 2 的幂，`M/K` 补齐到 64 并在 load/store 处 mask
* t7 的 epilogue 直接乘 `no` 掩码，`d4 * no` 那一遍消失
* t4/t5 仍走 vendor BLAS（它们本来就是高效的高瘦 GEMM）

### 调参

`BLOCK_CD` 与 `num_warps` 通过交替 A/B 选定（`n=49,b=49`，每档 3 轮 ×10 次）：

| 配置 | 中位耗时 |
|---|---:|
| block=64, warps=4 | **35.55 ms** |
| block=64, warps=8 | 36.10 ms |
| block=128, warps=4 | 36.34 ms |
| block=256 | 明显回退 |

默认 `BLOCK_CD=64`、`num_warps=4`，可用 `QDS_TAIL_BLOCK_CD` /
`QDS_TAIL_WARPS` 覆盖。

## 4. A100 实测

环境：A100-SXM4-40GB、PyTorch 2.5.1+cu124、Triton 3.1.0、float32、TF32 关闭。

| n | b | operator | 倍率 | 六分量 RHS | 倍率 | 逐位一致 |
|---:|---:|---:|---:|---:|---:|---|
| 49 | 49 | 40.57→35.64 ms | **1.138×** | 82.65→73.09 ms | **1.131×** | ✅ |
| 49 | 17 | 17.33→12.68 ms | 1.367× | 30.76→27.36 ms | 1.124× | ✅ |
| 49 | 8 | 8.55→6.40 ms | 1.337× | 16.44→14.77 ms | 1.113× | ✅ |
| 36 | 36 | 10.67→7.77 ms | 1.374× | 18.52→16.24 ms | 1.141× | ✅ |
| 30 | 30 | 4.13→3.11 ms | 1.331× | 8.58→6.28 ms | 1.367× | ✅ |

所有规模的六分量输出与 `axis_tail` **逐位相同**，SHA-256 一致。

## 5. 实现踩坑记录

融合初期出现大面积数值错误，三次定位：

1. **`p` 步长**：t6 中 `o4[s,a,p,c,d]` 的 `p` 步长是 `n²`（一个 `(c,d)` 平面），
   不是 `n³`；t7 才是 `n³`。
2. **输出行步长**：t6 的输出行是 `b`，步长 `n²`；t7 的输出行是 `a`，步长 `n³`。
   两者都用 `n³` 时，只有 `n=1` 能通过 —— 这也解释了为什么 `n=1` 的测试先过了。
3. 最小复现脚本本身也有 bug（只启动了一个 program），一度误导排查方向。

结论：这类多指标张量的 kernel 必须用**逐指标步长显式参数化**，并配
`n∈{1,3,8,30,36,49}` 的对照，单点测试会漏掉。

## 6. 复现

```bash
python flow_imb_optimized/run_checks.py
python -m unittest flow_imb_optimized.tests.test_kernel_tail -v
python diagnostics/kernel_20261106/run_tail_kernel_gpu.py \
  --repeats 7 --sweep --output results/tail_kernel.json
```

原始结果：tail_kernel.json（历史归档）。

## 7. 边界

- 只测单区间 RHS 与单次 operator，**不是**完整正反向长流程。
- `axis_tail_k` 是显式可选后端；默认 `axis_tail` 未变。
- 逐位一致只在 A100/sm_80 上验证；L4/sm_89 需重跑 `test_kernel_tail`。
- t4/t5 未融合。若要继续压缩，下一个目标是 t4+t5 共享 `o4[s,a,b]` 的读取，
  预期 operator 还能再降 2~3 ms。

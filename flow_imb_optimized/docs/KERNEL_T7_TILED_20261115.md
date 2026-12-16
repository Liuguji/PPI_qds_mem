# t7 分块试验记录（已回撤）

日期：2026-11-15（Asia/Shanghai）。范围：`flow_imb_optimized/kernels/triton_tail.py` 的 t7 项。
环境：RTX 5070 Ti 16 GB（SM 12.0）、PyTorch 2.8.0+cu128、Triton 3.4.0、驱动 595.84、FP32、TF32 关闭。

## 0. 状态与结论

**状态：已回撤。** 2026-11-15 当天实现、验证并接入（`QDS_T7_LEGACY=1` 可回退），随后决定
从生产代码中移除：`kernels/triton_tail.py` 与 `tests/test_kernel_tail.py` 已还原到
`5c0c827` 的状态，t7 重新只有旧实现这一条路径。实现本身以
[t7_tiled.patch](../validation/t7_tiled_20261115/t7_tiled.patch) 留档，测量数据在
[validation/t7_tiled_20261115](../validation/t7_tiled_20261115/README.md)。

回撤理由：真实生产在 A100，而这次改动只在 SM 12.0 生效，对 A100 的收益是 0；为一条
不产生收益的设备分支付出双路径维护和回归面不值得。若将来在 A100 上实测确认收益（见第 6 节），
可以直接把 patch 重新纳入。

这次试验留下两个比代码更重要的结论：

1. **旧 t7 的退化来自编译器，不来自架构。** Triton 3.4 把旧写法溢出成 1394 个 spill，
   n=49/b=49 从 A100 的 6.17 ms 掉到 145.37 ms；把同一份代码交叉编译到 sm_80/sm_90，
   ptxas 同样报 7840/7924 字节 spill。A100 现在没问题，是因为它的环境是 Triton 3.1.0。
   **把 A100 环境的 Triton 升级到 ≥ 3.4 之前，必须先重测 t7。**
2. **A100 上 t7 本身仍有空间。** 旧实现 6.17 ms 只用到 A100 约 35% 的 DRAM 带宽和 40% 的
   FP32 峰值（含 PAD 浪费），并不是屋顶。按带宽折算，分块写法在 A100 上约 2.4–3.4 ms
   （1.8–2.6×），折合完整 n=49 流程的 6–8%。这个收益没有被证伪，只是**没有 A100 实测**。

## 1. 问题定位

t7 是一族算子：固定 `b`，把 `eta2`（`n×n`）乘到 `o4[s,p,b,c,d]` 上并沿 `p` 收缩，
输出 `out[s,a,b,c,d]`。`(c,d)` 可以原样展平成一条长 `n³` 的 N 轴，所以它本质是
`batch` 个 `n×n · n×n³` 的 GEMM，每次 2n⁵ FLOP（n=49、b=49 共 27.7 GFLOP）。

旧实现（`_mode_contract_kernel`，t6/t7 共用）为每个 `(cd tile, fixed, batch)` 程序
一次性做 `PAD×PAD · PAD×BLOCK_CD` 的 `tl.dot`，`PAD` 取到不小于 n 的 2 的幂。
n=49 时 `PAD=64`、`BLOCK_CD=64`，累加器 64×64 加上双份 64×64 操作数装不进寄存器预算：

| 实现 | 寄存器 | spill | 共享内存 | n=49,b=49 t7 |
| --- | ---: | ---: | ---: | ---: |
| 旧 `_mode_contract_kernel`（t7 用法） | 40 | **1394** | 32 KiB | 145.37 ms |
| 试验的 `_t7_tiled_kernel` | 168 | **0** | 10 KiB | 6.48 ms |

同一份旧 kernel 在 A100（Triton 3.1.0）上是 6.17 ms，没有这种退化。

## 2. 试验实现

```text
t7:  out[s, a, (c,d)] += sum_p  W[a, p] * o4[s, p, (c,d)]     s=batch, p=a=n, (c,d)=n³
```

* 网格 `(cdiv(n³, 128), cdiv(n, 32), batch)`，输出块 32×128，K 方向按 16 分块流式累加；
* `tl.dot(..., input_precision='ieee')`，FP32 全精度，未使用 TF32；
* 掩码折进 epilogue（`apply_mask` 为 constexpr），累加 `load(out)+acc` 一次写回，
  与旧 kernel 的 `alpha=1` 语义一致；
* 只处理 t7；t6 的收缩指标在 `(c,d)` 平面之外，需要先置换，不在本次范围。

分块参数是 2026-11-13 在 b=8/b=49 两组输入上筛出来的：`32×128×16` 在 b=49 上 6.48 ms，
`16×128×16` 6.75 ms，`16×64×16` 7.92 ms，走 BLAS 的候选 9.27 ms，旧实现 145.37 ms。
所有候选的数值都与独立 FP32 表达式逐位相同。

当时的启用条件是 `SM 12.0 且 n>32`（另有 `QDS_T7_LEGACY=1` 回退）。`n>32` 取自旧实现
`PAD` 从 32 跳到 64 的位置，边界扫描（b=n、掩码开）为：

| n | 旧 t7 (ms) | 试验实现 (ms) | 比值 |
| ---: | ---: | ---: | ---: |
| 9 | 0.0228 | 0.0180 | 1.27× |
| 16 | 0.0211 | 0.0226 | 0.94× |
| 25 | 0.2621 | 0.1782 | 1.47× |
| 32 | 0.5304 | 0.5181 | 1.02× |
| 33 | 28.41 | 0.770 | 36.9× |

## 3. 测量

全部为 RTX 5070 Ti、单卡、FP32、TF32 关闭；`legacy` 与 `optimized` 在同一进程内交替测量，
中位数。原始样本见 e2e_kernel.json（历史归档）。

| 阶段 | n | batch | 旧 (ms) | 试验 (ms) | 加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| t7 kernel | 49 | 49 | 145.37 | 6.48 | 22.45× |
| 算子 t6+t7+mask | 49 | 49 | 192.77 | 48.23 | 4.00× |
| 算子 t6+t7+mask | 36 | 36 | 43.16 | 8.76 | 4.93× |
| 完整 RHS（6 分量） | 49 | 49 | 388.26 | 98.96 | 3.92× |
| 完整 RHS（6 分量） | 36 | 36 | 86.84 | 18.12 | 4.79× |
| 单区间（13 NFE，2 接受步） | 49 | 8 | 907.7 | 294.7 | 3.08× |
| 单区间（13 NFE，2 接受步） | 36 | 36 | 1177.3 | 295.8 | 3.98× |
| 短流程 pipeline（9 点 dl 网格） | 36 | 36 | 17588.8 | 4906.9 | 3.585× |

短流程用 production 预设 `dl_list=np.linspace(0,.016,9)`、`cutoff=0`、`t_val=10`、
`ckpt_step=4`、`checkpoint_compression='dense'`、`rtol=atol=1e-6`，两次重复各交替一遍：
legacy 17.82/17.36 s，试验实现 4.90/4.91 s。两次的
`nfe={forward_joint:98, recompute_h:75, backward_joint:135}`、`solves={8,6,8}`、缓存命中、
`allocated≈6.08 GiB` 全部相同。数组对照见
pipeline_ab.json（历史归档）：
`Hint`（复数）、`H0_diag`、`Imbalance`、`operator_forward2`、`operator_backward2` 逐位相同，
`Density` 与两个 `operator_*4` 的最大相对差 5.8e-8。

## 4. 数值验收

* 20 组跨规模 leaf check（n=33/36/49/65/80，两 seed，掩码开/关）：试验实现与独立
  `torch.einsum('spbcd,ap->sabcd')` + 掩码表达式**逐位相同**；旧实现有 1.86e-9–5.12e-9 的偏差。
* 三档 batch（33/36/41）的完整 RHS 逐分量对照：四个分量逐位相同，`o4` 相关分量差
  5e-11–7.6e-10。
* 三档 batch（8/33/36）的单区间端点对照：NFE/接受步完全一致，最大绝对差 2.33e-10。
* 41 项相关回归全通过（regressions.log（历史归档）），
  整包 95 项 94 通过 + 1 项环境跳过（full_suite.log（历史归档））。
  这些数字对应"带试验代码"的树；回撤后整包为 92 项。

## 5. 为什么回撤

1. **生产在 A100，而这个改动在 A100 上不生效。** 门控是 SM 12.0，A100 仍走旧路径，
   收益 0；代价是两条路径的维护、门控矩阵测试，以及"同一份代码在不同卡上行为不同"的
   长期解释成本。
2. **A100 + Triton 3.1 的旧路径本来就健康**（6.17 ms），没有修的必要。
3. 本机（5070 Ti）的收益是真的（短流程 3.585×），但那是开发机的便利，不是生产收益；
   需要时可以用 patch 临时装回。

## 6. A100 上还有多少空间（推断，未实测）

旧 t7 在 A100 上 6.17 ms 不代表贴着屋顶：

| 口径（n=49,b=49，A100，Triton 3.1） | 旧 t7 |
| --- | ---: |
| 墙钟 | 6.17 ms |
| 数学 FLOPs 27.7 GFLOP | 4.5 TFLOPS（23% FP32 峰值） |
| 含 padding 的 FLOPs 47.8 GFLOP（PAD=64 对 n=49，1.73× 浪费） | 7.75 TFLOPS（40% 峰值） |
| DRAM 流量 3.4 GB（o4 读 1.13 + out 读改写 2.26） | 551 GB/s（35% 带宽） |

试验实现在 5070 Ti 上是贴带宽的：同一算法、同样 1.71× padding，6.48 ms 对应约 5.2 GB 流量
（o4 因 BLOCK_M=32 被读两遍 = 2.95 GB，加 out 读改写 2.26 GB），≈800 GB/s，是该卡
896 GB/s 的 90%；b=8 的小形状同样一致（0.85 GB / 1.14 ms ≈ 745 GB/s）。

折算到 A100（1555 GB/s、19.5 TFLOPS FP32）：纯带宽口径 5.2 GB / 1555 GB/s ≈ 3.3 ms；
若 23 MB 的单批 o4 切片能留在 A100 的 40 MB L2 里，流量降到 ~3.4 GB → 2.2 ms，此时算力
下限 47 GFLOP / 19.5 TFLOPS ≈ 2.4 ms 成为约束。合理区间 **2.4–3.4 ms，即 1.8–2.6×**。

t7 占 A100 n=49 墙钟约 12–13%（反向 44.5k 次 ×2 个算子 + 正向 44.2k 次 ×1 个 × 6.17 ms
≈ 820 s / 6528 s），因此折合完整流程 **6–8%（约 320–450 s）**，与 stage_sum 融合（8.9%）
同量级，远大于 f0 直写（0.7%）。

这是推算不是结论：L2 复用是否成立、Triton 3.1 下这段代码能否编译且同样贴带宽，都要在
A100 上实测。2026-11-15 当天 远端连接中断，本轮没有 A100 数据。

## 7. 复现

回撤后生产树里没有试验代码，需要先打回 patch：

```bash
cd flow_imb_optimized/validation/t7_tiled_20261115
git apply t7_tiled.patch                       # 在仓库根执行，装回 t7 分支与开关
python gate_sweep.py ../..                     # 两条路径的 A/B（任意 CUDA 设备）
bash run_e2e_kernel.sh                         # 算子 / RHS / 单区间
bash run_pipeline_ab.sh                        # 真实短流程
python compile_stats.py ../..                  # 寄存器 / spill
python ptxas_arch.py ../..                     # sm_80/90/120 交叉编译
python screen.py --source ../.. --batch 49 --output screen_b49.json   # 无需 patch
```

`screen.py` 与 `candidates.py` 自带试验 kernel，不需要 patch。

## 8. 限制与后续

* **n=49 的完整流程在 16 GB 上跑不了**（production 实测 allocated 31.91 GiB），
  所以端到端 A/B 只能用 n=36（L=6）；n=49 只有 kernel/RHS/单区间数据。
* 3.585× 是 9 点 `dl_list` 的短流程，不是 6300 步的完整运行。
* 没有在 A100 上验证过试验实现，也没有 A100 的实测加速比。
* 后续若要重启：先在 A100 上跑 `gate_sweep.py`（约 2 分钟）。若实测 t7 ≤ 4 ms，
  重新评估是否把 patch 纳入默认路径（届时门控建议按实测收益而不是架构写）；
  若 A100 环境升级 Triton 到 ≥ 3.4，则**必须**做同一件事，因为旧写法在新 Triton 下会退化。

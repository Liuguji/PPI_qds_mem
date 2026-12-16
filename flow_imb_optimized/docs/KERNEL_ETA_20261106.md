# 自写 kernel 第一步：η 逐元融合（K1）

日期：2026-11-06（Asia/Shanghai）。范围：`flow_imb_optimized`，新增可选后端
`rhs_backend='axis_tail_eta'`。该后端自 2026-11-06 起为**默认**；无 Triton 时自动回退到 `axis_tail`。

## 1. 结论

- K1 已实现并通过全部回归（**52/52**，含 15 项新增测试）。
- Triton kernel 与 PyTorch 参考表达式在 A100 上**逐位一致**（`max_abs = 0`）。
- 该级自身加速 **1.60×**（0.405→0.254 ms），H 侧加速 **1.074×**（2.507→2.335 ms）。
- **端到端 RHS 只快 0.17%**（82.73→82.59 ms）。
- 因此本轮更重要的产出是**用实测纠正了 kernel 优先级**：H 侧只占 RHS 的 3%，
  operator 占 96%，后续 kernel 应全部投向 operator。

## 2. 实现内容

`build_eta_optimized` 在四次缩并前有 5 遍 `n⁴` 逐元运算，其中
`gap2[:, :, None, None] + gap2[None, None, :, :]` 还会额外物化一个 `n⁴` 广播张量。

K1 把前四步合成一次 pass，且不再物化该广播：

```text
hint0[a,b,c,d] = h4 * ex
vint [a,b,c,d] = (h4 - hint0) * (Ea - Eb + Ec - Ed) * no
```

`Ea = H2.diagonal()[a]` 由 kernel 内 4 次缓存标量 gather 得到。四次缩并
（`con42`）与 `n²` 级代数**保持不变**。

| 文件 | 作用 |
|---|---|
| `kernels/triton_eta.py` | Triton kernel、逐元回退、可用性判定 |
| `rhs_kernels.py` | `build_eta_fused`、`h_optimized_fused`、`forward/backward_axis_tail_eta` |
| `optimization.py` | `RHS_BACKENDS` 增加 `axis_tail_eta` |
| `tests/test_kernel_eta.py` | 15 项 parity / 所有权 / 接线测试 |

回退规则：非 CUDA、非 float32、`h4`/`ex`/`no` 非连续、numel 不匹配、
Triton 不可用，或设置 `QDS_DISABLE_TRITON=1` 时，自动走与 kernel 同构的
PyTorch 表达式。块大小可用 `QDS_ETA_BLOCK` 覆盖，默认 1024。

## 3. A100 实测

环境：NVIDIA A100-SXM4-40GB、PyTorch 2.5.1+cu124、Triton 3.1.0、
torchdiffeq 0.2.5、float32、TF32 关闭、`n=49`、`b=49`。

### 3.1 K1 自身

| 指标 | 基线 | K1 | 倍率 |
|---|---:|---:|---:|
| 逐元级 | 0.405 ms | **0.254 ms** | **1.60×** |
| H 侧 `h_optimized` | 2.507 ms | **2.335 ms** | **1.074×** |
| 六分量反向 RHS（无 out） | 82.732 ms | 82.591 ms | 1.002× |
| 六分量反向 RHS（out=） | 86.184 ms | 86.079 ms | 1.001× |

四组输出（H 侧、RHS、逐元、out 路径）**全部逐位相同**，`max_abs = 0`。

### 3.2 为什么收益这么小：operator 拆解

`operator_axis_tail` 总计 **40.38 ms**：

| 组成 | ms | 有效吞吐 |
|---|---:|---:|
| `d2`（2 次 matmul） | 0.06 | — |
| head 4 项 `eta4×o2`（einsum） | 7.3 | 15.2 TFLOPS |
| tail t4 contract d（addmm, M=b·n³） | 2.48 | 11.2 TFLOPS |
| tail t5 contract c（baddbmm, L=b·n²） | 3.86 | 7.2 TFLOPS |
| tail t6 contract b（baddbmm, L=b·n） | 4.92 | 5.6 TFLOPS |
| tail t7 contract a（baddbmm, L=b） | 6.17 | 4.5 TFLOPS |
| `d4 * no` 掩码 | 2.46 | — |
| 分配与其余开销 | ≈13 | — |

参照：`d4<-o4` 纯拷贝 2.1 GiB 实测 **1.74 ms / 1302 GB/s**。

两种关键事实：

1. **head 已达 FP32 峰值的 78%**（A100 FP32 19.5 TFLOPS），几乎没有 kernel 空间。
2. **tail 越"扁"越慢**：`L=b` 时每批只有 49×49 的矩阵乘，调度开销主导；
   总 tail 17.4 ms，而一次 o4 读写只要 1.74 ms。

### 3.3 失败的方案：按 s 分块吃 L2

假设：A100 L2 为 40 MiB，单个 `s` 的 `o4[s]` 为 22 MiB，分块后可让 4 次重复读命中 L2。
实测**反而更慢**：

| 规模 | 现路径 | s 分块 | 倍率 |
|---|---:|---:|---:|
| n=49,b=49 | 40.07 ms | 41.58 ms | 0.96× |
| n=49,b=17 | 14.18 ms | 14.66 ms | 0.97× |
| n=30,b=30 | 3.35 ms | 3.81 ms | 0.88× |

原因是单个 `s` 的工作集是 `o4[s]`(22 MiB) + `d4[s]`(22 MiB) = 44 MiB，已超出 40 MiB L2；
且 196 次小 kernel 启动抵消了任何复用。该方案不采纳。

## 4. 对 kernel 路线图的修正

原计划假设 H 侧约占 RHS 30%，据此安排 K2（`con42` 融合）。实测：

```text
RHS 82.6 ms = operator ~80 ms (96%) + H 侧 2.3 ms (3%) + 其他
```

因此：

| 原计划 | 修正 |
|---|---|
| K2 `con42` 四合一 | **取消**。H 侧上限仅 2.3 ms，收益 ≤2.8% |
| K3 tail 融合 | **保留并提前**，目标 17.4 → 8 ms 量级 |
| K4 head 优化 | **降级**。head 已 78% FP32 峰值，空间很小 |
| K5 8 合 1 全融合 | 保留，但预期下调 |

融合 kernel 的物理下限（`n=49,b=49`）：

```text
tail: 读 o4 ×4 (4.2 GiB) + 写 d4 ×1 (1.05 GiB) ≈ 5.25 GiB → 4.0 ms @1300 GB/s
      且计算 111 GFLOP → 5.7 ms @FP32 峰值
      合理目标 8~10 ms（当前 17.4 ms）
```

**端到端预期修正：**

| 场景 | 当前 | 融合 tail | 全融合 |
|---|---:|---:|---:|
| operator | 40 ms | ~30 ms | ~22 ms |
| RHS | 83 ms | ~72 ms | ~64 ms |
| 端到端倍率 | 1.0× | **1.15×** | **1.3×** |

原方案中"RHS 1.5~3×、端到端 1.3~2×"的估计偏乐观，应以 **1.15~1.3×** 作为规划值。

## 5. 复现

```bash
# 全量回归（含 15 项 kernel 测试）
python flow_imb_optimized/run_checks.py

# 只跑 kernel 测试
python -m unittest flow_imb_optimized.tests.test_kernel_eta -v

# A100 A/B
python diagnostics/kernel_20261106/run_eta_kernel_gpu.py \
  --n 49 --batch 49 --repeats 5 --output results/eta_n49_b49.json
```

原始结果：`diagnostics/kernel_20261106/results/eta_n49_b49.json`（待随本报告归档）。

## 6. 边界与风险

- 本报告只覆盖**单区间** RHS 与单次 operator，**不是**完整正反向长流程。
- `axis_tail_eta` 是显式可选后端，默认路径未变；前向快照会因新增源文件而失效，
  需要重建（`forward_snapshot._sources()` 已纳入 `kernels/`）。
- K1 的 Triton 路径与 PyTorch 路径在 A100 上逐位一致，但这不保证其他架构
  （如 L4/sm_89）逐位一致；换卡需重跑 `test_kernel_eta`。
- `n=49,b=49` 下 `d4` 为 1.05 GiB，任何融合 kernel 都要处理单次分配超过
  常规 kernel 工作负载的寄存器/共享内存压力。

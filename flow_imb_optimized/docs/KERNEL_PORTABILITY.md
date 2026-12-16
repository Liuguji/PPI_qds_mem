# Triton kernel 的适用范围与回退

适用于 `kernels/triton_eta.py`（η 逐元融合）与 `kernels/triton_tail.py`（t6/t7）。
核对日期：2026-11-06。

## 1. 哪些部分是通用的

kernel 里**没有写死 `n=49`、`b=49` 或 A100 的任何常量**。所有维度都通过参数传入：

| 参数 | 传入方式 | 说明 |
|---|---|---|
| `n` | `tl.constexpr` | 每个新 `n` 触发一次 JIT 编译 |
| `batch` | 运行时参数 | 不触发重编译 |
| 所有 stride | 运行时参数 | 支持非连续视图（不满足时整体回退） |
| `PAD` | `tl.constexpr = 下一个 2 的幂` | `n=49→64`、`n=65→128` |

索引算术由 `(a,b,c,d)` 逐指标展开，不依赖 `n` 的奇偶或是否为 2 的幂。

## 2. 跨规模实测（A100）

`backward_axis_tail` vs `backward_axis_tail_k`，覆盖 PAD 跳变点：

| n | 8 | 15 | 16 | 17 | 31 | 32 | 33 | 48 | 49 | 63 | 64 | 65 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PAD | 16 | 16 | 16 | 32 | 32 | 32 | 64 | 64 | 64 | 64 | 64 | 128 | 128 |
| 结果 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |

`n≥17` 全部逐位相同；`n≤16` 差 ~1e-9（BLAS 选路不同）。

## 3. 跨 GPU 的边界

| 条件 | 行为 |
|---|---|
| sm_70+（V100/A100/L4/RTX 20 系以上） | 正常走 Triton |
| sm_60 及更早（P100 等） | **自动回退**（`_capability_ok()` 返回 False） |
| Triton 未安装 / `QDS_DISABLE_TRITON=1` | 自动回退 |
| 运行期启动失败（驱动、架构、Triton 版本问题） | 捕获后**永久禁用**该进程的 kernel，并**重建整个 operator** |

回退路径是 `operator_axis_tail`，与改动前**逐位相同**，所以最坏情况等于退回旧性能，不会算错。

实测（n=49,b=49）：

```text
Triton on   66.65 ms
Triton off  76.29 ms   （== 原 axis_tail 76.28 ms，逐位相同）
```

## 4. 需要注意的三点

1. **首次调用延迟**：`n` 是 `constexpr`，每个新 `n` 第一次调用要 JIT 编译（数秒）。
   同一次运行内换 `n` 会重复编译。
2. **性能调参是 A100 专用**：`BLOCK_CD=64`、`num_warps=4` 是在 A100 上交替 A/B 选出的。
   换 L4 / RTX 等卡**正确性不受影响**，但不是最优配置，可用
   `QDS_TAIL_BLOCK_CD` / `QDS_TAIL_WARPS` 覆盖，或跑
   `diagnostics/kernel_20261106/run_tail_kernel_gpu.py --sweep` 重新选。
3. **逐位一致性依赖 GPU**：`baddbmm` 与 `einsum` 在 A100 上选同一条 cuBLAS 路径，
   所以 head 改写逐位相同；换卡后可能只到 ~1e-8。验收请用容差断言
   （`rtol=2e-5, atol=2e-6`），不要依赖 SHA-256。

## 5. 不会自动覆盖的情况

| 情况 | 行为 |
|---|---|
| `float64` / `float16` / `bfloat16` | 回退到 `operator_axis_tail`（kernel 只支持 float32） |
| `o4` 非连续 | 回退到 `operator_optimized` |
| 空 batch（`b=0`） | 回退到 `operator_optimized` |
| CPU | 回退到 PyTorch 表达式（测试用） |

扩大精度支持需要改 kernel 内的 `tl.dot` 累加类型并重新做数值验证，目前**未做**。

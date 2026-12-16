# 自写 kernel 第三步：head 的 `out=` 改写

日期：2026-11-06（Asia/Shanghai）。改动落在 `rhs_kernels.py: head_terms()`，
`operator_axis_tail` 与 `operator_axis_tail_k` 共用。

## 1. 结论

- head 四项 `eta4×o2` 中，**t0 和 t3 改写成 BLAS `out=` 直接累加进 `d4`**。
- A100 `n=49,b=49`：operator **40.07→32.34 ms（1.239×）**，
  六分量反向 RHS **82.31→66.73 ms（1.234×，−18.9%）**。
- 单区间积分 **897.7→774.2 ms（1.160×，−13.8%）**。
- **输出逐位相同**（`maxdiff = 0`），nfe 不变。
- 回归 **68/68** 通过。

## 2. 问题

`torch.einsum` 没有 `out=` 参数，所以原写法里每一次累加都要：

```text
物化 einsum 临时量（写 1.05 GiB） → 读 d4 → 读临时量 → 写 d4   ≈ 4.2 GiB
```

三次累加合计约 13.7 GiB，而单独测一次 einsum 只能看到 1.05 GiB —— 这是之前
把 head 估成 7.3 ms（实际 21.9 ms）的口径错误来源。

## 3. 改写

| 项 | 原写法 | 新写法 |
|---|---|---|
| t0 | `einsum('abcd,sdf->sabcf')` + 赋值 | `baddbmm(d4.view(b,n³,n), eta4.reshape(n³,n).expand(b,…), o2, beta=0, out=dest)` |
| t1 | `einsum('abcd,sec->sabed')` | 不变 |
| t2 | `einsum('abcd,sbf->safcd')` | 不变 |
| t3 | `einsum('abcd,sea->sebcd')` + 相减 | `addmm(d4.view(b·n,n³), o2.reshape(b·n,n), eta4.reshape(n,n³), beta=1, alpha=-1, out=dest)` |

t1/t2 收缩的是中间指标，改写成 GEMM 需要 `n` 次 Python 循环的 batched GEMM，
实测在小规模上得不偿失（n=36 时 0.84×、n=30 时 0.70×），因此保留 einsum。

**为什么不直接把四项都改成 GEMM**：t1/t2 需要 `b` 或 `n` 次 `baddbmm` 循环，
启动开销在 `n≤36` 时超过内存收益。只改 t0/t3 没有循环，在所有实测规模都赢。

## 4. 实测

| n | b | operator | RHS | 单区间 | 逐位一致 |
|---:|---:|---:|---:|---:|---|
| 49 | 49 | 40.07→**32.34 ms（1.239×）** | 82.31→**66.73 ms（1.234×）** | 897.7→774.2 ms（1.160×） | ✅ |
| 49 | 17 | 1.244× | 1.223× | 1.161× | ✅ |
| 36 | 36 | 1.231× | 1.220× | 1.158× | ✅ |
| 30 | 30 | 1.351× | 1.318× | 1.236× | ✅ |

nfe 保持不变（8/8），六分量端点 SHA-256 一致。

## 5. 与 einsum 的逐位一致性

| 规模 | GPU | CPU |
|---|---|---|
| n ≥ 30 | **逐位相同** | 约 1e-8 差异 |
| n ≤ 16 | 约 1e-10 差异 | 约 1e-10 差异 |

GPU 上 n≥30 时 `baddbmm`/`addmm` 与 `einsum` 选中同一条 BLAS 路径，结果逐位一致；
小 `n` 与 CPU 会走不同内核，只在最后几位有差异。测试据此分档断言。

## 6. 累计效果

| 阶段 | 六分量 RHS | 单区间 |
|---|---:|---:|
| 原始 einsum 实现 | 82.31 ms | 897.7 ms |
| + tail kernel (t6/t7+mask) | 73.09 ms（1.131×） | 821.0 ms（1.095×） |
| + head `out=` 改写 | **66.73 ms（1.234×）** | **774.2 ms（1.160×）** |

按反向求解占 70~100% 折算，完整 n=49 流程（stage-major 后 2.58 h）
预计降到 **约 2.23~2.32 h，节省 15~21 分钟**。该数字是推算，完整长流程尚未重跑。

## 7. 复现

```bash
python flow_imb_optimized/run_checks.py
python diagnostics/kernel_20261106/bench_final_gpu.py
python diagnostics/kernel_20261106/bench_interval_final_gpu.py
```

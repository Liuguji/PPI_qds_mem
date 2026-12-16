# t7 分块试验的证据（2026-11-15，已回撤）

**状态：试验已回撤。** 生产代码里 t7 只有旧实现；本目录是当天的测量数据与可复现材料。
实现以 [t7_tiled.patch](t7_tiled.patch) 留档，在仓库根执行 `git apply t7_tiled.patch`
即可装回（`e2e_kernel.py`、`validate.py`、`gate_sweep.py`、`compile_stats.py`、`ptxas_arch.py`
需要它；`screen.py` + `candidates.py` 自带候选实现，不需要）。

配套文档：[docs/KERNEL_T7_TILED_20261115.md](../../docs/KERNEL_T7_TILED_20261115.md)。
全部测量在 RTX 5070 Ti 16 GB（SM 12.0）、PyTorch 2.8.0+cu128、Triton 3.4.0 上完成；
`legacy` 与打补丁后的实现通过 `QDS_T7_LEGACY` 在同一进程内交替，取中位数。

| 文件 | 内容 |
| --- | --- |
| `t7_tiled.patch` | 回撤掉的那版实现（`triton_tail.py` 的部分），装回后才有分支与开关 |
| `screen_b8.json` / `screen_b49.json` | 候选筛选：legacy / BLAS / 分块 / 流式，数值 + 计时 + 编译统计 |
| `validation.json` | b=49 生产形状：20 组 leaf check、算子/RHS 计时与对照、端点、拒绝步 |
| `e2e_kernel.json` | n=33/36/41 的算子与完整 RHS A/B，n=33/36 的单区间 A/B |
| `pipeline_ab.json` | n=36 的 9 点短流程 A/B（wall、NFE、显存、数组对照与 SHA256） |
| `regressions.log` | 打补丁树上的 41 项相关回归（kernel / axis_tail / rhs_out / endpoint） |
| `full_suite.log` | 打补丁树上的整包 95 项回归：94 通过、1 项按环境跳过（`QDS_STAGE_SUM_BIG=1` 的 n=49/b=49 阶段求和对照在该卡上 OOM，属显存限制）。回撤后整包为 92 项 |
| `compile_stats.json` | 旧/新 t7 的寄存器、spill、共享内存 |
| `gate_sweep.json` / `gate_sweep.log` | n=9…33 的边界扫描：n≤32 两条路径同量级，n=33 起旧实现跳两个数量级 |
| `ptxas_arch.json` | 用 Triton 3.4 为 sm_80/90/120 交叉编译两条 kernel 的 ptxas 资源：旧写法在三个架构上都 spill，新写法都是 168 寄存器 / 0 spill |
| `t7_optimized_metadata.json`、`t7_optimized.details.txt` | 试验实现的 ncu 记录（168 regs、0 spill） |
| `summary.csv` | 上面各阶段的汇总表 |
| `screen.py`、`candidates.py` | 候选实现与筛选脚本（不依赖 patch） |
| `validate.py`、`e2e_kernel.py`、`pipeline_ab.py`、`compile_stats.py`、`gate_sweep.py`、`ptxas_arch.py` | 本目录的测量脚本（前五个需要 patch） |
| `accept_run.sh`、`run_e2e_kernel.sh`、`run_pipeline_ab.sh` | 可移植的入口脚本（`PY`、`PPI_ENV` 可覆盖） |

复现（先打补丁）：

```bash
cd flow_imb_optimized/validation/t7_tiled_20261115
git -C ../.. apply validation/t7_tiled_20261115/t7_tiled.patch   # 在仓库根装回试验实现
bash accept_run.sh          # 回归 + validation.json
bash run_e2e_kernel.sh      # e2e_kernel.json
bash run_pipeline_ab.sh     # pipeline_ab.json
python gate_sweep.py ../..  # 两条路径的 A/B（任意 CUDA 设备）
```

`t7_optimized.details.txt` 是 ncu 的 details 页导出；`.ncu-repz` 原始报告体积较大，留在实验机
`~/ppi_t7_opt_20261113_eY5oPL/`，未纳入本包。

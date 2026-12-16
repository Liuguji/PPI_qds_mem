# PPI_qds_mem

量子多体流方程与非平衡动力学研究代码。项目包含原版求解器、独立优化求解器、检查点编解码、单卡和多卡调度，以及复现脚本与验证用例。

[优化演进与实测结果](docs/优化演进与实测结果.md)按时间汇总了检查点压缩、显存消峰、算子与 RK 内核、双向共享 η 和调度规划器的实现、结果及验证范围。

## 代码入口

| 路径 | 内容 |
| --- | --- |
| [flow_imb_optimized/](flow_imb_optimized/README.md) | 当前优化求解器、运行选项、CUDA 内核和规划器 |
| [code/](code/README.md) | 原版 PyFlow 求解器、CPU/GPU 对照和模型 |
| [flow_imb_memory_study/](flow_imb_memory_study/README.md) | 独立学习版、实现说明和小规模验证 |
| [test_memory_pipeline/](test_memory_pipeline/README.md) | 原流水线复现、采样与数值验证工具 |
| [diagnostics/](diagnostics/README.md) | 历史实验补丁和部分原型实现 |

## 运行与验证

在项目根目录创建 Python 3.10–3.12 环境并安装独立优化包的依赖。基础检查只需 CPU。完整流水线需要 NVIDIA CUDA，最快路径还使用 Triton 和可用的 CUDA 编译器。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r flow_imb_optimized/requirements.txt
python -m flow_imb_optimized
python flow_imb_optimized/run_checks.py
python flow_imb_optimized/examples/single_reverse.py --run
```

原版求解器的完整依赖见 [environment.yml](environment.yml) 和 [原版运行说明](code/README.md)。

### A100 单卡与四卡对照

以下两条命令使用 2026-12-15 的 n=49 线性势配置。CUDA 序号指当前进程可见的 GPU。两条命令都加 `--intervals 81` 时，只执行原网格的前 81 个区间。

```bash
python flow_imb_optimized/examples/n49_a100_baseline.py --gpus 0 > /tmp/n49-single.json
python flow_imb_optimized/examples/n49_a100_baseline.py --gpus 0,1,2,3 \
  --compare-to /tmp/n49-single.json > /tmp/n49-four.json
```

脚本现场生成模型和网格，输出耗时、峰值显存以及结果一致性检查。历史完整对照在 A100-SXM4-40GB 上各跑一次，单卡 **3155.28 s**，四卡 **818.74 s**，加速 **3.854×**。该配置显式启用 H CUDA Graph 和反向 O 实虚合批。实验参数、比较口径以及较早版本的结果见 [优化纪要](docs/优化演进与实测结果.md)。

脚本先检查参考运行是否成功、卡数和分片是否匹配、流网格是否相同。两次运行均通过检查后才计算加速比。结果中的 `native_calls`、`grouped_t7_calls` 和 `expected_calls` 按 GPU 参数顺序列出各卡的实际和预期调用次数。旧版摘要缺少内核计数时，输出会标注 `reference_fusion_verified=false`。完整基准要求 H 阶段图实际回放，且编译环境支持原生 CUDA 头部与 Triton T7 内核。

## 实验数据与结果摘要

优化实验的检查点、数组、采样序列、运行日志、剖析文件和图表由脚本生成。建议将新实验的输出写入 `results/` 或仓库外的目录。优化纪要中标为“原归档”的路径可用于定位对应版本的实验记录。

优化求解器和学习版的上游署名与许可见 [源码声明](flow_imb_optimized/SOURCE_NOTICE.txt)。绘图字体随附 [OFL 声明](test_memory_pipeline/scripts/fonts/OFL.txt)。

早期 CPU 计时方案中的历史归档核验需要对应的原始输入及结果。缺少原始文件时会跳过相应的归档用例，配置校验和独立数值用例仍可运行。

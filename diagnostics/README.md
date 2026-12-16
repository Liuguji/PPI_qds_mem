# 历史优化实验源码

[优化演进与实测结果](../docs/优化演进与实测结果.md)记录各实验的参数、数据摘要与采纳状态。

本目录中的补丁和原型按原实验日期保存。其中一部分已进入当前求解器，一部分用于 A/B 对照或已回撤。补丁针对当时的源码，复现时应选用对应的历史基线。部分历史脚本需要另行生成输入或补齐本地实验路径。

[当前求解器](../flow_imb_optimized/README.md)提供现行运行入口。[n=49 A100 示例](../flow_imb_optimized/examples/n49_a100_baseline.py)用当前源码重新生成输入并打印小型结果摘要。

## 复核历史候选

- [位图编码](bitmap_single_gpu_20261210/benchmark.py)与 COO 共用保留规则。输入由[轨迹采集](sampling_compression_validation_20261125/run_validation.py)、[稀疏度模型](h4_sparsity_20261119/measure.py)和[基准参数](ppt_eval_20261202/common.py)生成。
- [单卡共享阶段](shared_stages_single_gpu_20261111/prototype.py)、[反向 η 广播](eta_broadcast_n49_20261119/bench.py)、[双流 H 重算](bottleneck_20261215/recompute/run.py)及[重算 CUDA Graph](scaling_20261215/recompute/recompute_graph.py)保留了各阶段的原型实现。
- [64 格点内部锚点补丁测试](n64_shard_pair_20261204/test_host_anchor_candidate.py)使用[冻结的 pipeline 源码](n64_shard_pair_20261204/fixtures/pipeline_ad43cb6d.py)在临时目录校验补丁安装和源码完整性。该文件只供历史测试使用。
- [历史四卡基准配置](scaling_20261215/n49_reference.json)提供 12 月 14 日与 15 日对照脚本所需的模型、求解参数和脚本哈希。运行历史脚本时将此文件传给 `--reference`，通过 `CUDA_VISIBLE_DEVICES` 指定本机的 GPU UUID 顺序。当前版本单卡和四卡的比较命令见[项目说明](../README.md)。

在项目根目录运行以下命令，可用 CPU 检查位图基准的依赖和历史锚点测试。

```bash
python diagnostics/bitmap_single_gpu_20261210/benchmark.py --help
python diagnostics/n64_shard_pair_20261204/test_host_anchor_candidate.py
```

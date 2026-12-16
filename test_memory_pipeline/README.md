# 原流水线复现

这里保留原版内存流水线的复现实验、数值对照、采样及绘图脚本。现行独立优化版本见 [flow_imb_optimized](../flow_imb_optimized/README.md)。

- [FRAMEWORK.md](FRAMEWORK.md) 说明检查点、重算、设备分工和 CUDA stream 依赖。
- [FORWARD_SNAPSHOT.md](FORWARD_SNAPSHOT.md) 说明正向快照的生成和复用。
- [FULL_GPU_TRAJECTORY.md](FULL_GPU_TRAJECTORY.md) 说明全 GPU 常驻轨迹对照。
- [ADAPTIVE_DESIGN.md](ADAPTIVE_DESIGN.md) 记录早期自适应方案。
- [优化演进与实测结果](../docs/优化演进与实测结果.md) 汇总性能和精度数据。

从仓库根目录运行小规模 CUDA 数值对照：

```bash
python test_memory_pipeline/scripts/test_reverse_operator_batches.py \
  --output /tmp/reverse-batch-validation
```

运行 49 格点单卡的八点显存短测：

```bash
python test_memory_pipeline/scripts/profile_converged_run.py --n 49 --gpu-ids 0 \
  --reverse-operator-batch-size 17 --segment-slots 1 --max-segment-slots 1 \
  --probe --probe-grid-points 8 --ckpt-step 3 --output /tmp/n49-reverse-batch-probe
```

短测重点是显存和输出有限性。原版求解器和当前优化包的端到端性能需分别按对应配置测量。结果文件由脚本生成，建议写入 `results/` 或项目外目录。

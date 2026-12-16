# 已验证优化的工程接入记录

日期：2026-11-11。工程入口：`flow_imb_optimized.flow_imb_memory_pipeline`；默认`optimizations=True`。

## 接入特性

1. `stage_sum_fused=True`：连续stage-major FP32/CUDA阶段加权和与base加法一次写回。非适用布局、CPU或禁用开关时保留原路径。七列RK缓冲与原自适应控制保持不变。
2. `_TupleRHSOut._perturb_time`读取`y.real.dtype`，替代为读取dtype而生成的`y.abs()`。保持实数/复数对应实类型及NEXT/PREV时间扰动行为。
3. 初始f0直写：`LowMemoryDopri5._before_integrate`使用仅作用于初始化调用的`_InitialDerivative`代理。已有initial_f0时直接返回缓存；没有缓存且存在out适配器时分配自有flat输出并调用原RHS的out路径；其余情况委托原包装器。后续调用恢复正常RHS，自适应、拒绝步、回调和初始步长搜索继续由原求解器处理。

f0适配器沿用已有`rhs_out`门槛，不新增冗余开关。适用于lowmem、tuple、非反转时间的out路径；没有out适配器时回退。直接计算O4所需条件仍由operator与stage开关共同决定。反向跨H锚点不启用导数缓存。

没有接入head双累加实验、CD32试验、flat输入复用、K拆分或精度/容限改变。当前工程包不依赖diagnostics实验模块，也不修改已安装torchdiffeq全局实现。

## 完整流程证据

单卡A100-SXM4-40GB、PyTorch2.5.1+cu124、Triton3.1.0、torchdiffeq0.2.5，n=49/b=49、linear/dim2、J=1、delta=.1、seed42、t=10、cutoff1e-3、rtol=atol=1e-6、H-only、10000点请求网格。

| 版本 | 完整wall/s | 相对上一版 |
| --- | ---: | ---: |
| 11-07基线 | 6527.935 | — |
| operator输出/端点导数复用 | 6031.900 | -7.599% |
| 阶段求和融合 | 5494.263 | -8.913% |
| dtype读取修复 | 5302.418 | -3.491% |
| 初始f0直写 | 5263.853 | -0.727% |

最新f0完整运行由ZCode实验在`/root/ppi_stage_sum_20261110/full_run_f0/`完成。工程接入保留其计算实现，本次仅修正说明并补充契约测试。此前阶段融合与dtype修复已在工程源代码中，f0直写的工作区实现已存在并经该完整运行验证。

独立核对结果：7个NPZ数组的shape/dtype及原始字节一致，无缺失键，全部有限；阶段融合、abs和f0三个版本的arrays.npz SHA256均为`6ae55996aa1fc878b21a50f4f10b737e698163d74aefa1a140c371a6f2be76ad`。正向/H重算/反向NFE=38114/37330/44477，solve次数6352/6193/6352，缓存命中6351/6034/0保持一致。allocated=34264526848 bytes、reserved=37673238528 bytes，与abs版相同。

归档只证明当前生产配置；不外推random、joint、多卡或新软件/GPU版本的逐位行为。0.727%来自一次完整对比，不提供统计置信区间；该小幅收益的来源主要是反向，不能把正向波动归于初始化优化。

本包包含`validation/engineering_20261111/`中的完整结果元数据、核验摘要及本次回归日志。大数组仍保留于服务器和原实验存档，以避免重复打包。

## 验证与回退

`python flow_imb_optimized/run_checks.py`检查独立可用性及回归。初始化路径新增检查：缓存只消费一次且不重算；无out适配器时正常委托；自动初始步长和真实拒绝步下端点、NFE与接受/拒绝轨迹一致。dtype与阶段融合沿用已有专项回归。

本次在本地离线隔离环境（PyTorch2.5.1、torchdiffeq0.2.5、CPU）执行该入口：独立目录检查通过；共92项测试，78项通过、14项CUDA测试按环境跳过，无失败。GPU生产性能与大规模数组等价性复用上面的已完成完整运行，没有在CPU环境声称重新验证GPU kernel。

随后按用户要求在服务器独立目录`/root/ppi_engineering_verify_20261111_01a1c53c/`追加验证，未覆盖生产实验目录：

- A100-SXM4-40GB、PyTorch2.5.1+cu124，开启`QDS_STAGE_SUM_BIG=1`：92项回归全部通过，无跳过，耗时40.818 s，含n=49/b=49阶段求和逐位测试。
- 与已完成5263.853 s验证的服务器版本对比，17个运行时Python文件去除docstring后的AST无差异。
- GPU实际入口n=49/b=17正向四分量、反向六分量，与关闭`rhs_out`的对照逐位相同，NFE均为7，初始化及阶段调用确实使用out路径。该独立首区间没有提供缓存，因此正向7 NFE属于预期，不代表生产缓存失效。
- n=4完整小流水线：全部检查的结果数组与算符分量相等；正向/H重算/反向NFE=50/39/57，缓存命中7/4/0，对照一致。

服务器原始日志、源码比较与短流程JSON归档于`validation/engineering_20261111/server/`。此次是当前工程快照的回归和GPU集成验证，不是重新测量90分钟完整流程的性能。

`OptimizationOptions(stage_sum_fused=False)`只回退阶段融合；`OptimizationOptions(rhs_out=False)`回退初始化与阶段out包装。`optimizations=False`继续选择reference/standard。手工回退不改变rtol/atol或H-only/joint模式。

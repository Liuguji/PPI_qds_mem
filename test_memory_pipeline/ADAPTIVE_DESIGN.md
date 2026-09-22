# 测试函数的自适应调度设计

本文档为 `flow_imb_memory_pipeline(...)` 设计 checkpoint 间隔、预取深度、GPU 分工和
CPU/GPU 交换的理论模型。目标是先给出可计算的上界和初始参数，再用运行时测量更新
模型，最后只在安全边界内调整后续任务。

## 1. 分段模型

设流时间轨迹共有 `Q` 个基本区间，两个 checkpoint 之间包含 `m` 个基本区间，
checkpoint 段数约为

\[
N_s(m)=\left\lceil\frac{Q}{m}\right\rceil .
\]

一次段处理包含四类时间：

- `t_h2d(m)`：CPU checkpoint 到重算 GPU 的传输和解码；
- `t_r(m)`：重算 GPU 从段左端点重算 Hamiltonian 轨迹；
- `t_d2d(m)`：重算 GPU 到算符 GPU 的轨迹传输；
- `t_o(m)`：算符 GPU 使用重算轨迹完成反向 H+O 联合演化。

初始模型使用“固定开销 + 随段长度线性增长”的形式：

\[
\begin{aligned}
t_{h2d}(m)&=a_{h2d}+\frac{B_{ckpt}(m)}{R_{h2d}},\\
t_r(m)&=a_r+m c_r,\\
t_{d2d}(m)&=a_{d2d}+\frac{B_{traj}(m)}{R_{d2d}},\\
t_o(m)&=a_o+m c_o.
\end{aligned}
\]

其中 `R` 是有效带宽，`B_ckpt` 是压缩 checkpoint 的字节数，`B_traj` 是重算轨迹
传输字节数，`c_r` 和 `c_o` 是每个基本区间的平均计算时间。实际实现中用 CUDA event
和 CPU wall time 估计这些参数，而不是把理论峰值带宽当作实测带宽。

重算生产者的有效时间为

\[
t_p(m)=t_{h2d}(m)+t_r(m)+t_{d2d}(m),
\]

消费者处理一个段的时间为 `t_o(m)`。预取流水线的稳态吞吐由慢的一侧决定：

\[
T_{steady}(m)\approx N_s(m)\max(t_p(m),t_o(m)).
\]

因此，单纯增加预取 slot 不能解决持续的生产者或消费者瓶颈；slot 只能隐藏启动、
短时抖动和一部分传输延迟。

## 2. checkpoint 间隔的选择

checkpoint 间隔越大，checkpoint 数量和固定调度开销越少，但单段重算轨迹、临时显存
和反向误差放大越大。首先计算候选上界：

\[
m_{mem}=\left\lfloor\frac{M_{gpu,target}-M_{live}-M_{batch}}
{K(B_{traj,2}+B_{traj,4})}\right\rfloor,
\]

其中 `K` 是同时保留的 segment slot 数量，`M_live` 是活动算符和 ODE 中间变量，
`M_batch` 是当前算符 batch 的临时内存。

反向稳定性和轨迹缓存还给出两个上界。设一个 checkpoint 段的流时间宽度为
`Delta_l_segment(m)`，反向微步数为

\[
N_{sub}(m)=\left\lceil\frac{\Delta l_{segment}(m)}
{reverse\_max\_step}\right\rceil .
\]

轨迹缓存首先要求

\[
m_{points}=\max\{m:N_{sub}(m)+1\leq replay\_max\_points\}.
\]

`reverse_max_step` 保证单个微步的局部稳定性，`replay_max_points` 保证整段不会超出
显存。实际稳定性还受反向误差累积影响，因此在运行后使用测得的端点误差 `E_H(m)`
增加经验约束 `E_H(m) <= E_max`，得到最终的 `m_stab`。这比仅依据积分器内部步数
更可靠。

安全候选间隔为

\[
m_{safe}=\min(m_{mem},m_{stab},m_{points}).
\]

在满足安全上界后，选择让生产者和消费者时间尽量接近的间隔：

\[
m^*=\arg\min_{1\le m\le m_{safe}}
\left|t_p(m)-t_o(m)\right|
+\lambda\,\frac{Q}{m}(a_p+a_o),
\]

其中第二项抑制过小间隔造成的段数和启动开销，`λ` 由 benchmark warm-up 估计。
若传输占主导，增加 `m` 通常可以摊薄固定传输开销；若反向 ODE 占主导，增加 `m`
不会消除主要瓶颈，应增加算符 GPU 或减小算符 batch 的临时开销。

当前实现的 `sqrt(grid_size)` 规则只能作为没有测量数据时的初始值。正式自适应过程
应在少量 warm-up 段之后使用上面的模型重新选择后续 checkpoint 间隔。已经生成并交给
反向阶段的 checkpoint 不再移动，避免破坏轨迹索引和数值复现。

## 3. slot 数量和预取深度

设生产者和消费者的平均段时间分别为 `t_p` 和 `t_o`，测量窗口内最大抖动为 `J`。
为了隐藏一次生产者抖动，所需的最小缓冲深度近似为

\[
K_{jitter}=1+\left\lceil\frac{J}{t_o}\right\rceil .
\]

若生产者明显更快，想让消费者在连续多个段中不等待，理论上需要

\[
K_{ahead}\geq\left\lceil\frac{t_p}{t_o}\right\rceil+1,
\]

但这只在生产者确实能持续快于消费者时有意义。若 `t_p > t_o`，增加 `K` 无法改变
稳态吞吐，只会增加内存占用。

因此动态策略为：

1. `K=2` 启动，完成若干 warm-up 段；
2. 计算 EWMA 平均时间和 p95 抖动；
3. 当队列经常为空且 `t_p < t_o` 时，增加 `K`，直到达到内存上限；
4. 当队列经常为满且 `t_p >= t_o` 时，不再增加 `K`，转而调整 checkpoint 间隔、GPU
   分工或压缩策略；
5. 连续多个窗口低占用时减少 `K`，释放 pinned host 和临时 GPU 内存。

slot 数量受硬约束限制：

\[
K(B_{host,slot}+B_{gpu,slot})
\leq M_{host,target}+M_{gpu,target}-M_{live}.
\]

实际修改只在当前段完成、所有相关 CUDA event 已记录之后发生，避免复用仍在 DMA 或
kernel 使用的 buffer。

## 4. CPU checkpoint、D2H 和压缩

正向阶段的 checkpoint 写入有三个串联环节：GPU 计算、D2H、CPU 压缩。记单个
checkpoint 的时间为 `t_fwd`、`t_d2h` 和 `t_c`。若

\[
t_{d2h}+t_c > t_{fwd},
\]

CPU 队列最终会积满，异步 D2H 不能继续隐藏开销。此时按以下顺序处理：

1. 增大 checkpoint 间隔，降低 checkpoint 产生频率；
2. 选择更快的压缩方式或把压缩迁移到 GPU；
3. 增加 CPU worker，但受内存和 CPU 核数限制；
4. 只有在总内存允许时增加 pinned staging buffer。

CPU staging 深度上限为

\[
K_{cpu}=\left\lfloor\frac{M_{pinned,target}}
{B_{raw,checkpoint}}\right\rfloor.
\]

长期 checkpoint 应尽快从 pinned staging 转为 pageable CPU 存储，避免把整条轨迹锁在
物理内存中。

## 5. GPU 数量的分配模型

设可用 GPU 总数为 `G`。至少需要一个算符 GPU；当 `G=1` 时，重算和算符反向共享
同一张卡，只能通过 stream 尝试局部重叠。当 `G>=2` 时，将 GPU 分成重算集合 `G_r`
和算符集合 `G_o`：

\[
G_r+G_o=G,\qquad G_o\geq1.
\]

若算符状态不切分，额外算符 GPU 只能用于 batch 并行或不产生收益；若按 site 切分，
算符计算时间近似为

\[
t_o(G_o)=a_o+\frac{n}{G_o}c_o+t_{broadcast}(G_o).
\]

重算生产能力近似为

\[
R_p(G_r)=\frac{G_r}{t_p(m)},
\]

但只有在段之间可以安全乱序预取时才成立。算符反向演化仍按段顺序消费，因此不能
简单把 GPU 数量乘到最终吞吐上。

运行时选择使下面的估计吞吐最大、同时满足显存和 peer-transfer 约束的分配：

\[
\max_{G_r,G_o}\min\left(R_p(G_r),\frac{1}{t_o(G_o)}\right).
\]

初始规则：

- `G=1`：单卡交替重算和反向演化；
- `G=2`：一张重算 GPU、一张算符 GPU；
- `G>=3`：先保留一张算符 GPU，其余用于重算；若测得算符阶段是瓶颈，再把 GPU
  转移给算符 batch；
- 如果 peer 传输速度不足以抵消并行计算收益，则回退到单算符 GPU。

每个窗口比较“增加一张重算 GPU”和“增加一张算符 GPU”的预测吞吐，只有收益超过
阈值且迁移成本可接受时才重新分配。GPU 迁移应在 segment 边界进行，不能在一个 ODE
solve 中途迁移活动算符状态。

## 6. 运行时测量与控制循环

每个阶段维护指数加权平均值：

\[
\hat t_{new}=(1-\alpha)\hat t_{old}+\alpha t_{obs},
\qquad \alpha\in[0.1,0.3].
\]

需要测量：

- 正向 joint ODE 的每区间时间；
- checkpoint D2H、CPU 压缩和待处理队列深度；
- checkpoint H2D、重算 ODE、D2D 和反向 joint ODE 时间；
- slot 空/满次数、消费者等待时间、生产者等待时间；
- 每张 GPU 的显存峰值、活动算符 batch 大小和 CUDA event 时间。

控制循环只在安全边界调整：

1. warm-up 阶段使用保守的 `m`、`K=2` 和调用者指定的 GPU 集合；
2. 每 `W` 个 segment 更新 EWMA 和 p95；
3. 用内存约束筛掉不可行候选；
4. 在剩余候选中选择预测总时间最小的策略；
5. 对新策略设置滞回阈值，例如预测收益低于 10% 时不切换，避免频繁抖动；
6. 保存每次调整的原因、旧值、新值和测量数据，写入结果字典。

影响数值正确性的参数（`rtol`、`atol`、`reverse_max_step`、停止阈值）不能仅因性能
测量而放宽。它们只能由误差估计和用户精度要求驱动；调度器只调整 checkpoint、slot、
batch、压缩位置和 GPU 分工。

## 7. 实现顺序

1. 先增加统一的运行时 telemetry：阶段时间、队列 occupancy、带宽、显存和等待原因。
2. 实现固定 checkpoint 下的动态 slot 调整，并验证不会复用未完成的 CUDA buffer。
3. 实现基于内存和 measured throughput 的 checkpoint 间隔选择。
4. 扩展 GPU 分配器，先支持任意数量 GPU 的重算 worker，再支持算符 batch 切分。
5. 最后将上述策略接入完整自适应控制循环，并用相同输入比较静态和自适应版本。

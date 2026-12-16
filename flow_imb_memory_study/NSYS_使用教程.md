# Nsight Systems（nsys）使用教程：从采集到看懂时间线

> 新版（A100，2026-11-10 实测）的数据解读教程：
> NSYS_NCU_数据解读教程_20261110.md（历史归档）。
> 本文件保留为 GUI 操作入门。

面向第一次用 nsys 的同学。目标：采集本项目 RHS kernel 的性能数据，并在
Nsight Systems GUI 里找到“时间花在哪个 kernel、哪次启动、哪段空隙”。

- 采集机：`gpu-host`（RTX 5070 Ti，16 GB，sm_120）
- nsys 路径：`/usr/local/cuda-13.2/bin/nsys`（版本 2025.6.3）
- 采集脚本：`flow_imb_memory_study/tools/nsys_bench.py`
- 统计脚本：`flow_imb_memory_study/tools/nsys_stats.sh`

## 1. nsys 是什么，能回答什么问题

nsys 是**系统级**时间线采样器，不是单 kernel 的深挖工具（那是 ncu）。它回答：

| 问题 | nsys 里看哪里 |
|---|---|
| GPU 上一共跑了哪些 kernel，各占多少时间 | Statistics → GPU Kernels / 时间线上的 CUDA HW 行 |
| 两次 kernel 之间为什么有空隙 | 时间线放大看 CUDA HW 行的空白 + CUDA API 行 |
| 时间花在 cuBLAS 还是我自己的 Triton kernel | kernel 名字（`ampere_sgemm`/`cutlass` vs `_four_body`） |
| CPU 端是不是瓶颈（launch 太多、同步太多） | CUDA API 行、OS Runtime 行、`cudaDeviceSynchronize` |
| 有没有意外的 H2D/D2H 拷贝 | Memory 行 / `cuda_gpu_mem_time_sum` |
| 我标记的每段代码耗时多少 | NVTX 行（本项目的 `micro/optimized` 等） |

一句话：**nsys 看“宏观时间去哪了”，ncu 看“单个 kernel 内部为什么慢”。**

## 2. 采集：三条命令

```bash
# ① 只看 8 项四次缩并的微基准（最适合判断要不要写 kernel）
nsys profile -t cuda,nvtx,cublas --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o rhs_micro \
    ~/.venvs/ppi/bin/python tools/nsys_bench.py \
    --mode micro --n 49 --batch 8 --iters 20

# ② 整条反向 ODE 的时间线（看 RHS 在积分器里占多少）
nsys profile -t cuda,nvtx,cublas --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o backward_ode \
    ~/.venvs/ppi/bin/python tools/nsys_bench.py \
    --mode ode --n 30 --batch 8 --delta 0.01

# ③ 导出可以直接用 Excel 看的 CSV
tools/nsys_stats.sh rhs_micro.nsys-rep
```

参数解释：

| 参数 | 含义 |
|---|---|
| `-t cuda,nvtx,cublas` | 采 CUDA 活动、我们的 NVTX 标记、cuBLAS 调用。默认还会采 OS runtime，噪声大 |
| `--capture-range=cudaProfilerApi` | 只采脚本里 `cudaProfilerStart()` 到 `Stop()` 之间，跳过 import/初始化 |
| `--capture-range-end=stop` | 采集结束就停止，不等到进程退出 |
| `-o rhs_micro` | 输出 `rhs_micro.nsys-rep` |
| `--iters 20` | 每个后端重复 20 次；太多会让报告很大 |

有三次预热（`--warmup 3`），所以 Triton 的首次编译、cuBLAS 的首次算法选择
不会被算进采集区间。

## 3. 把文件拿回本机

```bash
# 在 Mac 上执行
mkdir -p ~/Downloads/ppi_nsys
scp gpu-host:~/ppi_nsys/rhs_micro.nsys-rep ~/Downloads/ppi_nsys/
scp gpu-host:~/ppi_nsys/rhs_micro.kern_sum.csv ~/Downloads/ppi_nsys/
scp gpu-host:~/ppi_nsys/rhs_micro.stats.txt ~/Downloads/ppi_nsys/
```

`.nsys-rep` 是二进制报告，只能在 **Nsight Systems GUI** 里打开；
CSV/TXT 可以先快速扫一眼。

## 4. 安装 GUI（Mac）

1. 打开 <https://developer.nvidia.com/nsight-systems> ，下载 macOS 版 dmg；
2. 拖进“应用程序”，首次打开若提示“无法验证开发者”，去
   `系统设置 → 隐私与安全性` 点“仍要打开”；
3. 双击 `.nsys-rep`，或打开 App 后 `File → Open`。

GUI 只负责**看**报告，版本不必和采集端完全一致；采集端 2025.6 的报告，
用 2025.6 或更新的 GUI 打开最稳。

## 5. 看懂界面：五个区域

打开报告后，默认布局是：

```text
┌─────────────────────────────────────────────────────────────┐
│ ① 工具栏：时间范围、缩放、寻找、过滤                        │
├─────────────────────────────────────────────────────────────┤
│ ② 时间线（Timeline）                                        │
│   NVTX 行        │micro/optimized│micro/axis_tail│...       │
│   CUDA HW 行     ████ ██  ███████                            │
│   Stream 行      ██ ████                                     │
│   CUDA API 行    ▪▪▪▪▪▪▪▪▪▪                                  │
│   OS Runtime 行  ..                                          │
├─────────────────────────────────────────────────────────────┤
│ ③ 详情面板（选中某个 kernel 后的属性：grid/block、耗时、stream）│
├─────────────────────────────────────────────────────────────┤
│ ④ Events View：所有事件的可排序列表（可导出 CSV）             │
├─────────────────────────────────────────────────────────────┤
│ ⑤ Statistics 视图：按名字聚合的汇总表（最常用）               │
└─────────────────────────────────────────────────────────────┘
```

### 5.1 第一眼：Statistics → GPU Kernels

底部切到 `Statistics` 标签，左侧选 `GPU Kernels`（或 `CUDA GPU Kernel Summary`）：

- 按 **Total Time** 降序排，最上面的就是热点；
- 关注三列：`Total Time`、`Instances`（调用次数）、`Avg`（单次平均）；
- 本项目的期望结果：
  - 基线后端：大量 `ampere_sgemm_*` / `cutlass::Kernel` / `elementwise_kernel`
    （`einsum` 和 `mul_` 被拆成的 kernel）；
  - `fused` 后端：出现 `_four_body` 这个 Triton kernel，`Instances` 应该明显更少；
- 如果 `_four_body` 的平均耗时 **大于** 对应那几个 sgemm 之和，说明手写
  kernel 还没赢，先别继续优化。

### 5.2 第二眼：NVTX 行对齐后端

时间线顶部会有 `micro/reference`、`micro/optimized`、`micro/axis_tail`、
`micro/fused` 四条 NVTX 区间。把鼠标放到区间上会显示持续时间；
右键 → `Zoom to Range` 可以把该段铺满屏幕。

对比方法：依次放大每段，看：

1. CUDA HW 行里 kernel 的**总填充度**（空隙多 = 启动开销/CPU 跟不上）；
2. kernel 数量（`fused` 应该少很多，理想是每次调用 2~3 个 kernel）；
3. 是否有 `cudaMemcpy` / `memset` 出现在意外位置。

### 5.3 第三眼：找空隙（launch overhead）

放大到单次调用，看 CUDA HW 行中两个 kernel 之间是否有明显空白：

- 空白 < 5 µs：正常；
- 空白几十 µs 且每个 kernel 都出现：Python/CUDA API 启动开销，
  这时融合 kernel 减少 kernel 数**比**优化单个 kernel 更值钱；
- 空白处在上方 CUDA API 行有长条：CPU 端瓶颈，看是不是 `torch.empty`
  （分配器）或同步调用。

### 5.4 第四眼：Events View 导出

`Events View` 里可以用列头排序、筛选 `Event Type = CUDA Kernel`，
然后右键 `Export to CSV`。适合把某一段的 kernel 序列贴进报告。

### 5.5 常用操作速查

| 操作 | 快捷键 / 方式 |
|---|---|
| 放大 / 缩小 | 鼠标滚轮，或 `Ctrl + 滚轮` |
| 平移 | 按住中键拖动，或拖动时间轴 |
| 适配全部时间 | `Ctrl + 0`（View → Fit to Window） |
| 选中一个 kernel 看属性 | 单击，右侧/下方显示 grid、block、寄存器、耗时 |
| 只看某个 stream | 左侧行名旁的过滤图标 |
| 搜索 kernel 名 | 工具栏放大镜，输入 `sgemm`、`_four_body` |
| 统计汇总 | 底部 `Statistics` 标签 |

## 6. 判读标准（本项目专用）

用 `rhs_micro.stats.txt` 里的 `cuda_gpu_kern_sum` 做第一步判断：

```text
fused 总 kernel 时间 / reference 总 kernel 时间  < 1   → 融合有收益
fused 的 _four_body 单次耗时 vs optimized 的 sgemm 总和 → 决定是否继续
```

再看 `cuda_api_sum`：

- `cudaLaunchKernel` 次数从几百降到几十 → 融合确实减少了启动；
- `cudaDeviceSynchronize` 次数多 → 有隐式同步，可能是 `.item()` 或
  `torch.cuda.synchronize()` 混进了热点路径。

最后看 `nvtx_sum`：四个后端的区间总时长，应该和脚本打印的
`per_call_ms` 对得上。对不上说明采集区间没包住全部迭代。

## 7. 常见坑

| 坑 | 现象 | 处理 |
|---|---|---|
| 把 import/初始化也采进去 | 报告里前几秒全是 cuInit/加载 so | 用 `--capture-range=cudaProfilerApi` |
| 没预热 | 第一个 Triton kernel 特别慢（JIT 编译） | `--warmup 3`，或先跑一遍再采 |
| iters 太大 | 报告几个 GB，GUI 卡死 | 20~50 次足够 |
| 只看总时间不看次数 | 误判 | 同时看 `Instances` 和 `Avg` |
| 在有其他进程的卡上采 | 时间线混入别人的 kernel | 采前 `nvidia-smi` 确认占用 |
| 报告版本比 GUI 新 | GUI 打不开 | 升级 GUI，或采集端加 `--force-overwrite` 后用同版本 |

## 8. 一次完整流程（照着做）

```bash
# 1. 登录
ssh gpu-host

# 2. 进项目
cd ~/ppi_nsys/flow_imb_memory_study

# 3. 确认 GPU 空闲
nvidia-smi

# 4. 采集微基准
/usr/local/cuda-13.2/bin/nsys profile -t cuda,nvtx,cublas \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o ~/ppi_nsys/rhs_micro \
    ~/.venvs/ppi/bin/python tools/nsys_bench.py \
    --mode micro --n 49 --batch 8 --iters 20

# 5. 导出 CSV 摘要
tools/nsys_stats.sh ~/ppi_nsys/rhs_micro.nsys-rep

# 6. 回本机拉取
exit
scp -r gpu-host:~/ppi_nsys/rhs_micro* ~/Downloads/ppi_nsys/
```

然后在 Mac 上用 Nsight Systems GUI 打开 `.nsys-rep`，按第 5 节的
“第一眼 → 第二眼 → 第三眼”顺序看即可。

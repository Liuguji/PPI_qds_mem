"""Render the documented CPU/GPU framework as SVG, PDF and PNG.

This script draws documentation only; it does not import or run the simulator.
Run with the project's qds_venv_torch environment.
Use --language zh for a separate Chinese figure with portable outlined SVG text.
"""
import argparse
from pathlib import Path
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from matplotlib.path import Path as MplPath


LABELS_ZH = {
    'CPU–GPU flow-equation simulation framework': 'CPU–GPU 流方程量子动力学模拟框架',
    'Current implementation · flow_imb_memory_pipeline': '存储优化 × 执行优化',
    'CPU HOST': 'CPU 主机侧',
    'Grid & task control\nTiming / memory statistics\nPrefetch and batch updates':
        '运行调度\n预取 · 负载调整',
    'Pinned D2H\nstaging': '锁页缓冲\nD2H',
    'Checkpoint collection\nPageable CPU memory\nEncoded H + format tags':
        '压缩采样点\nCPU 普通内存',
    'CPU prefetch worker\nPinned H2D slots\nCapacity ≥ 2':
        '异步预取\n锁页缓冲 ≥ 2',
    'Returned CPU results\nFinal H ← sampling GPU S\nDensity, I ← GPU R':
        '最终结果\nH · 密度 · 不平衡度',
    'copy': '',
    'stage': '',
    '01  Initialization  /  02  Forward flow': '01  初始化  /  02  正向流',
    '03  Physical time': '03  物理时间演化',
    '04  Reverse flow': '04  反向流',
    'Build H on the first selected GPU; replicate H\nCreate each GPU’s local site-operator batch':
        'GPU 初始化 H 与算符\nH 副本分发 · 算符均分',
    'Sampling GPU S': '采样 GPU S',
    'Other GPUs': '其他 GPU',
    'Dynamic H + Oₛ\nForward ODE': '动态 H + Oₛ\n正向 ODE',
    'Dynamic H + Oɢ\nForward ODE': '动态 H + Oɢ\n正向 ODE',
    'H snapshot': 'H 快照',
    'H4 encoding\ndense / COO / rSVD\nSmallest valid size':
        'H4 压缩编码\ndense / COO / rSVD\n选择最小有效载荷',
    'ready event': '就绪事件',
    'Separate codec stream': '独立编码流',
    'Own H replica\nOwn O batch': '本卡 H 副本\n本卡算符批次',
    'No duplicate\ncheckpoint writes': '不重复保存\n采样点',
    'H2-only stop by default': '默认仅按 H2 判断停止',
    'Async D2H': '异步 D2H',
    'Every GPU': '每张 GPU',
    'Batched evolution\nin diagonal basis': '批量演化\n（对角基）',
    'Local Oɢ(t)': '本地 Oɢ(t)',
    'Real': '实部',
    'Imag.': '虚部',
    'Float tensors': '浮点张量',
    'No all-site gathering': '',
    'Encoded checkpoint\nGPU prefetch slots': '编码采样点\nGPU 预取槽',
    'Async H2D': '异步 H2D',
    'Final H reused from GPU S\nD2D only if S ≠ R':
        '复用最终 H',
    'R: H-recompute GPU': 'R：H 重算 GPU',
    'Other operator GPUs': '其他算符 GPU',
    'ONE compute stream · serial': '同一计算流 · 顺序执行',
    'Decode H checkpoint': '② 采样点解压',
    'Replay missing H points\nReuse saved endpoints': '① 短段轨迹重算\n复用已存端点',
    'H + local Oʳ / Oⁱ reverse': 'H + Oʳ / Oⁱ 联合反向',
    'Dense segment in GPU memory': '短段 H · 显存',
    'Dense segment buffer\nP2P / NVLink when available':
        '短段 H 缓冲\nP2P / NVLink（可用时）',
    'Keep local operator states\nUpdate batches only\nat segment boundaries':
        '按负载分配算符\n段边界调整',
    'Each GPU: local density and imbalance contribution\nGPU R: assemble Density and sum contributions':
        '各 GPU 局部计算 → R 汇总\n密度 · 不平衡度',
    'Cross-segment overlap': '跨段流水重叠',
    'R replays the next block after its local O finishes;\nother GPUs may still reverse the previous block.':
        'R 下一段重算 ∥ 其他 GPU 当前段反向',
    'S: fewest forward operators, then smallest GPU ID.   R: first selected GPU.   S and R may coincide.':
        'S：采样 GPU；R：重算 GPU。两者可为同一卡。',
    'Original flow grid · saved H endpoints reused · H-only ODE error norm · GPU count set by the caller':
        '存储优化：轨迹采样 + 采样点压缩     执行优化：算符批处理 + 多 GPU 流水线',
    'Data transfer': '数据传输',
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--language', choices=('en', 'zh'), default='en',
                    help='Figure language; Chinese outputs use a separate _zh basename.')
args = parser.parse_args()
FONT_FAMILIES = ['DejaVu Sans']
if args.language == 'zh':
    # Bundled OFL font subsets keep Chinese rendering reproducible offline.
    font_dir = Path(__file__).resolve().parent / 'fonts'
    for weight in ('Regular', 'Bold'):
        font_manager.fontManager.addfont(font_dir / f'PPIFrameworkSC-{weight}.ttf')
    FONT_FAMILIES = ['PPI Framework SC', 'DejaVu Sans']

OUT = Path(__file__).resolve().parents[1] / 'figures'
INK = '#243442'
BLUE = '#356b93'
GREY = '#6b7680'
CPU = '#e7eff7'
GPU = '#edf3e7'
BUFF = '#f9e8d6'
CODEC = '#fff1ca'
SAMPLED = '#e4eef8'
WHITE = '#ffffff'
W, H = 2000, 1390
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=WHITE)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis('off')
if args.language == 'zh':
    # Enclose the title, resource panels and legend with one overall frame.
    ax.set_xlim(-24, W + 24)
    ax.set_ylim(H + 24, -24)
    ax.add_patch(Rectangle((-12, -12), W + 24, H + 24,
                           fill=False, edgecolor=INK, linewidth=1.3, zorder=1))
text_bounds = []


def label(x, y, text, size=25, weight='normal', color=INK, align='center', width=None):
    if args.language == 'zh':
        text = LABELS_ZH.get(text, text)
    item = ax.text(x, y, text, fontsize=size * .72, weight=weight,
                   color=color, ha=align, va='center', fontfamily=FONT_FAMILIES,
                   linespacing=1.35, zorder=5)
    if width is not None:
        text_bounds.append((item, width, text))
    return item


def box(x, y, w, h, fill=WHITE, edge=INK, dash=False, radius=5, lw=1.5):
    patch = FancyBboxPatch((x, y), w, h,
                          boxstyle=f'round,pad=0,rounding_size={radius}',
                          facecolor=fill, edgecolor=edge, linewidth=lw,
                          linestyle=(0, (5, 4)) if dash else '-', zorder=2)
    ax.add_patch(patch)
    return patch


def node(x, y, w, h, text, fill=WHITE, size=25, weight='normal'):
    box(x, y, w, h, fill)
    label(x + w / 2, y + h / 2, text, size, weight, width=w - 18)


def arrow(points, color=INK, dash=False, lw=1.8):
    path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
    patch = FancyArrowPatch(path=path, arrowstyle='-|>', mutation_scale=13,
                            linewidth=lw, color=color,
                            linestyle=(0, (5, 4)) if dash else '-', zorder=4)
    ax.add_patch(patch)


def grid_icon(x, y, color, name):
    for row in range(3):
        for col in range(3):
            ax.add_patch(Rectangle((x + col * 17, y + row * 17), 17, 17,
                                   facecolor=color if row == col else WHITE,
                                   edgecolor=INK, linewidth=.7, zorder=3))
    label(x + 25.5, y + 75, name, 23)


def forward_zh():
    """Highlight the two storage layers within the sampling GPU's envelope."""
    node(65, 498, 590, 94,
         'Build H on the first selected GPU; replicate H\nCreate each GPU’s local site-operator batch',
         GPU, 26)
    arrow([(250, 592), (250, 625)])
    arrow([(555, 592), (555, 625)])
    box(65, 630, 370, 500, GPU)
    box(455, 630, 200, 500, GPU)
    label(250, 656, 'Sampling GPU S', 25, 'bold')
    label(555, 656, 'Other GPUs', 25, 'bold')
    node(85, 687, 330, 60, 'H + Oₛ 联合正向', size=26)
    node(475, 687, 160, 76, 'H + Oɢ\n联合正向', size=25)

    # Layer 1 keeps a subset of flow-grid states, rather than every H state.
    box(85, 777, 330, 127, SAMPLED, BLUE)
    label(250, 802, '① 轨迹采样存储', 25, 'bold')
    ax.plot([116, 384], [840, 840], color='#aab9c8', linewidth=1.2, zorder=3)
    for index in range(13):
        x = 116 + index * 268 / 12
        if index in (0, 4, 8, 12):
            ax.add_patch(Rectangle((x - 5.5, 834.5), 11, 11,
                                   facecolor=BLUE, edgecolor=BLUE, zorder=4))
        else:
            ax.add_patch(Circle((x, 840), 3.5, facecolor=WHITE,
                                edgecolor='#aab9c8', linewidth=1, zorder=4))
    label(250, 879, '仅保留采样点 · 减少点数', 22)
    arrow([(250, 747), (250, 777)])
    arrow([(250, 904), (250, 928)])

    # Layer 2 chooses an eligible representation per sampled H4 tensor.
    # Parallel boxes denote alternatives, not simultaneous codec execution.
    box(85, 928, 330, 185, CODEC, '#a7893d')
    label(250, 954, '② 采样点压缩存储', 25, 'bold')
    label(250, 983, 'H4 择小编码 · H2 原样', 20)
    for x, text in ((100, '稠密\ndense'), (205, '稀疏\nCOO'), (310, '低秩\nrSVD')):
        node(x, 1004, 90, 60, text, WHITE, 20)
    ax.plot([145, 250, 355], [1074, 1074, 1074], color=INK, linewidth=1, zorder=3)
    for x in (145, 250, 355):
        ax.plot([x, x], [1064, 1074], color=INK, linewidth=1, zorder=3)
    arrow([(250, 1074), (250, 1082)], lw=1.2)
    label(250, 1096, '最小有效表示 + 格式标识', 20, width=305)

    # The other forward GPUs hold only their H copy and local operators.
    label(555, 822, '算符批处理', 24, 'bold')
    for offset in (16, 8, 0):
        box(512 + offset, 872 + offset, 68, 52, WHITE, BLUE, radius=2, lw=1)
    label(546, 898, 'Oɢ', 25, 'bold')
    label(555, 974, '本地 H 副本', 22)

    # Encoded samples leave GPU S through a separate transfer channel.
    arrow([(415, 1096), (444, 1096), (444, 611), (705, 611),
           (705, 403), (584, 403), (584, 288)], BLUE, lw=2)
    label(485, 401, 'Async D2H', 23, color=BLUE)


label(40, 35, 'CPU–GPU flow-equation simulation framework', 33, 'bold', align='left')
label(1960, 35, 'Current implementation · flow_imb_memory_pipeline', 22, color=GREY, align='right')

# CPU memory is shared across the GPU phases, not an H/O initialization site.
box(40, 82, 1920, 257, CPU)
label(60, 111, 'CPU HOST', 26, 'bold', align='left')
node(60, 146, 360, 165,
     'Grid & task control\nTiming / memory statistics\nPrefetch and batch updates', size=24)
node(480, 165, 205, 122, 'Pinned D2H\nstaging', BUFF, 26)
node(755, 146, 380, 165,
     'Checkpoint collection\nPageable CPU memory\nEncoded H + format tags', WHITE, 25)
node(1190, 155, 270, 147,
     'CPU prefetch worker\nPinned H2D slots\nCapacity ≥ 2', BUFF, 24)
node(1540, 146, 390, 165,
     'Returned CPU results\nFinal H ← sampling GPU S\nDensity, I ← GPU R', WHITE, 24)
arrow([(685, 225), (755, 225)], BLUE)
label(719, 192, 'copy', 20, color=BLUE)
arrow([(1135, 225), (1190, 225)], BLUE)
label(1162, 192, 'stage', 20, color=BLUE)

# Phase envelopes group actual resources rather than ordinary flowchart nodes.
box(40, 425, 640, 727, '#fbfcf9', GREY, dash=True)
box(730, 425, 280, 727, '#fbfcf9', GREY, dash=True)
box(1060, 425, 900, 727, '#fbfcf9', GREY, dash=True)
label(60, 458, '01  Initialization  /  02  Forward flow', 27, 'bold', align='left')
label(870, 457, '03  Physical time', 27, 'bold')
label(1508, 457, '04  Reverse flow', 29, 'bold')

if args.language == 'zh':
    forward_zh()
else:
    node(65, 498, 590, 112,
         'Build H on the first selected GPU; replicate H\nCreate each GPU’s local site-operator batch', GPU, 26)
    arrow([(207, 610), (207, 645)])
    arrow([(515, 610), (515, 645)])

    box(65, 650, 285, 480, GPU)
    box(375, 650, 280, 480, GPU)
    label(207, 679, 'Sampling GPU S', 25, 'bold')
    label(515, 679, 'Other GPUs', 25, 'bold')
    node(85, 710, 245, 101, 'Dynamic H + Oₛ\nForward ODE', size=27)
    node(395, 710, 240, 101, 'Dynamic H + Oɢ\nForward ODE', size=27)
    node(85, 848, 245, 57, 'H snapshot', BUFF, 26)
    node(85, 951, 245, 124, 'H4 encoding\ndense / COO / rSVD\nSmallest valid size', CODEC, 23)
    arrow([(207, 811), (207, 848)])
    arrow([(207, 905), (207, 951)])
    label(207, 928, 'ready event', 19, color=GREY)
    label(207, 1103, 'Separate codec stream', 21)
    label(515, 868, 'Own H replica\nOwn O batch', 27)
    label(515, 972, 'No duplicate\ncheckpoint writes', 24, color=GREY)
    label(515, 1085, 'H2-only stop by default', 20, color=GREY)

    # D2H uses a side channel so it never appears to initialize H on the CPU.
    arrow([(330, 1014), (361, 1014), (361, 628), (705, 628),
           (705, 403), (584, 403), (584, 288)], BLUE, lw=2)
    label(485, 401, 'Async D2H', 23, color=BLUE)

# Per-device physical-time computation; the cross-panel arrows denote state
# continuity, not an operator gather onto the sampling or recompute GPU.
node(752, 650, 236, 432, ' ', GPU)
label(870, 681, 'Every GPU', 26, 'bold')
label(870, 754, 'Batched evolution\nin diagonal basis', 25)
label(870, 856, 'Local Oɢ(t)', 29, 'bold')
grid_icon(793, 917, '#d9e7f5', 'Real')
grid_icon(897, 917, '#e5edd7', 'Imag.')
label(870, 1050, 'Float tensors', 25)
if args.language == 'zh':
    arrow([(635, 725), (752, 725)])
    label(694, 699, 'Oɢ', 24)
else:
    arrow([(635, 765), (752, 765)])
    label(694, 739, 'Oɢ', 24)
arrow([(988, 754), (1060, 754)])
label(1023, 712, 'Oɢ(t)', 21)
label(870, 1110, 'No all-site gathering', 20, color=GREY)

# Reverse GPU roles. R can be the same physical GPU as S.
node(1110, 523, 350, 88, 'Encoded checkpoint\nGPU prefetch slots', BUFF, 27)
arrow([(1325, 302), (1325, 395), (1285, 395), (1285, 523)], BLUE, lw=2)
label(1430, 402, 'Async H2D', 24, color=BLUE)
label(1713, 556, 'Final H reused from GPU S\nD2D only if S ≠ R', 24)

box(1080, 648, 410, 483, GPU)
box(1520, 648, 420, 483, GPU)
label(1285, 680, 'R: H-recompute GPU', 27, 'bold')
label(1730, 680, 'Other operator GPUs', 26, 'bold')
box(1097, 712, 376, 400, WHITE, GREY, dash=True)
label(1285, 736, 'ONE compute stream · serial', 22, 'bold')
node(1110, 769, 350, 60, 'Decode H checkpoint',
     CODEC if args.language == 'zh' else BUFF, 27)
node(1110, 877, 350, 78, 'Replay missing H points\nReuse saved endpoints',
     SAMPLED if args.language == 'zh' else WHITE, 25)
node(1110, 1027, 350, 62, 'H + local Oʳ / Oⁱ reverse', WHITE, 24)
arrow([(1285, 611), (1090, 611), (1090, 798), (1110, 798)], BLUE)
arrow([(1285, 829), (1285, 877)])
if args.language == 'zh':
    arrow([(1285, 955), (1285, 1027)])
    label(1304, 989, 'Dense segment in GPU memory', 20, align='left')
else:
    arrow([(1285, 955), (1285, 976), (1118, 976), (1118, 1010), (1285, 1010), (1285, 1027)])
    label(1290, 989, 'Dense segment in GPU memory', 20)
node(1542, 877, 376, 78, 'Dense segment buffer\nP2P / NVLink when available', BUFF, 24)
node(1542, 1027, 376, 62, 'H + local Oʳ / Oⁱ reverse', WHITE, 25)
label(1730, 773, 'Keep local operator states\nUpdate batches only\nat segment boundaries', 25)
arrow([(1460, 914), (1542, 914)], BLUE, lw=2)
label(1501, 864, 'D2D', 21, color=BLUE)
arrow([(1730, 955), (1730, 1027)])

# Reverse output: local GPU reductions precede the small cross-device gather.
node(1105, 1190, 745, 87,
     'Each GPU: local density and imbalance contribution\nGPU R: assemble Density and sum contributions', CPU, 25)
arrow([(1285, 1131), (1285, 1190)])
arrow([(1730, 1131), (1730, 1190)])
arrow([(1850, 1234), (1980, 1234), (1980, 236), (1930, 236)], BLUE, lw=2)
label(1967, 1180, 'D2H', 20, color=BLUE, align='right')

label(50, 1198, 'Cross-segment overlap', 25, 'bold', align='left')
label(50, 1245, 'R replays the next block after its local O finishes;\nother GPUs may still reverse the previous block.',
      25, align='left')

label(40, 1324,
      'S: fewest forward operators, then smallest GPU ID.   R: first selected GPU.   S and R may coincide.',
      24, align='left')
label(40, 1362,
      'Original flow grid · saved H endpoints reused · H-only ODE error norm · GPU count set by the caller',
      23, color=GREY, align='left')
arrow([(1560, 1355), (1625, 1355)], BLUE)
label(1638, 1355, 'Data transfer', 22, color=BLUE, align='left')

fig.canvas.draw()
renderer = fig.canvas.get_renderer()
for item, width, text in text_bounds:
    actual = item.get_window_extent(renderer).width
    if actual > width + 1:
        new_size = item.get_fontsize() * width / actual
        if new_size < 14:
            raise ValueError(f'Text exceeds its box: {text!r}: {actual:.1f} > {width}')
        item.set_fontsize(new_size)
OUT.mkdir(parents=True, exist_ok=True)
matplotlib.rcParams['svg.fonttype'] = 'path' if args.language == 'zh' else 'none'
matplotlib.rcParams['pdf.fonttype'] = 42
basename = 'memory_pipeline_framework' + ('_zh' if args.language == 'zh' else '')
for suffix in ('svg', 'pdf', 'png'):
    fig.savefig(OUT / f'{basename}.{suffix}', dpi=180,
                facecolor=WHITE, metadata={'Creator': 'PPI-Quantum_Dynamics framework renderer'})
plt.close(fig)
print(f'Rendered {args.language} framework: {basename}.{{svg,pdf,png}}')

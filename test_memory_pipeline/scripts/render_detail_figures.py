"""Draw three Chinese paper figures for the memory pipeline implementation.

Documentation only: no simulator imports or benchmarks. Use qds_venv_torch.
Run without arguments for all figures, or --figure storage|physical|pipeline.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
INK = '#243442'
BLUE = '#356b93'
GREY = '#6b7680'
CPU = '#e7eff7'
GPU = '#edf3e7'
BUFF = '#f9e8d6'
CODEC = '#fff1ca'
SAMPLED = '#e4eef8'
WHITE = '#ffffff'
PALE = '#fbfcf9'
LINE = '#afbbc4'
FONTS = ['PPI Framework SC', 'DejaVu Sans']


class Figure:
    def __init__(self, title, subtitle, width=2000, height=1300):
        self.width, self.height = width, height
        self.fig = plt.figure(figsize=(width / 100, height / 100), dpi=100,
                              facecolor=WHITE)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis('off')
        self.text_limits = []
        self.ax.add_patch(Rectangle((12, 12), width - 24, height - 24,
                                   fill=False, edgecolor=INK, linewidth=1.3, zorder=1))
        self.text(42, 48, title, 33, bold=True, align='left')
        self.text(width - 42, 48, subtitle, 22, color=GREY, align='right')

    def text(self, x, y, text, size=25, bold=False, color=INK,
             align='center', width=None, height=None):
        item = self.ax.text(x, y, text, fontsize=size * .72,
                            fontfamily=FONTS, fontweight='bold' if bold else 'normal',
                            color=color, ha=align, va='center', linespacing=1.3, zorder=6)
        self.text_limits.append((item, width, height, text))
        return item

    def box(self, x, y, w, h, fill=WHITE, edge=INK, dash=False,
            radius=5, lw=1.4, zorder=2):
        patch = FancyBboxPatch((x, y), w, h,
                              boxstyle=f'round,pad=0,rounding_size={radius}',
                              facecolor=fill, edgecolor=edge, linewidth=lw,
                              linestyle=(0, (5, 4)) if dash else '-', zorder=zorder)
        self.ax.add_patch(patch)
        return patch

    def node(self, x, y, w, h, text, fill=WHITE, size=25, bold=False, edge=INK):
        self.box(x, y, w, h, fill, edge)
        return self.text(x + w / 2, y + h / 2, text, size, bold,
                         width=w - 20, height=h - 14)

    def arrow(self, points, color=INK, dash=False, lw=1.7):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        self.ax.add_patch(FancyArrowPatch(
            path=path, arrowstyle='-|>', mutation_scale=13, color=color,
            linewidth=lw, linestyle=(0, (5, 4)) if dash else '-', zorder=5))

    def line(self, points, color=LINE, dash=False, lw=1.2, zorder=3):
        self.ax.plot([x for x, _ in points], [y for _, y in points],
                     color=color, linewidth=lw, linestyle='--' if dash else '-', zorder=zorder)

    def matrix(self, x, y, cell=21, count=4, mode='dense', fill=SAMPLED):
        for row in range(count):
            for col in range(count):
                colored = (mode == 'dense' or (mode == 'diagonal' and row == col)
                           or (mode == 'sparse' and (row * count + col) % 5 == 0))
                self.ax.add_patch(Rectangle(
                    (x + col * cell, y + row * cell), cell, cell,
                    facecolor=fill if colored else WHITE,
                    edgecolor=INK, linewidth=.65, zorder=4))

    def tensor(self, x, y, fill=SAMPLED, cell=18):
        for offset in (16, 8, 0):
            self.box(x + offset, y - offset, 4 * cell, 4 * cell,
                     WHITE, GREY, radius=1, lw=.85, zorder=3)
        self.matrix(x, y, cell, fill=fill)

    def finish(self, name):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for item, width, height, text in self.text_limits:
            bounds = item.get_window_extent(renderer)
            factors = [1.0]
            if width is not None:
                factors.append(width / max(bounds.width, 1))
            if height is not None:
                factors.append(height / max(bounds.height, 1))
            factor = min(factors)
            if factor < 1:
                new_size = item.get_fontsize() * factor
                if new_size < 12:
                    raise ValueError(f'Label too small: {text!r}')
                item.set_fontsize(new_size)
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for item, width, height, text in self.text_limits:
            bounds = item.get_window_extent(renderer)
            if width is not None and bounds.width > width + 1:
                raise ValueError(f'Label exceeds width: {text!r}')
            if height is not None and bounds.height > height + 1:
                raise ValueError(f'Label exceeds height: {text!r}')
            if bounds.x0 < 20 or bounds.x1 > self.width - 20:
                raise ValueError(f'Label exceeds frame: {text!r}')
            if bounds.y0 < 20 or bounds.y1 > self.height - 20:
                raise ValueError(f'Label exceeds frame: {text!r}')
        OUT.mkdir(parents=True, exist_ok=True)
        for extension in ('svg', 'pdf', 'png'):
            self.fig.savefig(OUT / f'{name}.{extension}', dpi=180,
                             facecolor=WHITE,
                             metadata={'Creator': 'PPI-Quantum_Dynamics detail figures'})
        plt.close(self.fig)
        print(f'Rendered {name}: SVG, PDF, PNG')


def storage():
    f = Figure('两层压缩存储：轨迹采样与采样点压缩', '减少点数 × 减少单点空间')

    f.box(40, 95, 1920, 297, GPU)
    f.text(65, 128, '① 轨迹采样存储', 28, bold=True, align='left')
    f.text(1920, 128, '采样 GPU S', 24, bold=True, align='right')
    f.text(95, 210, '正向 H 轨迹', 25, align='left')
    f.text(95, 317, '保留采样点', 25, align='left')
    positions = [355 + index * 78 for index in range(13)]
    f.arrow([(335, 210), (1350, 210)], GREY)
    f.line([(335, 317), (1310, 317)])
    for index, x in enumerate(positions):
        f.ax.add_patch(Circle((x, 210), 8, facecolor=WHITE,
                             edgecolor=GREY, linewidth=1.2, zorder=5))
        if index % 4 == 0:
            f.arrow([(x, 225), (x, 301)], BLUE, dash=True, lw=1.2)
            f.ax.add_patch(Rectangle((x - 10, 307), 20, 20,
                                    facecolor=BLUE, edgecolor=BLUE, zorder=5))
            f.text(x, 357, f'$H(\u2113_{{{index}}})$', 23)
        else:
            f.ax.add_patch(Circle((x, 317), 4, facecolor=WHITE,
                                 edgecolor=LINE, linewidth=.85, zorder=4))
    f.text(821, 250, '沿初始网格演化 · 间隔取样 · 保留首末点', 22, color=GREY)
    f.node(1450, 178, 455, 152, '全轨迹 N 点 → 采样 M 点\n减少长期保存的 H 数量', SAMPLED, 28)

    f.box(40, 425, 1920, 430, GPU)
    f.text(65, 460, '② 采样点压缩存储', 28, bold=True, align='left')
    f.text(1920, 460, '逐点选择 H4 表示', 24, color=GREY, align='right')
    f.arrow([(355, 382), (355, 514), (182, 514), (182, 535)], BLUE, lw=1.2)
    f.box(70, 535, 225, 244, WHITE)
    f.text(182, 566, '单个采样点 H', 25, bold=True)
    f.node(98, 600, 168, 54, 'H2 · 稠密', SAMPLED, 24)
    f.node(98, 694, 168, 54, 'H4 · 张量', CODEC, 24)
    f.text(183, 674, 'H2 不压缩', 20, color=GREY)

    card_x = [390, 738, 1086]
    f.line([(335, 523), (1228, 523)], BLUE)
    f.arrow([(295, 721), (335, 721), (335, 523)], BLUE)
    for x, title in zip(card_x, ('稠密 dense', '稀疏 COO', '低秩 rSVD')):
        f.box(x, 555, 285, 192, CODEC)
        f.text(x + 142, 581, title, 25, bold=True)
        f.arrow([(x + 142, 523), (x + 142, 555)], BLUE)
    f.matrix(487, 614, cell=18)
    f.text(532, 721, '完整元素', 21)
    f.matrix(764, 617, cell=17, mode='sparse')
    f.arrow([(839, 654), (861, 654)], BLUE, lw=1.1)
    f.node(872, 615, 125, 70, '索引\n数值', WHITE, 21)
    f.text(880, 721, '非零 / 保留项', 21)
    f.node(1108, 625, 57, 57, 'U', WHITE, 26)
    f.node(1194, 625, 42, 57, 'Σ', WHITE, 26)
    f.node(1265, 625, 80, 57, 'Vᵀ', WHITE, 26)
    f.text(1180, 653, '×', 20)
    f.text(1251, 653, '×', 20)
    f.text(1228, 721, '低秩因子 + 结构保留项', 20, width=265)
    for x in card_x:
        f.line([(x + 142, 747), (x + 142, 764)], INK)
    f.line([(532, 764), (1228, 764)], INK)
    f.arrow([(880, 764), (880, 785)])
    f.node(390, 785, 981, 48, '误差合格 → 按实际字节数择小；不合格则保留稠密', WHITE, 24)
    f.node(1545, 563, 365, 201,
           '编码采样点\nH2 + 编码 H4\n位置 + 格式标识', BUFF, 28)
    f.arrow([(1371, 809), (1470, 809), (1470, 663), (1545, 663)], BLUE)

    f.box(40, 897, 1920, 115, CPU)
    f.text(72, 930, 'CPU 内存', 26, bold=True, align='left')
    for x, tag in ((520, 'dense'), (825, 'COO'), (1130, 'rSVD')):
        f.node(x, 925, 235, 56, f'采样点 · {tag}', WHITE, 24)
    f.text(1530, 955, '…', 35)
    f.arrow([(1727, 764), (1727, 954), (1630, 954)], BLUE, lw=2)
    f.text(1780, 875, '异步 D2H', 22, color=BLUE)

    f.box(40, 1050, 1920, 155, PALE, GREY, dash=True)
    f.text(70, 1080, '反向按需恢复', 26, bold=True, align='left')
    f.node(80, 1113, 365, 60, 'CPU 压缩采样点', CPU, 25)
    f.node(645, 1113, 390, 60, '② 解压 → 采样点 H', CODEC, 25)
    f.node(1220, 1113, 650, 60, '① 重算缺失点 → 显存内短段轨迹', SAMPLED, 25)
    f.arrow([(445, 1143), (645, 1143)], BLUE)
    f.text(545, 1121, '预取 H2D', 22, color=BLUE)
    f.arrow([(1035, 1143), (1220, 1143)])
    f.text(1930, 1080, 'GPU R 解压与重算', 22, color=GREY, align='right')
    f.text(62, 1251, '存储规模', 23, bold=True, align='left')
    f.text(910, 1251, r'$N B_H\quad\longrightarrow\quad M B_H\quad\longrightarrow\quad\Sigma_k B_k$',
           28, height=58)
    f.text(1927, 1251, '仅示意存储关系', 21, color=GREY, align='right')
    f.finish('memory_pipeline_storage_layers_zh')


def physical():
    f = Figure('物理时间演化：算符实部与虚部分离', '本地批处理 · 直接输出浮点张量', height=1240)
    f.box(40, 103, 1920, 762, GPU)
    f.text(68, 141, '每张 GPU 独立处理本地算符批次', 27, bold=True, align='left')
    f.text(1922, 141, '算符保持原卡分布', 22, color=GREY, align='right')

    f.box(77, 203, 347, 579, WHITE)
    f.text(250, 242, '对角基输入', 27, bold=True)
    f.matrix(110, 295, cell=23, count=5, mode='diagonal')
    f.text(322, 342, '最终 H', 25, bold=True)
    f.text(250, 455, '本地算符批次', 25, bold=True)
    f.tensor(109, 518, SAMPLED, cell=22)
    f.tensor(262, 518, GPU, cell=22)
    f.text(160, 651, '$O_2$', 29)
    f.text(310, 651, '$O_4$', 29)
    f.text(250, 731, '初始均为实值', 22, color=GREY)

    f.box(539, 203, 514, 579, WHITE)
    f.text(796, 242, '批量物理时间演化', 28, bold=True)
    f.node(582, 292, 428, 77, '共享 H 相关系数', SAMPLED, 26)
    f.arrow([(424, 349), (539, 349)])
    f.text(480, 321, 'H', 25)
    f.arrow([(424, 561), (539, 561)])
    f.text(480, 534, 'O', 25)
    f.text(796, 426, 'cos / sin 相位因子', 27)
    f.text(796, 473, '+ 相互作用修正', 25)
    f.arrow([(796, 369), (796, 400)])
    f.node(582, 527, 428, 78, '对整个 batch 执行张量运算', BUFF, 24)
    f.text(796, 670, r'$O(t)=O^{\mathrm{R}}(t)+iO^{\mathrm{I}}(t)$', 29)
    f.text(796, 736, '分离表示，不构造复数 batch', 22, color=GREY)

    # One physical evolution writes two real-valued output groups directly.
    f.line([(1053, 561), (1110, 561)], BLUE)
    f.arrow([(1110, 561), (1110, 329), (1184, 329)], BLUE)
    f.arrow([(1110, 561), (1110, 643), (1184, 643)], BLUE)
    f.box(1184, 203, 736, 265, SAMPLED, BLUE)
    f.text(1210, 239, '实部', 28, bold=True, align='left')
    f.text(1884, 239, '复用输入空间', 22, color=GREY, align='right')
    f.matrix(1240, 280, cell=19)
    f.tensor(1580, 282, SAMPLED, cell=19)
    f.text(1425, 319, r'$O_2^{\mathrm{R}}$', 31)
    f.text(1772, 319, r'$O_4^{\mathrm{R}}$', 31)
    f.text(1370, 409, r'$b_g\times n\times n$', 23)
    f.text(1740, 409, r'$b_g\times n\times n\times n\times n$', 23)

    f.box(1184, 512, 736, 270, BUFF, '#a78665')
    f.text(1210, 547, '虚部', 28, bold=True, align='left')
    f.text(1884, 547, '独立浮点空间', 22, color=GREY, align='right')
    f.matrix(1240, 587, cell=19, mode='zero', fill=BUFF)
    f.tensor(1580, 589, BUFF, cell=19)
    f.text(1425, 626, r'$O_2^{\mathrm{I}}=0$', 29)
    f.text(1772, 626, r'$O_4^{\mathrm{I}}$', 31)
    f.text(1552, 735, '二阶虚部为零：保留当前 cos 公式约定', 22, color=GREY)
    f.text(1552, 829, '四组张量均为 float32', 25, bold=True)

    f.box(40, 910, 1920, 215, PALE, GREY, dash=True)
    f.text(70, 945, '进入反向流', 26, bold=True, align='left')
    f.node(93, 984, 530, 88, '轨迹提供 H2 / H4\n每小步重新锚定 H', SAMPLED, 25)
    f.node(796, 984, 1108, 88,
           '联合反向 ODE：H + 算符实部 + 算符虚部\n实部与虚部使用同一动态生成元', WHITE, 27)
    f.arrow([(623, 1028), (796, 1028)])
    f.arrow([(1552, 865), (1552, 984)], BLUE)
    f.text(997, 1180,
           r'$(H_2,\ H_4,\ O_2^{\mathrm{R}},\ O_4^{\mathrm{R}},\ O_2^{\mathrm{I}},\ O_4^{\mathrm{I}})$', 31)
    f.finish('memory_pipeline_physical_real_imag_zh')


def pipeline():
    # A code-derived GPU-stream schematic, not a host trace or a measured
    # device trace. Coordinates express one possible ordering only. Explicit
    # conditional waits prevent an ideal, fully overlapped schedule from
    # being mistaken for current measured behavior.
    f = Figure('反向流：以 GPU R 为主线的执行与传输', '当前代码时序示意 · 非实测 GPU 时间轴',
               width=2200, height=1690)
    wait_fill, wait_edge = '#ececef', '#9199a1'

    f.box(40, 100, 460, 235, CPU)
    f.text(65, 138, 'CPU：提前准备采样点', 27, bold=True, align='left')
    f.node(67, 184, 174, 78, '普通内存\n编码采样点', WHITE, 24)
    f.node(289, 184, 179, 78, '锁页缓冲\n槽数 ≥ 2', BUFF, 24)
    f.arrow([(241, 223), (289, 223)], BLUE)
    f.text(270, 303, '预取线程 · 提前量自适应', 23)

    f.box(545, 100, 674, 235, GPU, BLUE, lw=2)
    f.text(571, 138, 'GPU R：H 重算 + 本卡算符', 27, bold=True, align='left')
    f.node(570, 190, 149, 67, '解压', CODEC, 25)
    f.node(757, 190, 177, 67, 'H 重算', SAMPLED, 25)
    f.node(972, 190, 221, 67, '本卡反向', WHITE, 25)
    f.arrow([(719, 223), (757, 223)])
    f.arrow([(934, 223), (972, 223)])
    f.text(882, 303, '同一线程提交 · 同一计算流串行 · D2D 独立发送', 23)

    f.box(1274, 100, 886, 235, GPU)
    f.text(1300, 138, '其他 GPU：本地算符批次反向', 27, bold=True, align='left')
    for x, label in ((1300, 'GPU 1'), (1585, 'GPU 2'), (1870, 'GPU …')):
        f.node(x, 184, 262, 78, f'{label}\nH + Oᴿ / Oᴵ', WHITE, 24)
    f.text(1717, 303, '每卡独立 FIFO · 可缓存多段 H', 23)

    f.text(45, 381, 'GPU 执行时间流：计算、复制与条件性等待', 27, bold=True, align='left')
    f.text(2150, 381, '段 0 → 1 → 2：反向处理顺序；条长不表示实测比例',
           22, color=GREY, align='right')
    f.arrow([(324, 426), (2140, 426)], GREY)
    f.text(2135, 451, '时间 →', 21, color=GREY, align='right')
    f.text(405, 451, '首点预热', 21, color=GREY)
    lanes = dict(cpu=498, h2d=594, r=762, d1=916, d2=994, g1=1116, g2=1216)
    labels = dict(cpu='CPU 预取线程', h2d='H2D 复制流', r='GPU R 计算流',
                  d1='D2D：R → GPU 1', d2='D2D：R → GPU 2',
                  g1='GPU 1 计算流', g2='GPU 2 计算流')
    for key, y in lanes.items():
        prominent = key == 'r'
        f.box(304, y - (45 if prominent else 35), 1843, 90 if prominent else 70,
              '#f5f9ef' if prominent else '#fafbfc', BLUE if prominent else '#d7dee3',
              radius=2, lw=1.7 if prominent else .7)
        f.text(276, y, labels[key], 27 if prominent else 24, bold=True,
               align='right', color=BLUE if prominent else INK)

    def bar(key, start, end, label, fill, edge=INK):
        height = 58 if key == 'r' else 50
        f.node(start, lanes[key] - height / 2, end - start, height,
               label, fill, 23 if key in ('r', 'g1', 'g2') else 21, edge=edge)

    def wait(key, start, end, label='', *, optional=True):
        height = 58 if key == 'r' else 50
        patch = f.box(start, lanes[key] - height / 2, end - start, height,
                      wait_fill, wait_edge, dash=optional, radius=1, lw=1)
        patch.set_hatch('///')
        if label:
            f.text((start + end) / 2, lanes[key], label, 21,
                   width=end - start - 8, height=height - 10)

    for start, end, tag in ((330, 400, '暂存0'), (400, 478, '暂存1'), (930, 1010, '暂存2')):
        bar('cpu', start, end, tag, CPU)
    for start, end, tag in ((400, 480, '采样0'), (480, 575, '采样1'), (1010, 1110, '采样2')):
        bar('h2d', start, end, tag, BUFF, BLUE)

    # Illustrative two-credit case: segment 2 cannot start until GPU 2
    # releases segment 0. This wait is conditional, not a global barrier.
    r_stages = [
        (480, 545, '解0', CODEC), (545, 735, 'H 重算 0', SAMPLED),
        (735, 985, '本卡反向 0', GPU),
        (985, 1050, '解1', CODEC), (1050, 1230, 'H 重算 1', SAMPLED),
        (1230, 1445, '本卡反向 1', GPU),
        (1510, 1575, '解2', CODEC), (1575, 1755, 'H 重算 2', SAMPLED),
        (1755, 1985, '本卡反向 2', GPU),
    ]
    wait('r', 330, 480, '等首点', optional=False)
    for start, end, tag, fill in r_stages:
        bar('r', start, end, tag, fill)
    wait('r', 1445, 1510, '②?')
    f.text(2070, lanes['r'], '后续段…', 22, color=GREY)

    # Both logical D2D routes use R's same send stream. Their source copies
    # are ordered, while each destination has its own independent copy stream.
    copies = [((755, 845), (845, 935)),
              ((1250, 1390), (1390, 1480)),
              ((1775, 1855), (1855, 1940))]
    for index, (first, second) in enumerate(copies):
        bar('d1', *first, f'段 {index}', BUFF, BLUE)
        bar('d2', *second, f'段 {index}', BUFF, BLUE)

    wait('g1', 330, 845, '启动：等待首段轨迹', optional=False)
    wait('g2', 330, 935, '启动：等待首段轨迹', optional=False)
    bar('g1', 845, 1305, '算符反向 · 段 0', GPU)
    wait('g1', 1305, 1390, '③?')
    bar('g1', 1390, 1885, '算符反向 · 段 1', GPU)
    bar('g1', 1885, 2133, '段 2 反向…', GPU)
    bar('g2', 935, 1510, '算符反向 · 段 0', GPU)
    bar('g2', 1510, 2030, '算符反向 · 段 1', GPU)
    bar('g2', 2030, 2133, '反向2…', GPU)

    # Ready-event dependencies, drawn without a fictitious global boundary.
    f.arrow([(480, 619), (480, 733)], BLUE, dash=True, lw=1.1)
    f.arrow([(575, 619), (575, 663), (985, 663), (985, 733)], BLUE, dash=True, lw=1.1)
    f.text(781, 646, '采样 1 已提前就绪', 21, color=BLUE)
    f.arrow([(1110, 619), (1110, 663), (1510, 663), (1510, 733)], BLUE, dash=True, lw=1.1)
    f.text(1310, 646, '采样 2 提前 H2D', 21, color=BLUE)
    for h_end, copy_start in ((735, 755), (1230, 1250), (1755, 1775)):
        f.arrow([(h_end, 791), (h_end, 850), (copy_start, 850), (copy_start, 891)],
                BLUE, lw=1.1)
    f.text(1040, 840, 'H-ready 事件接力；D2D 可与本卡反向重叠', 21, color=BLUE)
    for first, second in copies:
        f.arrow([(first[1], 941), (second[0], 969)], BLUE, lw=1)
    f.text(2028, 957, '同一源发送流', 20, color=GREY)

    # Remote stream waits and resident-ready intervals (not compute).
    # Follow the time coordinate vertically; avoid backwards-in-time routes.
    f.arrow([(845, 941), (845, 1091)],
            BLUE, dash=True, lw=1)
    f.arrow([(1390, 941), (1390, 1091)],
            BLUE, dash=True, lw=1)
    f.text(1520, 1052, '未及时到达 → ③ 数据等待', 21, color=GREY)
    f.line([(1855, 1057), (1885, 1057)], BLUE, dash=True, lw=1.4)
    f.arrow([(1855, 941), (1855, 1057), (1885, 1057), (1885, 1091)],
            BLUE, dash=True, lw=1)
    f.text(1980, 1047, '段 2 先到 → 缓存', 21, color=BLUE)

    # A lower ready marker makes the buffered state on GPU 2 explicit without
    # suggesting a cross-card computation barrier.
    f.line([(1940, 1170), (2030, 1170)], BLUE, dash=True, lw=1.4)
    f.arrow([(2030, 1170), (2030, 1191)], BLUE, dash=True, lw=1)
    f.text(1740, 1170, '轨迹先到可暂存，等本卡使用', 21, color=BLUE)
    f.text(45, 1285, 'D2D 两行表示传输路径：R 共用发送流，各目标 GPU 独立接收；均与计算流分离。',
           23, color=GREY, align='left')

    f.box(40, 1330, 1030, 288, CPU)
    f.text(65, 1369, '自适应分配与必要对齐', 27, bold=True, align='left')
    nodes = [(65, '实测耗时\nEMA 更新'), (315, '预测瓶颈\n整数分配'),
             (565, '共同边界\n快卡等慢卡'), (815, '迁移算符\n携带 site')]
    for x, tag in nodes:
        f.node(x, 1410, 226, 77, tag, WHITE, 24)
        if x != 815:
            f.arrow([(x + 226, 1448), (x + 250, 1448)])
    f.text(65, 1530, '只有请求迁移才对齐；普通段没有全卡等待。', 24, bold=True, align='left')
    f.text(65, 1576, 'R 按负载保留算符；采样预取、轨迹缓存各自有界。',
           22, color=GREY, align='left', width=978)

    f.box(1105, 1330, 1055, 288, PALE, GREY, dash=True)
    f.text(1131, 1369, '灰纹 / 问号：等待位置已知，是否发生及长度待测',
           25, bold=True, align='left', width=1003)
    f.text(1131, 1420, '①? CPU 提交本卡 O / D2D；是否显现为间隙待 GPU 时间线测量。',
           23, align='left', width=1003)
    f.text(1131, 1464, '② 若轨迹槽已满：R 等最晚使用者释放额度，再重算下一段。',
           23, align='left', width=1003)
    f.text(1131, 1508, '③ 若下一段轨迹未就绪：只阻塞该 GPU 的计算流。',
           23, align='left', width=1003)
    f.text(1131, 1574, '仅示意一种合法时序；重叠比例、等待时长仍需 GPU 时间线实测。',
           22, bold=True, color=BLUE, align='left', width=1003)
    f.text(45, 1655, '实线灰纹：启动等待；虚线灰纹 + ?：条件性等待。复制流空白不代表整卡空闲；ODE 内部子步未展开。',
           22, color=GREY, align='left')
    f.finish('memory_pipeline_reverse_schedule_zh')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figure', choices=('all', 'storage', 'physical', 'pipeline'), default='all')
    args = parser.parse_args()
    for weight in ('Regular', 'Bold'):
        font_manager.fontManager.addfont(ROOT / 'scripts/fonts' / f'PPIFrameworkSC-{weight}.ttf')
    matplotlib.rcParams['svg.fonttype'] = 'path'
    matplotlib.rcParams['pdf.fonttype'] = 42
    matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'
    renderers = {'storage': storage, 'physical': physical, 'pipeline': pipeline}
    for name, render in renderers.items():
        if args.figure in ('all', name):
            render()


if __name__ == '__main__':
    main()

"""Eight matching Chinese vector figures: framework + flow for four modules.

Documentation only. Reuses the established paper palette and drawing helpers;
does not import the simulator, use CUDA, or change any experiment configuration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Polygon, Rectangle
from PIL import Image, ImageOps

import render_detail_figures as base

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures/modules'
INK, BLUE, GREY, LINE = base.INK, base.BLUE, base.GREY, base.LINE
CPU, GPU, BUFF, CODEC = base.CPU, base.GPU, base.BUFF, base.CODEC
WHITE, PALE, SAMPLED = base.WHITE, base.PALE, base.SAMPLED
PDF = None
RECORDS = []


def setup_fonts():
    """Bundle a separate, reproducible subset without changing earlier fonts."""
    directory = ROOT / 'scripts/fonts'
    targets = [directory / f'PPIModulesSC-{w}.ttf' for w in ('Regular', 'Bold')]
    if not all(p.exists() for p in targets):
        from fontTools import subset
        from fontTools.ttLib import TTFont
        from fontTools.varLib.instancer import instantiateVariableFont
        source = Path.home() / '.cache/ppi-framework-fonts/NotoSansSC-variable.ttf'
        if not source.exists():
            raise FileNotFoundError('Need the existing Noto Sans SC source to rebuild font subsets')
        chars = ''.join(Path(p).read_text() for p in (__file__, base.__file__))
        chars += ''.join(chr(c) for c in range(32, 127)) + '①②③④ℓηΣσ→×≥≤…−'
        for target, weight in zip(targets, (400, 700)):
            font = TTFont(source)
            options = subset.Options()
            options.name_IDs = ['*']
            sub = subset.Subsetter(options=options)
            sub.populate(text=chars)
            sub.subset(font)
            instantiateVariableFont(font, {'wght': weight}, inplace=True)
            style = 'Regular' if weight == 400 else 'Bold'
            names = {1: 'PPI Modules SC', 2: style, 3: f'PPI Modules SC {style}',
                     4: f'PPI Modules SC {style}', 6: f'PPIModulesSC-{style}',
                     16: 'PPI Modules SC', 17: style}
            for record in font['name'].names:
                if record.nameID in names:
                    record.string = names[record.nameID].encode(record.getEncoding())
            font.save(target)
    for p in targets:
        font_manager.fontManager.addfont(p)
    base.FONTS = ['PPI Modules SC', 'DejaVu Sans']
    base.OUT = OUT
    matplotlib.rcParams.update({'svg.fonttype': 'path', 'pdf.fonttype': 42,
                               'mathtext.fontset': 'dejavusans'})


class Figure(base.Figure):
    def __init__(self, index, title, kind, height=1300):
        super().__init__(f'{index}  {title}', kind, width=2000, height=height)
        self.index, self.title, self.kind = index, title, kind
        self.line([(40, 91), (1960, 91)], INK, lw=1)
        labels = [(55, CPU, 'CPU / 调度'), (325, GPU, 'GPU / 计算'),
                  (605, BUFF, '缓冲 / 传输'), (900, CODEC, '编码 / 判定')]
        for x, fill, text in labels:
            self.box(x, 112, 24, 20, fill, LINE, radius=1, lw=.7)
            self.text(x+35, 122, text, 21, align='left')
        self.arrow([(1310, 122), (1370, 122)], BLUE)
        self.text(1380, 122, '数据 / 执行', 20, align='left')
        self.arrow([(1615, 122), (1675, 122)], GREY, dash=True)
        self.text(1685, 122, '控制 / 依赖', 20, align='left')

    def panel(self, x, y, w, h, title, fill=PALE, dash=False):
        self.box(x, y, w, h, fill, LINE, dash=dash)
        self.text(x+20, y+29, title, 26, bold=True, align='left', width=w-40)

    def diamond(self, x, y, w, h, text, size=24):
        self.ax.add_patch(Polygon([(x+w/2,y),(x+w,y+h/2),
                                  (x+w/2,y+h),(x,y+h/2)],
                                 facecolor=CODEC, edgecolor=INK, linewidth=1.3, zorder=3))
        self.text(x+w/2, y+h/2, text, size, width=w*.73, height=h*.6)

    def badge(self, x, y, text, width=160, fill=SAMPLED):
        self.node(x, y, width, 47, text, fill, 22)

    def foot(self, text):
        self.line([(40,self.height-77),(1960,self.height-77)], LINE)
        self.text(55,self.height-42,text,21,color=GREY,align='left',width=1890)

    def finish(self, name):
        super().finish(name)
        if PDF is not None:
            PDF.savefig(self.fig)
        RECORDS.append({'name': name, 'module': self.index,
                        'title': self.title, 'kind': self.kind})


def storage_framework():
    f = Figure('01A', '两层存储优化', '框架图 · 保存什么 / 如何恢复')
    f.panel(45,165,1910,200,'完整轨迹与采样轨迹',CPU)
    f.text(80,250,'原始网格',24,align='left')
    f.text(80,316,'采样存储',24,align='left')
    xs = [340+i*91 for i in range(14)]
    for y in (247,315):
        f.line([(320,y),(1550,y)],LINE)
    for i,x in enumerate(xs):
        f.ax.add_patch(Circle((x,247),8,facecolor=WHITE,edgecolor=GREY,zorder=4))
        if i in (0,4,8,12,13):
            f.box(x-10,305,20,20,BLUE,BLUE,radius=0)
            f.arrow([(x,260),(x,296)],BLUE,dash=True,lw=1)
        else:
            f.ax.add_patch(Circle((x,315),4,facecolor=WHITE,edgecolor=LINE,zorder=4))
    f.text(1690,248,'N 个 H 状态',25)
    f.text(1690,316,'M 个采样点',25,bold=True)
    f.panel(45,400,1910,365,'采样 GPU S：两层存储表示',GPU)
    f.panel(75,466,460,258,'① 轨迹采样存储',SAMPLED)
    f.node(115,524,380,76,'初始点 + 固定间隔点\n+ 实际最终点',WHITE,25)
    f.text(305,665,'仅沿初始流时间网格取样',22,color=GREY)
    f.panel(615,466,900,258,'② 采样点压缩存储',CODEC)
    f.badge(648,524,'H2 稠密',190,WHITE)
    for x,label in [(870,'dense'),(1080,'COO'),(1290,'rSVD')]:
        f.badge(x,524,label,180,WHITE)
    f.text(1070,607,'H4：选择误差合格的最小有效载荷',25,bold=True)
    f.text(1070,670,'保留格式、秩与网格位置；低秩候选按需计算',22,color=GREY,width=830)
    f.arrow([(535,592),(615,592)],BLUE)
    f.node(1580,510,330,169,'编码采样点\nH2 + 编码 H4\n+ 恢复元数据',BUFF,27)
    f.arrow([(1515,592),(1580,592)],BLUE)
    f.panel(45,800,1910,135,'CPU 普通内存：长期保存压缩采样点',CPU)
    for i,label in enumerate(('位置 0 · COO','位置 m · dense','位置 2m · rSVD','…','最终采样点')):
        f.node(485+i*277,856,248,51,label,WHITE,22)
    f.arrow([(1745,679),(1745,800)],BLUE)
    f.text(1780,748,'异步 D2H',21,color=BLUE,align='left')
    f.panel(45,974,1910,217,'GPU R：按段恢复与端点复用',GPU)
    nodes=[(80,300,'预取编码采样点',BUFF),(465,280,'按标识解压',CODEC),
           (825,460,'只重算缺失的 H\n直接复用已保存端点',SAMPLED),
           (1370,530,'显存内短段轨迹\n当前段 + 有限后续段',WHITE)]
    for x,w,t,c in nodes:
        f.node(x,1050,w,100,t,c,25)
    for a,b in [(380,465),(745,825),(1285,1370)]:
        f.arrow([(a,1100),(b,1100)],BLUE)
    f.foot('长期载荷：N × 单个稠密 H → M × 单个稠密 H → 各编码采样点载荷之和；不包含 ODE 临时空间。')
    f.finish('01_storage_framework_zh')


def storage_flow():
    f = Figure('01B','两层存储优化','流程图 · 取样 / 编码 / 恢复')
    f.panel(45,170,440,733,'正向取样：GPU S',GPU)
    f.panel(520,170,880,733,'单点编码：GPU S',GPU)
    f.panel(1435,170,520,733,'CPU 存储',CPU)
    f.node(90,248,350,76,'到达一个原始网格点',WHITE,24)
    f.diamond(65,385,400,156,'初始 / 间隔\n或最终点？',24)
    f.arrow([(265,324),(265,385)])
    f.node(90,650,350,85,'继续正向演化',WHITE,25)
    f.arrow([(265,541),(265,650)],GREY)
    f.text(288,585,'否',22,color=GREY,align='left')
    f.arrow([(90,692),(65,692),(65,286),(90,286)],GREY,dash=True,lw=1.1)
    f.node(565,245,790,79,'冻结 H 快照并入队；H2 保持稠密',WHITE,25)
    f.arrow([(465,463),(495,463),(495,285),(565,285)],BLUE)
    f.text(482,493,'是',22,color=BLUE)
    f.arrow([(615,324),(615,343),(505,343),(505,620),(405,620),(405,650)],GREY,dash=True,lw=1)
    f.text(265,807,'快照入队后即可继续',22,color=GREY,width=390)
    f.node(565,369,790,77,'比较 H4 的 dense 与有效 COO 候选',CODEC,25)
    f.arrow([(960,324),(960,369)])
    f.diamond(580,508,470,155,'rSVD 存储下界\n仍可能更小？',24)
    f.arrow([(960,446),(960,477),(815,477),(815,508)])
    f.node(1110,537,245,101,'计算 rSVD\n验收重构误差',CODEC,23)
    f.arrow([(1050,585),(1110,585)])
    f.text(1080,560,'是',21)
    f.node(565,754,790,88,'选择最小有效载荷；写入位置与格式标识',WHITE,25)
    f.arrow([(815,663),(815,754)])
    f.text(840,704,'否：跳过低秩计算',21,color=GREY,align='left')
    f.arrow([(1233,638),(1233,754)])
    f.node(1490,710,410,125,'异步 D2H → pinned\n→ CPU 普通内存',BUFF,25)
    f.arrow([(1355,798),(1490,798)],BLUE)
    f.node(1490,298,410,147,'采样点集合\n按网格位置索引\n保留编码格式',WHITE,26)
    f.arrow([(1695,710),(1695,445)],BLUE)
    f.text(1560,552,'每个采样点\n独立选择格式',22,color=GREY,width=200)
    f.panel(45,940,1910,245,'反向：沿已保存的采样位置恢复',PALE,dash=True)
    for x,w,t,c in [(80,340,'预取下一个采样点',BUFF),(490,350,'按格式解压 H',CODEC),
                    (910,470,'复用端点 + 补算缺失点',SAMPLED),(1450,455,'轨迹用于算符反向',GPU)]:
        f.node(x,1035,w,80,t,c,24)
    for a,b in [(420,490),(840,910),(1380,1450)]:
        f.arrow([(a,1075),(b,1075)],BLUE)
    f.arrow([(1850,445),(1930,445),(1930,997),(250,997),(250,1035)],GREY,dash=True,lw=1)
    f.text(960,959,'正向结束后',21,color=GREY)
    f.foot('压缩候选按需顺序评估；采样间隔在启动时确定。初始网格、ODE 方程和数值容差不因取样而改变。')
    f.finish('01_storage_flow_zh')


def compute_framework():
    f = Figure('02A','GPU 算符批量并行演化','框架图 · 共享计算 / 数据局部性')
    f.panel(45,170,465,1015,'Baseline：CPU 串行',CPU)
    f.node(85,245,385,105,'先完成 H 的正向流\n保存完整 H 轨迹',WHITE,26)
    for j,y in enumerate((432,620,808)):
        label=('site 0','site 1','site n−1')[j]
        f.node(85,y,385,128,f'{label}\n正向 → 物理时间 → 反向',WHITE,25)
        if j<2:
            f.arrow([(277,y+128),(277,y+188)],GREY)
    f.arrow([(277,350),(277,432)])
    f.text(278,1015,'逐算符重复局部 H / η 计算',23,width=405)
    f.text(278,1105,'轨迹端点作为积分锚点',22,color=GREY,width=405)
    f.arrow([(530,640),(645,640)],BLUE,lw=2)
    f.text(588,600,'批处理',22,color=BLUE)
    f.panel(670,170,1285,1015,'优化执行：多 GPU 保留各自算符批次',GPU)
    f.node(710,243,1205,75,'GPU 初始化 H 与算符；H 副本分发，算符按 site 划分',WHITE,26)
    for x,label,sym in [(710,'GPU R','R'),(1120,'GPU 1','1'),(1530,'GPU g','g')]:
        f.panel(x,370,385,232,label,GPU)
        f.node(x+24,430,337,59,'本地 H 副本 + 算符批次',WHITE,22)
        for j in range(3):
            f.badge(x+24+j*110,518,f'$O_{{{sym},{j}}}$',94,SAMPLED)
        f.arrow([(x+192,318),(x+192,370)],GREY,dash=True)
    f.panel(710,643,1205,320,'每张卡的一次联合 RHS：本地共享 H 与生成元',WHITE)
    f.node(745,744,208,78,'当前 H',SAMPLED,28)
    f.node(1010,744,235,78,'生成元 η(H)',SAMPLED,27)
    f.arrow([(953,783),(1010,783)])
    f.node(1365,716,500,73,'H 的导数 · 本批只计算一次',WHITE,24)
    f.node(1365,837,500,73,'批量算符导数 · 共享 η',WHITE,24)
    f.arrow([(1245,783),(1305,783),(1305,752),(1365,752)])
    f.arrow([(1305,783),(1305,873),(1365,873)])
    f.text(1080,905,'正向 H 轨迹生成与算符演化合并推进',22,color=GREY,width=635)
    f.node(710,1000,565,126,'每卡批量物理时间演化\n直接输出实部 / 虚部浮点张量',WHITE,25)
    f.node(1340,1000,575,126,'分布式反向后计算局部观测量\n仅汇总小型结果到 R',WHITE,25)
    f.arrow([(1275,1063),(1340,1063)],BLUE)
    f.foot('H+O 动态积分与实虚分离在 baseline 中已有；新增优化是批量共享、GPU 并行和直接生成实数表示。')
    f.finish('02_compute_framework_zh')


def compute_flow():
    f = Figure('02B','GPU 算符批量并行演化','流程图 · 从初始化到局部归约')
    f.node(640,176,720,70,'CPU：读取模型、GPU 列表和初始网格',CPU,26)
    f.node(640,289,720,85,'GPU：构造 H，分发相同副本\n各卡初始化自己的 site 算符批次',GPU,26)
    f.arrow([(1000,246),(1000,289)])
    f.node(640,423,720,86,'每张 GPU：动态 H + 本地算符批次\n联合推进一个原始网格区间',GPU,26)
    f.arrow([(1000,374),(1000,423)])
    f.node(70,430,430,145,'仅采样 GPU S\n取样 → 编码 → 异步回传',CODEC,25)
    f.arrow([(640,466),(500,466)],BLUE)
    f.text(284,627,'编码与传输可和后续计算重叠',22,color=GREY,width=435)
    f.diamond(740,555,520,135,'达到阈值\n或网格结束？',25)
    f.arrow([(1000,509),(1000,555)])
    f.node(1505,423,410,111,'下一原始网格区间',WHITE,26)
    f.arrow([(1260,623),(1710,623),(1710,534)],GREY)
    f.text(1450,600,'否',22,color=GREY)
    f.arrow([(1505,466),(1360,466)],GREY)
    f.node(640,744,720,82,'每卡在对角基下批量物理时间演化',GPU,26)
    f.arrow([(1000,690),(1000,744)])
    f.text(1027,717,'是 · 记录是否收敛',21,color=GREY,align='left')
    f.node(690,861,285,65,'O2 实部 · O4 实部',SAMPLED,23)
    f.node(1025,861,285,65,'O2 虚部 · O4 虚部',GPU,23)
    f.arrow([(832,826),(832,861)])
    f.arrow([(1168,826),(1168,861)])
    f.node(640,972,720,82,'每卡联合反向 H + 算符实部 / 虚部\n逐小步由恢复轨迹重锚定 H',GPU,25)
    f.arrow([(832,926),(832,972)])
    f.arrow([(1168,926),(1168,972)])
    f.node(1510,815,400,172,'模块 ③ 提供轨迹\n模块 ④ 调整分配\n算符保持分布式存储',BUFF,24)
    f.arrow([(1510,920),(1438,920),(1438,1013),(1360,1013)],GREY,dash=True)
    f.node(530,1104,940,76,'各卡局部观测量 → R 汇总 Density / Imbalance → CPU',CPU,24)
    f.arrow([(1000,1054),(1000,1104)])
    f.text(295,947,'全程维护 site 与算符的对应关系',23,color=GREY,width=475)
    f.foot('默认按 H2 判断收敛；网格耗尽不等于充分对角化。常规返回小型观测量，最终 H 由采样 GPU S 返回。')
    f.finish('02_compute_flow_zh')


def pipeline_framework():
    f = Figure('03A','CPU–多 GPU 异步流水线','框架图 · 分层缓冲 / 独立传输')
    f.panel(45,170,1910,220,'CPU 主机：长期采样点与有界锁页缓冲',CPU)
    f.node(95,249,355,92,'D2H pinned 缓冲',BUFF,26)
    f.node(630,249,610,92,'编码采样点集合\nCPU 普通内存',WHITE,27)
    f.node(1445,249,455,92,'H2D pinned 预取槽',BUFF,26)
    f.arrow([(450,295),(630,295)],BLUE)
    f.text(540,268,'后台转存',21,color=BLUE)
    f.arrow([(1240,295),(1445,295)],BLUE)
    f.text(1340,268,'提前 staging',21,color=BLUE)
    f.panel(45,485,500,675,'正向：采样 GPU S',GPU)
    f.panel(610,485,655,675,'反向：H 重算 GPU R',GPU)
    f.panel(1400,485,555,675,'反向：其他 GPU',GPU)
    f.node(85,556,420,100,'计算流\nH + 本地 O 正向',WHITE,26)
    f.node(85,746,420,100,'独立编码流\nH 快照 → 编码载荷',CODEC,26)
    f.arrow([(295,656),(295,746)])
    f.node(85,946,420,100,'独立 D2H 流\n等待编码就绪事件',BUFF,25)
    f.arrow([(295,846),(295,946)])
    f.arrow([(85,996),(30,996),(30,420),(272,420),(272,341)],BLUE)
    f.text(295,1096,'已取样后可继续正向计算',22,color=GREY,width=445)
    f.node(665,556,545,80,'编码采样点预取槽 · H2D 就绪',BUFF,25)
    f.arrow([(1672,341),(1672,429),(937,429),(937,556)],BLUE)
    f.text(1325,409,'独立 H2D 流',22,color=BLUE)
    f.panel(650,677,575,440,'同一计算流 · 顺序执行',WHITE,dash=True)
    for y,t,c in [(742,'解压采样点',CODEC),(871,'补算短段 H 轨迹',SAMPLED),
                  (1000,'本地小批算符联合反向',GPU)]:
        f.node(690,y,495,75,t,c,25)
    f.arrow([(1195,636),(1195,727),(937,727),(937,742)])
    f.arrow([(937,817),(937,871)])
    f.arrow([(937,946),(937,1000)])
    f.node(1440,556,475,130,'独立 D2D 接收流\n当前段 / 后续段轨迹缓冲',BUFF,25)
    f.node(1440,792,475,130,'本卡计算流\nH + 本地算符联合反向',WHITE,26)
    f.arrow([(1677,686),(1677,792)],GREY,dash=True)
    f.text(1765,733,'就绪事件',21,color=GREY)
    f.node(1440,1000,475,75,'局部完成 → 释放本段引用',WHITE,24)
    f.arrow([(1677,922),(1677,1000)])
    f.arrow([(1185,908),(1325,908),(1325,621),(1440,621)],BLUE,lw=2)
    f.text(1362,787,'独立\nD2D\n发送流',20,color=BLUE,width=69)
    f.text(1678,1120,'下一段就绪即可推进',22,color=GREY)
    f.foot('S 与 R 是任务角色，可属于同一卡。复制流独立于计算流；同卡编码仍可能竞争计算资源，不保证完全重叠。')
    f.finish('03_pipeline_framework_zh')


def pipeline_flow():
    f = Figure('03B','CPU–多 GPU 异步流水线','泳道流程图 · 可行稳态时序',height=1380)
    x0,scale=430,65
    def tx(t): return x0+t*scale
    def bar(t0,t1,y,label,fill=GPU,height=62):
        f.node(tx(t0),y,tx(t1)-tx(t0),height,label,fill,22)
    def small(t0,t1,y,fill,label=None):
        f.box(tx(t0),y,tx(t1)-tx(t0),62,fill,INK,radius=2,lw=1)
        if label:
            f.text((tx(t0)+tx(t1))/2,y+31,label,19)
    f.arrow([(x0,196),(1935,196)],INK)
    f.text(80,195,'设备执行时间 →',25,align='left')
    f.text(1890,173,'无数值刻度 · 非实测',20,color=GREY,align='right')
    ys=[255,405,575,745,905]
    labels=['CPU 暂存 / H2D','GPU R · 计算流','R → 各卡 · D2D','GPU 1 · 计算流','GPU 2 · 计算流']
    fills=[CPU,GPU,BUFF,GPU,GPU]
    for y,label,fill in zip(ys,labels,fills):
        f.box(45,y-28,1910,123,fill,LINE,lw=.8)
        f.text(72,y+30,label,25,bold=True,align='left',width=338)
    bar(0,2,ys[0],'预取 j+1',BUFF)
    bar(5,7,ys[0],'预取 j+2',BUFF)
    f.text(tx(11.9),ys[0]+31,'提前到达 → 编码槽暂存',23,color=BLUE)
    for j,start in enumerate((0,6.2,12.4)):
        small(start,start+.4,ys[1],CODEC)
        bar(start+.4,start+2.4,ys[1],f'H 段 j{f"+{j}" if j else ""}',SAMPLED)
        bar(start+2.4,start+6.2,ys[1],f'本地 O · j{f"+{j}" if j else ""}',GPU)
        a=start+2.4
        small(a,a+.4,ys[2],BUFF)
        small(a+.4,a+.8,ys[2],BUFF)
        f.text(tx(a+.4),ys[2]+86,f'段 j{f"+{j}" if j else ""} → 1、2',20,color=BLUE)
        f.arrow([(tx(a),ys[1]+62),(tx(a),ys[2])],GREY,dash=True,lw=.9)
        f.text(tx(start+.2),ys[1]-12,'解压',17,color=GREY)
    # Both destinations use the same source sending stream in fixed order.
    for row,start in [(3,3.1),(4,3.5)]:
        bar(0,start,ys[row],'上一段 O',WHITE)
        for j in range(3):
            a=start+6.4*j
            bar(a,a+6.4,ys[row],f'本地 O · 段 j{f"+{j}" if j else ""}',GPU)
            arrival=2.8+6.2*j+(0.4 if row==4 else 0.)
            f.line([(tx(arrival),ys[row]-14),(tx(a),ys[row]-14)],BLUE,dash=True,lw=1)
            f.arrow([(tx(a),ys[row]-14),(tx(a),ys[row])],BLUE,lw=.8)
    f.arrow([(tx(2),ys[0]+62),(tx(2),365),(tx(6.2),365),(tx(6.2),ys[1])],GREY,dash=True,lw=.9)
    f.arrow([(tx(7),ys[0]+62),(tx(7),350),(tx(12.4),350),(tx(12.4),ys[1])],GREY,dash=True,lw=.9)
    f.text(1830,370,'等采样点就绪',20,color=GREY,align='right')
    f.text(1920,696,'蓝色虚线：轨迹先到，等本卡当前段结束',21,color=BLUE,align='right')
    f.panel(45,1060,1910,215,'条件性等待：出现时只阻塞依赖该资源的路径',PALE,dash=True)
    f.node(78,1125,565,105,'R：采样点未就绪\n或稠密段额度耗尽时等待',WHITE,24)
    f.node(715,1125,565,105,'其他 GPU：当前算符已完成\n但下一段轨迹尚未到位时等待',WHITE,24)
    f.node(1352,1125,565,105,'算符迁移：需要共同边界\n无迁移请求时各卡独立推进',WHITE,24)
    f.foot('段 j 按反向消费顺序编号；R 解压/H/O 同流串行，D2D 按目标卡顺序发送。图示重叠可实现，条长不代表测量值。')
    f.finish('03_pipeline_flow_zh')


def adaptive_framework():
    f = Figure('04A','基于实测成本的自适应调度','框架图 · 观测 / 建模 / 分配')
    f.panel(45,170,1910,402,'CPU 调度器：面向所有参与 GPU',CPU)
    f.node(85,259,390,229,'逐段观测\n各卡算符耗时 / RHS 次数\nR 解压与 H 重算耗时\nD2D 时间 / 显存预算',WHITE,25)
    f.node(605,259,625,229,'每卡固定成本 + 算符增量成本\n实测校准，保留近期历史\nR 额外计入 H 准备负担',WHITE,27)
    f.arrow([(475,374),(605,374)],GREY,dash=True)
    f.node(1360,259,545,229,'整数算符分配\n最小化最慢卡预测周期\n迁移收益 / 边界成本验收',WHITE,27)
    f.arrow([(1230,374),(1360,374)],GREY,dash=True)
    f.text(917,529,r'$T_{O,g}(b_g)\approx F_g(a_g+c_g b_g)$',29)
    f.text(1660,529,'包含 R 本地算符工作',22,color=GREY)
    f.panel(45,640,1910,394,'GPU 执行层：算符状态与 site 标识一起迁移',GPU)
    for x,title,detail,b in [(90,'GPU R','H 准备 + 本地算符','R'),
                              (745,'GPU 1','本地算符联合反向','1'),
                              (1400,'GPU g','本地算符联合反向','g')]:
        f.panel(x,707,510,262,title,WHITE)
        f.text(x+255,783,detail,24)
        f.node(x+35,838,440,80,f'算符批次 $b_{{{b}}}$\n保持各自的 site 映射',SAMPLED,25)
    f.line([(1632,572),(1632,620),(345,620)],GREY,dash=True)
    for x in (345,1000,1655):
        f.arrow([(x,620),(x,707)],GREY,dash=True)
    f.text(975,595,'仅在收益成立时请求重分配',21,color=GREY)
    f.arrow([(600,877),(745,877)],BLUE)
    f.arrow([(1255,877),(1400,877)],BLUE)
    f.arrow([(1400,936),(1275,936),(1275,1004),(620,1004),(620,936),(600,936)],BLUE,lw=1.1)
    f.text(1000,985,'允许任意卡之间双向迁移',22,color=BLUE)
    f.arrow([(45,782),(28,782),(28,224),(280,224),(280,259)],GREY,dash=True,lw=1)
    f.node(90,1090,830,95,'预取提前量：结合 H2D 与 R 完整周期调整',BUFF,25)
    f.node(1010,1090,895,95,'稠密段容量：结合等待、额度压力和显存调整',BUFF,25)
    f.foot('R 固定为输入列表第一卡；不自动选择 GPU 总数。正向回传队列容量固定，采样间隔不在运行中调整。')
    f.finish('04_adaptive_framework_zh')


def adaptive_flow():
    f = Figure('04B','基于实测成本的自适应调度','流程图 · 两段确认 / 迁移收益',height=1450)
    cx=980
    f.node(625,180,710,70,'一段完成：采集各卡耗时、RHS 次数与状态',CPU,25)
    f.node(625,295,710,80,'更新每卡固定 / 增量成本模型\n区分持续变慢、恢复与单段抖动',CPU,25)
    f.arrow([(cx,250),(cx,295)])
    f.node(625,420,710,87,'在显存约束下求候选整数分配\nR 计入解压、H 重算与本地算符',CPU,25)
    f.arrow([(cx,375),(cx,420)])
    f.diamond(710,555,540,143,'连续两段均支持\n同一有收益的分配？',24)
    f.arrow([(cx,507),(cx,555)])
    f.diamond(670,769,620,160,'预计节省时间\n覆盖迁移成本与余量？',25)
    f.arrow([(cx,698),(cx,769)])
    f.text(1010,733,'是',22,align='left')
    f.node(625,988,710,80,'请求共同流时间边界\n到达后重新验收收益与显存',CPU,25)
    f.arrow([(cx,929),(cx,988)])
    f.text(1010,960,'是',22,align='left')
    f.diamond(735,1110,490,130,'仍满足迁移条件？',24)
    f.arrow([(cx,1068),(cx,1110)])
    f.node(1455,1135,450,85,'迁移差额算符与 site\n更新分配，恢复独立推进',GPU,24)
    f.arrow([(1225,1175),(1455,1175)],BLUE)
    f.text(1340,1150,'是',22,color=BLUE)
    f.node(95,774,410,134,'保持原分配\n继续独立执行下一段',GPU,26)
    f.arrow([(710,627),(300,627),(300,774)],GREY)
    f.text(625,604,'否',22,color=GREY)
    f.arrow([(670,849),(505,849)],GREY)
    f.text(585,823,'否',22,color=GREY)
    f.arrow([(735,1175),(300,1175),(300,908)],GREY)
    f.text(530,1150,'否：取消迁移',21,color=GREY)
    f.node(1455,290,450,247,'成本包含\n必要边界之外的额外等待\n算符复制\n迁移后状态重建\n安全余量',WHITE,25)
    f.arrow([(1455,455),(1405,455),(1405,849),(1290,849)],GREY,dash=True,lw=1)
    f.node(1455,671,450,167,'每段都更新模型\n不代表每段都迁移\n不修改 ODE 与流时间网格',WHITE,24)
    f.node(625,1295,710,66,'后续段完成 → 再次观测',CPU,25)
    f.arrow([(1680,1220),(1680,1328),(1335,1328)],GREY,dash=True)
    f.arrow([(300,908),(70,908),(70,1328),(625,1328)],GREY,dash=True)
    f.arrow([(625,1328),(540,1328),(540,215),(625,215)],GREY,dash=True,lw=1)
    f.foot('共同边界仅用于有收益的迁移；边界处再次验收，条件失效则取消。成本模型为实测预测，不保证全局零空闲。')
    f.finish('04_adaptive_flow_zh')


RENDERERS = {'storage': (storage_framework,storage_flow),
             'compute': (compute_framework,compute_flow),
             'pipeline': (pipeline_framework,pipeline_flow),
             'adaptive': (adaptive_framework,adaptive_flow)}


def previews():
    panels=[]
    for module in ('01_storage','02_compute','03_pipeline','04_adaptive'):
        images=[]
        for kind in ('framework','flow'):
            p=OUT/f'{module}_{kind}_zh.png'
            if not p.exists(): break
            im=Image.open(p).convert('RGB')
            im.thumbnail((1600,1160),Image.Resampling.LANCZOS)
            images.append(ImageOps.pad(im,(1600,1160),color='white',centering=(.5,0)))
        if len(images)!=2: continue
        pair=Image.new('RGB',(3230,1160),'white')
        pair.paste(images[0],(0,0)); pair.paste(images[1],(1630,0))
        pair.save(OUT/f'{module}_pair.png')
        small=pair.copy(); small.thumbnail((2000,718),Image.Resampling.LANCZOS)
        panels.append(small)
    if len(panels)==4:
        sheet=Image.new('RGB',(2000,sum(im.height for im in panels)+54),'white')
        y=0
        for im in panels:
            sheet.paste(im,(0,y));y+=im.height+18
        sheet.save(OUT/'modules_overview.png')


def main():
    global PDF
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module',choices=('all',*RENDERERS),default='all')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    setup_fonts()
    if args.module=='all':
        PDF=PdfPages(OUT/'all_modules_zh.pdf',metadata={'Title':'流方程模拟：四模块框架与流程','Author':'PPI-Quantum_Dynamics'})
    try:
        for key,renderers in RENDERERS.items():
            if args.module in ('all',key):
                for renderer in renderers:
                    renderer()
    finally:
        if PDF is not None:
            PDF.close()
    previews()
    (OUT/'figure_manifest.json').write_text(json.dumps(RECORDS,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()

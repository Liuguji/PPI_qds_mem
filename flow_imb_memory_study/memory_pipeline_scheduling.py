"""Host-only cost model for the experimental reverse flow pipeline.

No CUDA calls or simulation state live here. Times are CUDA event intervals
(including submission gaps), not pure kernel costs. Only completed segments
train the model; changing a partition still requires a safe flow boundary.
"""
# 中文学习导航：本文件只根据已完成分段的统计量预测负载，不持有 H/O 张量，也不搬移算符。
# 主线为 observe 收集耗时 → 每卡拟合固定/边际成本 → decide 提议分配 → 主流水线安全迁移。
# 时间单位统一为秒；RHS 是一次 ODE 右端函数调用，nfe 是该函数的实际调用次数。
# CUDA event 间隔可能包含提交空隙，因此模型描述实测流水线速度，不是纯算术运算量。
from collections import deque
from math import isfinite
from statistics import median


# 每张 GPU 独立维护一个二参数模型：每次 RHS 耗时 = fixed + marginal * 本卡算符行数。
# fixed 表示不随批次行数线性增长的部分；marginal 表示再加一行的估计边际耗时。
class _OperatorCost:
    """Fit seconds/RHS = fixed + marginal * operator_count.

    One batch size cannot identify both coefficients. In that case retain the
    last identified shape (initially the 1.9:1.7 theoretical prior) and calibrate
    its scale. Distinct batch sizes allow a regularized nonnegative affine fit.
    A sustained speed change starts a new history, in BOTH directions.
    """
    def __init__(self, window):
        # rows 是有上限的拟合窗口；pending 暂存待二次确认的速度异常，changed 标记本次确认。
        self.rows = deque(maxlen=window)
        self.pending = None
        self.fixed = self.marginal = None
        self.changed = False

    def predict(self, count):
        # update 首次初始化参数后才能调用；输出是每次 RHS 的秒数，并非整个分段耗时。
        return self.fixed + self.marginal * count

    def update(self, count, unit_s, h_unit_s):
        # unit_s 已经是本卡总算符计算时间/nfe；h_unit_s 用作首次拟合的固定成本先验尺度。
        self.changed = False
        if self.fixed is None:
            # 只有一个批次大小时无法唯一分解截距与斜率，先按 1.9:1.7 的既有先验分配，
            # 再整体缩放到实测耗时。1e-12 仅保护除法，不代表可测量的设备时间分辨率。
            self.fixed = max(h_unit_s, 1e-12)
            self.marginal = self.fixed * (1.7 / 1.9)
            scale = unit_s / self.predict(count)
            self.fixed *= scale
            self.marginal *= scale
        else:
            ratio = unit_s / max(self.predict(count), 1e-12)
            # 高于预测 25% 或低于预测 20% 才进入速度变化候选；变慢和恢复变快均需确认。
            direction = 1 if ratio > 1.25 else -1 if ratio < .8 else 0
            if direction:
                if self.pending is None or self.pending[2] != direction:
                    self.pending = (count, unit_s, direction)
                    return  # A single spike must not repartition all GPUs.
                # 连续两次同方向异常才整体校准速度，并丢弃旧窗口，避免旧设备速度拖住新估计。
                previous_count, previous_time, _ = self.pending
                scale = median([ratio, previous_time / self.predict(previous_count)])
                self.fixed *= scale
                self.marginal *= scale
                self.rows.clear()
                self.rows.append((previous_count, previous_time))
                self.changed = True
            # 正常样本会取消未确认异常；确认后的当前样本与前一次异常共同进入新窗口。
            self.pending = None
        self.rows.append((count, unit_s))
        self._fit()

    def _fit(self):
        # 拟合对象是 (算符行数, 秒/RHS)，不是 (分段编号, 总耗时)，避免将不同 nfe 混为一谈。
        rows = list(self.rows)
        # With no batch-size diversity only the overall speed is observable.
        # 样本不足 4 个或只有一种行数时，保留截距/斜率比例，仅用最近两次样本调整总尺度。
        if len(rows) < 4 or len({n for n, _ in rows}) < 2:
            scale = median([t / self.predict(n) for n, t in rows[-2:]])
            self.fixed *= scale
            self.marginal *= scale
            return
        # Scale the count feature so the intercept and slope priors have
        # comparable influence. Small ridge penalty resolves noisy fits.
        # 将行数除以 width 缩放到 [0,1]，再累积带岭正则的 2×2 正规方程。
        # 正则项向当前系数靠拢，使少量、带噪声的观测不会把模型形状骤然改得过大。
        width = max(1, max(n for n, _ in rows))
        ridge = .5
        aa = bb = ridge
        ab = 0.0
        ay, by = ridge * self.fixed, ridge * self.marginal * width
        for i, (n, value) in enumerate(rows):
            # 最新样本权重为 1，越旧每步乘 .75，在有限窗口内继续强调最近设备状态。
            weight = .75 ** (len(rows) - i - 1)
            x = n / width
            aa += weight
            ab += weight * x
            bb += weight * x * x
            ay += weight * value
            by += weight * x * value
        det = aa * bb - ab * ab
        a, b = (ay * bb - by * ab) / det, (by * aa - ay * ab) / det
        # 仿射成本必须随行数增加而增加：比较两个接近坐标轴的正系数解及可行的内部解，
        # 选取相同二次目标下代价最小者，避免噪声拟合出负耗时或负边际成本。
        candidates = [(max(ay / aa, 1e-12), 1e-12),
                      (1e-12, max(by / bb, 1e-12))]
        if a > 0 and b > 0:
            candidates.append((a, b))
        a, b = min(candidates, key=lambda p:
                   aa*p[0]**2 + 2*ab*p[0]*p[1] + bb*p[1]**2 - 2*ay*p[0] - 2*by*p[1])
        # b 对应归一化行数 n/width，除回 width 才得到“每一行”的边际成本。
        self.fixed, self.marginal = a, b / width


# 对多个 GPU 的模型做统一决策：目标是缩短最慢设备决定的段耗时，同时让收益覆盖迁移成本。
class ReverseLoadBalancer:
    """Continuously observe all GPUs; confirm moves using two complete segments."""
    policy = 'all_gpu_affine_two_segment_payback'

    def __init__(self, gpu_count, h_rank, *, window=4, hysteresis=.10,
                 operator_bytes=0):
        # h_rank 是所选设备列表中的位置，不一定等于 CUDA 设备号；该卡另承担 H 重算。
        self.h_rank = h_rank
        self.models = [_OperatorCost(max(4, 2*window)) for _ in range(gpu_count)]
        # 只保留最近两段用于收益确认；horizon 限制外推长度，防止用遥远未来收益证明迁移划算。
        self.samples = deque(maxlen=2)
        self.horizon = max(4, 2*window)
        # 实际最小增益限制在 1%~5%；operator_bytes 是迁移一整行算符所需的数据量。
        self.gain_threshold = min(.05, max(.01, hysteresis*.25))
        self.operator_bytes = operator_bytes
        self.migration_submit_s = .001
        self.last_migration = -2
        self.history = []

    def observe(self, *, segment, counts, compute_s, nfe, intervals,
                h_recompute_s, h_nfe, h_intervals, decode_s, copy_s, copy_bytes):
        # 只能送入已完成分段；counts/compute_s/nfe 按同一 GPU 顺序排列，intervals 是该段区间数。
        if self.samples and segment <= self.samples[-1]['segment']:
            raise ValueError('Each completed segment must be observed exactly once')
        if (intervals <= 0 or min(nfe, default=0) <= 0 or
                not all(isfinite(t) and t > 0 for t in compute_s)):
            # 零工作或非法耗时不能参与每 RHS 归一化，也不能充当“两段连续确认”中的一段。
            self.samples.clear()  # A zero-work boundary cannot confirm a move.
            return
        previous = self.samples[-1] if self.samples else None
        # h_unit 是秒/H-RHS，h_density 是 H-RHS/重放区间；两者相乘可预测每区间 H 重算耗时。
        # 当前没有 H 重算时复用上段估计；首段还没有历史则以算符计算统计作为备用尺度。
        h_unit = (h_recompute_s / h_nfe if h_nfe > 0 else
                  previous['h_unit'] if previous else min(t/f for t, f in zip(compute_s, nfe)))
        h_density = (h_nfe / h_intervals if h_intervals > 0 else
                     previous['h_density'] if previous else median(f/intervals for f in nfe))
        for model, count, value, rhs in zip(self.models, counts, compute_s, nfe):
            model.update(count, value / rhs, h_unit)
        # 保留原始段耗时供后面逐段复核，并同时保存解码、复制与 H 准备成本。
        self.samples.append(dict(segment=segment, counts=list(counts), compute=list(compute_s),
            nfe=list(nfe), intervals=intervals, h_unit=h_unit, h_density=h_density,
            h_prepare=h_recompute_s + decode_s, decode=decode_s,
            copy_s=max(0., copy_s), copy_bytes=copy_bytes))

    @staticmethod
    def _partition(total, fixed, slopes, caps, old):
        """Exact integer minimax for positive affine costs, bounded per GPU.

        Incremental finish times are sorted lists, one per GPU. Taking the
        smallest next finish time finds the minimum possible makespan.
        Start by retaining old rows within that makespan to minimize transfers.
        """
        # fixed[i]+slopes[i]*k 是第 i 卡持有 k 行的预测结束时间；caps[i] 给出可容纳行数上限。
        # 正斜率使各卡的“再多一行结束时间”递增，因此每次选最小者可构造整数最小瓶颈解。
        trial = [0] * len(old)
        for _ in range(total):
            available = [i for i in range(len(old)) if trial[i] < caps[i]]
            if not available:
                # 总容量不足时保留旧划分，交由调用方维持当前状态，不返回丢失算符行的部分结果。
                return list(old)
            rank = min(available, key=lambda i: (fixed[i]+slopes[i]*(trial[i]+1), i))
            trial[rank] += 1
        # 第一遍只确定最小瓶颈 limit；第二遍计算每卡在该瓶颈内允许的最多行数。
        # +1e-8 用于减轻浮点数恰在整数边界下方时的向下截断误差。
        limit = max(a+b*n for a, b, n in zip(fixed, slopes, trial))
        capacity = [min(cap, max(0, int((limit-a)/b + 1e-8)))
                    for a, b, cap in zip(fixed, slopes, caps)]
        # 先尽量保留原有行，只分配不得不挪出的余量：多个同样快的划分中减少迁移数量。
        counts = [min(n, cap) for n, cap in zip(old, capacity)]
        for _ in range(total-sum(counts)):
            available = [i for i in range(len(old)) if counts[i] < capacity[i]]
            if not available:
                return trial  # Floating-point boundary fallback.
            rank = min(available, key=lambda i: (fixed[i]+slopes[i]*(counts[i]+1), i))
            counts[rank] += 1
        return counts

    def decide(self, *, boundary, remaining, completed, caps=None, apply=False):
        """remaining holds (reverse intervals, H replay intervals) AFTER boundary.

        Compare projected completion WITH and WITHOUT a boundary: necessary
        queued work must not be charged again as migration overhead.
        Copy and rebuild cost plus a 25% margin must be paid back within a
        bounded forecast horizon; no extrapolation to an arbitrarily long run.
        """
        # remaining 的每个元素是边界之后一段的 (O 反向区间数, H 重放区间数)，二者可能不同。
        # 本方法仅返回并记录提议，不改变张量归属；真正移动由 pipeline.py 在安全边界完成。
        if not self.samples:
            return None
        latest = self.samples[-1]
        old = latest['counts']
        record = dict(segment=latest['segment']+1, boundary=boundary,
            counts_before=old.copy(), target_counts=old.copy(), moved=False,
            migration_requested=False, decision='apply' if apply else 'measure',
            reason='need_two_segments', policy=self.policy)
        self.history.append(record)
        # 两段必须使用同一划分，且距上次迁移留出确认期，避免迁移产生的瞬态触发来回抖动。
        if (len(self.samples) < 2 or self.samples[0]['counts'] != old or
                latest['segment'] - self.last_migration < 2):
            return record
        if not remaining or len(self.models) < 2:
            record['reason'] = 'no_remaining_work'
            return record
        size, replay = remaining[0]
        if size <= 0:
            record['reason'] = 'zero_work_segment'
            return record
        # 由最近两段的 RHS/区间密度把“秒/RHS”模型换算为下一段耗时；中位数缓和测量波动。
        density = [median(s['nfe'][i]/s['intervals'] for s in self.samples)
                   for i in range(len(old))]
        h_unit = median(s['h_unit'] for s in self.samples)
        h_density = median(s['h_density'] for s in self.samples)
        decode = median(s['decode'] for s in self.samples)
        producer = decode + h_unit*h_density*replay
        # H 重算卡的固定成本额外包含解码与重放；它分得 0 行算符时仍需承担这份工作。
        fixed = [m.fixed*f*size + (producer if i == self.h_rank else 0.)
                 for i, (m, f) in enumerate(zip(self.models, density))]
        slopes = [m.marginal*f*size for m, f in zip(self.models, density)]
        caps = list(caps) if caps is not None else [sum(old)] * len(old)
        target = self._partition(sum(old), fixed, slopes, caps, old)
        copy_floor = median(s['copy_s']/s['intervals'] for s in self.samples)*size
        def cycle(counts):
            # 流水线周期由最慢的计算卡或复制路径决定，用最大值而非简单累加各卡时间。
            return max([copy_floor] + [a+b*n for a, b, n in zip(fixed, slopes, counts)])
        old_time, new_time = cycle(old), cycle(target)
        record.update(target_counts=target, producer_s=producer,
            fixed_cost_s=fixed, operator_rate_s=slopes,
            fixed_rhs_s=[m.fixed for m in self.models],
            marginal_rhs_s=[m.marginal for m in self.models],
            sustained_speed_change=[m.changed for m in self.models],
            predicted_old_s=old_time, predicted_new_s=new_time,
            predicted_gpu_before_s=[a+b*n for a,b,n in zip(fixed, slopes, old)],
            predicted_gpu_after_s=[a+b*n for a,b,n in zip(fixed, slopes, target)],
            confirmation_segments=[s['segment']+1 for s in self.samples])
        # 若参与改分配的卡仍有未确认速度异常，或预计改善不足阈值，先继续观察而不迁移。
        if any(m.pending is not None and a != b for m,a,b in zip(self.models,old,target)):
            record['reason'] = 'unconfirmed_speed_change'
            return record
        if target == old or new_time >= old_time*(1-self.gain_threshold):
            record['reason'] = 'balanced_or_small_gain'
            return record
        # Re-evaluate the SAME proposed split using each of the two actual
        # samples. A single unusual H-replay or device interval cannot move it.
        # 把同一个 target 分别代入两段实测数据：仅按模型比例缩放算符时间，H 准备和复制仍固定。
        # 这一步要求两段各自都能证明收益，避免平均值掩盖其中一段实际没有收益的情况。
        gains = []
        for s in self.samples:
            before, after = [], []
            for i, model in enumerate(self.models):
                extra = s['h_prepare'] if i == self.h_rank else 0.
                before.append(extra+s['compute'][i])
                after.append(extra+s['compute'][i]*model.predict(target[i])/model.predict(old[i]))
            prev = max([s['copy_s']] + before)
            nxt = max([s['copy_s']] + after)
            gains.append((prev-nxt)/prev)
        record['confirmed_gain_fractions'] = gains
        if min(gains) < self.gain_threshold:
            record['reason'] = 'gain_not_confirmed_twice'
            return record
        # 只累加接收端增加的行数，避免源和目标把同一次搬移重复计数。
        moved = sum(max(0, b-a) for a,b in zip(old,target))
        bandwidths = [s['copy_bytes']/s['copy_s'] for s in self.samples
                      if s['copy_bytes'] > 0 and s['copy_s'] > 0]
        # 无有效复制样本时用 12e9 字节/秒作为估计，不把它解释为实测硬件链路带宽。
        bandwidth = median(bandwidths) if bandwidths else 12e9
        copy_cost = moved*self.operator_bytes/max(bandwidth, 1.)
        # Completed indices cannot reveal a partly executed segment. Predict
        # queued work, but charge only its EXTRA impact on the global finish
        # time. Charging max(backlog)-min(backlog) would count the slow GPU's
        # necessary work twice and can permanently prevent recovery moves.
        # completed 只能说明各卡已完成到哪里，不能看出正在执行的段完成百分比，因此 backlog 是估计。
        # 回本比较必须扣除本来就要完成的排队工作，仅将额外会合等待记作迁移代价。
        backlog = [max(0, boundary-done)*(a+b*n)
                   for done,a,b,n in zip(completed,fixed,slopes,old)]
        units = sum(work for work, _ in remaining[:self.horizon])/size
        # 用有限预测窗口的总 O 区间数换算成“下一段大小”的倍数；这是假定近期速度延续的估计。
        without_boundary = max([copy_floor*units] +
            [queued+units*(a+b*n) for queued,a,b,n in zip(backlog,fixed,slopes,old)])
        # apply 表示边界应用阶段的重新评估，已支付的会合等待不再计入未来成本。
        drain = 0. if apply else max(0., max(backlog)+units*old_time-without_boundary)
        cost = drain + self.migration_submit_s + copy_cost
        saving = (old_time-new_time)*units
        record.update(moved_operators=moved, estimated_drain_s=drain,
            estimated_boundary_wait_s=max(backlog),
            estimated_without_boundary_s=without_boundary,
            estimated_copy_s=copy_cost, estimated_rebuild_s=self.migration_submit_s,
            estimated_migration_cost_s=cost, forecast_segments=min(len(remaining),self.horizon),
            forecast_saving_s=saving, remaining_segments=len(remaining))
        # 节省必须覆盖“额外等待 + 提交/重建 + 数据复制”，再额外留出 25% 余量才请求迁移。
        if saving <= 1.25*cost:
            record['reason'] = 'migration_will_not_pay_back'
            return record
        record.update(migration_requested=True, reason='confirmed_net_benefit')
        return record

    def migrated(self, boundary, submit_s):
        # 由主流水线在迁移完成后回报：记下冷却边界，并以指数平滑更新提交/重建成本估计。
        self.last_migration = boundary
        self.migration_submit_s = max(.001, .5*self.migration_submit_s + .5*submit_s)

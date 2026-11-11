"""每块板的累积器（原型）：底板 + 差分投票 + 可见性归一化的活动量。

对应 01 新方案里的 (D) 阶段。三条关键设计：

1. **底板（bg）用「状态内、只统计可见像素的中值」**——定机位下老师站久了，
   他的像素会污染中值；所以中值只吃 `vis_eff` 内的像素（其它置 NaN）。
   状态起点是空板、且写了字的像素通常 <50% 帧数，中值自然收敛到「裸板」。
2. **投票（votes）用滑动窗口**——像素"最近有没有显著异于底板"。
   写上去的字会一直异于底板 → 票一直在；被擦掉的就掉出窗口。
   这样 `ink_mask` 表达的是**当前板面**，而不是"曾经出现过什么"。
3. **活动量按可见面积归一化，且只在「两帧都可见」的像素上算**——
   前者让「被另一块板/老师挡住」不会把新增率压低（否则会被误判成写完了）；
   后者让「老师走开重新露出旧字」不被算成新增笔画（方案 §4.1）。
"""
from __future__ import annotations

import warnings
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


def nan_median0(stack: np.ndarray) -> np.ndarray:
    """沿第 0 轴的 NaN 中值，与 ``np.nanmedian(stack, axis=0)`` 逐像素相同；全 NaN 给 NaN。

    numpy 对短轴（这里 ≤16 帧）走掩码数组的慢路径，并对每个全 NaN 像素发一次警告：
    data/2 1080p 实测每次 17 ms、3 分钟片段触发约 200 万次 warnings.warn，占 ① 单帧耗时 ~1/4。
    排序后 NaN 落在末尾，按每像素有效个数取中间一两个即可。
    """
    s = np.sort(stack, axis=0)
    n = (~np.isnan(stack)).sum(axis=0)
    lo = np.maximum((n - 1) // 2, 0)[None]
    hi = np.maximum(n // 2, 0)[None]
    if n.max(initial=0) == 0:
        return np.full(stack.shape[1:], np.nan, dtype=stack.dtype)
    med = (np.take_along_axis(s, lo, 0)[0] + np.take_along_axis(s, hi, 0)[0]) * 0.5
    med[n == 0] = np.nan
    return med


#: 「已成形」的墨迹：连续这么多次可信观测都是字（2 fps 下约 10 s）
ESTABLISHED_OBS = 20
#: 擦除量只算最近这么久内被擦掉的（配准噪声长期累积不会冒充擦板）
ERASED_WINDOW_S = 120.0
#: 已成形的字要连续这么多次可信观测都是空白才算擦掉；一次空白多半是手臂阴影/二值化抖动
ERASE_CONFIRM_OBS = 6
#: 被记为擦掉的像素又连续这么多次是字 → 撤销（人走开、阴影散了，字原样还在）
ERASE_REVERT_OBS = 3


@dataclass
class Obs:
    """一次观测的汇总量（喂给事件状态机）。"""
    t: float
    add_rate: float      # 新增笔画率（按可见面积归一化）
    rm_rate: float       # 消失笔画率（判擦板用）
    ink_frac: float      # 当前可见区域内墨迹占比
    vis_frac: float      # 板面可见比例（板被挡/被另一块板盖住时下降）
    occ_frac: float      # 其中被启发式判为"人"的比例
    conf: float          # 板面跟踪置信度
    slide_shift: int = 0  # 板面纵向平移量（px，0=静止）：相邻两次观测的墨迹
                          # 行剖面相关峰值在非零位移且明显强于原地重合时给出。
                          # 滑动期间事件机冻结一切判定（用户规则：等黑板静止了
                          # 再操作）。原地增减（写字/擦板）不产生位移，不受影响。
    edge_motion: bool = False  # 边缘框的纵向几何移动（外部检测器提供）
    suppress_start: bool = False  # 重定位后的稳定保护期：不把残余配准差异当落笔
    suppress_erase: bool = False  # 擦除检测的短保护；与较长的落笔保护分离
    transition_status: str = "stable"
    preexisting_ink: bool = False  # 配准失败后重建基准时，画面已有可信细笔画
    held_ink_frac: float = 0.0  # 含遮挡区旧字迹的板面占比；不作为擦板证据
    cx: float = 0.0      # 面板四角中心 x（帧坐标，主循环填）——轨迹诊断用
    cy: float = 0.0      # 面板四角中心 y（帧坐标，主循环填）
    illum_delta: float = 0.0  # 当前帧相对底板的全局亮度偏移（诊断）
    rm_cells: tuple[float, ...] = ()  # 擦除量在 4×2 板面网格中的分布
    # 最近 ERASED_WINDOW_S 内被擦掉的「已成形」墨迹：占本页（已成形 ∪ 已擦）的比例、
    # 占板面的比例、开始擦的时刻。边擦边写时新写的字不会抵消它（held 墨迹会）。
    erased_frac: float = 0.0
    erased_abs: float = 0.0
    erased_t0: float | None = None
    add_cells: tuple[float, ...] = ()  # 新增量在同一网格中的分布


class BoardAccum:
    def __init__(
        self,
        canvas: tuple[int, int],
        *,
        polarity: str = "light",     # light=浅色字（粉笔/白板笔）；dark=深色字
        thr: float = 18.0,           # 与底板差多少算"有笔画"
        vote_frac: float = 0.12,     # 滑动窗口内多少比例的可见帧命中才算笔画
        vote_window: int = 15,       # 投票滑窗（帧数，2 fps 时约 7.5 s）
        bg_window: int = 16,         # 底板中值窗口（状态内）
        occ_thr: float | None = None,
        occ_open: int = 11,
        occ_min_frac: float = 0.012,
        occ_enable: bool = True,
        bg_scale: float = 0.5,
        transition_guard_s: float = 2.0,
        erase_reacquire_guard_s: float = 12.0,
        reveal_guard_s: float = 1.2,
        transition_timeout_s: float = 6.0,
        rebase_min_ink: float = 0.005,
    ) -> None:
        self.w, self.h = canvas
        self.polarity = polarity
        self.thr = thr
        self.vote_frac = vote_frac
        self.occ_thr = occ_thr if occ_thr is not None else thr * 3
        self.occ_open = occ_open
        self.occ_min_frac = occ_min_frac
        self.occ_enable = occ_enable

        self.bg_scale = bg_scale
        self.transition_guard_s = max(0.0, transition_guard_s)
        self.erase_reacquire_guard_s = max(0.0, erase_reacquire_guard_s)
        self.reveal_guard_s = max(0.0, reveal_guard_s)
        self.transition_timeout_s = max(0.0, transition_timeout_s)
        self.rebase_min_ink = max(0.0, rebase_min_ink)
        self.bw = max(8, int(round(self.w * bg_scale)))
        self.bh = max(8, int(round(self.h * bg_scale)))
        self.bg_buf: deque[np.ndarray] = deque(maxlen=bg_window)
        self.vote_buf: deque[np.ndarray] = deque(maxlen=vote_window)
        self.bg: np.ndarray | None = None        # 全分辨率底板（差分用）
        self.bg_small: np.ndarray | None = None  # 半分辨率底板（NaN 兜底用，尺寸必须匹配）
        self.prev_ink = np.zeros((self.h, self.w), bool)
        self.prev_vis = np.zeros((self.h, self.w), bool)
        self.held_ink = np.zeros((self.h, self.w), bool)
        self.known_ink = np.zeros((self.h, self.w), bool)
        self.visible_streak = np.zeros((self.h, self.w), np.uint8)
        self.ink_age = np.zeros((self.h, self.w), np.uint8)
        self.erased_at = np.full((self.h, self.w), -1e9, np.float32)
        self.blank_run = np.zeros((self.h, self.w), np.uint8)
        self.blank_t0 = np.zeros((self.h, self.w), np.float32)
        self.ever_seen = np.zeros((self.h, self.w), np.int32)   # 每像素被看到过多少帧
        self.n_obs = 0
        self.last_occ = np.zeros((self.h, self.w), np.uint8)
        self._last_gray: np.ndarray | None = None
        self._transition_ref_gray: np.ndarray | None = None
        self._transition_ref_vis: np.ndarray | None = None
        self._transition_pending = False
        self._transition_failure_since: float | None = None
        self._suppress_start_until = -1e9
        self._suppress_erase_until = -1e9

    # ---------------------------------------------------------------- 观测
    def observe(self, gray: np.ndarray, vis: np.ndarray, t: float,
                conf: float = 1.0, *, freeze_background: bool = False,
                freeze_ink_mask: bool = False,
                fallback_allowed: bool = False) -> Obs:
        g = gray.astype(np.float32)
        vis = vis.astype(bool)

        # ① 人物启发式：大块、实心、且与底板差异大 → 判为遮挡（细笔画会被开运算吃掉）
        occ = self._occlusion(g)
        vis_eff = vis & ~occ

        # 框发生移动时保存最后一帧稳定板面。框停稳后，先用板书特征估计
        # 新旧本地画布间的仿射变换，再把投票窗/底板/前帧掩膜一起映射到
        # 新坐标。匹配不可靠时保持冻结，避免重绑定产生的整片 add/rm。
        if freeze_ink_mask and self.vote_buf and not self._transition_pending:
            self._transition_ref_gray = (self._last_gray.copy()
                                         if self._last_gray is not None else None)
            self._transition_ref_vis = self.prev_vis.copy()
            self._transition_pending = self._transition_ref_gray is not None
            self._transition_failure_since = None
        elif freeze_ink_mask and self._transition_pending:
            # A new movement interrupts the stable failure window.
            self._transition_failure_since = None
        transition_failed = False
        transition_status = "stable"
        preexisting_ink = False
        if freeze_ink_mask:
            transition_status = "moving"
        if (self._transition_pending and not freeze_ink_mask
                and self._transition_ref_gray is not None):
            transform = self._estimate_transition(self._transition_ref_gray, g,
                                                  self._transition_ref_vis,
                                                  vis_eff)
            if transform is None:
                transition_failed = True
                transition_status = "alignment_pending"
                if self._transition_failure_since is None:
                    self._transition_failure_since = t
                if (fallback_allowed and t - self._transition_failure_since
                        >= self.transition_timeout_s):
                    self._rebase_from_stable_view(g, vis_eff)
                    transition_failed = False
                    transition_status = "rebased_guard"
                    self._suppress_start_until = t + self.transition_guard_s
                    self._suppress_erase_until = t + max(2.0, self.erase_reacquire_guard_s)
                    preexisting_ink = (self.ink_frac_stroke(vis_eff)
                                       >= self.rebase_min_ink)
            else:
                self._warp_state(transform)
                self._transition_pending = False
                self._transition_ref_gray = None
                self._transition_ref_vis = None
                self._transition_failure_since = None
                self._suppress_start_until = t + self.transition_guard_s
                self._suppress_erase_until = t + self.erase_reacquire_guard_s
                transition_status = "aligned_guard"

        # ② 缩小图与可见区域。背景更新延后到当前帧墨迹识别后，避免把刚
        #    写上的粉笔字收进背景中值；旧实现先更新背景，持久笔画会在约 8 秒
        #    后变成“底色”，墨迹掩码随之衰减并触发假擦板。
        small = cv2.resize(g, (self.bw, self.bh), interpolation=cv2.INTER_AREA)
        small_vis = cv2.resize(vis_eff.astype(np.uint8), (self.bw, self.bh),
                               interpolation=cv2.INTER_NEAREST) > 0

        # ③ 投票滑窗：+1 命中笔画 / 0 可见但没命中 / −1 不可见
        vote = np.full((self.h, self.w), -1, np.int8)
        illum_delta = 0.0
        if self.bg is not None:
            d = g - self.bg
            # 全板曝光/照明漂移会令几乎每个像素都同向偏亮或偏暗，原始
            # 差分会把底色变化误当成粉笔。板书通常只占少数像素，因此用
            # 可见板面的差分中位数估计全局亮度偏移，再只对残差判笔画。
            # 中位数对少量真实笔画稳健；局部的笔画变化仍会保留下来。
            d_vis = d[vis_eff]
            d_finite = d_vis[np.isfinite(d_vis)]
            if d_finite.size:
                illum_delta = float(np.median(d_finite))
                d = d - illum_delta
            hit = (d >= self.thr) if self.polarity == "light" else (d <= -self.thr)
            vote[vis_eff] = 0
            vote[vis_eff & hit] = 1
        # 运动期间边缘重定位/透视变换会让同一笔画落在不同像素上。冻结时
        # 不把这些错位差异写入投票窗，保留最后一张稳定墨迹掩膜；否则运动本身
        # 会制造 add/rm，停稳后再被事件机误认为擦板。
        mask_frozen = ((freeze_ink_mask or transition_failed
                        or self._transition_pending) and bool(self.vote_buf))
        if mask_frozen:
            ink = self.ink_mask
            visible_now = vis_eff
        else:
            self.vote_buf.append(vote)
            V = np.stack(self.vote_buf)
            seen = (V != -1).sum(0)
            hits = (V == 1).sum(0)
            ink = (seen > 0) & (hits >= np.maximum(1, np.ceil(self.vote_frac * seen)))
            visible_now = V[-1] != -1
        # ④ 指标（按可见面积归一化；活动只算"两帧都可见"的像素）
        both = visible_now & self.prev_vis
        area_now = max(1, int(visible_now.sum()))
        area_both = max(1, int(both.sum()))
        ink_now = ink & visible_now
        add_mask = (ink & both & ~self.prev_ink) if not mask_frozen else None
        add = 0 if add_mask is None else int(add_mask.sum())
        rm_mask = (~ink & both & self.prev_ink) if not mask_frozen else None
        if rm_mask is not None:
            # 被挡着时擦掉的字：人挡在板前擦，擦完走开，这些像素从「不可见」
            # 直接变成「可见的空白」，从没有「两帧都可见」过，上面的 rm 永远数不到。
            # 用遮挡前最后一次可信的墨迹（held_ink）比：曾经是字、重新可见满
            # 3 帧（与下方 trust_current 同一门槛）后已经不是字 → 也算移除。
            # data/2：人形掩码改成逐帧后，b01e00 2657s 那次边讲边擦的擦板就只剩这条证据。
            reveal_rm = (visible_now & ~ink & self.known_ink & self.held_ink
                         & (self.visible_streak >= 2) & ~rm_mask)
            rm_mask |= reveal_rm
        rm = 0 if rm_mask is None else int(rm_mask.sum())
        rm_cells: tuple[float, ...] = ()
        add_cells: tuple[float, ...] = ()
        if rm_mask is not None and add_mask is not None:
            rm_values, add_values = [], []
            for ys in np.array_split(np.arange(self.h), 2):
                for xs in np.array_split(np.arange(self.w), 4):
                    if len(ys) and len(xs):
                        ix = np.ix_(ys, xs)
                        rm_values.append(float(rm_mask[ix].sum()) / area_both)
                        add_values.append(float(add_mask[ix].sum()) / area_both)
                    else:
                        rm_values.append(0.0)
                        add_values.append(0.0)
            rm_cells = tuple(rm_values)
            add_cells = tuple(add_values)

        # 人/邻板挡住的地方沿用最后一次可信观测。刚解除遮挡的前两帧
        # 投票窗可能只有极少量新样本，暂不让它覆盖旧字迹；随后接纳当前
        # 板面，使真实擦除最终仍可被观察到。
        self.visible_streak[~visible_now] = 0
        self.visible_streak[visible_now] = np.minimum(
            self.visible_streak[visible_now].astype(np.uint16) + 1,
            255).astype(np.uint8)
        trust_current = (visible_now & (not mask_frozen)
                         & ((self.visible_streak >= 3) | ~self.known_ink))
        metric_ink = np.where(trust_current, ink, self.held_ink)
        self.held_ink[trust_current] = ink[trust_current]
        # 已成形的字在可信观测里连续 ERASE_CONFIRM_OBS 次是空白 → 记为擦掉，时刻取
        # 空白开始的那次。data/2 只要一次空白就记时，人边写边挡（掩码外的手臂、阴影）
        # 把旁边的字记成「擦了」，erased_frac 在不擦板时也常冲到 0.6+。
        blank = trust_current & ~ink
        grow = trust_current & ink
        self.blank_run[blank] = np.minimum(self.blank_run[blank].astype(np.uint16) + 1,
                                           255).astype(np.uint8)
        self.blank_run[grow] = 0
        self.blank_t0[blank & (self.blank_run == 1)] = t
        confirmed = blank & (self.blank_run == ERASE_CONFIRM_OBS)
        hit = confirmed & (self.ink_age >= ESTABLISHED_OBS)
        self.erased_at[hit] = self.blank_t0[hit]
        self.ink_age[confirmed] = 0
        self.ink_age[grow] = np.minimum(self.ink_age[grow].astype(np.uint16) + 1,
                                        255).astype(np.uint8)
        # 记为擦掉后字又回来了 → 是遮挡不是擦。真擦后在原处重写的只占新字的一小部分，
        # 撤销它们只让 erased_frac 略低
        self.erased_at[grow & (self.ink_age >= ERASE_REVERT_OBS)] = -1e9
        recent = self.erased_at >= t - ERASED_WINDOW_S
        n_recent = int(recent.sum())
        n_page = int((recent | (self.ink_age >= ESTABLISHED_OBS)).sum())
        erased_t0 = (float(np.percentile(self.erased_at[recent], 10))
                     if n_recent else None)
        self.known_ink |= visible_now
        self.ever_seen += visible_now.astype(np.int32)

        # 人物掩码降频更新时，可见面积会突然增减。增大造成假新增，
        # 减小会让可见区墨迹比例骤降、被误当擦板；两种跃迁都须保护。
        visibility_shift = (self.n_obs > 0 and not mask_frozen
                            and abs(int(visible_now.sum())
                                    - int(self.prev_vis.sum()))
                            >= 0.05 * self.w * self.h)
        # 只防假开页。擦除证据不再因此清空：人形掩码逐帧更新后，老师走动就会让
        # 可见面积每帧变 5% 以上，旧做法会在他边走边擦时反复清掉擦除证据；
        # 重新露出的像素已由上面的 reveal_rm 按遮挡前的墨迹正确计入。
        if visibility_shift:
            self._suppress_start_until = max(
                self._suppress_start_until, t + self.reveal_guard_s)

        # 滑板检测：相邻两次观测的墨迹**行剖面**做一维相关。整体纵向平移
        # （滚动黑板）→ 相关峰在非零位移且明显强于原地重合；写字/擦板只改
        # 变局部，峰仍留在 0。行剖面（非逐像素）是为了便宜：观测频率低，
        # 这个信号只用来"冻结判定"，不需要精确配准。
        slide_shift = 0
        if not mask_frozen and self.n_obs > 0 and self.prev_ink is not None:
            a = self.prev_ink.sum(axis=1).astype(np.float32)
            b = ink.sum(axis=1).astype(np.float32)
            if a.sum() > 20 and b.sum() > 20:
                n = self.h
                corr = np.correlate(b - b.mean(), a - a.mean(), mode="full")
                mid = n - 1
                lim = int(0.6 * n)
                lo, hi = mid - lim, mid + lim + 1
                k = int(np.argmax(corr[lo:hi])) + lo - mid
                if abs(k) >= 6 and corr[mid + k] > 1.5 * max(corr[mid], 1e-6):
                    slide_shift = k

        # ③ 背景只用可见且非笔画的像素更新。保护上一帧与当前帧识别到的字：
        #    新字第一帧就会从旧背景中显现，之后不会被滚动中值吸收。换位或板面
        #    平移期间冻结背景更新；否则稳定保护期里仍会把恢复后可见的字学成底色。
        # A missing background must be bootstrapped even during an externally
        # flagged edge-motion window. Otherwise reset_state() after a page flip
        # can leave the accumulator permanently blind while the board remains
        # in that window (NaN illumination delta, zero ink forever).
        if (not freeze_background and not transition_failed
                and not self._transition_pending and slide_shift == 0):
            # During bootstrap there is no ink mask yet, so collect visible
            # pixels until a background can be formed. Once initialized, keep
            # current and previous strokes out of the rolling background.
            protected = ((ink | self.prev_ink) if self.bg is not None
                         else np.zeros((self.h, self.w), dtype=bool))
            protected_small = cv2.resize(
                protected.astype(np.uint8), (self.bw, self.bh),
                interpolation=cv2.INTER_AREA) > 0
            bg_vis = small_vis & ~protected_small
            self.bg_buf.append(np.where(bg_vis, small, np.nan).astype(np.float32))
            if len(self.bg_buf) >= 3:
                new_bg = nan_median0(np.stack(self.bg_buf))
                if self.bg_small is not None:
                    new_bg = np.where(np.isnan(new_bg), self.bg_small, new_bg)
                if not np.isnan(new_bg).all():
                    self.bg_small = new_bg
                    self.bg = cv2.resize(new_bg, (self.w, self.h),
                                         interpolation=cv2.INTER_LINEAR)

        if not mask_frozen:
            self.prev_ink, self.prev_vis = ink, visible_now
            self._last_gray = g.copy()
        self.n_obs += 1
        self.last_occ = occ.astype(np.uint8)

        return Obs(
            t=t,
            add_rate=add / area_both,
            rm_rate=rm / area_both,
            ink_frac=float(ink_now.sum()) / area_now,
            held_ink_frac=float(metric_ink.sum()) / (self.w * self.h),
            vis_frac=float(vis.sum()) / (self.w * self.h),
            occ_frac=float((vis & occ).sum()) / max(1, int(vis.sum())),
            conf=conf,
            slide_shift=slide_shift,
            illum_delta=illum_delta,
            rm_cells=rm_cells,
            add_cells=add_cells,
            edge_motion=bool(transition_failed or self._transition_pending),
            suppress_start=t < self._suppress_start_until,
            suppress_erase=t < self._suppress_erase_until,
            transition_status=transition_status,
            preexisting_ink=preexisting_ink,
            erased_frac=n_recent / max(1, n_page),
            erased_abs=n_recent / (self.w * self.h),
            erased_t0=erased_t0,
        )

    def _rebase_from_stable_view(self, gray: np.ndarray,
                                 vis: np.ndarray) -> None:
        """Restart in a stationary frame when old/new chalk cannot be aligned.

        A spatial median supplies a local bare-board estimate. Seed the vote
        window with visible thin chalk so writing already on the board survives
        rebasing; never treat the coordinate change as an add/rm observation.
        """
        u8 = np.clip(gray, 0, 255).astype(np.uint8)
        k = min(15, min(self.w, self.h) | 1)
        if k % 2 == 0:
            k -= 1
        base = cv2.medianBlur(u8, max(3, k)).astype(np.float32)
        delta = gray - base
        ink = ((delta >= self.thr) if self.polarity == "light"
               else (delta <= -self.thr)) & vis
        # The metal rim is not a chalk stroke and must not seed a page.
        rim_y = max(3, int(round(self.h * 0.08)))
        rim_x = max(3, int(round(self.w * 0.025)))
        ink[:rim_y] = ink[-rim_y:] = False
        ink[:, :rim_x] = ink[:, -rim_x:] = False
        # Long straight metal edges may lie several pixels inside the box.
        # Their connected components span much of a board; chalk characters do
        # not. Removing the entire component also removes a hanging microphone
        # attached to the upper frame (observed on the right blank boards).
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            ink.astype(np.uint8), 8)
        for i in range(1, n):
            if (stats[i, cv2.CC_STAT_WIDTH] >= 0.25 * self.w
                    or stats[i, cv2.CC_STAT_HEIGHT] >= 0.4 * self.h):
                ink[labels == i] = False
        vote = np.full((self.h, self.w), -1, np.int8)
        vote[vis] = 0
        vote[ink] = 1
        self.vote_buf.clear()
        self.vote_buf.append(vote)
        self.bg_buf.clear()
        self.bg = base
        self.bg_small = cv2.resize(base, (self.bw, self.bh),
                                   interpolation=cv2.INTER_AREA)
        self.prev_ink = ink.copy()
        self.prev_vis = vis.copy()
        self.held_ink = ink.copy()
        self.known_ink = vis.copy()
        self.visible_streak = vis.astype(np.uint8)
        self.ink_age = np.where(ink, ESTABLISHED_OBS, 0).astype(np.uint8)
        self.erased_at.fill(-1e9)
        self.blank_run.fill(0)
        self._last_gray = gray.copy()
        self._transition_pending = False
        self._transition_ref_gray = None
        self._transition_ref_vis = None
        self._transition_failure_since = None

    @staticmethod
    def _estimate_transition(reference: np.ndarray, current: np.ndarray,
                             reference_vis: np.ndarray | None,
                             current_vis: np.ndarray) -> np.ndarray | None:
        """Estimate a conservative old→new affine map from stable board content."""
        if reference.shape != current.shape or min(reference.shape) < 40:
            return None
        old = np.clip(reference, 0, 255).astype(np.uint8)
        new = np.clip(current, 0, 255).astype(np.uint8)
        old_mask = (reference_vis.astype(np.uint8) * 255
                    if reference_vis is not None else None)
        new_mask = current_vis.astype(np.uint8) * 255
        sift = cv2.SIFT_create(nfeatures=700, contrastThreshold=0.025)
        kp0, d0 = sift.detectAndCompute(old, old_mask)
        kp1, d1 = sift.detectAndCompute(new, new_mask)
        if d0 is None or d1 is None or len(kp0) < 12 or len(kp1) < 12:
            return None
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2)
        good = [m for pair in pairs if len(pair) == 2
                for m, n in [pair] if m.distance < 0.72 * n.distance]
        if len(good) < 12:
            return None
        src = np.float32([kp0[m.queryIdx].pt for m in good])
        dst = np.float32([kp1[m.trainIdx].pt for m in good])
        affine, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
            maxIters=2000, confidence=0.995)
        if affine is None or inliers is None or int(inliers.sum()) < 10:
            return None
        scale = float(np.hypot(affine[0, 0], affine[1, 0]))
        angle = abs(float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0]))))
        h, w = reference.shape
        if (not 0.8 <= scale <= 1.25 or angle > 12.0
                or abs(float(affine[0, 2])) > 0.30 * w
                or abs(float(affine[1, 2])) > 0.30 * h):
            return None
        return affine.astype(np.float32)

    def _warp_state(self, affine: np.ndarray) -> None:
        size = (self.w, self.h)
        self.vote_buf = deque((cv2.warpAffine(
            v, affine, size, flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=-1).astype(np.int8)
            for v in self.vote_buf), maxlen=self.vote_buf.maxlen)
        self.prev_ink = cv2.warpAffine(
            self.prev_ink.astype(np.uint8), affine, size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0).astype(bool)
        self.prev_vis = cv2.warpAffine(
            self.prev_vis.astype(np.uint8), affine, size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0).astype(bool)
        self.held_ink = cv2.warpAffine(
            self.held_ink.astype(np.uint8), affine, size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0).astype(bool)
        self.known_ink = cv2.warpAffine(
            self.known_ink.astype(np.uint8), affine, size,
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
            borderValue=0).astype(bool)
        self.visible_streak = cv2.warpAffine(
            self.visible_streak, affine, size, flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.ink_age = cv2.warpAffine(
            self.ink_age, affine, size, flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        self.erased_at.fill(-1e9)
        self.blank_run.fill(0)
        self.ever_seen = cv2.warpAffine(
            self.ever_seen, affine, size, flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if self.bg is not None:
            self.bg = cv2.warpAffine(self.bg, affine, size,
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT,
                                     borderValue=float("nan"))
        sx, sy = self.bw / self.w, self.bh / self.h
        small_affine = affine.copy()
        small_affine[0, :] *= sx
        small_affine[1, :] *= sy
        small_size = (self.bw, self.bh)
        self.bg_buf = deque((cv2.warpAffine(
            b, small_affine, small_size, flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))
            for b in self.bg_buf), maxlen=self.bg_buf.maxlen)
        if self.bg_small is not None:
            self.bg_small = cv2.warpAffine(
                self.bg_small, small_affine, small_size,
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"))

    def _occlusion(self, g: np.ndarray) -> np.ndarray:
        """大块实心差异区 = 人（细笔画开运算后消失，所以不会被误判）。"""
        if self.bg is None or not self.occ_enable:
            return np.zeros((self.h, self.w), bool)
        d = np.abs(g - self.bg)
        cand = (d > self.occ_thr).astype(np.uint8)
        k = np.ones((self.occ_open, self.occ_open), np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, k)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
        keep = np.zeros_like(cand)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= self.occ_min_frac * self.w * self.h:
                keep[lab == i] = 1
        return cv2.dilate(keep, k) > 0

    # ---------------------------------------------------------------- 产物
    @property
    def ink_mask(self) -> np.ndarray:
        """当前板面的笔画掩码；遮挡处沿用最后一次可见的字迹。"""
        if not self.vote_buf:
            return self.held_ink.copy()
        V = np.stack(self.vote_buf)
        seen = (V != -1).sum(0)
        hits = (V == 1).sum(0)
        voted = (seen > 0) & (hits >= np.maximum(1, np.ceil(self.vote_frac * seen)))
        return np.where(self.known_ink & ~self.prev_vis, self.held_ink, voted)

    def ink_mask_strict(self, frac: float = 0.5) -> np.ndarray:
        """严格版笔画掩码：要求**过半**可见帧都命中。

        面板切分要用它：默认的 `vote_frac=0.12` 对"滑板残留/轻微错位"太宽松，
        会在缝附近也点亮大片像素，导致"零墨迹带"判据失效（实测 ink 覆盖被抬到 0.4）。
        严格版只保留"确实一直写在板上"的笔画。
        """
        if not self.vote_buf:
            return np.zeros((self.h, self.w), bool)
        V = np.stack(self.vote_buf)
        seen = (V != -1).sum(0)
        hits = (V == 1).sum(0)
        return (seen > 0) & (hits >= np.maximum(1, np.ceil(frac * seen)))

    def seen_mask(self) -> np.ndarray:
        """至少被看到过一帧的像素（判完整性 revealed_frac 用）。"""
        return self.ever_seen > 0

    def ink_frac_stroke(self, vis: np.ndarray | None = None, *,
                        thick_px: int = 3) -> float:
        """判空专用的墨迹占比：只算**细笔画**，把"厚块"剔掉。

        动机（两个实测反例）：
          · `data/1010` 上排右侧面板从没写过字，但板前垂着一支笔（+阴影），
            一坨就占了 4.9%；
          · 上排左侧面板被幕布/另一块板盖住一截，**露出来的那条白边**在滑动
            窗口里被投成一大片"墨迹"，占 12.6%~15% —— 可这块板一个字也没写。

        判据取"形状"而不是"面积"：板书是**细笔画**（这块板 1600 宽的成品上，
        粉笔字约 2~3 px 宽），而上面两类都是**厚块**。用一次小核腐蚀把能撑住
        腐蚀的厚块找出来剔掉，剩下的才算字。

        代价（写清楚，别当它是万能的）：整块板只写了一个**又大又粗**的字时，
        也会被判成厚块 → 有漏掉的风险；`--min-ink` 可以往下调。
        """
        ink = (self.ink_mask if vis is None
               else (self.ink_mask & vis.astype(bool)))
        area = max(1, int(vis.sum()) if vis is not None else self.w * self.h)
        if not ink.any():
            return 0.0
        k = np.ones((max(1, thick_px), max(1, thick_px)), np.uint8)
        thick = cv2.dilate(cv2.erode(ink.astype(np.uint8), k), k) > 0
        return float((ink & ~thick).sum()) / area

    def reset_state(self) -> None:
        """确认擦板后重建；调用方必须先确认擦除，避免误报清空有效笔画。"""
        self.bg_buf.clear()
        self.vote_buf.clear()
        self.bg = None
        self.bg_small = None
        self.prev_ink = np.zeros((self.h, self.w), bool)
        self.prev_vis = np.zeros((self.h, self.w), bool)
        self.held_ink = np.zeros((self.h, self.w), bool)
        self.known_ink = np.zeros((self.h, self.w), bool)
        self.visible_streak = np.zeros((self.h, self.w), np.uint8)
        self.ink_age = np.zeros((self.h, self.w), np.uint8)
        self.erased_at.fill(-1e9)
        self.blank_run.fill(0)
        self._last_gray = None
        self._transition_ref_gray = None
        self._transition_ref_vis = None
        self._transition_pending = False
        self._transition_failure_since = None
        self._suppress_start_until = -1e9
        self._suppress_erase_until = -1e9

    # ---------------------------------------------------------- 颜色/渲染
    def colors(self, local_color: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """从本帧板本地彩色图估「底色」与「笔画色」（各自取中位数）。"""
        m = cv2.resize(self.ink_mask.astype(np.uint8), (local_color.shape[1],
                                                         local_color.shape[0]),
                       interpolation=cv2.INTER_NEAREST) > 0
        if m.sum() < 50:                       # 还没写什么字：整块当底色
            base = np.median(local_color.reshape(-1, 3), axis=0)
            stroke = base + (60 if self.polarity == "light" else -60)
            return base.astype(np.float32), stroke.astype(np.float32)
        base = np.median(local_color[~m].reshape(-1, 3), axis=0)
        stroke = np.median(local_color[m].reshape(-1, 3), axis=0)
        return base.astype(np.float32), stroke.astype(np.float32)

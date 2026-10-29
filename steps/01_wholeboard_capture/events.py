"""事件状态机（原型）：写完 / 擦板 / 挂起 / 恢复。

对应 01 新方案里的 (E) 阶段。**一条纪律**：可见面积不够时不下结论——
板被另一块板或老师挡住时，你根本不知道它写完没有，这时只能"弱观测"。

    IDLE ──检测到落笔──▶ WRITING ──停笔 ≥ quiet──▶ SETTLE（触发截图）
    WRITING ──墨迹相对峰值清空（擦板翻页；只擦一部分→续页）──▶ 结案 + 开新 state
    任意 ──可见率 < vis_min 持续 suspend_hold──▶ SUSPENDED（冻结，不判定）
    SUSPENDED ──重新可见──▶ RESUME
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from accum import Obs


@dataclass
class Event:
    name: str                 # start | settle | erase | suspend | resume | end
    t: float
    info: dict = field(default_factory=dict)


#: 慢擦：本页墨迹（含遮挡前沿用值）比近期峰值至少低这么多（相对）
SLOW_WIPE_DROP = 0.4
#: 慢擦：且绝对下降至少这么多（板面比例），防止稀疏页的小抖动
SLOW_WIPE_MIN_ABS = 0.035
#: 慢擦：低位要持续这么久才确认（老师边擦边讲，擦一半停下是常态）
SLOW_WIPE_HOLD_S = 6.0
#: 慢擦：峰值只在最近这么久内找
SLOW_WIPE_LOOKBACK_S = 180.0
#: 峰值用这么多个相邻观测的中位数，单帧尖峰（人影边缘、反光）不算峰
SLOW_WIPE_PEAK_SMOOTH = 5

#: 擦除比例判定（accum.erased_frac）：最近被擦掉的已成形墨迹占本页至少这么多
ERASED_WIPE_FRAC = 0.4
#: 且被擦面积占板面至少这么多（稀疏页擦两个字不算擦板）
ERASED_WIPE_ABS = 0.04
#: 且持续这么久（人刚走开、撤销还没来得及发生的那几帧不算）
ERASED_WIPE_HOLD_S = 10.0


def slow_wipe(hist, t: float) -> float | None:
    """边讲边擦：本页墨迹一点点被擦掉，任何 5 s 窗口里的移除量都不够「擦板」。

    data/2 b01 2657s：held 墨迹 35 s 内 0.152 → 0.054，单帧 rm 只有零点几个百分点。
    ``hist`` 是本页 (t, held_ink) 序列（板动/重配准时清空，所以峰值与当前值
    同一坐标系）。近期平滑峰值之后，墨迹持续 ``SLOW_WIPE_HOLD_S`` 低于峰值的
    (1-DROP) 且绝对下降 ≥ MIN_ABS → 返回下降开始的时刻（峰值之后最后一次
    还在峰值 95% 以上的时刻），否则 None。
    """
    pts = [(ti, v) for ti, v in hist if t - ti <= SLOW_WIPE_LOOKBACK_S]
    k = SLOW_WIPE_PEAK_SMOOTH
    if len(pts) < k + 4:
        return None
    vals = [v for _, v in pts]
    smooth = [sorted(vals[i:i + k])[k // 2] for i in range(len(vals) - k + 1)]
    i_peak = max(range(len(smooth)), key=lambda i: smooth[i])
    peak = smooth[i_peak]
    low = peak * (1.0 - SLOW_WIPE_DROP)
    if peak - low < SLOW_WIPE_MIN_ABS:
        low = peak - SLOW_WIPE_MIN_ABS
    tail = [(ti, v) for ti, v in pts if t - ti <= SLOW_WIPE_HOLD_S]
    if (len(tail) < 4 or tail[0][0] > t - SLOW_WIPE_HOLD_S + 1.0
            or tail[0][0] <= pts[i_peak + k // 2][0]
            or max(v for _, v in tail) > low):
        return None
    t_begin = pts[i_peak + k // 2][0]
    for ti, v in pts[i_peak + k // 2:]:
        if v >= 0.95 * peak:
            t_begin = ti
    return t_begin


class BoardState:
    def __init__(
        self,
        *,
        slow_wipe_enable: bool = False,  # 慢擦判定；capture.py 默认开（--no-slow-wipe 关）
        erased_wipe_enable: bool = False,  # 擦除比例判定（见 ERASED_WIPE_*）
        quiet: float = 4.0,            # 停笔多久算写完
        add_hi: float = 0.0015,        # 落笔阈值（新增率）
        add_lo: float = 0.0004,        # 停笔阈值（双阈值迟滞，避免抖动反复触发）
        cooldown: float = 2.0,         # 截图后的冷却
        vis_min: float = 0.6,          # 允许判定的最小可见面积比
        suspend_hold: float = 1.0,     # 完全不可观测多久算挂起
        wipe_min_abs: float = 0.03,    # 稳定板框内累计移除至少 3% 面积
        erase_writing_min_window_rm: float = 0.03,
        erase_writing_min_peak: float = 0.006,
        erase_writing_min_cell_support: int = 6,
        erase_writing_cell_min_rm: float = 0.004,
        erase_stable_max_cell_share: float = 0.34,
        erase_writing_min_rm_add_ratio: float = 3.0,
        wipe_window_s: float = 5.0,    # 当前移除量的短时累计窗口
        wipe_confirm_s: float = 0.75,  # 擦除证据持续确认时间，过滤短时差分突变
        wipe_min_hits: int = 3,
        wipe_min_peak: float = 0.008,
        wipe_min_span_s: float = 0.75,
        erase_refractory: float = 10.0,  # 翻页后短暂等待重建，避免把残留差分当成落笔
        calib_obs: int = 20,           # 用开头多少个观测标定"活动量噪声地板"
        start_confirm_hits: int = 2,   # 短窗口内至少几次越过落笔线才开页
        start_confirm_window: float = 1.2,
        illum_motion_threshold: float = 4.0,
        erase_occlusion_threshold: float = 0.08,
        erase_occlusion_hold: float = 3.0,
        erase_add_reset_cell_ratio: float = 1.3,
        erase_add_reset_max_overlap: float = 0.75,
        erase_add_reset_strong_ratio: float = 3.0,
        erase_max_rm_add_ratio: float = 5.0,
        erase_min_rm_add_ratio: float = 1.4,
        erase_max_window_rm: float = 0.09,
        erase_rebind_add_spike: float = 0.0225,
        erase_rebind_settle_s: float = 3.0,
        erase_reacquire_min_window_rm: float = 0.105,
        erase_reacquire_min_peak: float = 0.023,
        erase_reacquire_min_cell_support: int = 7,
        erase_reacquire_max_cell_share: float = 0.35,
        erase_reacquire_max_window_rm: float = 0.20,
        erase_reacquire_max_peak: float = 0.13,
        erase_reacquire_rebind_max_window_rm: float = 0.14,
        erase_reacquire_rebind_max_peak: float = 0.06,
        erase_reacquire_fast_min_window_rm: float = 0.055,
        erase_reacquire_fast_min_hits: int = 2,
        erase_reacquire_fast_min_span_s: float = 0.4,
        erase_reacquire_fast_min_cell_support: int = 8,
        erase_reacquire_fast_max_peak: float = 0.06,
        erase_reacquire_fast_rebind_min_window_rm: float = 0.08,
        erase_reacquire_fast_rebind_min_peak: float = 0.03,
        erase_reacquire_fast_rebind_max_peak: float = 0.05,
        erase_reacquire_fast_rebind_min_ratio: float = 0.8,
        erase_reacquire_fast_idle_min_ink: float = 0.12,
        erase_reacquire_idle_min_peak: float = 0.08,
        erase_reacquire_full_clear_min_window_rm: float = 0.08,
        erase_reacquire_full_clear_min_hits: int = 3,
        erase_reacquire_full_clear_max_ink: float = 0.06,
        erase_reacquire_full_clear_min_cell_support: int = 6,
        erase_reacquire_full_clear_min_drop: float = 0.10,

        erase_stable_min_peak: float = 0.0,
        erase_reacquire_fast_writing_max_window_rm: float = 0.075,
        erase_reacquire_fast_writing_max_peak: float = 0.04,
        erase_reacquire_fast_writing_max_cell_share: float = 0.30,
        erase_reacquire_fast_writing_min_ratio: float = 1.4,
        erase_reacquire_fast_writing_min_ink: float = 0.14,
        erase_reacquire_fast_writing_min_current_rm: float = 0.005,
        erase_reacquire_fast_writing_max_ratio: float = 2.0,
        erase_reacquire_fast_writing_weak_min_window_rm: float = 0.065,
        erase_reacquire_fast_writing_weak_min_peak: float = 0.012,
        erase_reacquire_fast_writing_weak_max_peak: float = 0.020,
        erase_reacquire_fast_writing_weak_min_ratio: float = 1.3,
        erase_reacquire_fast_writing_weak_min_cell_support: int = 5,
        erase_reacquire_fast_writing_weak_min_cell_share: float = 0.38,
        erase_reacquire_fast_writing_weak_max_cell_share: float = 0.50,
        erase_reacquire_fast_writing_weak_min_ink: float = 0.13,
        erase_reacquire_fast_writing_broad_min_window_rm: float = 0.10,
        erase_reacquire_fast_writing_broad_min_peak: float = 0.03,
        erase_reacquire_fast_writing_broad_max_peak: float = 0.04,
        erase_reacquire_fast_writing_broad_min_ratio: float = 1.2,
        erase_reacquire_fast_writing_broad_max_ratio: float = 2.0,
        erase_reacquire_fast_writing_broad_min_cell_support: int = 4,
        erase_reacquire_fast_writing_broad_max_cell_share: float = 0.45,
        erase_reacquire_fast_writing_broad_min_ink: float = 0.17,
        erase_reacquire_fast_min_ratio: float = 0.5,
        erase_reacquire_fast_max_ratio: float = 8.0,
        erase_reacquire_max_rm_add_ratio: float = 2.8,
        erase_reacquire_writing_max_rm_add_ratio: float = 1.6,
        erase_blank_recover_s: float = 5.0,
        erase_blank_recover_ink: float = 0.075,
        erase_blank_max_ink: float = 0.06,
        erase_partial_min_window_rm: float = 0.03,
        erase_partial_min_peak: float = 0.006,
        erase_partial_min_cell_support: int = 3,
        erase_partial_max_cell_share: float = 0.6,
        erase_partial_max_window_rm: float = 0.09,
        erase_partial_min_ink: float = 0.0,
        erase_partial_max_illum_delta: float = 6.0,
        erase_partial_max_rm_add_ratio: float = 5.0,
    ) -> None:
        self.quiet = quiet
        self.add_hi = add_hi
        self.add_lo = add_lo
        self.cooldown = cooldown
        self.vis_min = vis_min
        self.suspend_hold = suspend_hold
        self.wipe_min_abs = wipe_min_abs
        self.erase_writing_min_window_rm = max(
            self.wipe_min_abs, erase_writing_min_window_rm)
        self.erase_writing_min_peak = max(wipe_min_peak, erase_writing_min_peak)
        self.erase_writing_min_cell_support = max(
            1, int(erase_writing_min_cell_support))
        self.erase_writing_cell_min_rm = max(0.0, erase_writing_cell_min_rm)
        self.erase_stable_max_cell_share = max(
            0.0, min(1.0, erase_stable_max_cell_share))
        self.erase_writing_min_rm_add_ratio = max(
            0.0, erase_writing_min_rm_add_ratio)
        self.wipe_window_s = max(0.5, wipe_window_s)
        self.wipe_confirm_s = max(0.0, wipe_confirm_s)
        self.wipe_min_hits = max(1, int(wipe_min_hits))
        self.wipe_min_peak = max(0.0, wipe_min_peak)
        self.wipe_min_span_s = max(0.0, wipe_min_span_s)
        self.erase_candidate_since: float | None = None
        self.erase_refractory = erase_refractory
        # Preserve the timestamp of an almost-confirmed wipe if board motion or
        # a short reacquisition guard interrupts its rm window. Detection still
        # requires a fresh, fully-confirmed stable rm window; this only records
        # when that confirmed removal sequence began.
        self.last_motion_end_t: float | None = None
        self.erase_time_anchor_t: float | None = None
        self.erase_time_anchor_seen_t: float | None = None
        self.erase_time_anchor_interrupted = False
        self.start_confirm_hits = max(1, start_confirm_hits)
        self.start_confirm_window = max(0.0, start_confirm_window)
        self.illum_motion_threshold = max(0.0, illum_motion_threshold)
        self.erase_occlusion_threshold = max(0.0, erase_occlusion_threshold)
        self.erase_occlusion_hold = max(0.0, erase_occlusion_hold)
        self.erase_add_reset_cell_ratio = max(0.0, erase_add_reset_cell_ratio)
        self.erase_add_reset_max_overlap = max(0.0, min(1.0, erase_add_reset_max_overlap))
        self.erase_add_reset_strong_ratio = max(0.0, erase_add_reset_strong_ratio)
        self.erase_max_rm_add_ratio = max(0.0, erase_max_rm_add_ratio)
        self.erase_min_rm_add_ratio = max(0.0, erase_min_rm_add_ratio)
        self.erase_max_window_rm = max(0.0, erase_max_window_rm)
        self.erase_occlusion_until = -1e9
        self.erase_rebind_add_spike = max(0.0, erase_rebind_add_spike)
        self.erase_rebind_settle_s = max(0.0, erase_rebind_settle_s)
        self.erase_rebind_watch_until = -1e9
        self.erase_rebind_until = -1e9
        # Keep only short-term per-frame removal measurements across coordinate
        # reacquisition. They are not ink-history comparisons: this path uses
        # the same current-frame rm/add/cell deltas as the stable detector, with
        # stricter spatial-spread requirements while the normal path is gated.
        self.erase_reacquire_min_window_rm = max(
            0.0, erase_reacquire_min_window_rm)
        self.erase_reacquire_min_peak = max(0.0, erase_reacquire_min_peak)
        self.erase_reacquire_min_cell_support = max(
            1, int(erase_reacquire_min_cell_support))
        self.erase_reacquire_max_cell_share = max(
            0.0, min(1.0, erase_reacquire_max_cell_share))
        self.erase_reacquire_max_window_rm = max(
            self.erase_reacquire_min_window_rm,
            erase_reacquire_max_window_rm)
        self.erase_reacquire_max_peak = max(
            self.erase_reacquire_min_peak, erase_reacquire_max_peak)
        self.erase_reacquire_rebind_max_window_rm = max(
            self.erase_reacquire_min_window_rm,
            erase_reacquire_rebind_max_window_rm)
        self.erase_reacquire_rebind_max_peak = max(
            self.erase_reacquire_min_peak, erase_reacquire_rebind_max_peak)
        self.erase_reacquire_fast_min_window_rm = max(
            0.0, erase_reacquire_fast_min_window_rm)
        self.erase_reacquire_fast_min_hits = max(
            1, int(erase_reacquire_fast_min_hits))
        self.erase_reacquire_fast_min_span_s = max(
            0.0, erase_reacquire_fast_min_span_s)
        self.erase_reacquire_fast_min_cell_support = max(
            1, int(erase_reacquire_fast_min_cell_support))
        self.erase_reacquire_fast_max_peak = max(
            self.erase_reacquire_min_peak, erase_reacquire_fast_max_peak)
        self.erase_reacquire_fast_rebind_min_window_rm = max(
            0.0, erase_reacquire_fast_rebind_min_window_rm)
        self.erase_reacquire_fast_rebind_min_peak = max(
            self.erase_reacquire_min_peak, erase_reacquire_fast_rebind_min_peak)
        self.erase_reacquire_fast_rebind_max_peak = max(
            self.erase_reacquire_fast_rebind_min_peak,
            erase_reacquire_fast_rebind_max_peak)
        self.erase_reacquire_fast_rebind_min_ratio = max(
            0.0, erase_reacquire_fast_rebind_min_ratio)
        self.erase_reacquire_fast_idle_min_ink = max(
            0.0, erase_reacquire_fast_idle_min_ink)
        self.erase_reacquire_idle_min_peak = max(
            self.erase_reacquire_min_peak, erase_reacquire_idle_min_peak)
        self.erase_reacquire_full_clear_min_window_rm = erase_reacquire_full_clear_min_window_rm
        self.erase_reacquire_full_clear_min_hits = erase_reacquire_full_clear_min_hits
        self.erase_reacquire_full_clear_max_ink = erase_reacquire_full_clear_max_ink
        self.erase_reacquire_full_clear_min_cell_support = erase_reacquire_full_clear_min_cell_support
        self.erase_reacquire_full_clear_min_drop = erase_reacquire_full_clear_min_drop
        self.erase_stable_min_peak = max(0.0, erase_stable_min_peak)
        self.erase_reacquire_fast_writing_max_window_rm = max(
            self.erase_reacquire_fast_min_window_rm,
            erase_reacquire_fast_writing_max_window_rm)
        self.erase_reacquire_fast_writing_max_peak = max(
            self.erase_reacquire_min_peak,
            erase_reacquire_fast_writing_max_peak)
        self.erase_reacquire_fast_writing_max_cell_share = max(
            0.0, min(1.0, erase_reacquire_fast_writing_max_cell_share))
        self.erase_reacquire_fast_writing_min_ratio = max(
            0.0, erase_reacquire_fast_writing_min_ratio)
        self.erase_reacquire_fast_writing_min_ink = max(
            0.0, erase_reacquire_fast_writing_min_ink)
        self.erase_reacquire_fast_writing_min_current_rm = max(
            0.0, erase_reacquire_fast_writing_min_current_rm)
        self.erase_reacquire_fast_writing_max_ratio = max(
            0.0, erase_reacquire_fast_writing_max_ratio)
        self.erase_reacquire_fast_writing_weak_min_window_rm = max(
            0.0, erase_reacquire_fast_writing_weak_min_window_rm)
        self.erase_reacquire_fast_writing_weak_min_peak = max(
            0.0, erase_reacquire_fast_writing_weak_min_peak)
        self.erase_reacquire_fast_writing_weak_max_peak = max(
            self.erase_reacquire_fast_writing_weak_min_peak,
            erase_reacquire_fast_writing_weak_max_peak)
        self.erase_reacquire_fast_writing_weak_min_ratio = max(
            0.0, erase_reacquire_fast_writing_weak_min_ratio)
        self.erase_reacquire_fast_writing_weak_min_cell_support = max(
            1, int(erase_reacquire_fast_writing_weak_min_cell_support))
        self.erase_reacquire_fast_writing_weak_min_cell_share = max(
            0.0, min(1.0, erase_reacquire_fast_writing_weak_min_cell_share))
        self.erase_reacquire_fast_writing_weak_max_cell_share = max(
            self.erase_reacquire_fast_writing_weak_min_cell_share,
            min(1.0, erase_reacquire_fast_writing_weak_max_cell_share))
        self.erase_reacquire_fast_writing_weak_min_ink = max(
            0.0, erase_reacquire_fast_writing_weak_min_ink)
        self.erase_reacquire_fast_writing_broad_min_window_rm = max(
            self.erase_reacquire_fast_min_window_rm,
            erase_reacquire_fast_writing_broad_min_window_rm)
        self.erase_reacquire_fast_writing_broad_min_peak = max(
            0.0, erase_reacquire_fast_writing_broad_min_peak)
        self.erase_reacquire_fast_writing_broad_max_peak = max(
            self.erase_reacquire_fast_writing_broad_min_peak,
            erase_reacquire_fast_writing_broad_max_peak)
        self.erase_reacquire_fast_writing_broad_min_ratio = max(
            0.0, erase_reacquire_fast_writing_broad_min_ratio)
        self.erase_reacquire_fast_writing_broad_max_ratio = max(
            self.erase_reacquire_fast_writing_broad_min_ratio,
            erase_reacquire_fast_writing_broad_max_ratio)
        self.erase_reacquire_fast_writing_broad_min_cell_support = max(
            1, int(erase_reacquire_fast_writing_broad_min_cell_support))
        self.erase_reacquire_fast_writing_broad_max_cell_share = max(
            0.0, min(1.0, erase_reacquire_fast_writing_broad_max_cell_share))
        self.erase_reacquire_fast_writing_broad_min_ink = max(
            0.0, erase_reacquire_fast_writing_broad_min_ink)
        self.erase_reacquire_fast_min_ratio = max(
            0.0, erase_reacquire_fast_min_ratio)
        self.erase_reacquire_fast_max_ratio = max(
            self.erase_reacquire_fast_min_ratio,
            erase_reacquire_fast_max_ratio)
        self.erase_reacquire_max_rm_add_ratio = max(
            0.0, erase_reacquire_max_rm_add_ratio)
        self.erase_reacquire_writing_max_rm_add_ratio = max(
            0.0, erase_reacquire_writing_max_rm_add_ratio)
        self.erase_blank_recover_s = erase_blank_recover_s
        self.erase_blank_recover_ink = erase_blank_recover_ink
        self.erase_blank_max_ink = erase_blank_max_ink
        self.pending_erase: dict | None = None
        self.erase_partial_min_window_rm = max(0.0, erase_partial_min_window_rm)
        self.erase_partial_min_cell_support = max(
            1, int(erase_partial_min_cell_support))
        self.erase_partial_min_peak = max(0.0, erase_partial_min_peak)
        self.erase_partial_max_cell_share = max(
            0.0, min(1.0, erase_partial_max_cell_share))
        self.erase_partial_max_window_rm = max(
            self.erase_partial_min_window_rm, erase_partial_max_window_rm)
        self.erase_partial_min_ink = max(0.0, erase_partial_min_ink)
        self.erase_partial_max_illum_delta = max(
            0.0, erase_partial_max_illum_delta)
        self.erase_partial_max_rm_add_ratio = max(
            self.erase_min_rm_add_ratio, erase_partial_max_rm_add_ratio)
        self.partial_wipe_candidate: dict | None = None
        self.erase_reacquire_history: deque[
            tuple[float, float, float, tuple[float, ...], bool]
        ] = deque()
        self.erase_reacquire_candidate_since: float | None = None
        self.reacquire_guard_active = False
        self.start_candidates: deque[float] = deque()

        self.calib_obs = calib_obs
        self.calib: list[float] = []
        self.calibrated = calib_obs <= 0
        self.noise_floor = 0.0
        self.calib_obs = calib_obs
        self.calib: list[float] = []
        self.calibrated = calib_obs <= 0
        self.noise_floor = 0.0
        self.state = "IDLE"
        self.t_start: float | None = None
        self.t_last_change: float | None = None
        self.state_id = 0
        self.revision = 0
        self.n_captures = 0
        self.suspended = False
        self.low_vis_since: float | None = None
        self.cooldown_until = -1e9
        # 擦板判定只累计稳定观测中的当前 rm（像素移除量）；不保存或比较
        # 本页历史墨迹峰值、低谷或净下降。
        self.rm_run = 0.0
        self.motion_active = False
        self.erase_refractory_until = -1e9
        self.rm_history: deque[tuple[float, float]] = deque()
        self.ink_history: deque[tuple[float, float]] = deque(maxlen=64)
        self.held_history: deque[tuple[float, float]] = deque(maxlen=1200)
        self.slow_wipe_enable = slow_wipe_enable
        self.erased_wipe_enable = erased_wipe_enable
        self.erased_since: float | None = None
        self.rm_cells_history: deque[tuple[float, tuple[float, ...]]] = deque()
        self.add_window_history: deque[tuple[float, float]] = deque()
        # state 地板：合并回滚（capture.py 里的续页判定）会把 state_id 拨回旧号，
        # 新开的页必须越过「已用过的最大号」，否则会复用旧号、撞上旧 entry。
        self.state_floor = 0
        self.vis_hist: deque[tuple[float, float]] = deque(maxlen=4000)
        self.track: list[dict] = []        # 诊断用：逐观测记录

    def _clear_rm_history(self) -> None:
        self.rm_history.clear()
        self.rm_cells_history.clear()
        self.partial_wipe_candidate = None

    def _clear_reacquire_rm_history(self) -> None:
        self.erase_reacquire_history.clear()
        self.erase_reacquire_candidate_since = None

    # ---------------------------------------------------------------- 主入口
    def feed(self, obs: Obs) -> list[Event]:
        t = obs.t
        self.ink_history.append((t, float(obs.ink_frac)))
        while self.ink_history and t - self.ink_history[0][0] > 12.0:
            self.ink_history.popleft()
        self.track.append({
            "t": t, "add": obs.add_rate, "rm": obs.rm_rate, "ink": obs.ink_frac,
            "held_ink": obs.held_ink_frac,
            "vis": obs.vis_frac, "occ": obs.occ_frac, "conf": obs.conf,
            "state": self.state,
            "shift": obs.slide_shift,                # 内容滚动位移（行剖面相关）
            "edge_motion": obs.edge_motion,
            "suppress_start": obs.suppress_start,
            "suppress_erase": obs.suppress_erase,
            "transition_status": obs.transition_status,
            "preexisting_ink": obs.preexisting_ink,
            "illum_delta": obs.illum_delta,
            "cx": obs.cx, "cy": obs.cy,              # 面板四角中心（轨迹诊断）
            "rm_cells": [round(v, 5) for v in obs.rm_cells],
            "add_cells": [round(v, 5) for v in obs.add_cells],
            "erase_rebind_guard": False,
        })
        evs: list[Event] = []

        # 全板空白可能来自板面滑走/被完全挡住，而不是擦板。空白出现时
        # 先把擦板挂起；若数秒内墨迹重新出现，就撤销这次擦板。
        if self.pending_erase is not None:
            pending = self.pending_erase
            if (t - pending["at"] < self.erase_blank_recover_s
                    and obs.ink_frac >= self.erase_blank_recover_ink):
                self.pending_erase = None
            elif t - pending["at"] >= self.erase_blank_recover_s:
                self.pending_erase = None
                evs.append(Event("erase", pending["erase_t"], pending["info"]))
                self._close_page(t)
                return evs
            else:
                return evs

        # 先记录重配准状态。运动、照明突变和低可见率都可能使本次观测
        # 提前返回；若在这些分支之后才记录，保护期会被整个跳过，旧坐标
        # 下的峰值随后就会把正常的墨迹回落误判成擦板。
        if obs.transition_status in ("aligned_guard", "visibility_guard",
                                     "rebased_guard"):
            self._clear_rm_history()
            self.reacquire_guard_active = True
            if self.erase_time_anchor_t is not None:
                self.erase_time_anchor_interrupted = True
        # A fallback rebase establishes a fresh coordinate baseline; its first
        # differences can include real erasure. Only suppress large add spikes
        # after a verified alignment transform, where old/new coordinates can
        # temporarily disagree.
        if obs.transition_status == "aligned_guard":
            self.erase_rebind_watch_until = max(
                self.erase_rebind_watch_until, t + self.erase_rebind_settle_s)
        if (t <= self.erase_rebind_watch_until
                and obs.add_rate >= self.erase_rebind_add_spike):
            # 边缘重绑定后的大面积“新增”会先污染投票窗，随后同一批错位
            # 像素又表现为 rm。等投票窗重新稳定后再采集擦除证据。
            self.erase_rebind_until = max(
                self.erase_rebind_until, t + self.erase_rebind_settle_s)
        erase_rebind_guard = t < self.erase_rebind_until
        if (erase_rebind_guard
                and (obs.add_rate > self.add_lo or obs.rm_rate > 0.005)):
            # 活动仍在继续时，保护期从最后一帧活动重新计时。否则本次差分
            # 虽然被丢弃，保护结束后残余投票变化仍会以一组新 rm 重新触发。
            self.erase_rebind_until = max(
                self.erase_rebind_until, t + self.erase_rebind_settle_s)
        self.track[-1]["erase_rebind_guard"] = erase_rebind_guard
        if (self.reacquire_guard_active and not obs.suppress_start
                and not obs.edge_motion and obs.slide_shift == 0
                and obs.vis_frac >= self.vis_min
                and (self.illum_motion_threshold <= 0
                     or abs(obs.illum_delta) < self.illum_motion_threshold)):
            self.rm_run = 0.0
            self._clear_rm_history()
            self.reacquire_guard_active = False
        geometry_reacquire_guard = (bool(obs.suppress_start)
                                    or self.reacquire_guard_active)
        # 落笔保护可持续更久；稳定配准后的擦除检测使用独立短保护。
        erase_reacquire_guard = (bool(obs.suppress_erase)
                                 or obs.transition_status in (
                                     "aligned_guard", "visibility_guard",
                                     "rebased_guard"))

        # ⓪ 标定期：先量出"什么都没写"时的活动量噪声地板。
        #    板在滑动时（即使没人写字）差分投票也会有残留 → 噪声能到 0.01~0.04，
        #    硬编码 add_hi=0.0015 会让状态机一直以为在写。
        if not self.calibrated:
            if obs.vis_frac >= self.vis_min:
                self.calib.append(obs.add_rate)
            if len(self.calib) >= self.calib_obs:
                arr = sorted(self.calib)
                med = arr[len(arr) // 2]
                mad = sorted(abs(x - med) for x in arr)[len(arr) // 2]
                self.noise_floor = med
                self.add_hi = max(self.add_hi, med + 5.0 * max(mad, 1e-4))
                self.add_lo = max(self.add_lo, med + 2.0 * max(mad, 1e-4))
                self.calibrated = True
            return evs

        # 配准无法恢复但身份和框已确认：当前稳定帧的空间细笔画就是已有
        # 板书。给它建页，后续静默可结页；不把整板重定位差异当作一次落笔。
        if (obs.transition_status == "rebased_guard" and obs.preexisting_ink
                and self.state == "IDLE"):
            self.state = "WRITING"
            self.t_start = t
            self.t_last_change = t
            self.start_candidates.clear()
            self._clear_rm_history()
            self._clear_reacquire_rm_history()
            evs.append(Event("start", t, {
                "state_id": self.state_id, "confirmed_at": t,
                "cause": "rebase_existing_ink",
            }))
            return evs

        # ⓪-2 滑动冻结：板面正在平移（滑板）时**什么都不判**——不翻页、
        #    不结算（用户规则：移黑板的时候不要进行操作，等黑板静止了再操作）。
        #    行剖面位移由 accum 给出（obs.slide_shift）。滑动视为活动：
        #    静默时钟重置，静止后重新计 quiet。
        if obs.slide_shift != 0 or obs.edge_motion:
            if self.erase_time_anchor_t is not None:
                self.erase_time_anchor_interrupted = True
            self.motion_active = True
            self.t_last_change = t
            self.rm_run = 0.0
            self._clear_rm_history()
            self._clear_reacquire_rm_history()
            self.erase_candidate_since = None
            return evs

        if self.motion_active:
            # 运动结束后从稳定帧重新累计当前移除量；不把运动前后墨迹比例
            # 的差异当作擦除证据。
            self.motion_active = False
            self.last_motion_end_t = t
            self.rm_run = 0.0
            self._clear_rm_history()
            self.erase_candidate_since = None

        # 全板亮度突变会留下局部差分残影，尽管 accum 已扣除全局中位偏移，
        # 这些残影仍可能短暂越过 add_hi。亮度偏移超阈值时不把它当落笔/擦板；
        # 若页面正在写，则把静默计时推到当前时刻，等光照稳定后再重新计 quiet。
        illum_unstable = (
            self.illum_motion_threshold > 0
            and abs(obs.illum_delta) >= self.illum_motion_threshold)
        if illum_unstable:
            self.start_candidates.clear()
            self.rm_run = 0.0
            if self.state == "WRITING":
                self.t_last_change = t
            # A global brightness shift can contain real local removals too.
            # Keep rm observations in the short window; spatial spread, rm/add
            # balance and confirmation still gate a page flip. Page starts are
            # suppressed below while illumination is unstable.

        # ① 可见性门槛：看不见就不下结论
        if obs.vis_frac < self.vis_min:
            self._clear_reacquire_rm_history()
            if self.low_vis_since is None:
                self.low_vis_since = t
            elif not self.suspended and t - self.low_vis_since >= self.suspend_hold:
                self.suspended = True
                # 遮挡归因：vis 掩码已扣掉"其它板盖住"和"人"（boardloc.
                # visible_local_mask），occ_frac 是人占可见面的比例——可见度
                # 跌而人占比低 → 是被**另一块板**盖住（前板滚动停在本板前），
                # 不是人挡。人挡 = 只冻结；被板盖住 = 翻页（用户规则）。
                cause = "board" if obs.occ_frac < 0.15 else "person"
                evs.append(Event("suspend", t, {"vis": obs.vis_frac, "cause": cause}))
                # 用户规则：一旦黑板被遮挡，对被遮挡的黑板进行翻页操作；
                # 被遮挡期间一切操作冻结（suspend 早退本身就是冻结——不翻页、
                # 不截图、不比对）。翻页走 erase 通道（主循环照常定稿+登记
                # 闭页环），带 cause=occluded 供主循环区分日志、并让这页在
                # 闭页环里豁免"续页并回"（否则恢复后同内容又并回去，长页复现）。
                if cause == "board" and self.t_start is not None:
                    evs.append(Event("erase", t, {
                        "ink": obs.ink_frac,
                        "rm_run": round(self.rm_run, 4),
                        "closed_state_id": self.state_id,
                        "cause": "occluded"}))
                    self.state = "IDLE"
                    self.state_id = max(self.state_id + 1, self.state_floor)
                    self.revision = 0
                    self.t_start = None
                    self.t_last_change = None
                    self.rm_run = 0.0
                    self.add_sum = 0.0
                    self.rm_sum = 0.0
                    self.erase_refractory_until = t + self.erase_refractory
                    self.cooldown_until = t + self.cooldown
            return evs
        self.low_vis_since = None
        if self.suspended:
            self.suspended = False
            evs.append(Event("resume", t, {"vis": obs.vis_frac}))

        # 人体遮挡掩码可能逐帧闪断：被挡住的笔画会短暂从 ink mask 消失，
        # 而漏检帧又会把人体边缘记作 rm。检测到局部遮挡后，在缓冲期内不累计
        # 擦除证据；遮挡离开后，若笔画确实被擦除，重新可见时的 rm 仍可触发翻页。
        if (self.erase_occlusion_threshold > 0
                and obs.occ_frac >= self.erase_occlusion_threshold):
            self.erase_occlusion_until = max(
                self.erase_occlusion_until, t + self.erase_occlusion_hold)
        erase_occlusion_guard = t < self.erase_occlusion_until

        # Preserve short-term rm/add/cell deltas through reacquisition guards.
        # Normal evidence is still cleared below; this alternate route can only
        # pass with a large, spatially broad removal signature.
        reacquire_sample_ok = (
            not erase_occlusion_guard
            and obs.vis_frac >= self.vis_min
            and obs.slide_shift == 0
            and not obs.edge_motion
            and obs.transition_status in ("stable", "aligned_guard")
        )
        if reacquire_sample_ok:
            self.erase_reacquire_history.append((
                t, max(0.0, obs.rm_rate), max(0.0, obs.add_rate),
                tuple(max(0.0, value) for value in obs.rm_cells[:8]),
                bool(obs.suppress_erase), bool(erase_rebind_guard),
            ))
            while (self.erase_reacquire_history
                   and t - self.erase_reacquire_history[0][0]
                   > self.wipe_window_s):
                self.erase_reacquire_history.popleft()
        elif erase_occlusion_guard:
            self._clear_reacquire_rm_history()

        # A page that is still being written can produce rm when the vote mask
        # reshapes an existing stroke, then a strong add on the next frame as
        # the new stroke settles. Do not combine the pre-add rm votes with a
        # later erase candidate; require fresh removal evidence after writing
        # activity. This uses the current add signal, not the page's ink history.
        prior_rm_cells = [0.0] * 8
        for _, cells in self.rm_cells_history:
            for i, value in enumerate(cells[:8]):
                prior_rm_cells[i] += value
        add_cells = list(obs.add_cells[:8])
        add_cells_total = sum(max(0.0, value) for value in add_cells)
        add_cell_peak = max((max(0.0, value) for value in add_cells), default=0.0)
        add_rm_overlap = (
            sum(min(max(0.0, value), prior_rm_cells[i])
                for i, value in enumerate(add_cells))
            / add_cells_total if add_cells_total > 0 else 0.0
        )
        writing_add_reset = (
            self.state == "WRITING"
            and obs.add_rate >= self.add_hi
            and add_cell_peak >= self.erase_add_reset_cell_ratio * self.add_hi
            and (add_rm_overlap < self.erase_add_reset_max_overlap
                 or obs.add_rate >= self.erase_add_reset_strong_ratio * self.add_hi)
            and any(rate > 0.005 for _, rate in self.rm_history)
        )
        partial_wipe_on_add = None
        if (writing_add_reset and not erase_rebind_guard
                and self.partial_wipe_candidate is not None
                and t - self.partial_wipe_candidate["last_seen"]
                <= self.wipe_confirm_s):
            partial_wipe_on_add = dict(self.partial_wipe_candidate)
        if writing_add_reset and not erase_rebind_guard:
            self.rm_run = 0.0
            self._clear_rm_history()
            self.erase_candidate_since = None

        # ② 擦板：只看稳定板框内当前帧的像素移除量，不比较本页历史墨迹峰值、
        #    低谷或净下降。连续移除与 5 秒 rm 窗口双通道容忍投票间断；移动、
        #    遮挡和短暂擦除重配准保护会清空证据，确认时间过滤短瞬态。
        if erase_occlusion_guard or erase_rebind_guard:
            self.rm_run = 0.0
            self._clear_rm_history()
        elif erase_reacquire_guard:
            # 擦除保护独立于落笔保护；短保护结束后从已配准坐标累计 rm。
            self.rm_run = 0.0
            self._clear_rm_history()
        else:
            # rm 是当前观测相对上一观测消失的笔画面积；不因 ink_frac 的
            # 历史峰值或新增墨迹而重置。rm 中断才结束连续移除段。
            if obs.rm_rate > 0.005:
                self.rm_run += obs.rm_rate
            else:
                self.rm_run = 0.0                   # 擦除动作中断 → 连续性断掉
        if (not erase_occlusion_guard and not erase_rebind_guard
                and not erase_reacquire_guard):
            self.rm_history.append((t, obs.rm_rate))
            self.rm_cells_history.append((t, tuple(obs.rm_cells[:8])))
            while (self.rm_history
                   and t - self.rm_history[0][0] > self.wipe_window_s):
                self.rm_history.popleft()
            while (self.rm_cells_history
                   and t - self.rm_cells_history[0][0] > self.wipe_window_s):
                self.rm_cells_history.popleft()
        self.add_window_history.append((t, obs.add_rate))
        while (self.add_window_history
               and t - self.add_window_history[0][0] > self.wipe_window_s):
            self.add_window_history.popleft()
        armed = (self.t_start is not None
                 and t >= self.erase_refractory_until)
        window_rm = sum(item[1] for item in self.rm_history)
        window_rm_cells = [0.0] * 8
        for _, cells in self.rm_cells_history:
            for i, value in enumerate(cells[:8]):
                window_rm_cells[i] += max(0.0, value)
        rm_cell_support = sum(
            value >= self.erase_writing_cell_min_rm
            for value in window_rm_cells)
        rm_cell_share = (
            max(window_rm_cells) / sum(window_rm_cells)
            if sum(window_rm_cells) > 0 else 1.0)
        has_rm_cell_data = any(cells for _, cells in self.rm_cells_history)
        strong_rm = [item for item in self.rm_history if item[1] > 0.005]
        rm_span = (strong_rm[-1][0] - strong_rm[0][0]
                   if len(strong_rm) >= 2 else 0.0)
        rm_peak = max((item[1] for item in strong_rm), default=0.0)
        window_add = sum(item[1] for item in self.add_window_history)
        rm_add_window_ratio = window_rm / max(window_add, 1e-9)
        min_window_rm = (self.erase_writing_min_window_rm
                         if self.state == "WRITING" else self.wipe_min_abs)
        min_rm_peak = (self.erase_writing_min_peak
                       if self.state == "WRITING" else self.wipe_min_peak)
        min_rm_add_ratio = (max(self.erase_min_rm_add_ratio,
                                self.erase_writing_min_rm_add_ratio)
                            if self.state == "WRITING"
                            else self.erase_min_rm_add_ratio)

        reacquire_rm = sum(item[1] for item in self.erase_reacquire_history)
        reacquire_add = sum(item[2] for item in self.erase_reacquire_history)
        reacquire_ratio = reacquire_rm / max(reacquire_add, 1e-9)
        reacquire_cells = [0.0] * 8
        for item in self.erase_reacquire_history:
            for i, value in enumerate(item[3][:8]):
                reacquire_cells[i] += value
        reacquire_cell_support = sum(
            value >= self.erase_writing_cell_min_rm
            for value in reacquire_cells)
        reacquire_cell_share = (
            max(reacquire_cells) / sum(reacquire_cells)
            if sum(reacquire_cells) > 0 else 1.0)
        reacquire_strong = [
            item for item in self.erase_reacquire_history if item[1] > 0.005]
        reacquire_peak = max((item[1] for item in reacquire_strong), default=0.0)
        reacquire_span = (
            reacquire_strong[-1][0] - reacquire_strong[0][0]
            if len(reacquire_strong) >= 2 else 0.0)
        reacquire_has_rebind_guard = any(
            item[5] for item in self.erase_reacquire_history)
        reacquire_guard_active_now = (
            bool(obs.suppress_erase) or erase_rebind_guard)
        reacquire_max_window_rm = (
            self.erase_reacquire_rebind_max_window_rm
            if reacquire_has_rebind_guard
            else self.erase_reacquire_max_window_rm)
        reacquire_max_peak = (
            self.erase_reacquire_rebind_max_peak
            if reacquire_has_rebind_guard
            else self.erase_reacquire_max_peak)
        reacquire_wipe = (
            (reacquire_guard_active_now
             and reacquire_rm >= self.erase_reacquire_min_window_rm
             or reacquire_rm > self.erase_max_window_rm)
            and len(reacquire_strong) >= self.wipe_min_hits
            and reacquire_span >= self.wipe_min_span_s
            and reacquire_rm <= reacquire_max_window_rm
            and reacquire_peak >= self.erase_reacquire_min_peak
            and reacquire_peak <= reacquire_max_peak
            and self.erase_min_rm_add_ratio <= reacquire_ratio
            <= self.erase_reacquire_max_rm_add_ratio
            and (self.state != "WRITING"
                 or reacquire_ratio
                 <= self.erase_reacquire_writing_max_rm_add_ratio)
            and reacquire_cell_support
            >= self.erase_reacquire_min_cell_support
            and reacquire_cell_share
            <= self.erase_reacquire_max_cell_share
        )
        fast_min_window_rm = (
            self.erase_reacquire_fast_rebind_min_window_rm
            if reacquire_has_rebind_guard
            else self.erase_reacquire_fast_min_window_rm)
        fast_max_window_rm = min(
            reacquire_max_window_rm,
            self.erase_reacquire_fast_writing_max_window_rm
            if self.state == "WRITING" and not reacquire_has_rebind_guard
            else reacquire_max_window_rm)
        fast_max_peak = min(
            reacquire_max_peak,
            self.erase_reacquire_fast_writing_max_peak
            if self.state == "WRITING" and not reacquire_has_rebind_guard
            else self.erase_reacquire_fast_max_peak)
        fast_max_ratio = (
            self.erase_reacquire_fast_writing_max_ratio
            if self.state == "WRITING"
            else self.erase_reacquire_max_rm_add_ratio
            if reacquire_has_rebind_guard
            else self.erase_reacquire_fast_max_ratio)
        fast_min_ratio = (
            self.erase_reacquire_fast_rebind_min_ratio
            if reacquire_has_rebind_guard
            else self.erase_reacquire_fast_min_ratio)
        fast_min_peak = (
            self.erase_reacquire_fast_rebind_min_peak
            if reacquire_has_rebind_guard
            else self.erase_reacquire_min_peak)
        fast_max_peak = min(
            fast_max_peak,
            self.erase_reacquire_fast_rebind_max_peak
            if reacquire_has_rebind_guard
            else fast_max_peak)
        fast_cell_support_min = (
            max(self.erase_writing_min_cell_support,
                self.erase_reacquire_min_cell_support)
            if self.state == "WRITING"
            else self.erase_reacquire_fast_min_cell_support)
        fast_cell_share_max = (
            self.erase_reacquire_fast_writing_max_cell_share
            if self.state == "WRITING"
            else self.erase_reacquire_max_cell_share)
        idle_fast_ink_or_partial = (
            obs.ink_frac >= self.erase_reacquire_fast_idle_min_ink
            or (reacquire_rm <= 0.06
                and reacquire_peak >= 0.03
                and reacquire_ratio >= 1.5
                and reacquire_ratio <= 2.0)
        )
        reacquire_writing_weak_wipe = (
            self.state == "WRITING"
            and not obs.suppress_erase
            and not erase_rebind_guard
            and reacquire_rm >= self.erase_reacquire_fast_writing_weak_min_window_rm
            and reacquire_rm <= self.erase_reacquire_fast_writing_max_window_rm
            and len(reacquire_strong) >= self.erase_reacquire_fast_min_hits
            and reacquire_span >= self.erase_reacquire_fast_min_span_s
            and self.erase_reacquire_fast_writing_weak_min_peak
            <= reacquire_peak
            <= self.erase_reacquire_fast_writing_weak_max_peak
            and reacquire_ratio
            >= self.erase_reacquire_fast_writing_weak_min_ratio
            and reacquire_cell_support
            >= self.erase_reacquire_fast_writing_weak_min_cell_support
            and self.erase_reacquire_fast_writing_weak_min_cell_share
            <= reacquire_cell_share
            <= self.erase_reacquire_fast_writing_weak_max_cell_share
            and obs.ink_frac
            >= self.erase_reacquire_fast_writing_weak_min_ink
        )
        reacquire_writing_broad_wipe = (
            self.state == "WRITING"
            and not obs.suppress_erase
            and not erase_rebind_guard
            and reacquire_rm
            >= self.erase_reacquire_fast_writing_broad_min_window_rm
            and reacquire_rm <= reacquire_max_window_rm
            and len(reacquire_strong) >= self.erase_reacquire_fast_min_hits
            and reacquire_span >= self.erase_reacquire_fast_min_span_s
            and self.erase_reacquire_fast_writing_broad_min_peak
            <= reacquire_peak
            <= self.erase_reacquire_fast_writing_broad_max_peak
            and self.erase_reacquire_fast_writing_broad_min_ratio
            <= reacquire_ratio
            <= self.erase_reacquire_fast_writing_broad_max_ratio
            and reacquire_cell_support
            >= self.erase_reacquire_fast_writing_broad_min_cell_support
            and reacquire_cell_share
            <= self.erase_reacquire_fast_writing_broad_max_cell_share
            and obs.ink_frac
            >= self.erase_reacquire_fast_writing_broad_min_ink
        )
        # 保护期内整板墨迹塌到接近空白：这比“窗口移除量”更硬——即使
        # 几何重配准保护把常规证据清空，整板从有字变为近空也只能是擦除
        # （滑板位移会造成整块内容消失，但已有 slide_shift/edge_motion 拦截）。
        reacquire_full_clear = (
            self.state == "WRITING"
            and reacquire_guard_active_now
            and not erase_occlusion_guard
            and reacquire_rm >= self.erase_reacquire_full_clear_min_window_rm
            and reacquire_rm <= reacquire_max_window_rm
            and len(reacquire_strong) >= self.erase_reacquire_full_clear_min_hits
            and reacquire_span >= self.wipe_min_span_s
            and reacquire_peak >= self.erase_reacquire_min_peak
            and reacquire_peak <= reacquire_max_peak
            and obs.ink_frac <= self.erase_reacquire_full_clear_max_ink
            and (max((ink for _, ink in self.ink_history), default=0.0)
                 - obs.ink_frac) >= self.erase_reacquire_full_clear_min_drop
            and reacquire_cell_support >= self.erase_reacquire_full_clear_min_cell_support
            and reacquire_cell_share <= self.erase_reacquire_max_cell_share
        )
        reacquire_fast_wipe = (
            (
            reacquire_guard_active_now
            and (not reacquire_has_rebind_guard or self.state != "WRITING")
            and reacquire_rm >= fast_min_window_rm
            and reacquire_rm <= fast_max_window_rm
            and len(reacquire_strong) >= self.erase_reacquire_fast_min_hits
            and reacquire_span >= self.erase_reacquire_fast_min_span_s
            and self.erase_reacquire_min_peak <= reacquire_peak
            <= fast_max_peak
            and fast_min_peak <= reacquire_peak
            and fast_min_ratio <= reacquire_ratio
            <= fast_max_ratio
            and reacquire_cell_support
            >= fast_cell_support_min
            and reacquire_cell_share
            <= fast_cell_share_max
            and (self.state != "WRITING"
                 or obs.rm_rate
                 >= self.erase_reacquire_fast_writing_min_current_rm)
            and (self.state == "WRITING"
                 or reacquire_has_rebind_guard
                 or idle_fast_ink_or_partial)
            and (self.state != "WRITING"
                 or reacquire_ratio >= self.erase_reacquire_fast_writing_min_ratio
                 or obs.ink_frac >= self.erase_reacquire_fast_writing_min_ink)
            )
            or reacquire_writing_weak_wipe
            or reacquire_writing_broad_wipe
            or reacquire_full_clear
        )
        if (self.state != "WRITING" and not reacquire_has_rebind_guard
                and reacquire_wipe
                and reacquire_peak < self.erase_reacquire_idle_min_peak):
            reacquire_wipe = False
        if reacquire_wipe or reacquire_fast_wipe:
            if self.erase_reacquire_candidate_since is None:
                self.erase_reacquire_candidate_since = t
        else:
            self.erase_reacquire_candidate_since = None
        reacquire_wipe_confirmed = (
            (reacquire_wipe or reacquire_fast_wipe)
            and self.erase_reacquire_candidate_since is not None
            and (reacquire_fast_wipe
                 or t - self.erase_reacquire_candidate_since
                 >= self.wipe_confirm_s)
        )
        writing_spread_ok = (
            self.state != "WRITING"
            or not has_rm_cell_data
            or rm_cell_support >= self.erase_writing_min_cell_support)
        partial_wipe_candidate = (
            self.state == "WRITING"
            and not erase_occlusion_guard
            and not erase_rebind_guard
            and not erase_reacquire_guard
            and len(strong_rm) >= self.wipe_min_hits
            and self.erase_partial_min_peak <= rm_peak < self.wipe_min_peak
            and rm_span >= self.wipe_min_span_s
            and window_rm >= self.erase_partial_min_window_rm
            and window_rm <= min(self.erase_max_window_rm,
                                 self.erase_partial_max_window_rm)
            and obs.ink_frac >= self.erase_partial_min_ink
            and abs(obs.illum_delta) <= self.erase_partial_max_illum_delta
            and self.erase_min_rm_add_ratio <= rm_add_window_ratio
            <= min(self.erase_max_rm_add_ratio,
                   self.erase_partial_max_rm_add_ratio)
            and rm_cell_support >= self.erase_partial_min_cell_support
            and (not has_rm_cell_data
                 or rm_cell_share <= self.erase_partial_max_cell_share)
        )
        if partial_wipe_candidate:
            if self.partial_wipe_candidate is None:
                self.partial_wipe_candidate = {
                    "t": strong_rm[0][0], "last_seen": t,
                    "rm_window": window_rm, "rm_hits": len(strong_rm),
                    "rm_peak": rm_peak, "rm_cell_support": rm_cell_support,
                }
            else:
                self.partial_wipe_candidate.update({
                    "last_seen": t, "rm_window": window_rm,
                    "rm_hits": len(strong_rm), "rm_peak": rm_peak,
                    "rm_cell_support": rm_cell_support,
                })
        elif (self.partial_wipe_candidate is not None
              and t - self.partial_wipe_candidate["last_seen"]
              > self.wipe_confirm_s):
            self.partial_wipe_candidate = None
        wiped_window = (
            len(strong_rm) >= self.wipe_min_hits
            and rm_peak >= min_rm_peak
            and rm_peak >= self.erase_stable_min_peak
            and rm_span >= self.wipe_min_span_s
            and window_rm >= min_window_rm
            and window_rm <= self.erase_max_window_rm
            and rm_add_window_ratio <= self.erase_max_rm_add_ratio
            and (not has_rm_cell_data
                 or rm_cell_share <= self.erase_stable_max_cell_share)
            and writing_spread_ok
        )
        # A near-complete removal window can be interrupted by a brief geometry
        # reacquisition. Keep its onset as a timestamp hint, while requiring the
        # normal full wipe criteria again before emitting an erase event.
        anchor_evidence = (
            len(strong_rm) >= max(2, self.wipe_min_hits - 1)
            and rm_peak >= min_rm_peak
            and window_rm >= min_window_rm
            and window_rm <= self.erase_max_window_rm
            and rm_add_window_ratio <= self.erase_max_rm_add_ratio
            and (not has_rm_cell_data
                 or rm_cell_share <= self.erase_stable_max_cell_share)
            and writing_spread_ok
        )
        if self.erase_time_anchor_t is not None and (
                self.erase_time_anchor_seen_t is not None
                and t - self.erase_time_anchor_seen_t > 60.0):
            self.erase_time_anchor_t = None
            self.erase_time_anchor_seen_t = None
            self.erase_time_anchor_interrupted = False
        if anchor_evidence:
            if self.erase_time_anchor_t is None:
                # The first stable observation after movement is a useful
                # onset estimate when the removal begins immediately after the
                # board settles; otherwise use the first strong rm observation.
                if (self.last_motion_end_t is not None
                        and 0.0 <= t - self.last_motion_end_t <= 12.0):
                    self.erase_time_anchor_t = self.last_motion_end_t
                else:
                    self.erase_time_anchor_t = t
                self.erase_time_anchor_interrupted = False
            self.erase_time_anchor_seen_t = t
        elif self.erase_time_anchor_t is not None:
            if wiped_window:
                self.erase_time_anchor_seen_t = t
            elif not self.erase_time_anchor_interrupted:
                self.erase_time_anchor_t = None
                self.erase_time_anchor_seen_t = None
        if self.track:
            self.track[-1].update({"rm_window": round(window_rm, 5),
                                   "rm_hits": len(strong_rm),
                                   "rm_span": round(rm_span, 3),
                                   "rm_peak": round(rm_peak, 5),
                                   "rm_add_window_ratio": round(rm_add_window_ratio, 3),
                                   "rm_window_below_max": (
                                       window_rm <= self.erase_max_window_rm),
                                   "rm_window_min_required": round(min_window_rm, 5),
                                   "rm_peak_min_required": round(min_rm_peak, 5),
                                   "rm_cell_support": rm_cell_support,
                                   "rm_cell_share": round(rm_cell_share, 3),
                                   "rm_add_ratio_min_required": round(
                                       min_rm_add_ratio, 3),
                                   "rm_cell_support_min_required": (
                                       self.erase_writing_min_cell_support
                                       if self.state == "WRITING" else 0),
                                   "writing_spread_ok": writing_spread_ok,
                                   "reacquire_rm_window": round(reacquire_rm, 5),
                                   "reacquire_rm_hits": len(reacquire_strong),
                                   "reacquire_rm_span": round(reacquire_span, 3),
                                   "reacquire_rm_peak": round(reacquire_peak, 5),
                                   "reacquire_rm_add_ratio": round(reacquire_ratio, 3),
                                   "reacquire_writing_max_rm_add_ratio": round(
                                       self.erase_reacquire_writing_max_rm_add_ratio, 3),
                                   "reacquire_cell_support": reacquire_cell_support,
                                   "reacquire_cell_share": round(
                                       reacquire_cell_share, 3),
                                   "reacquire_guard_active_now": (
                                       reacquire_guard_active_now),
                                   "reacquire_wipe": reacquire_wipe,
                                   "reacquire_fast_wipe": reacquire_fast_wipe,
                                   "reacquire_wipe_confirmed": (
                                       reacquire_wipe_confirmed),
                                   "window_wipe": wiped_window,
                                   "partial_wipe_candidate": (
                                       partial_wipe_candidate),
                                   "partial_wipe_confirmed_on_add": (
                                       partial_wipe_on_add is not None),
                                   "reacquire_erase_guard": erase_reacquire_guard,
                                   "erase_rebind_watch_until": round(
                                       self.erase_rebind_watch_until, 3),
                                   "erase_rebind_until": round(
                                       self.erase_rebind_until, 3),
                                   "writing_add_reset": writing_add_reset,
                                   "add_rm_overlap": round(add_rm_overlap, 4),
                                   "add_cell_peak": round(add_cell_peak, 5)})
        # 单纯连续累加 rm 会把两帧配准残差（哪怕连续几帧都很大）误认成擦板；
        # 只接受跨越最短时间跨度的窗口证据。
        regular_wipe = wiped_window
        # 擦板候选必须在稳定、可观测的连续采样中持续成立，避免一两帧
        # 的配准/光照差分直接结页。候选中断即重新计时。
        if regular_wipe:
            if self.erase_candidate_since is None:
                self.erase_candidate_since = t
        else:
            self.erase_candidate_since = None
        wipe_confirmed = (
            regular_wipe
            and self.erase_candidate_since is not None
            and t - self.erase_candidate_since >= self.wipe_confirm_s
            # Apply the lower ratio at confirmation, not while accumulating
            # the candidate: delayed rm visibility can make a real wipe start
            # with mixed add/rm and become erase-dominant a few seconds later.
            and rm_add_window_ratio >= min_rm_add_ratio
        )
        if self.track:
            self.track[-1].update({
                "erase_candidate_since": self.erase_candidate_since,
                "wipe_confirmed": wipe_confirmed,
                "partial_wipe_confirmed_on_add": (
                    partial_wipe_on_add is not None),
            })
        # ②″ 慢擦（见 slow_wipe）。板动、重配准、看不清时清空历史：峰值必须与
        #     当前值在同一坐标系里比，否则旧坐标下的峰值会把正常回落当成擦板。
        if (obs.edge_motion or obs.slide_shift != 0
                or obs.transition_status != "stable" or erase_rebind_guard
                or erase_reacquire_guard):
            self.held_history.clear()
        elif obs.vis_frac >= self.vis_min and self.t_start is not None:
            self.held_history.append((t, float(obs.held_ink_frac)))
        slow_t = (slow_wipe(self.held_history, t)
                  if armed and self.slow_wipe_enable else None)
        # ②‴ 擦除比例：边擦边写时净墨迹量被新字补回，慢擦看不出；但「已成形的字
        #     被擦掉了多少」不会被别处的新字抵消（accum.erased_frac）。
        erased_ok = (self.erased_wipe_enable and self.t_start is not None
                     and obs.vis_frac >= self.vis_min and not obs.edge_motion
                     and obs.slide_shift == 0 and obs.transition_status == "stable"
                     and not erase_rebind_guard and not erase_reacquire_guard
                     and obs.erased_frac >= ERASED_WIPE_FRAC
                     and obs.erased_abs >= ERASED_WIPE_ABS)
        if not erased_ok:
            self.erased_since = None
        elif self.erased_since is None:
            self.erased_since = t
        if (slow_t is None and armed and erased_ok
                and t - self.erased_since >= ERASED_WIPE_HOLD_S):
            slow_t = obs.erased_t0 if obs.erased_t0 is not None else self.erased_since
            slow_cause = "erased_frac"
        else:
            slow_cause = "slow_held_drop"
        if slow_t is not None and not wipe_confirmed:
            vals = [v for _, v in self.held_history]
            info = {"ink": obs.ink_frac, "rm_run": round(self.rm_run, 4),
                    "rm_window": round(window_rm, 4), "rm_hits": 0,
                    "rm_peak": 0.0, "window_wipe": False,
                    "held_peak": round(max(vals, default=0.0), 4),
                    "held_now": round(float(obs.held_ink_frac), 4),
                    "closed_state_id": self.state_id, "confirmed_at": t,
                    "detection_delay": round(t - slow_t, 3),
                    "erased_frac": round(float(obs.erased_frac), 4),
                    "erased_abs": round(float(obs.erased_abs), 4),
                    "cause": slow_cause}
            self.erased_since = None
            evs.append(Event("erase", slow_t, info))
            self._close_page(t)
            return evs

        if (armed and not erase_occlusion_guard
                and obs.slide_shift == 0
                and not obs.edge_motion
                and ((not erase_rebind_guard and not erase_reacquire_guard
                      and wipe_confirmed)
                     or reacquire_wipe_confirmed
                     or partial_wipe_on_add is not None)):
            erase_t = (
                self.erase_reacquire_candidate_since
                if reacquire_wipe_confirmed
                else partial_wipe_on_add["t"]
                if partial_wipe_on_add is not None
                else self.erase_time_anchor_t
                if self.erase_time_anchor_t is not None else t)
            info = {"ink": obs.ink_frac,
                    "rm_run": round(self.rm_run, 4),
                    "rm_window": round(
                        reacquire_rm if reacquire_wipe_confirmed
                        else partial_wipe_on_add["rm_window"]
                        if partial_wipe_on_add is not None
                        else window_rm, 4),
                    "rm_hits": (len(reacquire_strong)
                                if reacquire_wipe_confirmed
                                else partial_wipe_on_add["rm_hits"]
                                if partial_wipe_on_add is not None
                                else len(strong_rm)),
                    "rm_peak": round(
                        partial_wipe_on_add["rm_peak"]
                        if partial_wipe_on_add is not None
                        else max((item[1] for item in (
                            reacquire_strong
                            if reacquire_wipe_confirmed
                            else strong_rm)),
                            default=0.0), 5),
                    "window_wipe": (wiped_window
                                    or reacquire_wipe_confirmed
                                    or partial_wipe_on_add is not None),
                    "closed_state_id": self.state_id,
                    "confirmed_at": t,
                    "detection_delay": round(t - erase_t, 3),
                    "cause": ("broad_reacquire_rm"
                              if reacquire_wipe_confirmed
                              else "partial_rm_then_add"
                              if partial_wipe_on_add is not None
                              else "stable_rm")}
            if obs.ink_frac <= self.erase_blank_max_ink:
                self.pending_erase = {"at": t, "erase_t": erase_t,
                                      "info": info}
                return evs
            evs.append(Event("erase", erase_t, info))
            self._close_page(t)
            return evs

        # ②′ 逐观测轨迹已记入 self.track（add/rm/ink/vis…），供离线分析判据
        # ③ 落笔 / 停笔（双阈值迟滞）
        #    ⚠️ 擦板后 25s 内不认「落笔」：reset_state() 清空累积器后，底板要从
        #    零重建（~2s）、滑窗墨迹也要重建（~8s）——重建期里板框/钢梁/邻板
        #    滑过的亮边会被当成墨迹，add 瞬态触发假「落笔」，开出只有结构线
        #    没有正文的「残影页」（实测 b00p00_s02/s03：ASCII 目检正文全无，
        #    墨迹全是框线；残影页的开页时刻都贴着冷却期抬起的瞬间：+25.6s、
        #    +25.0s——滑板瞬态比重建期更持久，单靠时间门限堵不全）。
        #    ⚠️ 试过「rm>0.01 不开页」「页内 rm 合计>0.6×add 合计不结案」两个
        #    滑板门槛——全片实测把真页也杀光了（稠密板上底板中值随新笔画
        #    更新，掩码边缘日常翻转 rm>0.01）：rm 只适合进「连续移除量」这类
        #    积分量的擦板检测，不能做逐观测的开/结案门槛。残影页交给
        #    capture.py 建页时的结构占比检查去滤（见 `_structure_dominated`）。
        if (obs.add_rate >= self.add_hi and not illum_unstable
                and not geometry_reacquire_guard
                and t >= self.erase_refractory_until
                and self.state == "WRITING"):
            self.t_last_change = t
        elif (obs.add_rate >= self.add_hi and not illum_unstable
              and not geometry_reacquire_guard
              and t >= self.erase_refractory_until):
            # 单次新增脉冲常由追踪残差、局部反光或掩码闪烁造成。只有短窗口
            # 内重复越过落笔线才开页；确认后仍从第一次脉冲计时，减少时间偏移。
            # 已在写作的页面不做此去抖，以免漏掉停顿后续写。
            self.start_candidates.append(t)
            while (self.start_candidates
                   and t - self.start_candidates[0] > self.start_confirm_window):
                self.start_candidates.popleft()
            if len(self.start_candidates) >= self.start_confirm_hits:
                first_hit = self.start_candidates[0]
                self.start_candidates.clear()
                self.t_last_change = t
                if self.state == "IDLE":
                    self.t_start = first_hit
                    self.state = "WRITING"
                    evs.append(Event("start", first_hit, {
                        "state_id": self.state_id, "confirmed_at": t,
                    }))
                    self._clear_rm_history()
                    self._clear_reacquire_rm_history()
                elif self.state in ("COOLDOWN", "SETTLE"):
                    self.state = "WRITING"          # 同一块板续写：不新开 state
        elif (obs.add_rate <= self.add_lo and not geometry_reacquire_guard
              and obs.slide_shift == 0
              and self.state == "WRITING"):
            # 静默满 quiet 才结算；滑动期间不算静默（slide_shift≠0 已在
            # 上面把 t_last_change 拨到当前时刻，这里再显式挡一道，防
            # "滑动中 add≈0 被当成停笔"）。
            if self.t_last_change is not None and t - self.t_last_change >= self.quiet:
                t_done = self.t_last_change
                self.state = "COOLDOWN"
                self.cooldown_until = t + self.cooldown
                self.n_captures += 1
                self.revision += 1
                evs.append(Event("settle", t, {
                    "t_done": t_done, "quiet_s": t - t_done,
                    "state_id": self.state_id, "revision": self.revision,
                    "ink": obs.ink_frac,
                }))
        return evs

    def _close_page(self, t: float) -> None:
        self.state = "IDLE"
        self.state_id = max(self.state_id + 1, self.state_floor)
        self.revision = 0
        self.t_start = None
        self.t_last_change = None
        self.rm_run = 0.0
        self._clear_rm_history()
        self._clear_reacquire_rm_history()
        self.erase_candidate_since = None
        self.erase_time_anchor_t = None
        self.erase_time_anchor_seen_t = None
        self.erase_time_anchor_interrupted = False
        self.motion_active = False
        self.add_sum = 0.0
        self.rm_sum = 0.0
        self.erase_refractory_until = t + self.erase_refractory
        self.cooldown_until = t + self.cooldown
        self.held_history.clear()

    # ---------------------------------------------------------------- 收尾
    def finish(self, t: float, obs: Obs | None = None) -> list[Event]:
        """视频结束：还处于 WRITING 且板上有东西 → 用最后一次变化时刻结案。"""
        if self.state == "WRITING" and self.t_last_change is not None:
            self.state = "COOLDOWN"
            self.n_captures += 1
            self.revision += 1
            return [Event("settle", t, {
                "t_done": self.t_last_change, "quiet_s": t - self.t_last_change,
                "state_id": self.state_id, "revision": self.revision,
                "ink": obs.ink_frac if obs else None, "at_end": True,
            })]
        return []

    def flip_at_end(self, t: float) -> Event:
        """视频结束时强制关闭当前页，并把每块板推进到一个空白新页。"""
        closed_state_id = self.state_id
        self.state_id = max(self.state_id + 1, self.state_floor)
        self.revision = 0
        self.state = "IDLE"
        self.t_start = None
        self.t_last_change = None
        self.rm_run = 0.0
        self.add_sum = 0.0
        self.rm_sum = 0.0
        self.erase_refractory_until = t + self.erase_refractory
        self.cooldown_until = t + self.cooldown
        return Event("end_flip", t, {
            "closed_state_id": closed_state_id,
            "state_id": self.state_id,
            "cause": "video_end",
        })

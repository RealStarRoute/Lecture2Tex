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


class BoardState:
    def __init__(
        self,
        *,
        quiet: float = 4.0,            # 停笔多久算写完
        add_hi: float = 0.0015,        # 落笔阈值（新增率）
        add_lo: float = 0.0004,        # 停笔阈值（双阈值迟滞，避免抖动反复触发）
        cooldown: float = 2.0,         # 截图后的冷却
        vis_min: float = 0.6,          # 允许判定的最小可见面积比
        suspend_hold: float = 1.0,     # 完全不可观测多久算挂起
        wipe_min_abs: float = 0.03,    # 稳定板框内累计移除至少 3% 面积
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
    ) -> None:
        self.quiet = quiet
        self.add_hi = add_hi
        self.add_lo = add_lo
        self.cooldown = cooldown
        self.vis_min = vis_min
        self.suspend_hold = suspend_hold
        self.wipe_min_abs = wipe_min_abs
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

    # ---------------------------------------------------------------- 主入口
    def feed(self, obs: Obs) -> list[Event]:
        t = obs.t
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
        if (self.illum_motion_threshold > 0
                and abs(obs.illum_delta) >= self.illum_motion_threshold):
            self.start_candidates.clear()
            self.rm_run = 0.0
            if self.state == "WRITING":
                self.t_last_change = t
            return evs

        # ① 可见性门槛：看不见就不下结论
        if obs.vis_frac < self.vis_min:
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
        strong_rm = [item for item in self.rm_history if item[1] > 0.005]
        rm_span = (strong_rm[-1][0] - strong_rm[0][0]
                   if len(strong_rm) >= 2 else 0.0)
        rm_peak = max((item[1] for item in strong_rm), default=0.0)
        window_add = sum(item[1] for item in self.add_window_history)
        rm_add_window_ratio = window_rm / max(window_add, 1e-9)
        wiped_window = (
            len(strong_rm) >= self.wipe_min_hits
            and rm_peak >= self.wipe_min_peak
            and rm_span >= self.wipe_min_span_s
            and window_rm >= self.wipe_min_abs
            and window_rm <= self.erase_max_window_rm
            and rm_add_window_ratio <= self.erase_max_rm_add_ratio
        )
        # A near-complete removal window can be interrupted by a brief geometry
        # reacquisition. Keep its onset as a timestamp hint, while requiring the
        # normal full wipe criteria again before emitting an erase event.
        anchor_evidence = (
            len(strong_rm) >= max(2, self.wipe_min_hits - 1)
            and rm_peak >= self.wipe_min_peak
            and window_rm >= self.wipe_min_abs
            and window_rm <= self.erase_max_window_rm
            and rm_add_window_ratio <= self.erase_max_rm_add_ratio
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
                                   "window_wipe": wiped_window,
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
            and rm_add_window_ratio >= self.erase_min_rm_add_ratio
        )
        if self.track:
            self.track[-1].update({
                "erase_candidate_since": self.erase_candidate_since,
                "wipe_confirmed": wipe_confirmed,
            })
        if (armed and not erase_occlusion_guard and not erase_rebind_guard
                and obs.slide_shift == 0
                and not obs.edge_motion
                and not erase_reacquire_guard and wipe_confirmed):
            erase_t = (self.erase_time_anchor_t
                       if self.erase_time_anchor_t is not None else t)
            evs.append(Event("erase", erase_t, {"ink": obs.ink_frac,
                                          "rm_run": round(self.rm_run, 4),
                                          "rm_window": round(window_rm, 4),
                                          "rm_hits": len(strong_rm),
                                          "rm_peak": round(rm_peak, 5),
                                          "window_wipe": wiped_window,
                                          "closed_state_id": self.state_id,
                                          "confirmed_at": t,
                                          "detection_delay": round(t - erase_t, 3)}))
            self.state = "IDLE"
            # 翻页：新号越过地板（见 state_floor 注释）。closed_state_id 已在
            # 上面随事件带给主循环——它才是被闭掉的那页的号。
            self.state_id = max(self.state_id + 1, self.state_floor)
            self.revision = 0
            self.t_start = None
            self.t_last_change = None
            self.rm_run = 0.0
            self._clear_rm_history()
            self.erase_candidate_since = None
            self.erase_time_anchor_t = None
            self.erase_time_anchor_seen_t = None
            self.erase_time_anchor_interrupted = False
            self.motion_active = False
            self.add_sum = 0.0
            self.rm_sum = 0.0
            self.erase_refractory_until = t + self.erase_refractory
            self.cooldown_until = t + self.cooldown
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
        if (obs.add_rate >= self.add_hi and not geometry_reacquire_guard
                and t >= self.erase_refractory_until
                and self.state == "WRITING"):
            self.t_last_change = t
        elif (obs.add_rate >= self.add_hi and not geometry_reacquire_guard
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

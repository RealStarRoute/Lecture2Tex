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
        erase_keep_frac: float = 0.30,  # 擦板判定：低谷 ≤ 该比例×本页峰值才算擦净
        wipe_min_rm: float = 0.15,     # 板擦翻页线：连续移除 ≥ 该比例×峰值就翻页（小擦也算）
        wipe_min_abs: float = 0.02,    # 板擦绝对下限：连续移除低于该墨迹占比不算擦——
                                       # 新开页峰值可能只有 0.05~0.15，纯相对线会掉进 rm 噪声
        wipe_window_s: float = 5.0,    # 投票窗造成 rm 间断时，短时累计并要求墨迹净下降
        wipe_max_keep: float = 0.85,   # 触发时墨迹必须 ≤ 该比例×峰值（净下降护栏）：
                                       # 写字时板擦顺带碰板的 rm 能凑够量，但那种
                                       # 情况墨迹持平（add 补回）；真擦除墨迹在掉
        erase_min_drop: float = 0.02,  # 低谷路径的绝对最小降幅：稀疏板（峰值本来就低）防噪声误翻页
        erase_refractory: float = 25.0,  # 翻页后不判擦板/落笔的冷却期：底板+滑窗重建（~10s）之外，滑板引起的擦板瞬态实测能拖到 +11s
        erase_min_ink: float = 0.01,   # 小于这个墨迹量就不谈擦板（防止空板乱报）
        calib_obs: int = 20,           # 用开头多少个观测标定"活动量噪声地板"
        start_confirm_hits: int = 2,   # 短窗口内至少几次越过落笔线才开页
        start_confirm_window: float = 1.2,
        illum_motion_threshold: float = 4.0,
        erase_occlusion_threshold: float = 0.08,
        erase_occlusion_hold: float = 3.0,
    ) -> None:
        self.quiet = quiet
        self.add_hi = add_hi
        self.add_lo = add_lo
        self.cooldown = cooldown
        self.vis_min = vis_min
        self.suspend_hold = suspend_hold
        self.erase_keep_frac = erase_keep_frac
        self.wipe_min_rm = wipe_min_rm
        self.wipe_min_abs = wipe_min_abs
        self.wipe_window_s = max(0.5, wipe_window_s)
        self.wipe_max_keep = wipe_max_keep
        self.erase_min_drop = erase_min_drop
        self.erase_refractory = erase_refractory
        self.erase_min_ink = erase_min_ink
        self.start_confirm_hits = max(1, start_confirm_hits)
        self.start_confirm_window = max(0.0, start_confirm_window)
        self.illum_motion_threshold = max(0.0, illum_motion_threshold)
        self.erase_occlusion_threshold = max(0.0, erase_occlusion_threshold)
        self.erase_occlusion_hold = max(0.0, erase_occlusion_hold)
        self.erase_occlusion_until = -1e9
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
        # 擦板跟踪器（都自上次翻页起）：
        #   peak_page   本页墨迹峰值（可见面积占比）
        #   trough_page 自峰值回落以来的最低墨迹（创新高即重置）
        #   rm_run      连续移除量（rm 信号积分；擦除动作一中断就清零——
        #               「一次性连续擦掉」才算擦板，跨循环累计会把多次部分
        #               擦除 + 回写误算成一次全擦）
        self.peak_page = 0.0
        self.trough_page = 0.0
        self.rm_run = 0.0
        # 运动冻结期间不直接使用 rm_rate（几何重映射会制造假消失），但保留
        # 墨迹比例的峰/谷；板停止并稳定后，若净下降达到板擦线则补判翻页。
        self.motion_ink_peak = 0.0
        self.motion_ink_min = 1.0
        self.motion_active = False
        self.motion_had_edge = False
        self.motion_pending_since: float | None = None
        self.motion_stable_min = 1.0
        self.erase_refractory_until = -1e9
        self.rm_history: deque[tuple[float, float, float]] = deque()
        # state 地板：合并回滚（capture.py 里的续页判定）会把 state_id 拨回旧号，
        # 新开的页必须越过「已用过的最大号」，否则会复用旧号、撞上旧 entry。
        self.state_floor = 0
        self.vis_hist: deque[tuple[float, float]] = deque(maxlen=4000)
        self.track: list[dict] = []        # 诊断用：逐观测记录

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
            "transition_status": obs.transition_status,
            "preexisting_ink": obs.preexisting_ink,
            "illum_delta": obs.illum_delta,
            "cx": obs.cx, "cy": obs.cy,              # 面板四角中心（轨迹诊断）
        })
        evs: list[Event] = []

        # 先记录重配准状态。运动、照明突变和低可见率都可能使本次观测
        # 提前返回；若在这些分支之后才记录，保护期会被整个跳过，旧坐标
        # 下的峰值随后就会把正常的墨迹回落误判成擦板。
        if obs.transition_status in ("aligned_guard", "visibility_guard",
                                     "rebased_guard"):
            self.rm_history.clear()
            self.reacquire_guard_active = True
        if (self.reacquire_guard_active and not obs.suppress_start
                and not obs.edge_motion and obs.slide_shift == 0
                and obs.vis_frac >= self.vis_min
                and (self.illum_motion_threshold <= 0
                     or abs(obs.illum_delta) < self.illum_motion_threshold)):
            self.peak_page = obs.ink_frac
            self.trough_page = obs.ink_frac
            self.rm_run = 0.0
            self.rm_history.clear()
            self.reacquire_guard_active = False
        geometry_reacquire_guard = (bool(obs.suppress_start)
                                    or self.reacquire_guard_active)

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
            self.rm_history.clear()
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
            if not self.motion_active:
                self.motion_active = True
                self.motion_ink_peak = max(self.peak_page, obs.ink_frac)
                self.motion_ink_min = obs.ink_frac
                self.motion_had_edge = bool(obs.edge_motion)
            else:
                self.motion_ink_peak = max(self.motion_ink_peak, obs.ink_frac)
                self.motion_ink_min = min(self.motion_ink_min, obs.ink_frac)
                self.motion_had_edge = self.motion_had_edge or bool(obs.edge_motion)
            self.motion_pending_since = None
            self.t_last_change = t
            # A moving board can make the ink mask look erased. Do not let that
            # transient removal accumulate into a wipe decision after it stops.
            self.rm_run = 0.0
            self.trough_page = self.peak_page
            self.rm_history.clear()
            return evs

        if self.motion_active:
            # 运动结束后先等待至少 1 秒；只接受稳定后仍存在的净下降，避免把
            # 滑动瞬间的配准误差直接当成擦板。
            self.motion_active = False
            self.motion_pending_since = t
            self.motion_stable_min = obs.ink_frac
        elif self.motion_pending_since is not None:
            self.motion_stable_min = min(self.motion_stable_min, obs.ink_frac)

        motion_peak = self.motion_ink_peak
        motion_drop = motion_peak - self.motion_stable_min
        deferred_motion_wipe = (
            self.motion_pending_since is not None
            and not self.motion_had_edge
            and t - self.motion_pending_since >= 1.0
            and self.t_start is not None
            and t >= self.erase_refractory_until
            and motion_peak >= self.erase_min_ink
            and motion_drop >= max(self.wipe_min_abs,
                                   (1.0 - self.wipe_max_keep) * motion_peak)
        )
        # 延迟确认窗口到期后丢弃候选，避免把后续正常变化并入这次运动。
        if (self.motion_pending_since is not None
                and t - self.motion_pending_since > 5.0):
            self.motion_pending_since = None
            self.motion_ink_peak = 0.0
            self.motion_ink_min = 1.0
            self.motion_stable_min = 1.0
            self.motion_had_edge = False
            deferred_motion_wipe = False

        # 全板亮度突变会留下局部差分残影，尽管 accum 已扣除全局中位偏移，
        # 这些残影仍可能短暂越过 add_hi。亮度偏移超阈值时不把它当落笔/擦板；
        # 若页面正在写，则把静默计时推到当前时刻，等光照稳定后再重新计 quiet。
        if (self.illum_motion_threshold > 0
                and abs(obs.illum_delta) >= self.illum_motion_threshold):
            self.start_candidates.clear()
            self.rm_run = 0.0
            self.trough_page = self.peak_page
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
                if (cause == "board" and self.t_start is not None
                        and self.peak_page >= self.erase_min_ink):
                    evs.append(Event("erase", t, {
                        "peak": round(self.peak_page, 4),
                        "ink": obs.ink_frac,
                        "trough": round(self.trough_page, 4),
                        "rm_run": round(self.rm_run, 4),
                        "keep_frac": round(min(self.trough_page, 1.0)
                                           / max(self.peak_page, 1e-6), 2),
                        "closed_state_id": self.state_id,
                        "cause": "occluded"}))
                    self.state = "IDLE"
                    self.state_id = max(self.state_id + 1, self.state_floor)
                    self.revision = 0
                    self.t_start = None
                    self.t_last_change = None
                    self.peak_page = 0.0
                    self.trough_page = 0.0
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

        # ② 擦板：相对**本页峰值**几乎清空（低谷路径）或移除量积分达标（rm 路径）。
        #    ⚠️ 踩过的坑，别改回去：
        #    ① 绝对骤降 ≥0.30——面板墨迹占比通常只有 0.05~0.20，全擦也凑不出
        #       → 擦板从未触发（40min 实测 154 个 revision 挤在同一个 entry）；
        #    ② 峰值取近 5s——擦除要经 ~8s 的滑窗投票才淡出，峰值跟着衰减，
        #       相对判据同样永不满足（实测 0 触发）；
        #    ③ 「本页峰值 + 低谷回看」连跑——翻页后滑窗墨迹从零重建的几秒里
        #       掩码闪烁（±0.02），反复满足判据 → 自激振荡翻了 598 页。
        #    现行机制（三条护栏 + 双通道）：
        #    · 单调跟踪：创新高 → 重置低谷基线、清零移除量（新内容成立，旧账作废）；
        #    · 低谷路径：trough_page ≤ 30%×峰值 且降幅 ≥ 绝对下限（稀疏板防噪声）；
        #    · rm 路径：**连续**移除量 ≥ (1−keep_frac)×峰值——**擦完立刻写**时
        #      低谷会被新字填平，但"擦"这个动作在 rm 信号里留痕（每个像素只在
        #      其消失的那次观测计一次；rm>0.005 才计入，滤掉笔画边缘的抖动
        #      翻转；一观测没擦就清零 → 跨"擦-写"循环不累计）。擦除淡出期
        #      rm≈0.02/观测，抖动期 ≈0，天然分开；
        #    · 武装条件：本页发生过落笔（t_start 非空，纯空板/积灰板不判擦板）
        #      且不在翻页后的 10s 冷却期内（滑窗重建稳定期）。
        #    只擦掉一部分（低谷与移除量都不足 30%）→ 部分擦除续页：滑窗墨迹掩码
        #    自动淡出被擦笔画，无需额外处理。
        if erase_occlusion_guard:
            self.rm_run = 0.0
            self.trough_page = self.peak_page
            self.rm_history.clear()
        elif geometry_reacquire_guard:
            # 重定位稳定期不使用任何擦除证据；保护结束后从新基线重新累计。
            self.rm_run = 0.0
            self.trough_page = self.peak_page
            self.rm_history.clear()
        elif obs.ink_frac >= self.peak_page:
            self.peak_page = obs.ink_frac
            self.trough_page = obs.ink_frac
            self.rm_run = 0.0
        else:
            self.trough_page = min(self.trough_page, obs.ink_frac)
            # ⚠️ "连续擦除"做实（用户规则：只考虑连续的擦除）：擦除段一旦
            #    插入真实落笔（add ≥ add_hi）就断——写中蹭板的 rm 会被落笔
            #    打散成 1~2 拍小段，永远凑不够翻页线；专门擦除（停笔连擦）
            #    自然累积。板擦举起（rm 掉回 0）同样断。擦除本身的 add 噪声
            #    （粉笔灰/遮挡抖动）低于 add_hi，不会误断。
            if obs.rm_rate > 0.005 and obs.add_rate < self.add_hi:
                self.rm_run += obs.rm_rate
            else:
                self.rm_run = 0.0                   # 擦除动作中断 → 连续性断掉
        if not erase_occlusion_guard and not geometry_reacquire_guard:
            self.rm_history.append((t, obs.rm_rate, obs.ink_frac))
            while (self.rm_history
                   and t - self.rm_history[0][0] > self.wipe_window_s):
                self.rm_history.popleft()
        armed = (self.t_start is not None
                 and t >= self.erase_refractory_until)
        window_rm = sum(item[1] for item in self.rm_history)
        # trough 路径（擦净）：净下降还须有对应的逐像素移除证据。重定位后
        # 掩膜可能整帧归零，但 rm_rate=0；只看墨迹占比会把这种失效当擦板。
        low_trough = (self.peak_page >= self.erase_min_ink
                      and self.trough_page <= self.erase_keep_frac * self.peak_page
                      and self.peak_page - self.trough_page >= self.erase_min_drop
                      and window_rm >= max(
                          self.wipe_min_abs,
                          0.5 * (self.peak_page - self.trough_page)))
        # wipe 路径（板擦）：连续移除 ≥ wipe_min_rm×峰值 → 翻页——半擦也算
        # （用户规则：拿板擦擦=翻页）。⚠️ 不设"期间写入量"上限（用户指令：
        # 删掉 ≤15%×峰值条件）——滑板与擦板的区分由**行剖面位移**
        # （obs.slide_shift）直接承担：滑动中 erase 整体被冻结，位移信号在
        # 就不会误翻；写入量门槛反而漏掉"擦完立刻接着写"的常见动作序列。
        wiped_out = (self.peak_page >= self.erase_min_ink
                     and self.rm_run >= max(self.wipe_min_rm * self.peak_page,
                                            self.wipe_min_abs)
                     and obs.ink_frac <= self.wipe_max_keep * self.peak_page)
        window_start_ink = (self.rm_history[0][2]
                            if self.rm_history else obs.ink_frac)
        window_drop = max(0.0, window_start_ink - obs.ink_frac)
        wiped_window = (
            self.peak_page >= self.erase_min_ink
            and len(self.rm_history) >= 2
            and t - self.rm_history[0][0] >= 0.75
            and window_rm >= max(self.wipe_min_rm * self.peak_page,
                                 self.wipe_min_abs)
            and window_drop >= max(self.wipe_min_abs,
                                   (1.0 - self.wipe_max_keep) * window_start_ink)
            and obs.ink_frac <= self.wipe_max_keep * self.peak_page
        )
        if self.track:
            self.track[-1].update({"rm_window": round(window_rm, 5),
                                   "window_drop": round(window_drop, 5),
                                   "window_wipe": wiped_window,
                                   "reacquire_erase_guard": geometry_reacquire_guard})
        regular_wipe = (low_trough or wiped_out or wiped_window
                        or deferred_motion_wipe)
        if (armed and not erase_occlusion_guard and obs.slide_shift == 0
                and not obs.edge_motion
                and not geometry_reacquire_guard and regular_wipe):
            event_peak = max(self.peak_page, motion_peak if deferred_motion_wipe else 0.0)
            event_trough = (self.motion_stable_min if deferred_motion_wipe
                            else self.trough_page)
            evs.append(Event("erase", t, {"peak": round(event_peak, 4),
                                          "ink": obs.ink_frac,
                                          "trough": round(event_trough, 4),
                                          "rm_run": round(self.rm_run, 4),
                                          "deferred_motion": deferred_motion_wipe,
                                          "motion_peak": round(motion_peak, 4),
                                          "motion_min": round(self.motion_stable_min, 4),
                                          "rm_window": round(window_rm, 4),
                                          "window_drop": round(window_drop, 4),
                                          "window_wipe": wiped_window,
                                          "keep_frac": round(min(event_trough, 1.0)
                                                             / max(event_peak, 1e-6), 2),
                                          "closed_state_id": self.state_id}))
            self.state = "IDLE"
            # 翻页：新号越过地板（见 state_floor 注释）。closed_state_id 已在
            # 上面随事件带给主循环——它才是被闭掉的那页的号。
            self.state_id = max(self.state_id + 1, self.state_floor)
            self.revision = 0
            self.t_start = None
            self.t_last_change = None
            self.peak_page = 0.0
            self.trough_page = 0.0
            self.rm_run = 0.0
            self.rm_history.clear()
            self.motion_active = False
            self.motion_had_edge = False
            self.motion_pending_since = None
            self.motion_ink_peak = 0.0
            self.motion_ink_min = 1.0
            self.motion_stable_min = 1.0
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
                    self.rm_history.clear()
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
        self.peak_page = 0.0
        self.trough_page = 0.0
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

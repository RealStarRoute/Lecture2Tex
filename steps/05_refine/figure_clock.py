"""图片精准视觉时钟：基于 scan.npz 粗扫网格定位黑板落笔时刻与 PPT 首次翻页时刻。

核心设计：
1. 整讲单次加载 `scan.npz`（`ScanClockCache`），避免 N 张图重复解压；
2. 精确映射 `bbox_native` + `board.rect` + `INSET` → `240×135` 粗扫网格；
3. 仅在 `board.time_spans` 各连续时间区间内独立搜索，绝不跨不连续间隔判定稳定性或擦除重绘；
4. 黑板模式：目标墨迹掩码重合度 r(i) + 遮挡感知三态基线（确认有墨/确认无墨/未知）+ 最小增长门槛 δ_min
   + 遮挡作缺失观测（记录不确定区间 t_range）+ 基于真实时间差的稳定性判定 + 擦除重绘取最后上升沿；
5. PPT 模式：独立走目标区域灰度 MAE + dark IoU 页面切换检测，定位首次连续稳定出现时刻。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# 与 steps/01_wholeboard_capture/scan_config.py 保持一致
WS = 960
GRID = 4
INSET_CLASSROOM = -6
INK_STRONG = 4
OCC_ON = 3

MIN_GRID_CELLS = 4
MIN_VISIBLE_FRAC = 0.35
DEFAULT_MIN_GROWTH = 0.10
DEFAULT_STABLE_S = 2.0
DEFAULT_MAX_OBS_GAP_S = 8.0


@dataclass
class FigureClockResult:
    t_draw: float | None
    t_range: tuple[float, float] | None
    source: str                 # "visual_draw" | "ppt_transition" | "none"
    confidence: float           # 启发式质量分 [0, 1]
    detail: str = ""


class ScanClockCache:
    """单讲 scan.npz + boards.json 坐标缓存（每讲只读盘一次）。"""

    def __init__(
        self,
        *,
        t: np.ndarray,
        ink: np.ndarray | None,
        dark: np.ndarray | None,
        occ: np.ndarray | None,
        gray: np.ndarray | None,
        cal: dict[str, Any],
        board_rects: dict[str, list[int]] | None = None,
    ) -> None:
        self.t = np.asarray(t, dtype=np.float64)
        self.ink = None if ink is None else np.asarray(ink)
        self.dark = None if dark is None else np.asarray(dark)
        self.occ = None if occ is None else np.asarray(occ)
        self.gray = None if gray is None else np.asarray(gray)
        self.cal = cal
        self.board_rects: dict[str, list[int]] = board_rects or {}
        size = cal.get("size") or [1920, 1080]
        self.orig_w = max(1, int(size[0]))
        self.orig_h = max(1, int(size[1]))
        self.scale = WS / float(self.orig_w)
        grid = self.ink if self.ink is not None else self.dark
        self.gh, self.gw = grid.shape[1:3]

    @classmethod
    def from_workdir(cls, workdir: str | Path, *, mode: str | None = None) -> "ScanClockCache | None":
        wd = Path(workdir)
        npz_path = wd / "scan.npz"
        if not npz_path.is_file():
            return None
        try:
            # 两种定位算法使用互不重叠的数组。混合或未知模式保留全量加载。
            with np.load(npz_path, allow_pickle=False) as z:
                cal = json.loads(str(z["cal"]))
                t = z["t"]
                ink = occ = dark = gray = None
                if mode != "ppt":
                    ink, occ = z["ink"], z["occ"]
                if mode != "classroom":
                    dark = z["dark"]
                    gray = z["gray"] if "gray" in z.files else None
        except Exception:
            return None

        board_rects: dict[str, list[int]] = {}
        bp = wd / "boards.json"
        if bp.is_file():
            try:
                bdoc = json.loads(bp.read_text(encoding="utf-8"))
                for b in bdoc.get("boards") or []:
                    r = b.get("rect")
                    if isinstance(r, (list, tuple)) and len(r) == 4:
                        key = str(b.get("image") or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
                        if key:
                            board_rects[key] = [int(v) for v in r]
            except Exception:
                pass
        return cls(t=t, ink=ink, dark=dark, occ=occ, gray=gray, cal=cal, board_rects=board_rects)

    def map_picture_to_grid(
        self,
        board_rect: Sequence[int | float] | None,
        bbox_native: Sequence[int | float] | None,
        *,
        is_ppt: bool = False,
    ) -> tuple[int, int, int, int] | None:
        """将图片在整板原图上的 bbox_native 精确映射到 scan.npz 的 (gx0, gy0, gx1, gy1) 网格。"""
        if not board_rect or len(board_rect) != 4 or not bbox_native or len(bbox_native) != 4:
            return None
        inv_s = 1.0 / self.scale
        inset = 0 if is_ppt else INSET_CLASSROOM
        bx0 = max(0, int(round(float(board_rect[0]) * inv_s)) + inset)
        by0 = max(0, int(round(float(board_rect[1]) * inv_s)) + inset)
        fx0 = bx0 + float(bbox_native[0])
        fy0 = by0 + float(bbox_native[1])
        fx1 = bx0 + float(bbox_native[2])
        fy1 = by0 + float(bbox_native[3])
        if fx1 <= fx0 or fy1 <= fy0:
            return None

        gscale = self.scale / float(GRID)
        gx0 = max(0, min(self.gw - 1, int(math.floor(fx0 * gscale))))
        gy0 = max(0, min(self.gh - 1, int(math.floor(fy0 * gscale))))
        gx1 = max(gx0 + 1, min(self.gw, int(math.ceil(fx1 * gscale))))
        gy1 = max(gy0 + 1, min(self.gh, int(math.ceil(fy1 * gscale))))
        if (gx1 - gx0) * (gy1 - gy0) < MIN_GRID_CELLS:
            return None
        return gx0, gy0, gx1, gy1

    def _span_indices(self, spans: Sequence[Sequence[float]]) -> list[np.ndarray]:
        """将 time_spans 转为各自独立的连续帧下标数组，绝不跨不连续间隔合并。"""
        out: list[np.ndarray] = []
        for sp in spans:
            if not sp or len(sp) < 2:
                continue
            a, b = float(sp[0]), float(sp[1])
            if b < a:
                a, b = b, a
            idx = np.flatnonzero((self.t >= a - 1e-6) & (self.t <= b + 1e-6))
            if idx.size >= 2:
                out.append(idx)
        return out

    def _locate_blackboard(
        self,
        span_list: list[np.ndarray],
        grid_box: tuple[int, int, int, int],
        *,
        t_picked: float | None = None,
        min_growth: float = DEFAULT_MIN_GROWTH,
        stable_s: float = DEFAULT_STABLE_S,
        max_obs_gap_s: float = DEFAULT_MAX_OBS_GAP_S,
    ) -> FigureClockResult:
        gx0, gy0, gx1, gy1 = grid_box
        # 选择包含最终定稿图的连续 span（优先包含 t_picked 的段，否则最后一段）
        target_span = span_list[-1]
        if t_picked is not None:
            for sp in reversed(span_list):
                if float(self.t[sp[0]]) - 2.0 <= t_picked <= float(self.t[sp[-1]]) + 2.0:
                    target_span = sp
                    break

        # 1. 在 target_span 末尾寻找可见比例 >= MIN_VISIBLE_FRAC 的可靠定稿帧构造目标掩码 F(x, y)
        sub_ink = self.ink[target_span, gy0:gy1, gx0:gx1] >= INK_STRONG
        sub_vis = self.occ[target_span, gy0:gy1, gx0:gx1] < OCC_ON
        ts = self.t[target_span]
        m_len = len(target_span)

        # 按距离 t_picked（或段尾）由近及远挑定稿帧
        anchor_t = float(t_picked) if t_picked is not None else float(ts[-1])
        order_end = sorted(range(m_len), key=lambda k: abs(float(ts[k]) - anchor_t))
        target_mask = np.zeros(sub_ink.shape[1:], dtype=bool)
        used_target_frames = 0
        for k in order_end:
            if float(sub_vis[k].mean()) < MIN_VISIBLE_FRAC:
                continue
            target_mask |= (sub_ink[k] & sub_vis[k])
            used_target_frames += 1
            if used_target_frames >= 3 and int(target_mask.sum()) >= 3:
                break
        n_target = int(target_mask.sum())
        if used_target_frames == 0 or n_target < 3:
            return FigureClockResult(None, None, "none", 0.0, "target_insufficient_ink_or_occluded")

        # 2. 遮挡感知多帧初始基线（三态：确认有墨 / 确认无墨 / 未知遮挡）
        init_end_t = float(ts[0]) + min(6.0, 0.15 * max(1.0, float(ts[-1] - ts[0])))
        init_idx = [k for k in range(m_len) if float(ts[k]) <= init_end_t] or [0]
        confirmed_ink = np.zeros_like(target_mask)
        confirmed_empty = np.zeros_like(target_mask)
        for k in init_idx:
            confirmed_ink |= (sub_ink[k] & sub_vis[k])
            confirmed_empty |= (~sub_ink[k] & sub_vis[k])
        # 若某格既观察到无墨又观察到有墨，以最早确认状态为主；这里保守：只要在初始窗口确认过有墨，就排除出新增目标
        new_target = target_mask & ~confirmed_ink & confirmed_empty
        if int(new_target.sum()) >= max(3, int(0.25 * n_target)):
            eval_mask = new_target
            used_new_mask = True
        else:
            eval_mask = target_mask
            used_new_mask = False

        # 3. 逐帧计算目标重合度 r(i)，遮挡帧作为缺失观测（None）
        obs_t: list[float] = []
        obs_r: list[float] = []
        for k in range(m_len):
            vis_target = eval_mask & sub_vis[k]
            vis_cnt = int(vis_target.sum())
            if vis_cnt < max(2, int(MIN_VISIBLE_FRAC * int(eval_mask.sum()))):
                continue  # 缺失观测：不把遮挡当成 0
            hit_cnt = int((sub_ink[k] & vis_target).sum())
            obs_t.append(float(ts[k]))
            obs_r.append(hit_cnt / float(vis_cnt))

        if len(obs_t) < 2:
            return FigureClockResult(None, None, "none", 0.0, "insufficient_visible_observations")

        # 初始基线重合度 r0（取前 3 个有效观测的中位数，防单帧抖动）
        r0 = float(np.median(obs_r[:min(3, len(obs_r))]))
        r_max = float(max(obs_r))
        growth = r_max - r0

        # 最小增长门槛：防止 r_max == r0 退化误返回板头时间
        if growth < min_growth:
            if r0 >= 0.60:
                return FigureClockResult(
                    t_draw=obs_t[0],
                    t_range=(obs_t[0], obs_t[0]),
                    source="visual_draw",
                    confidence=0.35,
                    detail="already_present_at_span_start",
                )
            return FigureClockResult(None, None, "none", 0.0, f"growth_below_min({growth:.3f})")

        theta = r0 + max(min_growth, 0.25 * growth)
        low_thr = r0 + 0.10 * growth

        # 4. 在当前连续时间区间内查找上升沿（支持擦除后重绘：取最后一次有效上升沿）
        rising_events: list[tuple[int, int | None]] = []
        in_present = False
        last_absent_idx: int | None = None
        for idx in range(len(obs_t)):
            r_val = obs_r[idx]
            if not in_present:
                if r_val < theta:
                    last_absent_idx = idx
                else:
                    # 检查在真实时间差 >= stable_s 的后续有效观测中是否持续稳定（且观测间隔不过大）
                    if self._is_sustained(obs_t, obs_r, idx, theta, stable_s, max_obs_gap_s):
                        rising_events.append((idx, last_absent_idx))
                        in_present = True
            else:
                # 只有显著跌回低位才认为被擦除（擦除重绘检测）
                if r_val <= low_thr and self._is_sustained_below(obs_t, obs_r, idx, low_thr, stable_s, max_obs_gap_s):
                    in_present = False
                    last_absent_idx = idx

        if not rising_events:
            # 兜底：若持续上升但末尾不足 stable_s，找首次跨过 theta 的有效观测
            first_hit = next((i for i, rv in enumerate(obs_r) if rv >= theta), None)
            if first_hit is None:
                return FigureClockResult(None, None, "none", 0.0, "no_rising_edge")
            prev_abs = first_hit - 1 if first_hit > 0 else None
            rising_events.append((first_hit, prev_abs))

        hit_idx, abs_idx = rising_events[-1]
        t_first = obs_t[hit_idx]
        t_prev = obs_t[abs_idx] if abs_idx is not None else t_first
        gap = max(0.0, t_first - t_prev)
        if gap <= 5.0:
            conf = min(0.95, 0.72 + 0.23 * min(1.0, growth / 0.5) + (0.05 if used_new_mask else 0.0))
            return FigureClockResult(
                t_draw=round(t_first, 2),
                t_range=(round(t_prev, 2), round(t_first, 2)),
                source="visual_draw",
                confidence=round(min(0.98, conf), 3),
                detail=f"r0={r0:.2f},rmax={r_max:.2f},new_mask={used_new_mask}",
            )
        # 期间存在较长遮挡：记录不确定区间并降低置信度
        t_est = round(0.5 * (t_prev + t_first), 2)
        conf = max(0.35, min(0.75, 0.75 - 0.015 * gap))
        return FigureClockResult(
            t_draw=t_est,
            t_range=(round(t_prev, 2), round(t_first, 2)),
            source="visual_draw",
            confidence=round(conf, 3),
            detail=f"occluded_gap={gap:.1f}s,r0={r0:.2f},rmax={r_max:.2f}",
        )

    @staticmethod
    def _is_sustained(
        obs_t: list[float],
        obs_r: list[float],
        start_idx: int,
        thr: float,
        stable_s: float,
        max_gap_s: float,
    ) -> bool:
        t0 = obs_t[start_idx]
        prev_t = t0
        for j in range(start_idx + 1, len(obs_t)):
            if obs_t[j] - prev_t > max_gap_s:
                return False
            if obs_r[j] < thr * 0.85:
                return False
            if obs_t[j] - t0 >= stable_s:
                return True
            prev_t = obs_t[j]
        # 若已临近段尾且剩余帧均达标，也视为稳定
        return (len(obs_t) - start_idx) >= 2 and all(rv >= thr * 0.85 for rv in obs_r[start_idx:])

    @staticmethod
    def _is_sustained_below(
        obs_t: list[float],
        obs_r: list[float],
        start_idx: int,
        thr: float,
        stable_s: float,
        max_gap_s: float,
    ) -> bool:
        t0 = obs_t[start_idx]
        prev_t = t0
        for j in range(start_idx + 1, len(obs_t)):
            if obs_t[j] - prev_t > max_gap_s:
                return False
            if obs_r[j] > thr * 1.2 + 0.05:
                return False
            if obs_t[j] - t0 >= stable_s:
                return True
            prev_t = obs_t[j]
        return False

    def _locate_ppt(
        self,
        span_list: list[np.ndarray],
        grid_box: tuple[int, int, int, int],
        *,
        t_picked: float | None = None,
        stable_s: float = DEFAULT_STABLE_S,
        max_obs_gap_s: float = DEFAULT_MAX_OBS_GAP_S,
    ) -> FigureClockResult:
        """PPT 独立定位：基于目标帧的区域灰度 MAE + dark IoU 找该页首次连续稳定出现时刻。"""
        gx0, gy0, gx1, gy1 = grid_box
        target_span = span_list[0]
        if t_picked is not None:
            for sp in span_list:
                if float(self.t[sp[0]]) - 2.0 <= t_picked <= float(self.t[sp[-1]]) + 2.0:
                    target_span = sp
                    break
        ts = self.t[target_span]
        anchor_t = float(t_picked) if t_picked is not None else float(ts[-1])
        ref_k = int(np.argmin(np.abs(ts - anchor_t)))

        sub_dark = self.dark[target_span, gy0:gy1, gx0:gx1] >= INK_STRONG
        ref_dark = sub_dark[ref_k]
        ref_dark_sum = int(ref_dark.sum())
        sub_gray = (self.gray[target_span, gy0:gy1, gx0:gx1].astype(np.float32)
                    if self.gray is not None else None)
        ref_gray = sub_gray[ref_k] if sub_gray is not None else None

        # 计算每帧与目标定稿帧的综合相似度 sim ∈ [0, 1]
        sims: list[float] = []
        for k in range(len(target_span)):
            if ref_dark_sum >= 3:
                inter = int((sub_dark[k] & ref_dark).sum())
                union = int((sub_dark[k] | ref_dark).sum())
                iou = inter / float(max(1, union))
            else:
                iou = 1.0
            if ref_gray is not None and sub_gray is not None:
                mae = float(np.abs(sub_gray[k] - ref_gray).mean())
                g_sim = max(0.0, 1.0 - mae / 25.0)
                sim = 0.55 * iou + 0.45 * g_sim if ref_dark_sum >= 3 else g_sim
            else:
                sim = iou
            sims.append(sim)

        # 找首次连续稳定匹配目标页（sim >= 0.78 持续 >= stable_s）的切换时刻
        obs_t = [float(x) for x in ts]
        for k in range(len(obs_t)):
            if sims[k] >= 0.78 and self._is_sustained(obs_t, sims, k, 0.78, stable_s, max_obs_gap_s):
                prev_t = obs_t[k - 1] if k > 0 else obs_t[k]
                return FigureClockResult(
                    t_draw=round(obs_t[k], 2),
                    t_range=(round(prev_t, 2), round(obs_t[k], 2)),
                    source="ppt_transition",
                    confidence=0.90,
                    detail=f"ppt_sim={sims[k]:.2f}",
                )
        return FigureClockResult(
            t_draw=round(obs_t[0], 2),
            t_range=(round(obs_t[0], 2), round(obs_t[0], 2)),
            source="ppt_transition",
            confidence=0.55,
            detail="ppt_span_start_fallback",
        )

    def locate(
        self,
        *,
        board_image: str,
        board_rect: Sequence[int | float] | None,
        bbox_native: Sequence[int | float] | None,
        time_spans: Sequence[Sequence[float]] | None,
        t_start: float | None = None,
        t_done: float | None = None,
        t_picked: float | None = None,
        board_mode: str | None = None,
    ) -> FigureClockResult:
        is_ppt = str(board_mode or "").lower() == "ppt"
        if (is_ppt and self.dark is None) or (not is_ppt and (self.ink is None or self.occ is None)):
            return FigureClockResult(None, None, "none", 0.0, "scan_mode_unavailable")
        rect = board_rect
        if not rect and board_image:
            key = str(board_image).replace("\\", "/").rsplit("/", 1)[-1].lower()
            rect = self.board_rects.get(key)
        grid_box = self.map_picture_to_grid(rect, bbox_native, is_ppt=is_ppt)
        if grid_box is None:
            return FigureClockResult(None, None, "none", 0.0, "grid_box_unavailable_or_too_small")

        spans: list[Sequence[float]] = list(time_spans or [])
        if not spans and t_start is not None and t_done is not None:
            spans = [[float(t_start), float(t_done)]]
        span_list = self._span_indices(spans)
        if not span_list:
            return FigureClockResult(None, None, "none", 0.0, "no_valid_scan_frames_in_spans")

        if is_ppt:
            return self._locate_ppt(span_list, grid_box, t_picked=t_picked)
        return self._locate_blackboard(span_list, grid_box, t_picked=t_picked)

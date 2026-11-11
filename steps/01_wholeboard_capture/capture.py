#!/usr/bin/env python3
"""整板捕获：等一块黑板写完，截一张干净的整板图。

    ~/miniconda3/envs/20260930/bin/python capture.py <视频> [--outdir <目录>] [--fps 2]

这是正式第 01 步的实现，由 `run.sh` 和 `run_incremental.py` 调用；下游 OCR/排版
仍使用旧的 `lines.json` 接口，当前流程暂不运行这些下游步骤。

流程（对应方案 §2 的 A–G）：
    A 采样      video_sampling 思路：grab 跳帧，按 --fps 取
    B 板面定位   YOLOE 抽稀投票（或 --roi）→ 逐帧模板跟踪（板会动）
    C 板本地    每帧 warp 到规范画布；可见掩码 = 板 − 其它板 − 人
    D 累积      底板中值 + 滑动窗口投票 → 新增率/墨迹量/可见率/被看到计数
    E 事件      IDLE/WRITING/SETTLE + 擦板 + 挂起/恢复（events.py）
    F 结案      活动期间定时取候选帧；逐张只补遮挡像素，按修复覆盖率和清晰度选单帧
    G 落盘      boards/board_XXXX*.png + boards.json + boards_diag/

产物：
    <outdir>/boards/board_0001.png          整板（干净底 + 真实笔画）
    <outdir>/boards/board_0001_ocr.png      黑字白底 ×2（喂 ③ 用）
    <outdir>/boards/board_0001_src.png      选中那一帧的整板裁剪（含人，溯证用）
    <outdir>/boards/board_0001_revealed.png 每像素被看到过多少（完整性热图）
    <outdir>/boards.json                    板表（含每次截图的 revision 与事件）
    <outdir>/boards_diag/board_0001.png     曲线 + 事件打点
    <outdir>/run.log
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import warnings
from collections import deque
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lecture2tex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent                      # steps
ROOT = HERE.parents[1]                    # 仓库根
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from accum import BoardAccum, nan_median0         # noqa: E402
from boardloc import (Tracker, associate, board_homography,  # noqa: E402
                      canvas_for, detect_board_quads, load_detector,
                      order_quad, rect_quad, split_panels, trim_frame, visible_local_mask,
                      warp_to_local)
from events import BoardState                     # noqa: E402
from edge_gate import EdgeGate, confirm_edge_boxes  # noqa: E402
from edge_identity import (complete_unique_pair, decide_assignment,
                           geometry_assignment, match_scores,  # noqa: E402
                           remember_board)


# ═══════════════════════════════════════════════════════════════ 小工具
def log(msg: str, path: Path | None = None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def sharpen_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def render_board(local_color: np.ndarray, ink_small: np.ndarray,
                 base: np.ndarray, polarity: str) -> np.ndarray:
    """干净底 + 真实笔画：底色统一，笔画取选中帧的真实像素（去噪一点）。"""
    h, w = local_color.shape[:2]
    ink = cv2.resize(ink_small.astype(np.uint8), (w, h),
                     interpolation=cv2.INTER_NEAREST) > 0
    out = np.empty_like(local_color)
    out[:] = base.astype(np.uint8)
    soft = cv2.medianBlur(local_color, 3)
    out[ink] = soft[ink]
    return out


def to_ocr_image(board_bgr: np.ndarray, polarity: str, scale: float = 2.0) -> np.ndarray:
    """整板彩图 → 黑字白底（喂 OCR）。

    先 Otsu 二值化再放大（NEAREST）：二值图笔画边缘干净，放大不发虚；
    前景占比异常（大块遮挡/近乎空板）时回退灰度 CUBIC。
    scale：相对当前成品的放大倍数（成品已是 2× 超分时传 1.0，别再放大）。
    """
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    if polarity == "light":
        gray = 255 - gray
    lo, hi = np.percentile(gray, (2, 98))
    gray = np.clip((gray - lo) * 255.0 / max(hi - lo, 1e-6), 0, 255).astype(np.uint8)
    fx = fy = max(1.0, float(scale))
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = float((bw > 0).mean())
    if 0.002 <= fg <= 0.40:
        big = cv2.resize(bw, None, fx=fx, fy=fy, interpolation=cv2.INTER_NEAREST)
    else:
        big = cv2.resize(gray, None, fx=fx, fy=fy, interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)


class LazyPlate:
    """中值板缓存的一帧：存原帧引用 + 单应，用到时才透视变换（结果与当场变换相同）。

    缓存每帧都进（每个单元一次 1080p → 成品分辨率的变换），但只在结案/切分时
    取用——逐帧变换占 ① 主线程 ~10%。原帧在主循环里不被原地改写。
    """
    __slots__ = ("_frame", "_H", "_size", "_img")

    def __init__(self, frame: np.ndarray, H: np.ndarray, size: tuple[int, int]):
        self._frame, self._H, self._size, self._img = frame, H, size, None

    def get(self) -> np.ndarray:
        if self._img is None:
            self._img = warp_to_local(self._frame, self._H, self._size)
            self._frame = None
        return self._img


def _plate_img(img) -> np.ndarray:
    return img.get() if isinstance(img, LazyPlate) else img


def median_plate(buf: deque, size: tuple[int, int]) -> np.ndarray | None:
    """结算窗口内的板本地中值板（NaN 中值：只吃可见像素）。"""
    if not buf:
        return None
    w, h = size
    frames, masks = [], []
    for _t, img, m in buf:
        im = cv2.resize(_plate_img(img), (w, h), interpolation=cv2.INTER_AREA)
        mm = cv2.resize(m.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        if mm.sum() < 0.2 * w * h:            # 这一帧基本看不见，不参与
            continue
        frames.append(np.where(mm[..., None], im.astype(np.float32), np.nan))
        masks.append(mm)
    if not frames:
        return None
    with np.errstate(all="ignore"):
        # 与 np.nanmedian 逐位相同；后者对短轴走掩码慢路径（16 帧成品板 ~350ms → ~90ms）
        plate = nan_median0(np.stack(frames))
    if np.isnan(plate).any():                 # 从没露出的像素用最后一帧补
        last = cv2.resize(_plate_img(buf[-1][1]), (w, h), interpolation=cv2.INTER_AREA)
        plate = np.where(np.isnan(plate), last.astype(np.float32), plate)
    return np.clip(plate, 0, 255).astype(np.uint8)


def page_frame_score(vis_frac: float, sharpness: float) -> float:
    """Select for coverage and detail; person occlusion is repaired from history."""
    return max(0.0, float(vis_frac)) * (1.0 + max(0.0, float(sharpness)) / 500.0)


def edge_track_swap_offset(prev_edge: tuple, new_id: str, y0: float, y1: float,
                           tol_px: float) -> tuple[float, float] | None:
    """框 id 变了但只是**一条边换了相邻轨迹**时，返回 (dy0, dy1) 偏移；否则 None。

    ``prev_edge`` 是 (y0, y1, box_id)，box_id 形如 ``cabinet_0:e33-e5``（上边-下边）。
    条件：同一柜体、上下边恰好一条 id 相同、两条边的位移都不超过 ``tol_px``。
    真正的推拉移动是几十到几百像素，且同一 id 的逐帧位移另有判据，不受影响。
    """
    py0, py1, pid = prev_edge
    if not pid or pid == new_id or ":" not in pid or ":" not in new_id:
        return None
    pc, pe = pid.split(":", 1)
    nc, ne = new_id.split(":", 1)
    pe, ne = pe.split("-"), ne.split("-")
    if pc != nc or len(pe) != 2 or len(ne) != 2:
        return None
    if (pe[0] == ne[0]) == (pe[1] == ne[1]):        # 两条都同或都不同
        return None
    d0, d1 = float(y0) - float(py0), float(y1) - float(py1)
    if abs(d0) > tol_px or abs(d1) > tol_px:
        return None
    return d0, d1


def single_edge_jitter(prev_edge: tuple, y0: float, y1: float, tol_px: float,
                       still_px: float = 2.5) -> bool:
    """只有一条边跳了一小段、另一条纹丝不动 → 边缘检测在两条平行线之间跳，板没动。

    推拉板是刚体，滑动时上下沿一起走；高度变了只能是检测器换了线。data/2 b00e01
    1690~1780s：轨迹 id 一直是 e3-e4，下沿却在 755（板沿）和 745（粉笔槽）之间来回跳，
    上沿钉在 525 —— 每跳一次触发 4 秒冻结、错位产生假的移除量，擦板和慢擦都判不出来。
    """
    d0, d1 = abs(float(y0) - prev_edge[0]), abs(float(y1) - prev_edge[1])
    return min(d0, d1) <= still_px and max(d0, d1) <= tol_px


#: 收尾选帧只看最后一次结案前这么久以内的样本
SELECT_WINDOW_S = 600.0
#: 擦板起始估计前留的余量（擦板判定有回溯误差）
ERASE_GUARD_S = 2.0


def page_selection_samples(samples: list[dict], t_done: float | None,
                           t_erase: float | None) -> list[dict]:
    """收尾「定时帧修复选优」的候选：只要擦板之前、且靠近最后一次结案的样本。

    data/2 整课实测：``select_repaired_view`` 只按覆盖率×清晰度打分，不看内容是否写全，
    16 页里 5 页挑中了比最后一次结案早 8~50 分钟的帧——b00e00_s01 最终图取自
    1746s（该页刚开始、板还在下方、留着上一页的残字），而 2218s 的完整内容被丢掉；
    另有页挑中擦板起始前 0.4s 的帧。同一页的内容以最后一次结案为准，所以：
    擦板起始前 ``ERASE_GUARD_S`` 之后的样本一律不要；其余优先取最后一次结案前
    ``SELECT_WINDOW_S`` 以内的，窗口里没有样本时才退回全部。
    """
    if t_erase is not None:
        samples = [s for s in samples
                   if float(s.get("t", 0.0)) <= float(t_erase) - ERASE_GUARD_S] or samples
    if t_done is None:
        return samples
    near = [s for s in samples
            if float(s.get("t", 0.0)) >= float(t_done) - SELECT_WINDOW_S]
    return near or samples


def select_repaired_view(samples: list[dict]) -> tuple | None:
    """Repair each periodic view from nearby views, then select its best result.

    All samples belong to one board page and share its rectified coordinates.
    A sample supplies its own visible pixels; other samples may only fill pixels
    hidden in it. Nearest-in-time donors reduce the chance of borrowing content
    from a substantially different writing moment.
    """
    samples = [s for s in samples
               if s.get("img") is not None and s.get("vis") is not None]
    if not samples:
        return None
    h, w = samples[0]["img"].shape[:2]
    normalized = []
    for sample in samples:
        img, vis = sample["img"], sample["vis"]
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
        if vis.shape != (h, w):
            vis = cv2.resize(vis.astype(np.uint8), (w, h),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
        # Measure only visible board pixels. Otherwise the teacher's edges can
        # make an occluded candidate look artificially sharper than a clean one.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        inner = cv2.erode(vis.astype(np.uint8),
                           np.ones((3, 3), np.uint8)) > 0
        sample_sharp = float(lap[inner].var()) if inner.any() else 0.0
        normalized.append((sample, img, vis, max(0.0, float(sample_sharp))))

    best = None
    for i, (sample, img, vis, _) in enumerate(normalized):
        repaired = img.copy()
        filled = vis.copy()
        owner = np.full((h, w), -1, np.int16)
        owner[vis] = i
        donors = sorted((j for j in range(len(normalized)) if j != i),
                        key=lambda j: (abs(float(normalized[j][0]["t"])
                                           - float(sample["t"])),
                                       -float(normalized[j][0]["t"])))
        for j in donors:
            _, donor_img, donor_vis, _ = normalized[j]
            missing = ~filled & donor_vis
            if missing.any():
                repaired[missing] = donor_img[missing]
                owner[missing] = j
                filled |= donor_vis

        # Score the repaired image by the sharpness of the frames that supplied
        # its pixels, rather than by composite-edge gradients (which can reward
        # a hard seam as if it were useful detail).
        counts = np.bincount(owner[owner >= 0], minlength=len(normalized))
        sharp = (float(sum(counts[k] * normalized[k][3]
                           for k in range(len(normalized)))
                        / max(1, int(counts.sum()))))
        coverage = float(filled.mean())
        score = page_frame_score(coverage, sharp)
        candidate = (score, repaired, img, float(sample["t"]),
                     coverage, sharp, len(donors))
        if (best is None or score > best[0] + 1e-9
                or (abs(score - best[0]) <= 1e-9
                    and float(sample["t"]) > best[3])):
            best = candidate
    return best


def page_revision_score(ink_clean: float, vis_frac: float,
                        coverage: float) -> float:
    """Page score excludes person occlusion; hidden pixels are filled temporally."""
    return (max(0.0, float(ink_clean)) * max(0.0, float(vis_frac))
            * max(float(coverage), 0.05))


#: 人形掩码向外扩的像素（YOLOE 掩码边缘贴得紧，衣角/手臂常漏一圈）
PERSON_MASK_PAD_PX = 12


class FramePrefetch:
    """后台线程：按步长 grab/retrieve 采样帧，并（可选）先跑好 YOLOE。

    队列里放 ``(idx, frame, dets, 解码秒, 检测秒)``；读完放 ``None``，``end_idx`` 是
    停下时的帧号（等于原串行循环结束时的 ``idx``）。torch 推理和 OpenCV 解码都释放 GIL，
    能与主线程的 numpy/OpenCV 处理真正并行。队列有界，最多领先几帧。
    """

    def __init__(self, cap, f0: int, n_proc: int, stride: int, unknown_length: bool,
                 detect=None, depth: int = 4):
        import queue
        import threading
        self.q: "queue.Queue" = queue.Queue(maxsize=depth)
        self.end_idx = f0
        self.error: BaseException | None = None
        self._args = (cap, f0, n_proc, stride, unknown_length, detect)
        self._t = threading.Thread(target=self._run, daemon=True, name="frame-prefetch")
        self._t.start()

    def _run(self):
        cap, f0, n_proc, stride, unknown_length, detect = self._args
        idx = f0
        try:
            while unknown_length or idx < f0 + n_proc:
                t0 = time.perf_counter()
                if not cap.grab():
                    break
                if (idx - f0) % stride == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    t1 = time.perf_counter()
                    dets = detect(frame) if detect is not None else None
                    self.q.put((idx, frame, dets, t1 - t0, time.perf_counter() - t1))
                idx += 1
        except BaseException as e:             # noqa: BLE001  交给主线程抛
            self.error = e
        finally:
            self.end_idx = idx
            self.q.put(None)

    def get(self):
        item = self.q.get()
        if item is None:
            self._t.join()
            if self.error is not None:
                raise self.error
        return item


def person_mask_from(dets, shape: tuple[int, int]) -> np.ndarray:
    """本帧检测结果里所有 person 的并集，外扩 ``PERSON_MASK_PAD_PX``。

    必须用**本帧**的检测：以前人形单独降频（2 s 一次）再跑一遍 YOLOE，中间帧沿用
    旧掩码。data/2 b00e01_s03：老师 2 s 内从板左端走到板中间，新位置被当成
    「可见板面」，成品图里留下两个人影，累积器也把被挡住的字当成「被擦掉」。
    而板面定位本来就逐帧跑 YOLOE，结果里就有 person——复用它，零额外开销。
    """
    m = np.zeros(shape, np.uint8)
    for b in dets:
        if b.label == "person" and b.mask is not None:
            m |= b.mask.astype(np.uint8)
    if not m.any():
        return m.astype(bool)
    pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PERSON_MASK_PAD_PX + 1,) * 2)
    # 只在人形包围盒外扩 pad 的范围里膨胀：框外离任何人形像素都超过 pad，
    # 结果必为 0，与整帧膨胀逐像素相同（整帧 1080p 大核膨胀占主线程 ~7%）。
    x, y, w, h = cv2.boundingRect(m)
    r = PERSON_MASK_PAD_PX
    y0, y1 = max(0, y - r), min(m.shape[0], y + h + r)
    x0, x1 = max(0, x - r), min(m.shape[1], x + w + r)
    out = np.zeros(m.shape, bool)
    out[y0:y1, x0:x1] = cv2.dilate(np.ascontiguousarray(m[y0:y1, x0:x1]), pad) > 0
    return out


#: 新一次结案（同页更晚的 revision）至少要这么「看得清」才无条件覆盖旧图
NEWER_REV_VIS_MIN = 0.95


def newer_revision_wins(revision: int, kept_revision: int | None, vis_frac: float,
                        coverage: float, degraded: bool, min_coverage: float) -> bool:
    """同一页上更晚的一次结案，只要看得清，就应覆盖旧图。

    同一 state 内书写只增不减（擦板会开新 state），所以**更晚 = 内容更全**。
    质量分 ``page_revision_score`` 却不随内容单调：实测 data/1 板 0#0，
    rev5（老师半挡在板前，vis 0.935）细笔画分 0.104，而内容更全、完全无遮挡的
    rev7（vis 0.99）只有 0.088 —— 人的轮廓被算成了笔画。于是 rev6/rev7 都被
    判 "worse"，成品缺了最后一行「从而 Σ1/n = +∞」，下游 OCR 无从识别。

    这里不碰质量分本身（它还用于跨页去重），只加一条「新且清楚就赢」的规则。
    """
    return (not degraded and kept_revision is not None and revision > kept_revision
            and vis_frac >= NEWER_REV_VIS_MIN and coverage >= min_coverage)


def fill_hidden_from_history(image: np.ndarray, visible: np.ndarray,
                             history: np.ndarray | None) -> np.ndarray:
    """Fill pixels hidden in this frame from the temporally sampled board plate."""
    if history is None:
        return image
    if history.shape[:2] != image.shape[:2]:
        history = cv2.resize(history, (image.shape[1], image.shape[0]),
                             interpolation=cv2.INTER_AREA)
    if visible.shape != image.shape[:2]:
        visible = cv2.resize(visible.astype(np.uint8),
                             (image.shape[1], image.shape[0]),
                             interpolation=cv2.INTER_NEAREST).astype(bool)
    out = image.copy()
    out[~visible] = history[~visible]
    return out


def remember_repair_sample(history: list[dict], sample: dict,
                           max_samples: int = 8) -> None:
    """Keep later page views that add visible pixels for end-of-run repair."""
    t = float(sample["t"])
    for i, old in enumerate(history):
        if abs(float(old["t"]) - t) < 0.05:
            old_vis = old.get("vis")
            new_vis = sample.get("vis")
            old_area = int(old_vis.sum()) if old_vis is not None else -1
            new_area = int(new_vis.sum()) if new_vis is not None else -1
            if (float(sample.get("q", 0.0)) > float(old.get("q", 0.0))
                    or new_area > old_area):
                history[i] = sample
            return

    if not history:
        history.append(sample)
        return

    vis = sample.get("vis")
    known = [p["vis"] for p in history if p.get("vis") is not None]
    novel = False
    if vis is not None:
        covered = np.logical_or.reduce(known) if known else np.zeros_like(vis)
        novel = bool(np.any(vis & ~covered))
    best_q = max(float(p.get("q", 0.0)) for p in history)
    if not novel and float(sample.get("q", 0.0)) <= best_q:
        return

    if len(history) >= max(1, int(max_samples)):
        # Keep the sharpest/quality-leading reference and discard the most
        # redundant view, so a long lecture does not retain every screenshot.
        best_i = max(range(len(history)),
                     key=lambda i: float(history[i].get("q", 0.0)))
        removable = []
        for i, old in enumerate(history):
            if i == best_i:
                continue
            old_vis = old.get("vis")
            if old_vis is None:
                unique = 0
            else:
                others = [p["vis"] for j, p in enumerate(history)
                          if j != i and p.get("vis") is not None]
                # 新样本也能保住旧样本覆盖到的区域。遗漏它会导致缓存满时
                # 永远拒绝无遮挡帧：每张被遮挡帧都有一点独有区域，恰好把
                # 后续完整视图挡在缓存外。
                if vis is not None:
                    others.append(vis)
                covered_by_others = (np.logical_or.reduce(others) if others
                                     else np.zeros_like(old_vis))
                unique = int((old_vis & ~covered_by_others).sum())
            removable.append((unique, float(old.get("q", 0.0)), i))
        if not removable:
            return
        unique, _, drop_i = min(removable)
        if unique > 0 and novel:
            return
        history.pop(drop_i)
    history.append(sample)
    history.sort(key=lambda p: float(p["t"]))


def tighten_box(img: np.ndarray, tol: float = 45.0,
                max_side_frac: float = 0.08,
                min_area_frac: float = 0.80) -> tuple[int, int, int, int] | None:
    """裁掉贴着四条边的"非板面"条带（天花板/时钟/粉笔槽/墙）。

    ⚠️ 这里改成**只准贴边裁**。老实现是"取与主色距离 <tol 的**最大连通域**的外接框"，
    它的行为**跟写字多少相关**：板面写满时粉笔字把同色区切碎，最大那块只剩一部分，
    外接框缩进去把内容一起裁掉——实测把一块上排面板从 1600×270 裁成 1320×156，
    右端与底部的内容被切（`b00p00_s00.png` 就是这么来的）。

    新做法：从四条边逐行/逐列向内扫，遇到"过半像素是板面色"的行/列就停。
    它**永远不可能切到图像内部**，并且有两道自检：
      · 每条边最多裁 `max_side_frac`（默认 8%）；
      · 裁完面积不得小于原图的 `min_area_frac`（默认 80%），否则放弃裁剪。
    """
    if img.size == 0:
        return None
    h, w = img.shape[:2]
    med = np.median(img.reshape(-1, 3), axis=0)

    def is_board(line: np.ndarray) -> bool:
        d = np.linalg.norm(line.astype(np.float32) - med, axis=-1)
        return float((d < tol).mean()) >= 0.5        # 过半是板面色 → 这行/列算板面

    lim_y, lim_x = max(1, int(h * max_side_frac)), max(1, int(w * max_side_frac))
    top = bot = left = right = 0
    while top < lim_y and not is_board(img[top]):
        top += 1
    while bot < lim_y and not is_board(img[h - 1 - bot]):
        bot += 1
    while left < lim_x and not is_board(img[:, left]):
        left += 1
    while right < lim_x and not is_board(img[:, w - 1 - right]):
        right += 1
    if top == bot == left == right == 0:
        return None                                   # 四条边都是板面 → 不用裁
    x0, y0, x1, y1 = left, top, w - right, h - bot
    if (x1 - x0) * (y1 - y0) < min_area_frac * h * w:
        return None                                   # 裁得太多 → 宁可不动
    return (x0, y0, x1, y1)


def heat_image(seen: np.ndarray, n_obs: int, size: tuple[int, int]) -> np.ndarray:
    frac = seen.astype(np.float32) / max(1, n_obs)
    h, w = size[1], size[0]
    up = cv2.resize(frac, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap((np.clip(up, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)


def _h33(A: np.ndarray) -> np.ndarray:
    M = np.eye(3, dtype=np.float64)
    M[:2, :] = A
    return M


def _ecc_affine(template_f32: np.ndarray, input_gray: np.ndarray,
                mask_u8: np.ndarray | None) -> np.ndarray | None:
    """估计 input→template 的亚像素仿射（ECC）；失败/参数越界返回 None。

    越界护栏：ECC 在弱纹理上偶发乱飘——平移 >4px、旋转/剪切 >0.05、
    缩放超出 0.97~1.03 一律不采信。跟踪的平移对齐本来就把帧送到 ±1px 内，
    ECC 只负责磨掉剩下的旋转/剪切残差。
    """
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _cc, warp = cv2.findTransformECC(
            template_f32, input_gray.astype(np.float32), warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4),
            inputMask=mask_u8, gaussFiltSize=5)
    except cv2.error:                                         # noqa: BLE001
        return None
    if not np.isfinite(warp).all():
        return None
    if (abs(float(warp[0, 2])) > 4 or abs(float(warp[1, 2])) > 4
            or abs(float(warp[0, 1])) > 0.05 or abs(float(warp[1, 0])) > 0.05
            or not 0.97 <= float(np.hypot(warp[0, 0], warp[1, 0])) <= 1.03):
        return None
    return warp


def _nanmedian_build(items: list[dict], ckey: str, vkey: str,
                     h: int, w: int, fallback: np.ndarray | None) -> np.ndarray:
    """对齐帧的逐像素 NaN 中值（只有可见像素入统计）；洞用 fallback 兜底。"""
    stack = np.empty((len(items), h, w, 3), np.float32)
    for i, it in enumerate(items):
        v = it[vkey]
        stack[i] = np.where(v[..., None], it[ckey].astype(np.float32), np.nan)
    base = nan_median0(stack)          # 与 np.nanmedian(axis=0) 逐像素相同，快且不刷警告
    del stack
    hole = np.isnan(base).any(axis=2)
    if hole.any():
        fill = fallback if fallback is not None else items[-1][ckey]
        if fill.shape[:2] != (h, w):
            fill = cv2.resize(fill, (w, h), interpolation=cv2.INTER_AREA)
        base[hole] = fill[hole]
    return np.clip(base, 0, 255).astype(np.uint8)


def aligned_median_composite(plate: np.ndarray | None, canvas_out: tuple[int, int],
                             canvas1: tuple[int, int], key: str,
                             cands: list[dict], *, args) -> np.ndarray:
    """ECC 对齐后的多帧中值合成（治「字体过糊/重影」的第四版）。

    v3 的「单一供帧」杜绝了混帧重影，但仍有两处系统性的发虚：
      ① 供帧被重采样两次（透视 warp + ECC warpAffine），每次线性插值都抹
         ~0.5px——细笔画只有 2~3px，经不起两道；
      ② 基底中值板由**未对齐**的帧累计而成，笔画被抹成糊团；供帧足印只盖得住
         核心 ±2px，糊边残留成晕。
    v4 把顺序反过来——**先对齐、再重建基底**：
      pass1  每帧 ECC 对准存储中值板（粗目标，只估仿射、不落图）
      →      用融合变换 M⁻¹·H 做**一次** INTER_CUBIC 重采样
      pass2  每帧再 ECC 对准 pass1 的对齐中值（准目标），仿射右乘累积
      →      再次融合单次重采样；基底 = 对齐帧的逐像素中值
    中值天然拒绝个别对齐失败的帧；静态内容被去噪；笔画边缘不再有晕。
    ECC 全部在 1× 画布上估（亚像素精度已够）；--out-scale 2 时仿射平移 ×2
    （S·A·S⁻¹，线性部分不变），用同一套融合变换直接在 2× 画布上单次重采样
    → 真正的 2× 多帧超分：多帧亚像素错位攒出来的额外细节。
    """
    h1, w1 = canvas1[1], canvas1[0]
    hs, ws = canvas_out[1], canvas_out[0]
    s = max(1, int(getattr(args, "out_scale", 1)))

    nb = max(2, int(getattr(args, "sharp_frames", 12)))
    idxs = np.linspace(0, len(cands) - 1, min(len(cands), nb)).astype(int)

    plate1 = None
    if plate is not None:
        plate1 = (cv2.resize(plate, (w1, h1), interpolation=cv2.INTER_AREA)
                  if plate.shape[:2] != (h1, w1) else plate)
    tgt1 = (cv2.cvtColor(plate1, cv2.COLOR_BGR2GRAY).astype(np.float32)
            if plate1 is not None else None)

    items: list[dict] = []
    for k in idxs:
        r = cands[int(k)]
        quad = r["quads"].get(key)
        if quad is None:
            continue
        v = r["vis"].get(key)
        valid1 = (cv2.resize(v.astype(np.uint8), (w1, h1),
                             interpolation=cv2.INTER_NEAREST) > 0
                  if v is not None else np.ones((h1, w1), bool))
        om = r["occ"].get(key)
        if om is not None:
            valid1 &= ~(cv2.resize(om.astype(np.uint8), (w1, h1),
                                   interpolation=cv2.INTER_NEAREST) > 0)
        if int(valid1.sum()) < 0.15 * w1 * h1:      # 几乎整帧被挡：不参与
            continue
        items.append({"frame": r["frame"],
                      "H1": board_homography(quad, canvas1),
                      "Hs": board_homography(quad, canvas_out),
                      "valid1": valid1})
    if not items:
        return (cv2.resize(plate, (ws, hs), interpolation=cv2.INTER_AREA)
                if plate is not None else np.zeros((hs, ws, 3), np.uint8))

    # pass1：对准存储中值板（粗目标）
    for it in items:
        col1 = cv2.warpPerspective(it["frame"], it["H1"], (w1, h1),
                                   flags=cv2.INTER_CUBIC)
        A = (_ecc_affine(tgt1, cv2.cvtColor(col1, cv2.COLOR_BGR2GRAY),
                         it["valid1"].astype(np.uint8) * 255)
             if tgt1 is not None else None)
        it["M"] = _h33(A) if A is not None else np.eye(3, dtype=np.float64)
        F1 = (np.linalg.inv(it["M"]) @ it["H1"]).astype(np.float32)
        it["colA"] = cv2.warpPerspective(it["frame"], F1, (w1, h1),
                                         flags=cv2.INTER_CUBIC)
    base1 = _nanmedian_build(items, "colA", "valid1", h1, w1, plate1)

    # pass2：对准 pass1 的对齐中值（准目标），仿射右乘累积
    tgt2 = cv2.cvtColor(base1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    for it in items:
        A2 = _ecc_affine(tgt2, cv2.cvtColor(it["colA"], cv2.COLOR_BGR2GRAY),
                         it["valid1"].astype(np.uint8) * 255)
        if A2 is not None:
            it["M"] = it["M"] @ _h33(A2)

    # 终轮：单次重采样（1× 原生或 S× 超分）+ 对齐中值
    if s == 1:
        for it in items:
            F = (np.linalg.inv(it["M"]) @ it["H1"]).astype(np.float32)
            it["colW"] = cv2.warpPerspective(it["frame"], F, (w1, h1),
                                             flags=cv2.INTER_CUBIC)
        return _nanmedian_build(items, "colW", "valid1", h1, w1, plate1)
    for it in items:
        Ms = it["M"].copy()
        Ms[:2, 2] *= s                       # S·A·S⁻¹：线性部分不变，平移 ×s
        F = (np.linalg.inv(Ms) @ it["Hs"]).astype(np.float32)
        it["colW"] = cv2.warpPerspective(it["frame"], F, (ws, hs),
                                         flags=cv2.INTER_CUBIC)
        it["validW"] = cv2.resize(it["valid1"].astype(np.uint8), (ws, hs),
                                  interpolation=cv2.INTER_NEAREST) > 0
    fill = (cv2.resize(plate, (ws, hs), interpolation=cv2.INTER_AREA)
            if plate is not None else None)
    return _nanmedian_build(items, "colW", "validW", hs, ws, fill)


# ═══════════════════════════════════════════════════════════════ 主流程
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="整板捕获原型（01 新目标）")
    ap.add_argument("video", type=Path)
    ap.add_argument("--outdir", type=Path, default=None)
    ap.add_argument("--start", type=float, default=0.0, help="从第几秒开始")
    ap.add_argument("--duration", type=float, default=0.0, help="处理多少秒（0=全片）")
    ap.add_argument("--fps", type=float, default=2.0, help="采样帧率")
    ap.add_argument("--max-boards", type=int, default=2,
                    help="最多跟踪几块板（取首帧里面积最大的几块）")
    ap.add_argument("--det-every", type=int, default=1,
                    help="每 N 个采样帧做一次 YOLOE 定位；间隔的帧用模板跟踪兜底")
    ap.add_argument("--det-min-area", type=float, default=0.01,
                    help="板面至少要占画面多大比例，才当一块板")
    ap.add_argument("--boot-frames", type=int, default=60,
                    help="引导：开头最多扫多少个采样帧来找到第一块板（不是固定 ROI）")
    ap.add_argument("--lost-close", type=int, default=8,
                    help="连续多少个采样帧既没检出、又跟丢了 → 认为这块板离场")
    ap.add_argument("--polarity", choices=["light", "dark"], default="light",
                    help="light=浅色字（粉笔/白板笔，默认）；dark=深色字")
    ap.add_argument("--person", choices=["off", "heuristic", "yoloe"], default="yoloe",
                    help="遮挡掩码来源；默认 YOLOE，避免启发式背景模型漏检静止/移动的人体")
    ap.add_argument("--yolo-every", type=float, default=2.0)
    ap.add_argument("--weights", default=None)
    # 算法参数（都进 boards.json 的 params）
    ap.add_argument("--canvas-width", type=int, default=480)
    ap.add_argument("--plate-width", type=int, default=0,
                    help="中值板的宽度；0 = 与 --out-width 相同（避免算完再放大导致糊）")
    ap.add_argument("--plate-window", type=float, default=8.0,
                    help="算中值板的回看秒数（结算窗口；人会被中值抹掉，字会留下）")
    ap.add_argument("--out-width", type=int, default=1600,
                    help="成品最大宽度；实际 ≤ min(它, 面板在原帧里的原生宽度)，"
                         "0 = 完全按原生宽度（不上采样，治整体糊）")
    ap.add_argument("--thr", type=float, default=18.0)
    ap.add_argument("--vote-frac", type=float, default=0.12)
    ap.add_argument("--vote-window", type=int, default=15)
    ap.add_argument("--quiet", type=float, default=4.0)
    ap.add_argument("--erase-refractory", type=float, default=30.0,
                    help="擦板翻页后忽略残留变化的时长，合并短间隔重复候选")
    ap.add_argument("--calib-obs", type=int, default=20,
                    help="用开头多少个观测标定活动量噪声地板（板在滑时噪声很大，"
                         "硬编码阈值必然失效）")
    ap.add_argument("--add-hi", type=float, default=0.0015)
    ap.add_argument("--add-lo", type=float, default=0.0004)
    ap.add_argument("--start-confirm-hits", type=int, default=2,
                    help="开页前短窗口内需要几次落笔信号（抑制单帧差分噪声）")
    ap.add_argument("--start-confirm-window", type=float, default=1.2,
                    help="开页确认窗口秒数")
    ap.add_argument("--illum-motion-threshold", type=float, default=4.0,
                    help="全板亮度偏移达到该灰度级时冻结落笔/擦板/结案判定")
    ap.add_argument("--vis-min", type=float, default=0.6)
    ap.add_argument("--wipe-min-abs", type=float, default=0.03,
                    help="当前帧移除墨迹的绝对下限，占整块板面积的比例")
    ap.add_argument("--erase-writing-min-window-rm", type=float, default=0.03,
                    help="WRITING 状态下触发擦板所需的窗口移除量")
    ap.add_argument("--erase-writing-min-peak", type=float, default=0.006,
                    help="WRITING 状态下触发擦板所需的单次移除峰值")
    ap.add_argument("--erase-writing-min-cell-support", type=int, default=6,
                    help="WRITING 状态的移除量至少分布在多少个网格，过滤局部书写差分")
    ap.add_argument("--erase-writing-cell-min-rm", type=float, default=0.004,
                    help="单个网格在擦板窗口内达到多少移除量才计为有效支持")
    ap.add_argument("--erase-stable-max-cell-share", type=float, default=0.34,
                    help="稳定擦板判据中单个网格占总移除量的最大比例")
    ap.add_argument("--erase-writing-min-rm-add-ratio", type=float, default=3.0,
                    help="WRITING 状态下擦板所需的最低窗口移除/新增比")
    ap.add_argument("--wipe-window-s", type=float, default=5.0,
                    help="短时当前移除量累计窗口；兼容投票窗造成的 rm 间断")
    ap.add_argument("--wipe-confirm-s", type=float, default=0.75,
                    help="窗口内移除证据达到门槛后，持续确认时间（秒）")
    ap.add_argument("--wipe-min-hits", type=int, default=3,
                    help="擦板窗口内至少多少次强移除命中")
    ap.add_argument("--wipe-min-peak", type=float, default=0.008,
                    help="擦板窗口内强移除峰值下限")
    ap.add_argument("--wipe-min-span-s", type=float, default=0.75,
                    help="强移除命中至少跨越的时间（秒）")
    ap.add_argument("--erase-stable-min-peak", type=float, default=0.045,
                    help="普通稳定擦板事件要求的单帧峰值下限；独立于重捕获与弱擦除通道")
    ap.add_argument("--erase-occlusion-threshold", type=float, default=0.08,
                    help="明显遮挡比例达到该值时启动擦板判定保护（0 关闭）；" 
                         "低比例遮挡像素已由可见掩膜逐像素排除")
    ap.add_argument("--erase-occlusion-hold", type=float, default=3.0,
                    help="检测到局部遮挡后暂停累计擦除证据的秒数")
    ap.add_argument("--erase-add-reset-cell-ratio", type=float, default=1.3,
                    help="写作中的新增信号若在单个网格超过落笔阈值的此倍数，且此前已有擦除候选，则丢弃旧擦除投票")
    ap.add_argument("--erase-add-reset-max-overlap", type=float, default=0.75,
                    help="新增与已有移除证据在网格上的重叠比例低于此值时，才清除旧擦除投票")
    ap.add_argument("--erase-add-reset-strong-ratio", type=float, default=3.0,
                    help="强新增率达到落笔阈值此倍数时，可忽略空间重叠限制并清除旧擦除投票")
    ap.add_argument("--erase-max-rm-add-ratio", type=float, default=5.0,
                    help="5 秒窗口内移除/新增比高于此值时，视为混合书写变化而不判擦板")
    ap.add_argument("--erase-min-rm-add-ratio", type=float, default=1.4,
                    help="擦板确认帧的移除/新增比低于此值时不触发翻页；保留候选以容忍墨迹掩码延迟")
    ap.add_argument("--erase-reacquire-min-window-rm", type=float, default=0.105,
                    help="重新配准保护期内接受擦板的最小 5 秒移除量；仍需满足分布、命中数和持续时间条件")
    ap.add_argument("--erase-reacquire-min-peak", type=float, default=0.023,
                    help="重新配准擦除通道要求的单次最小移除峰值，用于过滤细碎像素漂移")
    ap.add_argument("--erase-reacquire-min-cell-support", type=int, default=7,
                    help="重新配准保护期内，移除量至少分布在多少个网格才允许翻页")
    ap.add_argument("--erase-reacquire-max-cell-share", type=float, default=0.35,
                    help="重新配准保护期内单个网格所占移除量的最大比例，限制局部错配")
    ap.add_argument("--erase-reacquire-max-window-rm", type=float, default=0.20,
                    help="对齐保护期内允许的最大窗口移除量，过滤过大的整体错位")
    ap.add_argument("--erase-reacquire-max-peak", type=float, default=0.13,
                    help="对齐保护期内允许的最大单帧移除峰值")
    ap.add_argument("--erase-reacquire-rebind-max-window-rm", type=float,
                    default=0.14,
                    help="边缘重绑定保护期允许的最大窗口移除量")
    ap.add_argument("--erase-reacquire-rebind-max-peak", type=float,
                    default=0.06,
                    help="边缘重绑定保护期允许的最大单帧移除峰值")
    ap.add_argument("--erase-reacquire-fast-min-window-rm", type=float,
                    default=0.055,
                    help="强空间分布擦除证据可快速确认的最小窗口移除量")
    ap.add_argument("--erase-reacquire-fast-min-hits", type=int, default=2,
                    help="强空间分布擦除证据快速确认所需的移除观测数")
    ap.add_argument("--erase-reacquire-fast-min-span-s", type=float,
                    default=0.4,
                    help="快速确认所需的移除观测最短跨度")
    ap.add_argument("--erase-reacquire-fast-min-cell-support", type=int,
                    default=8,
                    help="非书写状态快速确认所需的最少移除网格数")
    ap.add_argument("--erase-reacquire-fast-max-peak", type=float,
                    default=0.06,
                    help="非书写状态快速确认允许的最大单帧移除峰值")
    ap.add_argument("--erase-reacquire-fast-rebind-min-window-rm", type=float,
                    default=0.08,
                    help="边缘重绑定后快速确认的窗口移除量下限")
    ap.add_argument("--erase-reacquire-fast-rebind-min-peak", type=float,
                    default=0.03,
                    help="边缘重绑定后快速确认的单帧移除峰值下限")
    ap.add_argument("--erase-reacquire-fast-rebind-max-peak", type=float,
                    default=0.05,
                    help="边缘重绑定后快速确认的单帧移除峰值上限")
    ap.add_argument("--erase-reacquire-fast-rebind-min-ratio", type=float,
                    default=0.8,
                    help="边缘重绑定后快速确认的移除/新增率下限")
    ap.add_argument("--erase-reacquire-fast-idle-min-ink", type=float,
                    default=0.12,
                    help="非书写、非重绑定状态快速确认要求的最低当前墨迹比例")
    ap.add_argument("--erase-reacquire-idle-min-peak", type=float,
                    default=0.08,
                    help="非书写、非重绑定状态的常规重捕获路径要求的最小单帧移除峰值")
    ap.add_argument("--erase-reacquire-fast-writing-max-window-rm", type=float,
                    default=0.075,
                    help="仍在书写时快速擦除通道允许的窗口移除量上限")
    ap.add_argument("--erase-reacquire-fast-writing-max-peak", type=float,
                    default=0.04,
                    help="仍在书写时快速擦除通道允许的单帧移除峰值上限")
    ap.add_argument("--erase-reacquire-fast-writing-max-cell-share", type=float,
                    default=0.30,
                    help="仍在书写时快速擦除通道允许的最大单网格移除占比")
    ap.add_argument("--erase-reacquire-fast-writing-min-ratio", type=float,
                    default=1.4,
                    help="仍在书写时快速擦除通道通常要求的移除/新增率下限")
    ap.add_argument("--erase-reacquire-fast-writing-min-ink", type=float,
                    default=0.14,
                    help="仍在书写时允许低移除/新增率通过的最低当前墨迹比例")
    ap.add_argument("--erase-reacquire-fast-writing-min-current-rm", type=float,
                    default=0.005,
                    help="书写中快速擦除通道要求确认帧的最低当前移除率")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-window-rm", type=float,
                    default=0.065,
                    help="书写中较弱擦除补充通道的窗口移除量下限")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-peak", type=float,
                    default=0.012,
                    help="书写中较弱擦除补充通道的单帧移除峰值下限")
    ap.add_argument("--erase-reacquire-fast-writing-weak-max-peak", type=float,
                    default=0.020,
                    help="书写中较弱擦除补充通道的单帧移除峰值上限")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-ratio", type=float,
                    default=1.3,
                    help="书写中较弱擦除补充通道的移除/新增率下限")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-cell-support", type=int,
                    default=5,
                    help="书写中较弱擦除补充通道要求的最少网格数")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-cell-share", type=float,
                    default=0.38,
                    help="书写中较弱擦除补充通道要求的最小单网格占比")
    ap.add_argument("--erase-reacquire-fast-writing-weak-max-cell-share", type=float,
                    default=0.50,
                    help="书写中较弱擦除补充通道允许的最大单网格占比")
    ap.add_argument("--erase-reacquire-fast-writing-weak-min-ink", type=float,
                    default=0.13,
                    help="书写中较弱擦除补充通道要求的当前墨迹比例")
    ap.add_argument("--erase-reacquire-fast-writing-broad-min-window-rm", type=float,
                    default=0.10,
                    help="书写中分布广泛的擦除补充通道窗口移除量下限")
    ap.add_argument("--erase-reacquire-fast-writing-broad-min-peak", type=float,
                    default=0.03,
                    help="书写中分布广泛的擦除补充通道单帧峰值下限")
    ap.add_argument("--erase-reacquire-fast-writing-broad-max-peak", type=float,
                    default=0.04,
                    help="书写中分布广泛的擦除补充通道单帧峰值上限")
    ap.add_argument("--erase-reacquire-fast-writing-broad-min-ratio", type=float,
                    default=1.2,
                    help="书写中分布广泛的擦除补充通道移除/新增率下限")
    ap.add_argument("--erase-reacquire-fast-writing-broad-max-ratio", type=float,
                    default=2.0,
                    help="书写中分布广泛的擦除补充通道移除/新增率上限")
    ap.add_argument("--erase-reacquire-fast-writing-broad-min-cell-support", type=int,
                    default=4,
                    help="书写中分布广泛的擦除补充通道要求的最少网格数")
    ap.add_argument("--erase-reacquire-fast-writing-broad-max-cell-share", type=float,
                    default=0.45,
                    help="书写中分布广泛的擦除补充通道允许的最大单网格占比")
    ap.add_argument("--erase-reacquire-fast-writing-broad-min-ink", type=float,
                    default=0.17,
                    help="书写中分布广泛的擦除补充通道要求的当前墨迹比例")
    ap.add_argument("--erase-reacquire-fast-writing-max-ratio", type=float,
                    default=2.0,
                    help="仍在书写时快速擦除通道允许的最大移除/新增率")
    ap.add_argument("--erase-reacquire-fast-min-ratio", type=float, default=0.5,
                    help="快速确认所需的窗口移除/新增比下限")
    ap.add_argument("--erase-reacquire-fast-max-ratio", type=float, default=8.0,
                    help="快速确认所需的窗口移除/新增比上限")
    ap.add_argument("--erase-reacquire-max-rm-add-ratio", type=float, default=2.8,
                    help="重新配准保护期内移除/新增率的最大比值")
    ap.add_argument("--erase-reacquire-writing-max-rm-add-ratio", type=float,
                    default=1.6,
                    help="重新配准保护期且仍在书写时，移除/新增率的严格上限")
    ap.add_argument("--erase-partial-min-peak", type=float, default=0.006,
                    help="较弱擦除后紧接新书写时，部分擦除候选允许的单帧峰值下限")
    ap.add_argument("--erase-partial-min-window-rm", type=float, default=0.03,
                    help="部分擦除候选自己的窗口移除量下限，与普通擦除阈值分开")
    ap.add_argument("--erase-partial-min-cell-support", type=int, default=3,
                    help="弱擦除后紧接新书写路径要求移除量至少覆盖的网格数")
    ap.add_argument("--erase-partial-max-cell-share", type=float, default=0.6,
                    help="弱擦除路径允许的单网格最大移除占比")
    ap.add_argument("--erase-partial-max-window-rm", type=float, default=0.043,
                    help="弱擦除路径允许的窗口移除量上限")
    ap.add_argument("--erase-partial-min-ink", type=float, default=0.15,
                    help="弱擦除候选要求的当前墨迹比例下限")
    ap.add_argument("--erase-partial-max-illum-delta", type=float, default=6.0,
                    help="部分擦除通道允许的最大亮度偏移")
    ap.add_argument("--erase-partial-max-rm-add-ratio", type=float, default=3.0,
                    help="弱擦除候选允许的最大窗口移除/新增比")
    ap.add_argument("--erase-max-window-rm", type=float, default=0.12,
                    help="5 秒窗口内移除总量超过此值时，视为突变/配准误差而不判擦板")
    ap.add_argument("--erase-rebind-add-spike", type=float, default=0.0225,
                    help="重配准后触发擦除保护的新增率突刺阈值")
    ap.add_argument("--erase-rebind-settle-s", type=float, default=3.0,
                    help="重配准差分活动停止后，恢复擦除判定前需稳定的秒数")
    ap.add_argument("--page-reopen-s", type=float, default=300.0,
                    help="闭页多少秒内允许按内容匹配续回；默认 300 秒，<=0 表示不限时")
    ap.add_argument("--page-state-gap", type=int, default=2,
                    help="续回同一页最多跨过多少个板页状态；默认 2，防止旧页残留误并")
    ap.add_argument("--page-merge-iou", type=float, default=0.55,
                    help="续页判定的模糊 IoU 门槛（两侧膨胀 5px 后的交并比）。"
                         "离线标定：真重复 0.61/0.72、不同真页 0.46、残影 0.37/0.40")
    ap.add_argument("--page-confirm-s", type=float, default=60.0,
                    help="开页后多少秒内每次 settle 都重做续页判定（滑板把内容慢慢"
                         "送回来，首次 settle 的掩码往往不完整）；超时后页已定形")
    ap.add_argument("--page-cross-cover", type=float, default=0.75,
                    help="跨面板（移黑板）合并门槛：旧页墨迹被新页墨迹覆盖的比例"
                         "（多尺度 0.6~1.6× 归一后取最高）。标定：真·移黑板 0.79，"
                         "同板不同 era 0.69，跨物理板稠密页 0.64——所有判据里最紧")
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--pick-back", type=float, default=2.0, help="选帧窗口往前多少秒")
    ap.add_argument("--tighten", dest="tighten", action="store_true", default=False,
                    help="成品落盘前再按颜色裁一次边（**默认关**）。外框现在在"
                         "**切分时**就按实测边界削掉了（boardloc.trim_frame），"
                         "这里再裁一次只会把内容切掉；留它是给「切分失败、整块出图」兜底")
    ap.add_argument("--no-tighten", dest="tighten", action="store_false",
                    help="（默认就是这样）显式关掉成品阶段的二次裁边")
    ap.add_argument("--occ-off", action="store_true",
                    help="关掉启发式遮挡（大块实心差异区=人/幕布/另一块板）")
    ap.add_argument("--transient-thr", type=float, default=50.0,
                    help="选中帧与中值板差多少算「瞬时物体」（手/胳膊）→ 换成中值板"
                         "（仅 --no-sharp-composite 的旧合成路径用）")
    ap.add_argument("--final-wait", type=float, default=10.0,
                    help="settle 后的定稿宽限秒数：期间继续等更完整/更清晰的帧，"
                         "到时、或出现新落笔/擦板/离场才重合成定稿（0=立即定稿）")
    ap.add_argument("--min-coverage", type=float, default=0.5,
                    help="定稿时「墨迹像素中至少被看清过一帧」的最低比例；"
                         "低于它 → keep=false，drop_reason=incomplete")
    ap.add_argument("--plate-vis-min", type=float, default=0.45,
                    help="板面可见率达到多少才把帧放进中值板缓冲（低于 --vis-min；"
                         "遮挡像素入队时逐像素剔除，半挡的帧也能贡献看得到的部分）")
    ap.add_argument("--repair-sample-interval", type=float, default=1.5,
                    help="页面活动期间定时保存一张候选图，用于跨帧补人形/遮挡区域")
    ap.add_argument("--repair-sample-limit", type=int, default=12,
                    help="每页最多保留多少张定时修复候选图")
    ap.add_argument("--sharpen", type=float, default=0.0,
                    help="落盘前的 USM 锐化强度（0=关；建议 0.4~0.6）")
    ap.add_argument("--sharp-frames", type=int, default=12,
                    help="对齐/合成最多取结算窗口里的多少个候选帧")
    ap.add_argument("--out-scale", type=int, default=1, choices=[1, 2],
                    help="成品相对面板原生宽度的倍数：2 = 用多帧亚像素错位做 2× 多帧"
                         "超分（像素多于原生；ECC 仍在 1× 估计，只放大最终重采样）；"
                         "1 = 原生 1:1")
    ap.add_argument("--no-sharp-composite", dest="sharp_composite",
                    action="store_false", default=True,
                    help="关掉「笔画逐像素取最清晰帧」合成，退回 单帧+中值板 的旧办法")
    ap.add_argument("--panels", default=None, metavar="RxC",
                    help="人工指定每块板的面板布局（如 2x2）；不给就自动找缝")
    ap.add_argument("--split-retry", type=float, default=30.0,
                    help="热身期里隔多久再试一次切分（缝要等板面写起来才看得见）")
    ap.add_argument("--split-warmup", type=float, default=25.0,
                    help="先按整块板累积多少秒，再用中值板+严格笔画掩码做面板切分"
                         "（首帧原图上切分不可靠：横缝检测会把板框当缝）")
    ap.add_argument("--panels-force", action="store_true",
                    help="--panels 给的行列数即使没检测到缝也强行几何均分"
                         "（会让一块完整面板被切成两半，慎用）")
    ap.add_argument("--no-panels", action="store_true",
                    help="关掉面板切分（只出整块板的图）")
    ap.add_argument("--min-panel-frac", type=float, default=0.06,
                    help="面板至少占板面多大比例才算一块面板")
    ap.add_argument("--keep-empty", action="store_true",
                    help="连空板（细笔画 < --min-ink）的图也落盘；默认不落盘，只在 JSON 里记一笔")
    ap.add_argument("--min-ink", type=float, default=0.015,
                    help="结案时**细笔画**占比低于它 → 判为空板，keep=false（粗块如露出的白边/垂着的笔不算）")
    ap.add_argument("--max-occ", type=float, default=0.5,
                    help="结案时被遮挡比例高于它 → 判为看不清，keep=false")
    ap.add_argument("--no-diag", action="store_true")
    ap.add_argument("--slow-wipe", action=argparse.BooleanOptionalAction, default=True,
                    help="按本页墨迹相对近期峰值的持续下降判「边讲边擦」（见 events.slow_wipe）；"
                         "data/2 整课命中 3→5，误报交给收尾去重")
    ap.add_argument("--erased-wipe", action=argparse.BooleanOptionalAction, default=True,
                    help="按「最近被擦掉的已成形墨迹占本页比例」判擦板（accum.erased_frac，"
                         "边擦边写时慢擦看不出来）；data/2 整课按板命中 3→9（按柜 11/12），"
                         "多切的页见 采集优化记录")
    ap.add_argument("--no-page-dedup", dest="page_dedup", action="store_false",
                    help="不做收尾的相邻页去重（page_dedup.py）")
    ap.add_argument("--obs-trace", type=Path, default=None,
                    help="诊断：每块板每次观测（add/rm/ink/held/vis/事件）写成 JSONL，"
                         "调擦板判定时用（整课约 60 MB）")
    ap.add_argument("--no-post-analysis", dest="post_analysis", action="store_false",
                    help="跳过收尾的轨迹重绘与换位检测（纯诊断，2 小时视频约 6 分钟；"
                         "不影响 boards/ 与 boards.json）")
    ap.add_argument("--edge-gap-s", type=float, default=2.0,
                    help="板边轨迹允许插值的最大缺口；超过后该板框视为不完整")
    ap.add_argument("--edge-tracks", type=str, default=None,
                    help="复用已完成的全片板边轨迹，用于短片段回归诊断")
    ap.add_argument("--device", type=str, default=None,
                    help="YOLOE 推理设备（cuda / cpu）；默认有 CUDA 就用 GPU")
    ap.add_argument("--edge-min-height-frac", type=float, default=0.58,
                    help="完整板框的最小可见高度占期望板高的比例；滑动板只露出一截时仍可参与")
    ap.add_argument("--edge-search-pad-px", type=int, default=48,
                    help="在柜体检测框下方额外搜索板底边的像素数")
    ap.add_argument("--edge-confirm-s", type=float, default=5.0,
                    help="新边缘框组合持续多久才用于实体板关联；过滤短暂过渡框")
    ap.add_argument("--edge-confirm-geometry-px", type=float, default=18.0,
                    help="确认期间允许同一完整框的上下边缘各移动多少像素；边缘编号变化不重计时")
    ap.add_argument("--edge-motion-threshold-px", type=float, default=8.0,
                    help="板框至少移动多少像素才视为真实运动，过滤边缘定位抖动")
    ap.add_argument("--edge-motion-hold-s", type=float, default=4.0,
                    help="普通板框移动后继续冻结活动判定的秒数")
    ap.add_argument("--edge-swap-motion-hold-s", type=float, default=4.0,
                    help="板框移动超过半块板高度（换位）后的冻结秒数")
    ap.add_argument("--edge-reacquire-guard-s", type=float, default=10.0,
                    help="移动后内容重新匹配成功时，额外抑制落笔判定的稳定保护秒数")
    ap.add_argument("--edge-erase-reacquire-guard-s", type=float, default=12.0,
                    help="内容重新配准成功后，额外冻结擦除检测的秒数")
    ap.add_argument("--edge-rebase-timeout-s", type=float, default=6.0,
                    help="旧新画面连续配准失败多久后允许以稳定画面重建基准")
    ap.add_argument("--edge-rebase-stable-s", type=float, default=2.0,
                    help="重建基准前板框须连续静止的秒数")
    ap.add_argument("--edge-rebase-vis-min", type=float, default=0.8,
                    help="重建基准时板面至少要有多少比例可见")
    ap.add_argument("--edge-rebase-min-ink", type=float, default=0.005,
                    help="重建基准帧已有细笔画达到该比例才建立已有内容页")
    ap.add_argument("--vis-reveal-guard-s", type=float, default=1.2,
                    help="遮挡掩码大面积解除后抑制假落笔的秒数")
    ap.add_argument("--identity-min-inliers", type=int, default=12,
                    help="换位时确认同一实体板所需的粉笔特征内点数")
    ap.add_argument("--identity-min-margin", type=int, default=8,
                    help="换位匹配与另一种对应关系至少相差的内点数")
    ap.add_argument("--identity-ref-s", type=float, default=5.0,
                    help="实体板身份参照帧的更新间隔（秒）")
    ap.add_argument("--identity-single-wait-s", type=float, default=10.0,
                    help="仅一块完整板可见时，等候另一块板出现后再允许位置兜底关联")
    ap.add_argument("--identity-retry-s", type=float, default=0.5,
                    help="完整框身份暂未确认时，隔多少秒重新尝试内容匹配")
    ap.add_argument("--profile", action="store_true",
                    help="统计各阶段耗时（YOLOE 定位 / 板本地+累积 / 中值缓冲 / 诊断）")
    args = ap.parse_args(argv)

    video = args.video.resolve()
    outdir = (args.outdir or (ROOT / "data" / f"new_{video.stem}")).resolve()
    (outdir / "boards").mkdir(parents=True, exist_ok=True)
    (outdir / "boards_diag").mkdir(parents=True, exist_ok=True)
    logpath = outdir / "run.log"
    review_dir = outdir / "boards_review"
    review_candidates = []

    def preserve_review_candidate(stem: str, reason: str, **details) -> list[str]:
        """归档被筛掉的页图，供人工复核，避免判重/质量规则造成不可逆丢图。"""
        files = sorted((outdir / "boards").glob(f"{stem}*.png"))
        if not files:
            return []
        review_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{stem}__{reason}"
        copied = []
        for src in files:
            dst = review_dir / f"{prefix}{src.name[len(stem):]}"
            shutil.copy2(src, dst)
            copied.append(str(dst.relative_to(outdir)))
        if not any(x.get("stem") == stem and x.get("reason") == reason
                   for x in review_candidates):
            review_candidates.append({"stem": stem, "reason": reason,
                                      "files": copied, **details})
        return copied

    log(f"整板捕获原型：{video.name} → {outdir}", logpath)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        log(f"❌ 打不开视频 {video}", logpath)
        return 2
    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(native_fps) or native_fps <= 0:
        cap.release()
        log(f"❌ 视频帧率无效，无法计算时间轴：{video} (fps={native_fps})", logpath)
        return 2
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(native_fps / max(args.fps, 0.1))))
    f0 = int(args.start * native_fps)
    # 某些容器/流无法报告总帧数（CAP_PROP_FRAME_COUNT=0）。全片模式下
    # 不能因此把处理长度算成 0；主循环会在读到 EOF 时自然结束。
    n_proc = (int(args.duration * native_fps) if args.duration > 0 else
              max(0, n_total - f0))
    unknown_length = args.duration <= 0 and n_total <= 0
    length_note = "未知（读到 EOF）" if unknown_length else f"{n_proc} 帧"
    log(f"视频 {W}×{H} @{native_fps:.2f}fps，共 {n_total or '未知'} 帧；"
        f"每 {stride} 帧取 1（≈{native_fps/stride:.2f} fps），处理 {length_note}", logpath)

    # 先跑板面边缘检测，捕获期间只处理由两条有效横边和柜体两侧
    # 构成的完整板框。没有边缘证据时必须停住该板，不能退回柜体大框。
    cut_dir = outdir / "board_cut"
    cut_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = cut_dir / "tracks.json"
    cut_script = HERE / "board_cut" / "cut_surface.py"
    cut_cmd = [sys.executable, str(cut_script), "--video", str(video),
               "--outdir", str(cut_dir), "--start", str(args.start),
               "--edge-search-pad-px", str(args.edge_search_pad_px)]
    if args.device:
        cut_cmd += ["--device", str(args.device)]
    if args.no_diag:
        cut_cmd += ["--no-plot"]
    if args.duration > 0:
        cut_cmd += ["--limit", str(args.start + args.duration)]
    cap.release()
    try:
        if args.edge_tracks is None:
            log("▶ 预扫描滑动板边缘；不完整板框将被冻结", logpath)
            subprocess.run(cut_cmd, cwd=ROOT, check=True)
        else:
            source_tracks = Path(args.edge_tracks).resolve()
            if source_tracks != tracks_path:
                shutil.copy2(source_tracks, tracks_path)
            log(f"▶ 复用板边轨迹 {source_tracks}；不完整板框将被冻结", logpath)
        edge_gate = EdgeGate(tracks_path, max_gap_s=args.edge_gap_s,
                             min_height_frac=args.edge_min_height_frac)
    except (subprocess.CalledProcessError, OSError, ValueError, KeyError) as e:
        log(f"❌ 板边预扫描失败，无法安全判断完整框：{e}", logpath)
        return 2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        log(f"❌ 板边预扫描后无法重新打开视频 {video}", logpath)
        return 2

    # ── B 板面定位：**逐帧定位，禁止固定 ROI**（板是滑动的，位置不是常量）──
    # 引导：首帧可能恰好检不到（老师挡住/运动模糊/画面里还没有板），
    # 于是沿采样步长往后扫几帧，用**第一帧真正检出板**的作为起点。
    # ⚠️ 这不是固定 ROI —— 找到之后仍然每帧重新定位。
    det = load_detector(args.weights, device=args.device)
    seed: list[np.ndarray] = []
    boot_idx, boot_t = f0, args.start
    cap0 = cv2.VideoCapture(str(video))
    cap0.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for k in range(args.boot_frames):
        if not cap0.grab():
            break
        if k % stride:
            continue
        ok0, frame0 = cap0.retrieve()
        if not ok0:
            break
        qs = detect_board_quads(frame0, det, min_area_frac=args.det_min_area)
        valid_qs = []
        seen_cabinets = set()
        for q in qs:
            cabinet = edge_gate.cabinet_for(q)
            # 即使启动时板框不完整，也保留柜体跟踪锚点；只有边缘框完整后
            # 才创建板状态并处理图像，这样后续重新露出时可以恢复工作。
            if cabinet and cabinet not in seen_cabinets:
                valid_qs.append(q)
                seen_cabinets.add(cabinet)
        if valid_qs:
            seed = valid_qs[: args.max_boards]
            boot_idx = f0 + k
            boot_t = boot_idx / native_fps
            break
    cap0.release()
    if not seed:
        log(f"❌ 开头 {args.boot_frames} 帧内都没检出板面（逐帧定位，不做固定 ROI）；"
            f"换个 --start 或调 --det-min-area 再试", logpath)
        return 2
    f0 = boot_idx                      # 从真正找到板的那一帧开始
    log(f"[定位] 逐帧 YOLOE；第 {boot_t:.1f}s 帧检出 {len(seed)} 个柜体跟踪锚点，"
        f"四边形 {[np.round(q, 1).tolist() for q in seed]}", logpath)

    # ⚠️ 主循环的取帧句柄必须定位到 f0：cap 是独立于 cap0 打开的，一直从第 0 帧
    #    开始 grab，而 idx 从 f0 起算 → 打过 --start 的所有运行，实际处理的都是
    #    「视频开头」的画面，只是时间标签被平移了 start 秒（实测 --start 1700 时
    #    处理的是 0~8s 的画面，板自然"检不到"、8 帧后被误判离场）。
    #    --start 0 时两者重合，所以这个 bug 一直没暴露。
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    def _mk_state():
        return BoardState(slow_wipe_enable=args.slow_wipe,
                          erased_wipe_enable=args.erased_wipe,
                          quiet=args.quiet, add_hi=args.add_hi, add_lo=args.add_lo,
                          vis_min=args.vis_min, wipe_min_abs=args.wipe_min_abs,
                          erase_writing_min_window_rm=args.erase_writing_min_window_rm,
                          erase_writing_min_peak=args.erase_writing_min_peak,
                          erase_writing_min_cell_support=(
                              args.erase_writing_min_cell_support),
                          erase_writing_cell_min_rm=(
                              args.erase_writing_cell_min_rm),
                          erase_stable_max_cell_share=(
                              args.erase_stable_max_cell_share),
                          erase_writing_min_rm_add_ratio=(
                              args.erase_writing_min_rm_add_ratio),
                          wipe_window_s=args.wipe_window_s,
                          wipe_confirm_s=args.wipe_confirm_s,
                          wipe_min_hits=args.wipe_min_hits,
                          wipe_min_peak=args.wipe_min_peak,
                          erase_stable_min_peak=args.erase_stable_min_peak,
                          wipe_min_span_s=args.wipe_min_span_s,
                          cooldown=args.cooldown,
                          erase_refractory=args.erase_refractory,
                          calib_obs=args.calib_obs,
                          start_confirm_hits=args.start_confirm_hits,
                          start_confirm_window=args.start_confirm_window,
                          illum_motion_threshold=args.illum_motion_threshold,
                          erase_occlusion_threshold=args.erase_occlusion_threshold,
                          erase_occlusion_hold=args.erase_occlusion_hold,
                          erase_add_reset_cell_ratio=args.erase_add_reset_cell_ratio,
                          erase_add_reset_max_overlap=args.erase_add_reset_max_overlap,
                          erase_add_reset_strong_ratio=args.erase_add_reset_strong_ratio,
                          erase_max_rm_add_ratio=args.erase_max_rm_add_ratio,
                          erase_min_rm_add_ratio=args.erase_min_rm_add_ratio,
                          erase_max_window_rm=args.erase_max_window_rm,
                          erase_rebind_add_spike=args.erase_rebind_add_spike,
                          erase_rebind_settle_s=args.erase_rebind_settle_s,
                          erase_reacquire_min_window_rm=(
                              args.erase_reacquire_min_window_rm),
                          erase_reacquire_min_peak=(
                              args.erase_reacquire_min_peak),
                          erase_reacquire_min_cell_support=(
                              args.erase_reacquire_min_cell_support),
                          erase_reacquire_max_cell_share=(
                              args.erase_reacquire_max_cell_share),
                          erase_reacquire_max_window_rm=(
                              args.erase_reacquire_max_window_rm),
                          erase_reacquire_max_peak=(
                              args.erase_reacquire_max_peak),
                          erase_reacquire_rebind_max_window_rm=(
                              args.erase_reacquire_rebind_max_window_rm),
                          erase_reacquire_rebind_max_peak=(
                              args.erase_reacquire_rebind_max_peak),
                          erase_reacquire_fast_min_window_rm=(
                              args.erase_reacquire_fast_min_window_rm),
                          erase_reacquire_fast_min_hits=(
                              args.erase_reacquire_fast_min_hits),
                          erase_reacquire_fast_min_span_s=(
                              args.erase_reacquire_fast_min_span_s),
                          erase_reacquire_fast_min_cell_support=(
                              args.erase_reacquire_fast_min_cell_support),
                          erase_reacquire_fast_max_peak=(
                              args.erase_reacquire_fast_max_peak),
                          erase_reacquire_fast_rebind_min_window_rm=(
                              args.erase_reacquire_fast_rebind_min_window_rm),
                          erase_reacquire_fast_rebind_min_peak=(
                              args.erase_reacquire_fast_rebind_min_peak),
                          erase_reacquire_fast_rebind_max_peak=(
                              args.erase_reacquire_fast_rebind_max_peak),
                          erase_reacquire_fast_rebind_min_ratio=(
                              args.erase_reacquire_fast_rebind_min_ratio),
                          erase_reacquire_fast_idle_min_ink=(
                              args.erase_reacquire_fast_idle_min_ink),
                          erase_reacquire_idle_min_peak=(
                              args.erase_reacquire_idle_min_peak),
                          erase_reacquire_fast_writing_max_window_rm=(
                              args.erase_reacquire_fast_writing_max_window_rm),
                          erase_reacquire_fast_writing_max_peak=(
                              args.erase_reacquire_fast_writing_max_peak),
                          erase_reacquire_fast_writing_max_cell_share=(
                              args.erase_reacquire_fast_writing_max_cell_share),
                          erase_reacquire_fast_writing_min_ratio=(
                              args.erase_reacquire_fast_writing_min_ratio),
                          erase_reacquire_fast_writing_min_ink=(
                              args.erase_reacquire_fast_writing_min_ink),
                          erase_reacquire_fast_writing_min_current_rm=(
                              args.erase_reacquire_fast_writing_min_current_rm),
                          erase_reacquire_fast_writing_weak_min_window_rm=(
                              args.erase_reacquire_fast_writing_weak_min_window_rm),
                          erase_reacquire_fast_writing_weak_min_peak=(
                              args.erase_reacquire_fast_writing_weak_min_peak),
                          erase_reacquire_fast_writing_weak_max_peak=(
                              args.erase_reacquire_fast_writing_weak_max_peak),
                          erase_reacquire_fast_writing_weak_min_ratio=(
                              args.erase_reacquire_fast_writing_weak_min_ratio),
                          erase_reacquire_fast_writing_weak_min_cell_support=(
                              args.erase_reacquire_fast_writing_weak_min_cell_support),
                          erase_reacquire_fast_writing_weak_min_cell_share=(
                              args.erase_reacquire_fast_writing_weak_min_cell_share),
                          erase_reacquire_fast_writing_weak_max_cell_share=(
                              args.erase_reacquire_fast_writing_weak_max_cell_share),
                          erase_reacquire_fast_writing_weak_min_ink=(
                              args.erase_reacquire_fast_writing_weak_min_ink),
                          erase_reacquire_fast_writing_broad_min_window_rm=(
                              args.erase_reacquire_fast_writing_broad_min_window_rm),
                          erase_reacquire_fast_writing_broad_min_peak=(
                              args.erase_reacquire_fast_writing_broad_min_peak),
                          erase_reacquire_fast_writing_broad_max_peak=(
                              args.erase_reacquire_fast_writing_broad_max_peak),
                          erase_reacquire_fast_writing_broad_min_ratio=(
                              args.erase_reacquire_fast_writing_broad_min_ratio),
                          erase_reacquire_fast_writing_broad_max_ratio=(
                              args.erase_reacquire_fast_writing_broad_max_ratio),
                          erase_reacquire_fast_writing_broad_min_cell_support=(
                              args.erase_reacquire_fast_writing_broad_min_cell_support),
                          erase_reacquire_fast_writing_broad_max_cell_share=(
                              args.erase_reacquire_fast_writing_broad_max_cell_share),
                          erase_reacquire_fast_writing_broad_min_ink=(
                              args.erase_reacquire_fast_writing_broad_min_ink),
                          erase_reacquire_fast_writing_max_ratio=(
                              args.erase_reacquire_fast_writing_max_ratio),
                          erase_reacquire_fast_min_ratio=(
                              args.erase_reacquire_fast_min_ratio),
                          erase_reacquire_fast_max_ratio=(
                              args.erase_reacquire_fast_max_ratio),
                          erase_reacquire_max_rm_add_ratio=(
                              args.erase_reacquire_max_rm_add_ratio),
                          erase_reacquire_writing_max_rm_add_ratio=(
                              args.erase_reacquire_writing_max_rm_add_ratio),
                          erase_partial_min_window_rm=(
                              args.erase_partial_min_window_rm),
                          erase_partial_min_peak=args.erase_partial_min_peak,
                          erase_partial_min_cell_support=(
                              args.erase_partial_min_cell_support),
                          erase_partial_max_cell_share=(
                              args.erase_partial_max_cell_share),
                          erase_partial_max_window_rm=(
                              args.erase_partial_max_window_rm),
                          erase_partial_min_ink=args.erase_partial_min_ink,
                          erase_partial_max_illum_delta=(
                              args.erase_partial_max_illum_delta),
                          erase_partial_max_rm_add_ratio=(
                              args.erase_partial_max_rm_add_ratio))

    def _mk_accum(canvas):
        return BoardAccum(canvas, polarity=args.polarity, thr=args.thr,
                          vote_frac=args.vote_frac, vote_window=args.vote_window,
                          transition_guard_s=args.edge_reacquire_guard_s,
                          erase_reacquire_guard_s=args.edge_erase_reacquire_guard_s,
                          transition_timeout_s=args.edge_rebase_timeout_s,
                          rebase_min_ink=args.edge_rebase_min_ink,
                          reveal_guard_s=args.vis_reveal_guard_s,
                          occ_enable=not args.occ_off)

    # ① 组件：**只负责逐帧定位/跟踪**（一块 YOLOE 实例 = 一个板组件）
    comps = []
    for i, q in enumerate(seed):
        comps.append({"id": i, "quad": q, "ref_quad": q.copy(),   # ← 形状基准
                      "miss": 0, "gone": False,
                      "split_done": False, "split_info": None,
                      "tracker": Tracker(q), "canvas": canvas_for(q, args.canvas_width)})
        comps[-1]["edge_cabinet"] = edge_gate.cabinet_for(q)
        log(f"[组件 {i}] 初始四边形 {np.round(q, 1).tolist()}，"
            f"本地画布 {comps[-1]['canvas']}", logpath)

    # ② 单板：每个完整边缘框对应一台累积器和一个状态机。
    #    旧版静态面板切分参数保留作兼容；实际框由 board_cut 每帧更新。
    want = None
    if args.panels:
        try:
            rr, cc = str(args.panels).lower().split("x")
            want = (int(rr), int(cc))
        except Exception:                                             # noqa: BLE001
            log(f"⚠️ --panels {args.panels} 解析失败（应写成 2x2）", logpath)
    if args.no_panels:
        want = None

    def _make_unit(c, r, cc, rect_px, pre, ref_canvas=None):
        """按组件本地坐标里的矩形造一个面板 unit（各自一台累积器 + 状态机）。

        ⚠️ `rect_px` 是在 `ref_canvas`（切分用的高分辨率画布）里的像素坐标，
        但**累积画布要按组件的累积画布等比缩小**——否则一块面板的累积画布会变成
        780×330，累积耗时直接涨 9 倍（实测 8 面板时 21 ms/帧 → 220 ms/帧）。

        ⚠️ 累积画布的**长宽比必须等于面板矩形在参考画布里的长宽比**：
            `pw = Wc·nw`，`ph = Hc·nh`（Wc/Hc 是组件累积画布）。
        曾经写成 `ph = pw·nh/nw`（= Wc·nh，少了 Hc/Wc 这个因子）——组件画布不是
        正方形（480×231），于是面板画布被拉高 1600/771≈2.07 倍，板书被横向拉扁，
        成品高度也就虚高到 640（正确值 ~294）。
        """
        W, H = ref_canvas or c["canvas"]
        x0, y0, x1, y1 = rect_px
        nw, nh = (x1 - x0) / W, (y1 - y0) / H          # 归一化尺寸（与画布无关）
        Wc, Hc_ = c["canvas"]                           # 组件累积画布
        pw = max(120, int(round(Wc * nw)))
        ph = max(60, int(round(Hc_ * nh)))
        multi = not (x0 == 0 and y0 == 0 and x1 == W and y1 == H)
        return {
            "id": len(boards), "comp": c["id"], "panel": [r, cc],
            "tag": (f"b{c['id']:02d}p{r}{cc}" if multi else f"b{c['id']:02d}"),
            "ref_canvas": (W, H),
            "rect_norm": (x0 / W, y0 / H, x1 / W, y1 / H),
            "quad": c["quad"].copy(), "miss": 0, "gone": False,
            "canvas": (pw, ph), "pre": pre,
            "accum": _mk_accum((pw, ph)), "state": _mk_state(),
            "quad_track": [],
            "plate_buf": deque(maxlen=int(args.plate_window * max(args.fps, 0.5))),
            "entries": [], "events": [],
        }

    def _make_edge_unit(c, slot, edge_box):
        """Create one stateful capture unit for a detected complete board box."""
        Wc, _ = c["canvas"]
        x0, y0, x1, y1 = edge_box["box"]
        ph = max(60, int(round(Wc * (y1 - y0) / max(x1 - x0, 1))))
        unit = _make_unit(c, slot, 0, (0, 0, *c["canvas"]), pre=False)
        unit.update({"tag": f"b{c['id']:02d}e{slot:02d}",
                     "edge_box_id": edge_box["id"], "edge_complete": True,
                     "edge_identity_id": edge_box["id"], "edge_slot": slot,
                     "identity_reliable": True,
                     "edge_center_y": (y0 + y1) / 2.0,
                     "canvas": (Wc, ph), "pre": False,
                     "accum": _mk_accum((Wc, ph)),
                     "plate_buf": deque(maxlen=int(args.plate_window * max(args.fps, 0.5)))})
        return unit

    # 档案属于实体板；边缘对只描述当前可见位置，交换时整套状态跟随板面。
    boards = []
    for c in comps:
        c["split_done"] = True
    log("[板框] 稳定完整框建立实体板档案；换位时重关联身份与当前框；不完整框冻结", logpath)

    def split_component(c, frame_now):
        """用当前组件的**中值板 + 严格笔画掩码**做切分，并把该组件的 units 换成面板。"""
        unit = next(u for u in boards if u["comp"] == c["id"] and u["pre"])
        # ⚠️ 必须在**成品分辨率**上切：累积画布只有 480 宽，钢梁才 2px，
        #    降采样把它的亮度平均掉 → 缝检测直接失效（实测踩过）。
        c_canvas = canvas_for(c["quad"], args.out_width)
        plate = median_plate(unit["plate_buf"], c_canvas)
        if plate is None:
            return False
        ink_strict = cv2.resize(unit["accum"].ink_mask_strict().astype(np.uint8),
                                c_canvas, interpolation=cv2.INTER_NEAREST) > 0
        if args.profile and not c.get("dbg_dumped"):
            c["dbg_dumped"] = True
            np.save(outdir / "boards_diag" / f"split_dbg_c{c['id']}_plate.npy", plate)
            np.save(outdir / "boards_diag" / f"split_dbg_c{c['id']}_ink.npy", ink_strict)
        want = None
        if args.panels:
            try:
                rr, cc2 = str(args.panels).lower().split("x")
                want = (int(rr), int(cc2))
            except Exception:                                        # noqa: BLE001
                pass
        # ② 先削掉组件自己的**外框**（钢梁/粉笔槽/幕布白条），再在里面找缝。
        #    外框不是书写面：它留在面板里会被当成板书（实测把一块从没写过字的
        #    面板刷出 11.5% 墨迹 → 空板被当成成品落盘），它自己的亮边也会被
        #    当成"横缝"（实测把组件切成"梁带 + 两块面板"）。
        #    ink=：削完再拿严格笔画掩码复核一遍，边缘真有字就把那条边放回去。
        fbox = trim_frame(plate, ink=ink_strict, verbose=True)
        if fbox is None:
            fx0, fy0, fx1, fy1 = 0, 0, c_canvas[0], c_canvas[1]
        else:
            fx0, fy0, fx1, fy1 = fbox
            log(f"[组件 {c['id']}] 削外框 {fbox} → 书写区 "
                f"{fx1 - fx0}×{fy1 - fy0}（原 {c_canvas[0]}×{c_canvas[1]}）", logpath)
        plate_in = plate[fy0:fy1, fx0:fx1]
        ink_in = ink_strict[fy0:fy1, fx0:fx1]
        try:
            rects = split_panels(plate_in, ink_in, panels=want,
                                 force=args.panels_force,
                                 min_panel_frac=args.min_panel_frac, verbose=True)
        except Exception as e:                                       # noqa: BLE001
            log(f"⚠️ 面板切分失败（{type(e).__name__}: {e}）→ 保持整块", logpath)
            rects = None
        if rects:
            rects = [(r, cc3, x0 + fx0, y0 + fy0, x1 + fx0, y1 + fy0)
                     for (r, cc3, x0, y0, x1, y1) in rects]
        if not rects or (len(rects) <= 1 and not args.panels_force):
            log(f"[组件 {c['id']}] 当前中值板上没找到真实缝 → 继续等（保持整块）", logpath)
            return False
        # 换掉该组件的 units（保留 id 序号连续）
        keep_other = [u for u in boards if u["comp"] != c["id"]]
        new_units = [_make_unit(c, r, cc, (x0, y0, x1, y1), pre=False,
                                ref_canvas=c_canvas)
                     for (r, cc, x0, y0, x1, y1) in rects]
        boards[:] = keep_other + new_units
        for i, u in enumerate(boards):
            u["id"] = i
        c["split_done"] = True
        c["split_info"] = {"rects": [list(r) for r in rects],
                           "n_panels": len(rects)}
        log(f"[组件 {c['id']}] 切出 {len(rects)} 块面板（"
            + "、".join(u["tag"] for u in new_units) + "）", logpath)
        return True

    person_mask = None
    next_yolo = 0.0
    if args.person == "yoloe":
        # 与板面定位共用同一个检测器、同一次逐帧检测（以前另载一份模型、2 s 才跑一次）
        log("[人] 人物掩码：YOLOE（与板面定位同帧检测）", logpath)

    PROF: dict[str, float] = {}
    import time as _time

    def _tick(key: str, t0: float) -> float:
        d = _time.perf_counter() - t0
        PROF[key] = PROF.get(key, 0.0) + d
        return _time.perf_counter()

    # ring 要覆盖整个「选帧 + 定稿宽限」窗口：[t_done−pick_back, settle+final_wait]
    ring_span = args.pick_back + args.quiet + args.final_wait + 2.0
    ring: deque[dict] = deque(maxlen=int(ring_span * max(args.fps, 0.5)))
    # 闭页注册表：按**物理板**共享（tag 去掉面板号 → "b00"/"b01"）。移黑板会把
    # 整块内容从一块面板的区域搬进另一块面板的区域（实测 b00p10_s00 的内容被
    # b00p00_s04 包含）——身份校验必须跨本板的两块面板比，只比本面板接不住。
    page_reg: dict[str, list] = {}

    def _page_group(tag: str) -> str:
        """Group sliding-board slots under their cabinet for cross-slot dedup."""
        root = str(tag).split("_s", 1)[0]
        if "e" in root:
            head, slot = root.rsplit("e", 1)
            if head.startswith("b") and head[1:].isdigit() and slot.isdigit():
                return head
        return root.rsplit("p", 1)[0]

    def _finalize(b: dict, t: float) -> None:
        """定稿宽限期结束（或新落笔/擦板/离场提前触发）→ 用全窗口重合成一次。"""
        p = b.pop("pending", None)
        if not p:
            return
        log(f"[板 {b['id']}] {t:7.1f}s 定稿（宽限期结束）→ status=final", logpath)
        capture(b, ring, outdir, args, t, p["info"], logpath, final=True)

    prev_gray = None
    t_start = time.time()
    n_seen = 0
    idx = f0
    edge_box_history = []
    edge_candidates: dict[int, dict[str, dict[str, float]]] = {}
    identity_state: dict[int, dict] = {}
    obs_trace = (open(args.obs_trace, "w", encoding="utf-8", buffering=1)
                 if args.obs_trace else None)

    # 解码 + YOLOE 放到预取线程里，和本线程的累积/事件/选图（CPU）重叠：
    # data/2 1080p 每帧 ~200 ms 里 YOLOE ~65 ms、解码 ~5 ms。只在逐帧检测（--det-every 1，
    # 默认）时预取检测——那时「哪些帧要检测」与处理结果无关，结果和串行逐帧完全相同。
    prefetch = FramePrefetch(cap, f0, n_proc, stride, unknown_length,
                             det.detect if max(args.det_every, 1) == 1 else None)
    while True:
        _tg = _time.perf_counter()
        item = prefetch.get()
        if item is None:
            idx = prefetch.end_idx
            break
        idx, frame, pre_dets, t_decode, t_detect = item
        t = idx / native_fps
        if frame is not None:                 # 预取线程只送采样帧
            n_seen += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            PROF["0_grab_decode"] = PROF.get("0_grab_decode", 0.0) + t_decode
            PROF["0_wait_prefetch"] = PROF.get("0_wait_prefetch", 0.0) + (
                _time.perf_counter() - _tg)

            # 人物掩码（可选，降频）
            # 板面定位与人形掩码共用同一次检测（逐帧）；只有 --det-every>1 时，
            # 非检测帧才按 --yolo-every 单独补跑人形
            run_det = (n_seen - 1) % max(args.det_every, 1) == 0
            dets = None
            if run_det or (args.person == "yoloe" and t >= next_yolo):
                if pre_dets is not None:
                    dets = pre_dets
                    PROF["1_yoloe_detect"] = PROF.get("1_yoloe_detect", 0.0) + t_detect
                else:
                    _t0 = _time.perf_counter()
                    dets = det.detect(frame)
                    PROF["1_yoloe_detect"] = PROF.get("1_yoloe_detect", 0.0) + (
                        _time.perf_counter() - _t0)
            if args.person == "yoloe" and dets is not None:
                person_mask = person_mask_from(dets, gray.shape)
                next_yolo = t + args.yolo_every

            # ③-1 逐帧定位（板会滑动，不能一次定死）：YOLOE 检出 → 与上一帧按 IoU 关联
            hit: dict[int, np.ndarray] = {}
            # ⚠️ 别写 `n_seen % det_every == 1`：det_every=1 时 x%1 恒为 0，永远不触发
            if run_det:
                new_q = detect_board_quads(frame, det, min_area_frac=args.det_min_area,
                                           dets=dets)
                _t0 = _time.perf_counter()
                hit = associate([c["quad"] for c in comps], new_q, gray.shape[:2])
                PROF["2_associate"] = PROF.get("2_associate", 0.0) + (
                    _time.perf_counter() - _t0)
            # ③-2 没检出的板用模板跟踪兜底（给下一帧的关联提供位置）
            for i, c in enumerate(comps):
                if i in hit:
                    # ⚠️ 只取检测的**平移**，形状/缩放沿用参考四边形。
                    #    否则 YOLOE 每帧给的范围会缩放（有时只圈到一排板），
                    #    而面板矩形是"组件本地归一化坐标"→ 板面整体漂移，
                    #    实测把一块面板从 1600×310 变成 1600×156（内容被切）。
                    d = hit[i].mean(0) - c["ref_quad"].mean(0)
                    c["quad"] = order_quad(c["ref_quad"] + d)
                    c["tracker"].quad = c["quad"]
                    c["tracker"].conf = 1.0
                    c["miss"] = 0
                    c["gone"] = False
                elif prev_gray is not None:
                    q, conf = c["tracker"].update(prev_gray, gray)
                    c["quad"] = q
                    c["miss"] = c.get("miss", 0) + 1
                else:
                    c["miss"] = c.get("miss", 0) + 1
                if c["miss"] >= args.lost_close and not c["gone"]:
                    c["gone"] = True
                    log(f"[组件 {c['id']}] {t:7.1f}s 连续 {c['miss']} 帧既没检出又跟丢"
                        f" → 视为离场", logpath)
            # 面板四边形：把「面板在组件本地画布里的矩形」按当前组件四边形反算回原图
            for b in boards:
                c = comps[b["comp"]]
                if c["gone"]:
                    b["gone"] = True
                    b["edge_complete"] = False
                    edge_box_history.append({
                        "t": round(t, 3), "tag": b["tag"],
                        "cabinet": c.get("edge_cabinet"), "complete": False,
                        "edge_box_id": None, "box_xyxy": None,
                    })
                    continue
                b["gone"] = False
                Wc, Hc_ = b.get("ref_canvas") or c["canvas"]
                nx0, ny0, nx1, ny1 = b["rect_norm"]
                corners = np.array([[nx0 * Wc, ny0 * Hc_], [nx1 * Wc, ny0 * Hc_],
                                    [nx1 * Wc, ny1 * Hc_], [nx0 * Wc, ny1 * Hc_]],
                                   np.float32)
                # ⚠️ board_homography 给的是「原图 → 组件本地」，这里要**反向**：
                #    面板矩形是本地坐标，要送回原图去找它在画面里的四边形。
                Hc = board_homography(c["quad"], (Wc, Hc_))
                Hc_inv = np.linalg.inv(Hc)
                b["quad"] = order_quad(
                    cv2.perspectiveTransform(corners.reshape(1, -1, 2), Hc_inv)[0])
            # 每个捕获 unit 匹配到一块完整板框；框缺任一横边、缺失过久或
            # 高度不符合整板尺度时，冻结该 unit 的所有状态与图像操作。
            for comp in comps:
                if comp["gone"]:
                    continue
                members = [b for b in boards if b["comp"] == comp["id"]
                           and not b.get("gone")]
                cabinet = comp.get("edge_cabinet")
                boxes = (edge_gate.complete_boxes(cabinet, t)
                         if cabinet else [])
                candidates = edge_candidates.setdefault(comp["id"], {})
                confirmed = confirm_edge_boxes(
                    candidates, boxes, t, gap_s=args.edge_gap_s,
                    confirm_s=args.edge_confirm_s,
                    geometry_px=args.edge_confirm_geometry_px)
                ids = tuple(box["id"] for box in confirmed)
                assoc = identity_state.setdefault(comp["id"],
                                                   {"ids": (), "last_try": -1e9,
                                                    "single_since": None})
                if len(confirmed) == 1:
                    if assoc["single_since"] is None:
                        assoc["single_since"] = t
                else:
                    assoc["single_since"] = None
                unresolved = any(not any(b.get("edge_assignment_active")
                                         and b.get("edge_identity_id") == box["id"]
                                         for b in members) for box in confirmed)
                if (ids != assoc["ids"] or
                        (unresolved and t - assoc["last_try"] >= args.identity_retry_s)):
                    for b in members:
                        b["edge_assignment_active"] = False
                    old_ids = [b.get("edge_identity_id") for b in members]
                    scores = match_scores(members, confirmed, frame)
                    assignment = decide_assignment(
                        scores, old_ids, list(ids),
                        min_inliers=args.identity_min_inliers,
                        min_margin=args.identity_min_margin)
                    if len(members) == len(confirmed) == 1 and assignment[0] is None:
                        assignment[0] = 0
                    if len(confirmed) >= 2:
                        # 空板没有粉笔特征。若另一块板已凭内容或原边缘对确认，
                        # 剩余板在原位置附近且共享一条边缘，可安全延续身份。
                        for j, box in enumerate(confirmed):
                            if assignment[j] is not None:
                                continue
                            free = [i for i in range(len(members))
                                    if i not in assignment]
                            new_edges = set(box["id"].split(":")[-1].split("-"))
                            center = (box["box"][1] + box["box"][3]) / 2
                            height = box["box"][3] - box["box"][1]
                            near = [i for i in free
                                    if (new_edges & set((old_ids[i] or "")
                                                       .split(":")[-1].split("-")))
                                    and abs(center - members[i].get(
                                        "edge_center_y", center)) <= 0.35 * height]
                            if len(near) == 1:
                                assignment[j] = near[0]
                    if len(members) == len(confirmed) == 2:
                        assignment = complete_unique_pair(
                            assignment, scores,
                            min_inliers=args.identity_min_inliers,
                            min_margin=args.identity_min_margin)
                    assignment, geometry_identity = geometry_assignment(
                        members, confirmed, assignment)
                    # 只见一块完整板很久时，新墨迹可能已完全改写，内容特征无从
                    # 匹配。允许共享边缘且位置接近的唯一旧板接回；刚进入过渡期
                    # 先等另一块板，避免 11:55 的空下框抢走正在上移的有字板。
                    if (len(members) == 2 and len(confirmed) == 1
                            and assignment[0] is None
                            and t - assoc["single_since"] >= args.identity_single_wait_s):
                        new_box = confirmed[0]
                        new_edges = set(new_box["id"].split(":")[-1].split("-"))
                        center = (new_box["box"][1] + new_box["box"][3]) / 2
                        height = new_box["box"][3] - new_box["box"][1]
                        nearby = []
                        for i, b in enumerate(members):
                            old_edges = set((b.get("edge_identity_id") or "")
                                            .split(":")[-1].split("-"))
                            distance = abs(center - b.get("edge_center_y", center))
                            if new_edges & old_edges and distance <= 0.6 * height:
                                nearby.append((distance, i))
                        nearby.sort()
                        if (len(nearby) == 1
                                or (len(nearby) > 1
                                    and nearby[1][0] - nearby[0][0] >= 0.25 * height)):
                            assignment[0] = nearby[0][1]
                    for j, box in enumerate(confirmed):
                        i = assignment[j]
                        if i is None and len(members) < len(confirmed):
                            slot = max((int(b.get("edge_slot", -1)) for b in boards
                                        if b["comp"] == comp["id"]), default=-1) + 1
                            new_unit = _make_edge_unit(comp, slot, box)
                            boards.append(new_unit)
                            members.append(new_unit)
                            i = len(members) - 1
                            log(f"[组件 {comp['id']}] {t:7.1f}s 完整框 {box['id']}"
                                f" → 建立实体板档案 {new_unit['tag']}", logpath)
                        if i is None:
                            continue                 # 身份不明，整块板继续冻结
                        b = members[i]
                        old_id = b.get("edge_identity_id")
                        b["edge_identity_id"] = box["id"]
                        b["edge_assignment_active"] = True
                        if geometry_identity[j]:
                            b["identity_reliable"] = True
                        if old_id != box["id"]:
                            evidence = scores[i][j] if i < len(scores) else 0
                            corroborated = any(
                                k != i and assignment[jj] == k
                                and scores[k][jj] >= args.identity_min_inliers
                                and scores[k][jj] - scores[i][jj]
                                >= args.identity_min_margin
                                for jj in range(len(confirmed)) if jj != j
                                for k in range(len(members)) if k < len(scores))
                            b["identity_reliable"] = (
                                geometry_identity[j]
                                or evidence >= args.identity_min_inliers
                                or corroborated)
                            log(f"[组件 {comp['id']}] {t:7.1f}s 实体板 {b['tag']}"
                                f"：{old_id} → {box['id']}"
                                f"（粉笔内点 {evidence}，身份"
                                f"{'已互证' if b['identity_reliable'] else '待核'}）", logpath)
                    assoc["ids"], assoc["last_try"] = ids, t
                if not members and not boxes:
                    edge_box_history.append({
                        "t": round(t, 3), "tag": None, "cabinet": cabinet,
                        "complete": False, "edge_box_id": None,
                        "box_xyxy": None,
                    })
                confirmed_by_id = {box["id"]: box for box in confirmed}
                for bi, b in enumerate(members):
                    found = (confirmed_by_id.get(b.get("edge_identity_id"))
                             if b.get("edge_assignment_active") else None)
                    was_complete = bool(b.get("edge_complete"))
                    b["edge_complete"] = found is not None
                    if found is None:
                        # 框短暂丢失也可能意味着边缘重定位。把丢失标记传给
                        # 恢复后的首帧，启动与显式几何移动相同的冻结/重配准。
                        b["_edge_gap_seen"] = True
                        b["edge_motion_until"] = max(
                            float(b.get("edge_motion_until", -1e9)),
                            t + args.edge_motion_hold_s)
                    else:
                        if b.pop("_edge_gap_seen", False) or not was_complete:
                            b["edge_motion_until"] = max(
                                float(b.get("edge_motion_until", -1e9)),
                                t + args.edge_motion_hold_s)
                        x0, y0, x1, y1 = found["box"]
                        prev_edge = b.get("_edge_motion_box")
                        # 同一块板的一条边在两条平行线（板沿 / 柜框横档，相距
                        # 6~13 px）之间来回认：只换了轨迹 id、板没动。记下偏移，
                        # 之后按偏移把这条轨迹折回原几何，免得每次换轨都触发
                        # 4 秒冻结（data/2 第 50 分钟后 436 次换轨，擦板全漏）。
                        offsets = b.setdefault("_edge_track_offsets", {})
                        if prev_edge is not None and found["id"] not in offsets:
                            off = edge_track_swap_offset(
                                prev_edge, found["id"], float(y0), float(y1),
                                tol_px=max(2.5 * args.edge_motion_threshold_px,
                                           0.08 * (float(y1) - float(y0))))
                            if off is not None:
                                offsets[found["id"]] = off
                        if found["id"] in offsets:
                            y0 = float(y0) - offsets[found["id"]][0]
                            y1 = float(y1) - offsets[found["id"]][1]
                        if prev_edge is not None and single_edge_jitter(
                                prev_edge, y0, y1,
                                tol_px=max(2.5 * args.edge_motion_threshold_px,
                                           0.08 * (prev_edge[1] - prev_edge[0]))):
                            # 只有一条边在两条平行线间跳：沿用上一帧几何，不算移动
                            y0, y1 = prev_edge[0], prev_edge[1]
                        if prev_edge is not None:
                            edge_delta = max(abs(float(y0) - prev_edge[0]),
                                             abs(float(y1) - prev_edge[1]))
                            # A track ID can change while the same physical
                            # rectangle stays put; only geometry demonstrates
                            # board motion here.
                            if edge_delta >= args.edge_motion_threshold_px:
                                # Geometry can move before the local ink profile
                                # reports a shift (the warp partially cancels it).
                                board_height = max(float(y1) - float(y0),
                                                   prev_edge[1] - prev_edge[0])
                                hold_s = (args.edge_swap_motion_hold_s
                                          if edge_delta >= 0.5 * board_height
                                          else args.edge_motion_hold_s)
                                b["edge_motion_until"] = max(
                                    float(b.get("edge_motion_until", -1e9)),
                                    t + hold_s)
                                # 真动了：换轨偏移作废（几何已经变了），用原始框
                                if offsets:
                                    offsets.clear()
                                    x0, y0, x1, y1 = found["box"]
                        b["_edge_motion_box"] = (float(y0), float(y1), found["id"])
                        b["quad"] = rect_quad(x0, y0, x1, y1)
                        b["edge_box_id"] = found["id"]
                        b["edge_center_y"] = (y0 + y1) / 2.0
                        b["_identity_box"] = found["box"]
                    edge_box_history.append({
                        "t": round(t, 3), "tag": b["tag"],
                        "cabinet": cabinet, "complete": bool(b["edge_complete"]),
                        "identity_reliable": bool(b.get("identity_reliable")),
                        "edge_box_id": b.get("edge_box_id") if found is not None else None,
                        "box_xyxy": ([round(float(v), 2) for v in found["box"]]
                                     if found is not None else None),
                    })
                    if b.get("edge_logged_state") != b["edge_complete"]:
                        state = "完整" if b["edge_complete"] else "不完整，冻结"
                        log(f"[板 {b['id']}] {t:7.1f}s 边缘框 {state}"
                            + (f"（{b.get('edge_box_id')}）" if found is not None else ""),
                            logpath)
                        b["edge_logged_state"] = b["edge_complete"]
            cur_units = [b for b in boards
                         if b.get("edge_complete") and not b.get("gone")]
            cur_quads = [b["quad"] for b in cur_units]

            _tu = _time.perf_counter()
            for b in boards:
                if not b.get("edge_complete"):
                    continue
                if b.get("pending") and t >= b["pending"]["until"]:
                    _finalize(b, t)          # 宽限期到 / 板离场 → 就地定稿
                if b.get("gone"):
                    continue
                _tb = _time.perf_counter()
                canvas = b["canvas"]
                Hm = board_homography(b["quad"], canvas)
                local_color = warp_to_local(frame, Hm, canvas)
                local_gray = cv2.cvtColor(local_color, cv2.COLOR_BGR2GRAY)
                pm = person_mask if args.person == "yoloe" else None
                # ⚠️ 可见性的"其它遮住我的东西"要含**同组件的其它面板**：
                #    推拉黑板里一块面板滑过来就会盖住另一块。
                _tv = _time.perf_counter()
                # Board ids remain stable when edge-gated units are added later,
                # while cur_quads is a compact list of currently complete units.
                # Pass the unit's current list position, not its global id.
                self_i = next(i for i, unit in enumerate(cur_units) if unit is b)
                vis = visible_local_mask(cur_quads, self_i, canvas, pm, Hm)
                PROF["5_visibility"] = PROF.get("5_visibility", 0.0) + (
                    _time.perf_counter() - _tv)
                qc = b["quad"].mean(0)
                b["quad_track"].append((t, float(qc[0]), float(qc[1])))
                conf = comps[b["comp"]]["tracker"].conf      # 面板没有自己的跟踪器
                edge_motion = t < float(b.get("edge_motion_until", -1e9))
                if edge_motion:
                    b["edge_stable_since"] = None
                elif b.get("edge_stable_since") is None:
                    b["edge_stable_since"] = t
                fallback_allowed = (
                    bool(b.get("identity_reliable")) and not edge_motion
                    and float(vis.mean()) >= args.edge_rebase_vis_min
                    and t - b["edge_stable_since"]
                    >= args.edge_rebase_stable_s)
                obs = b["accum"].observe(
                    local_gray, vis, t, conf=conf,
                    freeze_background=edge_motion,
                    freeze_ink_mask=edge_motion,
                    fallback_allowed=fallback_allowed)
                obs.edge_motion = edge_motion or obs.edge_motion
                if (not obs.edge_motion and obs.vis_frac >= args.plate_vis_min
                        and obs.occ_frac <= args.max_occ):
                    remember_board(b, frame, b["_identity_box"], t,
                                   interval_s=args.identity_ref_s)
                b["last_vis"] = vis
                if obs.vis_frac >= args.plate_vis_min:  # 半挡的帧也入队（像素级剔除遮挡）
                    # ⚠️ 热身期（还没切分）必须按**成品分辨率**缓存板面：
                    #    切缝要在上面找钢梁，而钢梁在 480 宽的累积画布上只有 2px，
                    #    放到 1600 也补不回来（第一版就是这么一直"找不到缝"的）。
                    if b.get("pre"):
                        pc = canvas_for(b["quad"], args.out_width)
                    else:
                        # ⚠️ 真 bug 修复：旧代码在 --plate-width 0（默认）时，
                        #    面板的中值板缓冲存的是**累积画布**（~220px 宽），
                        #    结案时再放大 5~7 倍 → 凡是中值板填的地方全是糊的。
                        #    现在按帮助文本承诺的语义：0 = 与 --out-width 相同。
                        pc = canvas_for(b["quad"], args.plate_width
                                        if args.plate_width > 0 else args.out_width)
                    Hp = board_homography(b["quad"], pc)
                    # ⚠️ 中值板要排除「人」的像素：否则老师在一个位置站够久，
                    #    中值就会把他留下（然后"瞬时替换"也拿他没辙）。occ 由 accum 给。
                    valid = cv2.resize(vis.astype(np.uint8), pc,
                                       interpolation=cv2.INTER_NEAREST).astype(bool)
                    occ = cv2.resize(b["accum"].last_occ, pc,
                                     interpolation=cv2.INTER_NEAREST).astype(bool)
                    valid &= ~occ
                    _tp = _time.perf_counter()
                    b["plate_buf"].append((t, LazyPlate(frame, Hp, pc), valid))
                    PROF["4_plate_buffer"] = PROF.get("4_plate_buffer", 0.0) + (
                        _time.perf_counter() - _tp)
                b["last_obs"] = obs
                b["last_sharp"] = sharpen_score(local_gray)

                PROF["3_boardlocal_accum"] = PROF.get("3_boardlocal_accum", 0.0) + (
                    _time.perf_counter() - _tb)
                st = b["state"]
                if st.calibrated and not b.get("logged_calib"):
                    b["logged_calib"] = True
                    log(f"[板 {b['id']}] 活动量标定完成（前 {args.calib_obs} 个观测）："
                        f"add_hi={st.add_hi:.4f} add_lo={st.add_lo:.4f}", logpath)
                obs.cx = float(b["quad"][:, 0].mean())     # 面板中心（轨迹诊断）
                obs.cy = float(b["quad"][:, 1].mean())
                _evs = st.feed(obs)
                if obs_trace is not None:
                    _o = {k: (round(v, 5) if isinstance(v, float) else v)
                          for k, v in vars(obs).items()
                          if not isinstance(v, (tuple, list, np.ndarray))}
                    _o.update(tag=b["tag"], state_id=st.state_id,
                              events=[[e.name, round(e.t, 2), e.info.get("cause")]
                                      for e in _evs])
                    obs_trace.write(json.dumps(_o, ensure_ascii=False) + "\n")
                for ev in _evs:
                    b["events"].append({"name": ev.name, "t": ev.t, **ev.info})
                    if (ev.name == "start"
                            and ev.info.get("cause") == "rebase_existing_ink"):
                        b["rebase_existing_state"] = ev.info["state_id"]
                        log(f"[板 {b['id']}] {t:7.1f}s 配准失败后板框已静止，"
                            f"从现有字迹建立页 s{ev.info['state_id']:02d}", logpath)
                    if ev.name in ("start", "erase") and b.get("pending"):
                        # 又开始写 / 擦板 → 宽限期提前结束。
                        # ⚠️ 必须赶在下面擦板 reset_state() 清空累积**之前**定稿，
                        #    否则 capture 读到的 ink 全空，会把整块板判成 empty。
                        _finalize(b, t)
                    if ev.name == "erase":
                        # 本页已随上面的 finalize 定稿。把「页引用内容」（最后一次
                        # settle 时的 ink 掩码快照）压入**闭页环**（最近 8 页）：
                        # 竖直/水平滑板会让同一内容隔几页后被送回来，只比"刚闭的
                        # 那页"接不住（实测 b00p00 s04→s06 竖直滑板重复页），
                        # 新页开页时要跟环里每一页都比。然后清空累积开新页。
                        sid = ev.info.get("closed_state_id", b["state"].state_id - 1)
                        prev_entry = next((e for e in b["entries"]
                                           if e["state_id"] == sid), None)
                        if prev_entry is not None:
                            # 擦板起始估计：收尾选帧不许用这之后的帧（板正在被擦）
                            prev_entry["t_erase"] = float(ev.t)
                        comp = _page_group(b["tag"])
                        closed = page_reg.setdefault(comp, [])
                        pref = b.get("page_ink_ref")
                        closed.append({"tag": b["tag"],
                                       "state_id": sid,
                                       "ink": pref,
                                       "dil": (cv2.dilate(pref.astype(np.uint8),
                                                          np.ones((5, 5), np.uint8)) > 0
                                               if pref is not None else None),
                                       "t": ev.t,
                                       "t_start": (prev_entry or {}).get("t_start"),
                                       # 被板遮挡而翻的页：翻页是终局——恢复后
                                       # 同内容重新可见也算新页（用户规则），
                                       # 不做"续页并回"目标，否则长页复现。
                                       "occl": ev.info.get("cause") == "occluded"})
                        if len(closed) > 16:
                            closed.pop(0)
                        b["page_merged"] = False       # 新页：允许一次续页判定
                        b["page_ink_ref"] = None
                        b["accum"].reset_state()
                        if ev.info.get("cause") == "occluded":
                            log(f"[板 {b['id']}] {t:7.1f}s 板面被另一块板遮挡 → 翻页 "
                                f"s{b['state'].state_id:02d}（遮挡期间冻结，恢复后开新页）",
                                logpath)
                        else:
                            wipe_timing = ""
                            if ev.t < t - 0.1:
                                wipe_timing = (
                                    f"（起始估计 {ev.t:.1f}s，确认 {t:.1f}s，"
                                    f"回溯 {t - ev.t:.1f}s）")
                            log(f"[板 {b['id']}] {t:7.1f}s 擦板(当前移除 "
                                f"连续={ev.info.get('rm_run', 0):.3f}，"
                                f"窗口={ev.info.get('rm_window', 0):.3f}，"
                                f"命中={ev.info.get('rm_hits', 0)}) → 翻页 "
                                f"s{b['state'].state_id:02d}{wipe_timing}", logpath)
                    elif ev.name == "settle" and b.get("pre"):
                        # 结案时刻的板面最干净（人走开了、板写完了）→ 是切分的最佳时机
                        if (not args.no_panels
                                and t - comps[b["comp"]].get("last_split_try", -1e9)
                                >= args.split_retry):
                            comps[b["comp"]]["last_split_try"] = t
                            split_component(comps[b["comp"]], frame)
                            cur_units = [u for u in boards
                                         if u.get("edge_complete") and not u.get("gone")]
                            cur_quads = [u["quad"] for u in cur_units]
                            now = next((u for u in boards if u["comp"] == b["comp"]), None)
                            if now is not None and not now.get("pre"):
                                log(f"[组件 {b['comp']}] {t:7.1f}s 结案时切分成功 → "
                                    f"本次按面板重来", logpath)
                                continue
                        if t - boot_t < args.split_warmup:
                            log(f"[板 {b['id']}] {t:7.1f}s 写完但还没到切分热身时间"
                                f"（{args.split_warmup:.0f}s）→ 暂不结案", logpath)
                            continue
                        for u in boards:                 # 放弃切分：整块板结案
                            if u["comp"] == b["comp"]:
                                u["pre"] = False
                    elif ev.name == "settle":
                        # P3 移动黑板身份校验：本页**年幼期内**（--page-confirm-s，
                        # 默认 60s）每次 settle 都判——滑板是把内容**慢慢**送回来
                        # 的，第一次 settle 时掩码往往只回来一部分（实测 s07 首判
                        # IoU 0.25 被拒，30s 后才能判准）。
                        # ⚠️ 指标用**模糊 IoU**（两侧各膨胀 5px 后算交并比）：
                        # 严格逐像素比对对细笔画+几 px 的滑板残差极不鲁棒（实测
                        # 同内容严格 IoU 只有 0.14，模糊 IoU 0.61）。离线标定：
                        # 真重复 0.61/0.72 ≥ 0.55 > 不同真页 0.46 > 残影 0.37/0.40。
                        # ⚠️ 不要用「包含度」类指标：残影的横贯带挨着真内容，模糊
                        # 包含度能到 0.82——比真重复还高，必然误并。
                        # ⚠️ 查**闭页环**（最近 8 页）：中间隔着别的闭页也能并回去。
                        # 并上则回滚 state_id（stem 按 state_id 取，本页截图自然
                        # 并回原 entry），同时：
                        #   · 抬高 state_floor——被放弃的新号永不复用（否则下次
                        #     擦板的新页会撞上同号旧 entry）；
                        #   · 若新号已经落过盘（年幼期重判才会发生），该 entry 与
                        #     文件一并删除——它就是即将产生的重复页；
                        #   · 同步 ev.info["state_id"]——capture 按 info 查 entry，
                        #     事件生成时还没回滚，不同步会写进凭空多出的 entry。
                        # ⚠️ 每页最多并一次（page_merged 旗标，擦板时清零）：
                        # 合并后页身份已定，再判只会引入「自己并进自己刚闭的
                        # 引用」这类自合并——实测把 s00 的 160 次截图整页删除。
                        # 环里 state_id == 当前活动页 的引用也跳过（同理）。
                        # ⚠️ 检查跑**整页生命周期**（不只年幼窗）：老师落笔后可以
                        # 几分钟不停笔（实测 s04 首个 settle 在页龄 145s），滑回的
                        # 内容也常在页面中段才滑进来。page_merged 旗标保证每页
                        # 最多并一次，不会反复翻旧账。
                        page_t0 = b["state"].t_start
                        comp = _page_group(b["tag"])
                        young = (page_t0 is not None
                                 and t - page_t0 <= args.page_confirm_s)
                        if (not b.get("page_merged")) and page_t0 is not None:
                            cur = b["accum"].ink_mask
                            units_by_tag = {u.get("tag"): u for u in boards}
                            best = None
                            for cp in reversed(page_reg.get(comp, []) or []):
                                if cp.get("tag") == b["tag"]:
                                    # 同一面板的闭页不再做模糊匹配续回。
                                    # 这种回滚曾把擦板后的新页误并到旧页；擦板后
                                    # 始终保留新 state。跨面板去重仍在下方执行。
                                    continue
                                # 跨面板重复候选也限制在近期、相邻页号内，避免旧内容
                                # 残留把不同页错误标为重复；同面板续回已在上方禁用。
                                state_gap = (b["state"].state_id
                                             - int(cp.get("state_id", -1)))
                                if state_gap < 1 or state_gap > args.page_state_gap:
                                    continue
                                page_age = t - float(cp.get("t", t))
                                if args.page_reopen_s > 0 and page_age > args.page_reopen_s:
                                    continue
                                # 残影/被挡页的引用不可靠（实测垃圾页的身份吸收了
                                # s04 时代的真实内容）——不当代合并目标。
                                te = units_by_tag.get(cp.get("tag"))
                                te_e = next((x for x in te["entries"]
                                             if x["state_id"] == cp.get("state_id")),
                                            None) if te else None
                                if te_e is not None and te_e.get("keep") is False:
                                    continue
                                if cp.get("occl"):
                                    # 被板遮挡而翻的页：翻页是终局（用户规则：
                                    # 一旦被遮挡就翻页），恢复后同内容重新可见
                                    # = 新页，不并回——否则又并成长页。
                                    continue
                                cross = cp.get("tag") != b["tag"]
                                if cross:
                                    # 跨面板：quad 尺寸不同 → 内容比例不同，
                                    # 平移对齐无效，走尺度归一覆盖。
                                    if cp.get("ink") is None:
                                        continue      # 从没 settle 过的闭页（残影 era）
                                    cov = _cross_cover(cp["ink"], cur)
                                    if best is None or cov > best[0]:
                                        best = (cov, cp, (0, 0))
                                    continue
                                r, rd = cp.get("ink"), cp.get("dil")
                                if r is None or rd is None or r.shape != cur.shape:
                                    continue
                                aligned, dxy = _align_to_ref(r, cur)
                                if aligned.sum() < 0.25 * max(int(r.sum()), 1):
                                    continue      # 新墨迹太少：大面积新写不算续页
                                dal = cv2.dilate(aligned.astype(np.uint8),
                                                 np.ones((5, 5), np.uint8)) > 0
                                fiou = (int((aligned & rd).sum())
                                        + int((r & dal).sum())) / max(
                                    int(aligned.sum()) + int(r.sum()), 1)
                                if best is None or fiou > best[0]:
                                    best = (fiou, cp, dxy)
                            if best is not None:
                                score, cp, dxy = best
                                same = cp.get("tag") == b["tag"]
                                ok = score >= (args.page_merge_iou if same
                                               else args.page_cross_cover)
                                if ok:
                                    if same:
                                        # 同面板：回滚 state_id，本页截图自然并回
                                        # 原 entry（stem 按 state_id 取）。
                                        prev_id = b["state"].state_id
                                        orphan = next((e for e in b["entries"]
                                                       if e["state_id"] == prev_id), None)
                                        if orphan is not None:
                                            b["entries"].remove(orphan)
                                            review_files = preserve_review_candidate(
                                                orphan["stem"], "same_panel_merge",
                                                board_id=b["id"], state_id=prev_id,
                                                merged_into=cp.get("state_id"))
                                            for p in (outdir / "boards").glob(
                                                    f"{orphan['stem']}*.png"):
                                                p.unlink(missing_ok=True)
                                            log(f"    ⚠️ 弃用中途误开的 s{prev_id:02d}"
                                                f"（{orphan['stem']}，{len(orphan['captures'])}"
                                                f" 次截图）→ 已归档候选图 {len(review_files)} 张", logpath)
                                            page_reg[comp] = [
                                                c for c in page_reg.get(comp, [])
                                                if not (c.get("tag") == b["tag"]
                                                        and c.get("state_id") == prev_id)]
                                        # 时代帧跟着页走：被弃时代的帧并入目标桶，
                                        # 否则拼接会漏掉整个时代（era_hist 按
                                        # state_id 分桶，回滚后旧桶成孤儿）。
                                        _eh = b.setdefault("era_hist", {})
                                        _ab = _eh.get(prev_id) or []
                                        if _ab:
                                            _eh.setdefault(cp["state_id"], []).extend(_ab)
                                            _eh[prev_id] = []
                                        b["state"].state_id = cp["state_id"]
                                        if cp.get("t_start") is not None:
                                            b["state"].t_start = cp["t_start"]
                                        b["state"].state_floor = max(
                                            getattr(b["state"], "state_floor", 0),
                                            prev_id + 1)
                                        ev.info["state_id"] = cp["state_id"]
                                        log(f"[板 {b['id']}] {t:7.1f}s 内容与已闭页一致"
                                            f"（模糊 IoU {score:.2f} ≥ "
                                            f"{args.page_merge_iou:.2f}，平移 "
                                            f"dx={dxy[0]},dy={dxy[1]}，页龄 "
                                            f"{t - page_t0:.0f}s）→ 续页 "
                                            f"s{cp['state_id']:02d}", logpath)
                                    else:
                                        # 跨面板：移黑板把别的面板的内容整块搬了过来。
                                        # 两套页号各自独立，不回滚本面板的 state_id；
                                        # 内容的新家在当前面板（保留最新的时代），
                                        # 把旧面板那条页标记为重复，随 dropped_pages
                                        # 走，文件由收尾 prune 清掉。
                                        ob = next((u for u in boards
                                                   if u.get("tag") == cp["tag"]), None)
                                        oe = next((e for e in ob["entries"]
                                                   if e["state_id"] == cp["state_id"]),
                                                  None) if ob else None
                                        if oe is not None:
                                            if oe.get("keep") is not False:
                                                oe["keep"] = False
                                                oe["drop_reason"] = "duplicate"
                                                oe["duplicate_of"] = (
                                                    f"{b['tag']}_s"
                                                    f"{b['state'].state_id:02d}")
                                                for k in ("image", "image_ocr",
                                                          "image_src", "image_revealed"):
                                                    oe[k] = None
                                                log(f"    ⚠️ {oe['stem']} 的内容被移黑板"
                                                    f"搬到了本面板（覆盖 {score:.2f} ≥ "
                                                    f"{args.page_cross_cover:.2f}）"
                                                    f"→ 标记重复，保留本页 "
                                                    f"{b['tag']}_s"
                                                    f"{b['state'].state_id:02d}", logpath)
                                            else:
                                                # 目标已在重复链上：本页与链同内容，
                                                # 一并标记（指向链的最终保留者，收尾
                                                # 链折叠统一解析归属）。
                                                ce = next((e2 for e2 in b["entries"]
                                                           if e2["state_id"]
                                                           == b["state"].state_id), None)
                                                if (ce is not None
                                                        and not ce.get("duplicate_of")):
                                                    ce["keep"] = False
                                                    ce["drop_reason"] = "duplicate"
                                                    ce["duplicate_of"] = (
                                                        oe.get("duplicate_of")
                                                        or oe["stem"])
                                                    for k in ("image", "image_ocr",
                                                              "image_src",
                                                              "image_revealed"):
                                                        ce[k] = None
                                                    log(f"    ⚠️ {ce['stem']} 与重复链"
                                                        f"同内容（覆盖 {score:.2f}）"
                                                        f"→ 一并标记", logpath)
                                        b["page_merged"] = True
                                elif young:
                                    # 年幼期的拒绝才记日志（检查现在整页生命周期
                                    # 都跑，每次 settle 都记会刷屏）。
                                    log(f"[板 {b['id']}] {t:7.1f}s 与最近闭页都不一致"
                                        f"（最优 {'模糊 IoU' if same else '跨面板覆盖'} "
                                        f"{score:.2f} < "
                                        f"{args.page_merge_iou if same else args.page_cross_cover:.2f}）"
                                        f"→ 新页 s{b['state'].state_id:02d}", logpath)
                        log(f"[板 {b['id']}] {t:7.1f}s 判定写完：t_done="
                            f"{ev.info['t_done']:.1f}s（停笔 {ev.info['quiet_s']:.1f}s，"
                            f"墨迹 {ev.info.get('ink', 0):.3f}）", logpath)
                        capture(b, ring, outdir, args, t, ev.info, logpath,
                                final=args.final_wait <= 0)
                        if args.final_wait > 0:
                            # 定稿宽限期：先出 provisional，等人走开/板面全露再交终稿
                            b["pending"] = {"until": t + args.final_wait,
                                            "info": dict(ev.info)}
                        # 页引用内容：每次停笔都刷新（擦板翻页/续页判定用它的快照）
                        b["page_ink_ref"] = b["accum"].ink_mask.copy()

                # 页面处于活动状态时持续保留少量无遮挡视图。结案瞬间老师
                # 可能仍挡在板前；只靠 settle 截图就无法在结尾修复这部分。
                # state_id 分桶，且翻页/擦板后不会把新页面的帧借给旧页。
                if (st.t_start is not None and not edge_motion
                        and obs.vis_frac >= args.plate_vis_min):
                    repair_views = b.setdefault("repair_views", {}).setdefault(
                        st.state_id, [])
                    last_repair_t = b.setdefault("repair_last_t", {}).get(
                        st.state_id, -1e9)
                    if t - last_repair_t >= max(0.1, args.repair_sample_interval):
                        # 补图必须直接按成品分辨率采集。若保存 480px 跟踪画布，
                        # 收尾时放大到约 1000px 会在人物区域留下明显糊块。
                        bw_c, bh_c = b["canvas"]
                        native_w = 0.5 * (
                            float(np.linalg.norm(b["quad"][1] - b["quad"][0]))
                            + float(np.linalg.norm(b["quad"][2] - b["quad"][3])))
                        want_w = (native_w if args.out_width <= 0 else
                                  min(args.out_width, native_w))
                        out_w = max(320, int(round(want_w / 8.0)) * 8)
                        out_scale = max(1, int(getattr(args, "out_scale", 1)))
                        repair_canvas = (
                            out_w * out_scale,
                            max(60, int(round(out_w * bh_c / bw_c)) * out_scale))
                        repair_H = board_homography(b["quad"], repair_canvas)
                        repair_color = warp_to_local(frame, repair_H,
                                                     repair_canvas)
                        repair_vis = cv2.resize(
                            vis.astype(np.uint8), repair_canvas,
                            interpolation=cv2.INTER_NEAREST).astype(bool)
                        repair_sample = {
                            "img": repair_color, "vis": repair_vis,
                            "t": float(t),
                            "sharp": float(b.get("last_sharp", 0.0)),
                            "q": page_frame_score(obs.vis_frac,
                                                  b.get("last_sharp", 0.0)),
                        }
                        remember_repair_sample(repair_views, repair_sample,
                                               max_samples=max(1, args.repair_sample_limit))
                        b["repair_last_t"][st.state_id] = float(t)

            PROF["7_unit_loop"] = PROF.get("7_unit_loop", 0.0) + (
                _time.perf_counter() - _tu)
            _tr = _time.perf_counter()
            # 兜底：热身时间到了但一直没结案 → 也试一次切分（仍然只认真实的缝）
            if not args.no_panels and t - boot_t >= args.split_warmup:
                for c in comps:
                    if (not c["split_done"] and not c["gone"]
                            and all(b.get("edge_complete") for b in boards
                                    if b["comp"] == c["id"])
                            and t - c.get("last_split_try", -1e9) >= args.split_retry):
                        c["last_split_try"] = t
                        if split_component(c, frame):
                            cur_units = [b for b in boards
                                         if b.get("edge_complete") and not b.get("gone")]
                            cur_quads = [b["quad"] for b in cur_units]
            # ⚠️ ring 按 **tag**（组件+面板号，跨切分稳定）存取，不按 board id：
            #    组件切分会在中途重排 boards、id 会变，按 id 取会拿错板
            #    （定稿宽限期越长越容易踩到）。
            active_boards = [b for b in boards if b.get("edge_complete")]
            ring.append({"t": t, "frame": frame,
                         "quads": {b["tag"]: b["quad"] for b in active_boards},
                         "obs": {b["tag"]: b.get("last_obs") for b in active_boards},
                         "vis": {b["tag"]: b.get("last_vis") for b in active_boards},
                         "occ": {b["tag"]: (b["accum"].last_occ > 0)
                                 for b in active_boards},
                         "sharp": {b["tag"]: b.get("last_sharp", 0.0)
                                   for b in active_boards}})
            PROF["8_ring"] = PROF.get("8_ring", 0.0) + (_time.perf_counter() - _tr)
            prev_gray = gray
            PROF["9_frame_total"] = PROF.get("9_frame_total", 0.0) + (
                _time.perf_counter() - _tg)

            if n_seen % 60 == 0:
                el = time.time() - t_start
                rate = el / max(n_seen, 1)
                eta = rate * max(n_proc / stride - n_seen, 0)
                log(f"  … {t:7.1f}s 已处理 {n_seen} 帧（{el:.0f}s，"
                    f"{rate*1000:.0f} ms/帧，剩余约 {eta/60:.1f} 分钟）", logpath)
        idx += 1

    # ── 收尾：还停在 WRITING 的板结案 ───────────────────────────
    for b in boards:                      # 活动量摘要：解释"为什么没有结案"
        tr = [r["add"] for r in b["state"].track]
        if tr:
            arr = sorted(tr)
            b["act"] = {
                "n": len(arr), "max": round(arr[-1], 4),
                "p90": round(arr[int(0.9 * len(arr))], 4),
                "median": round(arr[len(arr) // 2], 4),
                "add_hi": round(b["state"].add_hi, 4),
                "add_lo": round(b["state"].add_lo, 4),
                "n_over_hi": sum(1 for v in arr if v >= b["state"].add_hi),
            }
    for b in boards:                      # 宽限期没走完的就地定稿
        if b.get("pending") and b.get("edge_complete"):
            _finalize(b, idx / native_fps)
    for b in boards:
        if b.get("edge_complete"):
            for ev in b["state"].finish(idx / native_fps, b.get("last_obs")):
                b["events"].append({"name": ev.name, "t": ev.t, **ev.info})
                log(f"[板 {b['id']}] 片尾结案：t_done={ev.info['t_done']:.1f}s", logpath)
                capture(b, ring, outdir, args, idx / native_fps, ev.info, logpath, at_end=True)
        # 片尾把每块板的当前页关闭并推进到下一页。这里不生成空白页截图；
        # 所有板都推进页号；只有完整框的 WRITING 页会由 finish() 结案并捕获。
        ev = b["state"].flip_at_end(idx / native_fps)
        b["events"].append({"name": ev.name, "t": ev.t, **ev.info})
        b["accum"].reset_state()
        b["page_ink_ref"] = None
        b["page_merged"] = False
        log(f"[板 {b['id']}] 片尾翻页：s{ev.info['closed_state_id']:02d} → "
            f"s{ev.info['state_id']:02d}", logpath)
    cap.release()

    # 诊断：逐观测轨迹（add/rm/ink/vis/occ…）落盘，供离线分析状态机判据
    try:
        (outdir / "boards_diag").mkdir(exist_ok=True)
        for b in boards:
            (outdir / "boards_diag" / f"track_{b['tag']}.json").write_text(
                json.dumps(b["state"].track), encoding="utf-8")
    except Exception as e:                                        # noqa: BLE001
        log(f"⚠️ 轨迹落盘失败（{type(e).__name__}: {e}）", logpath)

    # ── 全局编号：按 t_done 排序（写完的先后），与文件名的 b/s 编号解耦 ──
    # 「只留非空页」：empty_board 的页没有图、对下游毫无价值 → 不进 boards，
    # 挪到 dropped_pages 留审计（drop_reason 一眼可查）；
    # 被挡/不完整的页仍留在 boards（有图有内容，只是 keep=false 供人工核对）。
    all_entries = [e for b in boards for e in b["entries"]]

    # ── 残痕页降级：翻页后没写任何新内容的页 ─────────────────────
    # 板擦翻页（用户规则：拿板擦擦=翻页）之后，老师可能直接去写别处，
    # 刚翻出的页上只有擦剩的残痕——判定特征：t_done == t_start（从开页
    # 到结案没有任何一次落笔让 t_last_change 前移）。实测 b00p00_s03：
    # 擦后 1.4s 选帧，残痕 + 时代帧合成 = 用户报"重影/怪内容"。这种页
    # 对下游没有价值，内容只是"上一页的残余"→ 不交付，进审计。
    # 放在最前面：别让它当折叠 keeper，也别给它做拼接。
    demoted = 0
    for e in all_entries:
        capture_times = [float(c["t_done"]) for c in (e.get("captures") or [])
                         if c.get("t_done") is not None]
        has_earlier_written_capture = (
            e.get("t_start") is not None
            and any(t_done < float(e["t_start"]) - 1.0
                    for t_done in capture_times))
        if (e.get("keep") and e.get("stem")
                and e.get("t_done") is not None and e.get("t_start") is not None
                and e["t_done"] == e["t_start"]
                # 解冻/片头已有的字不是擦板残痕；它们本来就在建页帧上。
                and e.get("origin") not in ("preexisting", "rebase_existing_ink")
                and not has_earlier_written_capture):
            e.update({"keep": False, "drop_reason": "no_new_content",
                      "image": None, "image_ocr": None, "image_src": None,
                      "image_revealed": None})
            demoted += 1
    if demoted:
        log(f"🧹 残痕页降级：{demoted} 页翻页后未写新内容 → dropped_pages 审计",
            logpath)
    # ── 落实合并标记：重复链折叠 ─────────────────────────────────
    # 运行中的标记会被被标记页自己的后续截图（entry.update）重置 keep/drop，
    # 而 duplicate_of 字段不受影响——收尾在这里统一落实。指针可能成链
    # （内容在面板间反复搬迁，"最新家"往往是几秒的碎片）：每条链只保留
    # 质量最高的快照作为交付页，其余全部入 dropped_pages。
    # ⚠️ 折叠前必须做**图像级校验**：运行时标记用的是 ring 引用（闭页那一刻
    #    的滑窗掩码），而交付的是页图（keeper 挑的**另一帧**）。滚动黑板上
    #    同一"页"的不同时代看到的是板面的不同窗口——ring 引用盖得住、页图
    #    盖不住，折掉就是丢内容（实测 b00p00_s04 的 s04 时代正文整块消失，
    #    用户报"缺少了好多页内容"）。盖不住的成员不折，独立交付——宁可
    #    多一页，不可丢内容。
    def _ink_of(stem: str):
        g = cv2.imread(str(outdir / "boards" / f"{stem}_ink.png"), 0)
        return (g > 60) if g is not None else None

    ents_by_stem = {}
    for e in all_entries:
        if e.get("stem"):
            ents_by_stem[e["stem"]] = e
    chain_done = set()
    for e in all_entries:
        if not e.get("duplicate_of") or e.get("stem") in chain_done:
            continue
        chain, cur, guard = [], e, 0
        while cur is not None and guard < 16:
            if cur.get("stem") in {c.get("stem") for c in chain}:
                break                                   # 环防御
            chain.append(cur)
            chain_done.add(cur.get("stem"))
            cur = ents_by_stem.get(cur.get("duplicate_of") or "")
            guard += 1
        cands = [m for m in chain
                 if m.get("drop_reason") in (None, "duplicate")]
        if not cands:
            continue
        keeper = max(cands, key=lambda x: (x.get("quality_score") or 0.0))
        kink = _ink_of(keeper["stem"])
        for m in chain:
            if m is keeper:
                m["keep"] = True
                m["drop_reason"] = None
                m.pop("duplicate_of", None)
            elif m.get("drop_reason") in (None, "duplicate"):
                # 截图次数少不代表内容重复；统一要求页图达到运行时的覆盖门槛。
                thr = args.page_cross_cover
                mink = _ink_of(m["stem"])
                if kink is None or mink is None:
                    cov = 0.0                           # 没图可验：保留，不能证实重复
                else:
                    cov = _cross_cover(mink, kink)      # 成员被 keeper 页图覆盖
                if cov < thr:
                    m["keep"] = True
                    m["drop_reason"] = None
                    m.pop("duplicate_of", None)
                    # 标记时 image 指针可能被清过且之后没有新截图回填——
                    # 文件在盘上（最后一次 capture 写的），把指针接回去，
                    # 否则收尾 prune 会把不折叠的页的文件误删。
                    m["image"] = f"boards/{m['stem']}.png"
                    m["image_ocr"] = f"boards/{m['stem']}_ocr.png"
                    m["image_src"] = f"boards/{m['stem']}_src.png"
                    m["image_revealed"] = f"boards/{m['stem']}_revealed.png"
                    log(f"    ⚠️ {m['stem']} 的页图只被 {keeper['stem']} 覆盖 "
                        f"{cov:.2f} < {thr:.2f}（ring 引用过线但页图盖不住，"
                        f"滚动黑板不同时代的窗口不同）→ 不折叠，独立交付", logpath)
                    continue
                # 有真实丢弃理由的成员（残影/被挡）保留原理由，不冒充重复
                m["keep"] = False
                m["drop_reason"] = "duplicate"
                m["duplicate_of"] = keeper["stem"]
                for k in ("image", "image_ocr", "image_src", "image_revealed"):
                    m[k] = None

    # 折叠/否决之后统一把 keep=true 条目的图指针接回去：运行中的标记会清
    # image 字段，若之后没有新截图回填（截图停在标记之前），指针悬空会让
    # 收尾 prune 把保留页的文件也删掉（实测 b00p00_s00：标记后无新截图，
    # 文件被误删）。文件在盘上（最后一次 capture 写的），接回即可。
    for e in all_entries:
        if e.get("keep") and not e.get("image"):
            e["image"] = f"boards/{e['stem']}.png"
            e["image_ocr"] = f"boards/{e['stem']}_ocr.png"
            e["image_src"] = f"boards/{e['stem']}_src.png"
            e["image_revealed"] = f"boards/{e['stem']}_revealed.png"

    # ── 定时采样、跨帧补遮挡、选出最佳单帧 ────────────────────────
    # 每个候选仍对应一个真实时刻；其他同页帧只填候选帧中不可见的像素，
    # 不再把不同时间的板面拼成滚动全景。放在折叠/否决之后，避免处理
    # 最终不交付的页。
    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    scale = max(1, int(getattr(args, "out_scale", 1)))
    for b in boards:
        hist = b.get("era_hist") or {}
        for e in b["entries"]:
            state_id = e.get("state_id")
            if not e.get("keep") or not e.get("stem"):
                continue
            # 结页候选与活动期定时样本合并去重。每个样本都带自己的逐像素
            # 可见掩码；人形/另一块板遮住的区域只允许由同 state_id 的可见帧填。
            samples = list(hist.get(state_id) or [])
            samples.extend((b.get("repair_views") or {}).get(state_id, []))
            unique = {}
            for sample in samples:
                if sample.get("img") is None or sample.get("vis") is None:
                    continue
                key = round(float(sample.get("t", 0.0)), 2)
                old = unique.get(key)
                if old is None or float(sample.get("q", 0.0)) > float(old.get("q", 0.0)):
                    unique[key] = sample
            cands = page_selection_samples(list(unique.values()),
                                           e.get("t_done"), e.get("t_erase"))
            result = select_repaired_view(cands)
            if result is None:
                continue
            score, img, src, picked_t, coverage, sharp, _ = result
            stem = e["stem"]
            cv2.imwrite(str(outdir / "boards" / f"{stem}.png"), img, png_fast)
            cv2.imwrite(str(outdir / "boards" / f"{stem}_src.png"), src, png_fast)
            ocr_img = to_ocr_image(
                img, args.polarity, scale=(2.0 / scale if scale > 1 else 2.0))
            cv2.imwrite(str(outdir / "boards" / f"{stem}_ocr.png"),
                        ocr_img, png_fast)
            e["out_size"] = [int(img.shape[1]), int(img.shape[0])]
            e["t_image_selected"] = picked_t
            e["image_selection_score"] = round(float(score), 5)
            e["image_repair_coverage"] = round(float(coverage), 4)
            e["image_sharpness"] = round(float(sharp), 1)
            e["image_repair_samples"] = len(unique)
            e["stitched"] = False
            log(f"[板 {b['id']}] {stem} 定时帧修复选优：{len(unique)} 张候选，"
                f"选中 t={picked_t:.2f}s，修复覆盖 {coverage:.3f}，"
                f"评分 {score:.3f} → {img.shape[1]}x{img.shape[0]}", logpath)

    kept_entries = [e for e in all_entries
                    if e.get("drop_reason") not in ("empty_board", "duplicate",
                                                    "no_new_content")]
    dropped_entries = [e for e in all_entries
                       if e.get("drop_reason") in ("empty_board", "duplicate",
                                                   "no_new_content")]
    for k, e in enumerate(sorted(kept_entries, key=lambda x: x.get("t_done") or 0), 1):
        e["id"] = k

    # ── 清掉"最后一次判定为丢弃"的图（同前缀一族）────────────────
    # 判空/判遮挡是**走到最后才知道**的：早先某次结案写了图（分数刚好超过门槛），
    # 后面发现这个 state 其实是空板 → 文件就留在盘上了。
    # 实测 `b01p00`：134~169s 那几次结案都过了门槛（板前垂着的笔在摆动），
    # 最后判空 → JSON 里 image=null，可 boards/ 里还躺着 5 个文件。
    # "空板不落盘"是硬要求，不能让它们混进 boards/，所以在写板表前统一清一遍。
    pruned = []
    for e in all_entries:
        if e.get("keep") and e.get("image"):
            continue
        stem = e.get("stem")
        if not stem:
            continue
        reason = e.get("drop_reason") or "filtered"
        review_files = preserve_review_candidate(
            stem, reason, board_id=e.get("board_id"),
            state_id=e.get("state_id"), drop_reason=e.get("drop_reason"))
        if review_files:
            e["review_images"] = review_files
        for f in sorted((outdir / "boards").glob(f"{stem}*.png")):
            f.unlink()
            pruned.append(f.name)
    if pruned:
        log(f"🧹 清掉 {len(pruned)} 个被丢弃 state 的图（例：{pruned[:4]}）", logpath)

    # ── boards.json ────────────────────────────────────────────
    wall = time.time() - t_start
    vid_s = n_seen * stride / native_fps
    timing = {
        "wall_s": round(wall, 1),
        "frames": n_seen,
        "ms_per_frame": round(wall / max(n_seen, 1) * 1000, 1),
        "video_s_processed": round(vid_s, 1),
        "speed_vs_realtime": round(vid_s / max(wall, 1e-9), 2),
        "stages_s": {k: round(v, 1) for k, v in
                     sorted(PROF.items())} if args.profile else None,
    }
    payload = {
        "video": str(video), "duration_s": round(n_total / native_fps, 1),
        "timing": timing,
        "activity": {(b.get("tag") or f"b{b['id']:02d}"): b.get("act")
                     for b in boards},
        "processed": {"start": args.start, "duration": args.duration,
                      "fps": native_fps / stride, "frames": n_seen},
        "params": {k: (str(v) if isinstance(v, Path) else v)
                   for k, v in vars(args).items() if k not in ("video", "outdir")},
        "units": "「页」= 一块面板在两次擦板之间的一次状态（state）：擦板翻页、"
                 "部分擦除续页（滑窗墨迹掩码自动淡出被擦笔画）、滑走又滑回且内容"
                 "一致（包含度≥0.6 或 IoU≥0.5，不限时）也续页。boards 只留非空页；"
                 "空页进 dropped_pages 留审计。id 按结案先后编号，revision 是"
                 "同一页内第几次截图。⚠️ 交付契约：01 只出原生面板分辨率的页图，"
                 "精细裁剪/统一尺寸/缩放放到流水线最末端统一做。",
        "n_boards": len(kept_entries),
        "boards": sorted(kept_entries, key=lambda x: x["id"]),
        "dropped_pages": dropped_entries,
        "events": [{"board_id": i, "tag": b.get("tag"), **ev}
                   for i, b in enumerate(boards)
                   for ev in b["events"]],
    }
    if review_candidates:
        (review_dir / "index.json").write_text(
            json.dumps(review_candidates, ensure_ascii=False, indent=2),
            encoding="utf-8")
    (outdir / "boards.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (cut_dir / "board_boxes.json").write_text(json.dumps({
        "source_tracks": str(tracks_path),
        "edge_gap_s": args.edge_gap_s,
        "incomplete_policy": "freeze all per-board accumulation, event, finalize, and candidate-frame operations",
        "samples": edge_box_history,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"✅ 板表 → {outdir/'boards.json'}（{payload['n_boards']} 块）", logpath)
    # 收尾去重：被遮挡误判的擦板会交付几张内容相同的页（data/2：b01e01 s01~s04）
    if getattr(args, "page_dedup", True):
        try:
            from page_dedup import dedup_boards
            n_dup = dedup_boards(outdir, log=lambda m: log(m, logpath))
            if n_dup:
                log(f"✅ 收尾去重：并掉 {n_dup} 页内容相同的页（挪到 boards_dup/）", logpath)
        except Exception as e:                                # noqa: BLE001
            log(f"⚠️ 收尾去重失败（boards.json 保持原样）：{type(e).__name__}: {e}", logpath)

    if args.profile:
        total = time.time() - t_start
        log("── 阶段耗时 ──", logpath)
        for k in sorted(PROF):
            log(f"   {k:20s} {PROF[k]:8.1f}s  ({PROF[k]/max(total,1e-9)*100:4.1f}%)", logpath)
        log(f"   {'其它(采样/结案/落盘)':20s} "
            f"{total - sum(PROF.values()):8.1f}s", logpath)
        log(f"   {'合计':20s} {total:8.1f}s（{n_seen} 帧，"
            f"{total/max(n_seen,1)*1000:.0f} ms/帧）", logpath)
        (outdir / "profile.json").write_text(json.dumps(
            {"total_s": round(total, 1), "frames": n_seen,
             "ms_per_frame": round(total / max(n_seen, 1) * 1000, 1),
             "stages": {k: round(v, 1) for k, v in PROF.items()}},
            ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.no_diag:
        try:
            from diagnostics import plot_board, plot_overview
            for b in boards:
                if b["entries"] or b["state"].track:
                    p = plot_board(b, outdir / "boards_diag" / f"board_{b['id']:04d}.png")
                    log(f"   诊断图 {p}", logpath)
            plot_overview(boards, outdir / "boards_diag" / "_overview.png")
        except Exception as e:                                    # noqa: BLE001
            log(f"⚠️ 诊断图生成失败（不影响产物）：{type(e).__name__}: {e}", logpath)

    log(f"完成：{n_seen} 帧 / {wall:.0f}s（{timing['ms_per_frame']} ms/帧；"
        f"处理了 {vid_s/60:.1f} 分钟视频，约 {timing['speed_vs_realtime']}× 实时）", logpath)
    if not getattr(args, "post_analysis", True):
        log(f"✅ 板边框已用于逐帧处理（跳过轨迹重绘/换位检测；需要时去掉 --no-post-analysis）", logpath)
        return 0
    try:
        for plotter in ("replot.py", "bands.py"):
            result = subprocess.run([sys.executable, str(HERE / "board_cut" / plotter),
                            "--tracks", str(tracks_path), "--out",
                            str(cut_dir / ("trajectory_v2.png" if plotter == "replot.py"
                                           else "trajectory_bands.png"))],
                           cwd=ROOT, check=False)
            if result.returncode:
                log(f"⚠️ {plotter} 返回 {result.returncode}", logpath)
        for cabinet in edge_gate.cabinets:
            cmd = [sys.executable, str(HERE / "board_cut" / "detect_swap.py"),
                   "--video", str(video), "--tracks", str(tracks_path),
                   "--cabinet", cabinet]
            swap_limit = (args.start + args.duration if args.duration > 0
                          else n_total / native_fps)
            cmd += ["--limit", str(swap_limit)]
            result = subprocess.run(cmd, cwd=ROOT, check=False)
            if result.returncode:
                log(f"ℹ️ {cabinet} 换位检测没有产出确认结果", logpath)
        log(f"✅ 板边框已用于逐帧处理；轨迹与换位分析见 {cut_dir}", logpath)
    except OSError as e:
        log(f"⚠️ 轨迹图/换位报告生成失败（逐帧完整框门控已生效）：{e}", logpath)
    return 0


# ═══════════════════════════════════════════════════════════════ 结案
def stitch_surface(picks, supplements=None):
    """把同一页的多个时代帧拼成完整板面（纵向平移全景）。

    滚动黑板把整块板面**分批**送进 quad：单帧只见当时的窗口，其他窗口的
    内容全丢（用户报"漏了右边黑板的部分内容"）。相邻时代窗口重叠大，逐对
    FFT 估纵向位移再累加成板面坐标；相关峰太弱（整板滑过、无重叠）按上一
    步方向延续。

    ⚠️ 合成用**分层覆盖**（基底 = 墨迹最多的时代整帧，其他时代只填基底没
    有的行带），不要用均值：各时代帧之间有 1~2px 的对齐残差（warp 抖动，
    且只估纵向），均值一叠就是全图重影——实测五张交付页全糊（用户报
    "所有照片都很糊了"）。分层覆盖每个像素只来自一个单帧，锐度与单帧一致。

    ⚠️ 只有**真正扩展覆盖面**的时代才参与行带拼接（新行 ≥ 0.15×H）：滚动黑板
    常常转回**同一窗口**（位移≈0 但带 ±几px 噪声）——把回归时代当新行带，
    会把十几帧不同时刻的图切成细条马赛克，接缝错位=神秘花纹、字被切开=糊
    （用户报 b00p10_s00"字迹很糊、有神秘花纹"）。

    ⚠️ 同窗回归时代用于**遮挡修复（只补缺，不覆写）**：前板（另一面板）
    滚动时会停在半途遮住本板，选中帧的被遮区域在别的时代可见（用户报
    b00p00_s03"有重影、被移动黑板遮挡"）。基底可见的像素锁定不动（内容
    与锐度来自一个单帧），只有基底 vis=False 的像素才从其他时代里"看得见"
    它的帧补（从新到旧取第一个）；全程没人看见的像素保留基底的中值板
    填充。⚠️ 不能全图按可见度覆写——同一窗口的不同时代往往不是同一内容
    状态（滚动黑板转走又转回），全图覆写=把几十个时代打成马赛克（用户报
    b01p10_s12 很糊，46 个时代）。
    返回 (拼接图, 墨迹并集)；可用时代不足返回 None。
    """
    picks = [p for p in picks
             if p.get("img") is not None and p.get("ink") is not None]
    supplements = supplements or []
    if not picks:
        return None
    H, W = picks[0]["ink"].shape[:2]
    pos, last_dy = [0], 0
    for a, c in zip(picks, picks[1:]):
        corr = np.fft.irfft2(
            np.fft.rfft2(c["ink"].astype(np.float32), s=(H, W))
            * np.conj(np.fft.rfft2(a["ink"].astype(np.float32), s=(H, W))))
        peak, base_e = float(corr.max()), float(corr.mean()) + 1e-6
        dy_col = int(np.unravel_index(np.argmax(corr), corr.shape)[0])
        dy = dy_col - H if dy_col >= H // 2 else dy_col
        if peak < 4.0 * base_e:      # 相邻时代无重叠（整板滑过）：延续原方向
            dy = last_dy
        dy = max(-int(0.45 * H), min(int(0.45 * H), dy))
        last_dy = dy
        pos.append(pos[-1] + dy)
    # 选参与拼接的时代：按墨迹量从大到小，窗口对已覆盖范围的新行 ≥ 0.15×H
    # 才收——同一窗口的回归时代弃用。
    # 基底 = **最锐**的时代，不是墨迹最多的：运动模糊会把笔画摊宽，墨迹
    # 像素反而更多——按墨迹选正好挑中最糊的帧（用户报 b01p10_s12 很糊，
    # 成品 Laplacian 242 vs 单帧 626）。锐度用整图 Laplacian 方差，与用户
    # 感知一致；拼接输出的每个像素都来自某个单帧，基底锐 = 全图锐。
    def _era_sharp(p):
        g = cv2.cvtColor(p["img"], cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(g, cv2.CV_64F).var())
    base_i = max(range(len(picks)), key=lambda k: _era_sharp(picks[k]))
    chosen, cov_top, cov_bot = [base_i], pos[base_i], pos[base_i] + H
    for i in sorted(range(len(picks)), key=lambda k: -picks[k]["ink"].sum()):
        if i == base_i:
            continue
        p0, p1 = pos[i], pos[i] + H
        new_rows = max(0, p1 - cov_bot) + max(0, cov_top - p0)
        if new_rows >= 0.15 * H:
            chosen.append(i)
            cov_top, cov_bot = min(cov_top, p0), max(cov_bot, p1)
    # 同窗回归时代：做可见度优先合成（见 docstring），不做行带
    rest = [i for i in range(len(picks))
            if i not in chosen and picks[i].get("vis") is not None]
    if len(chosen) < 2 and not rest and not supplements:
        return None
    top, bot = cov_top, cov_bot
    sh = bot - top
    # 分层覆盖：基底优先，其余按顺序补空
    out = np.full((sh, W, 3), 255.0, np.float32)
    inku = np.zeros((sh, W), bool)
    filled = np.zeros((sh, W), bool)
    for i in chosen:
        y = pos[i] - top
        m = ~filled[y:y + H]
        out[y:y + H][m] = picks[i]["img"][m]
        filled[y:y + H] = True
        inku[y:y + H] |= picks[i]["ink"]
    if rest:
        # 遮挡修复（只补缺，不覆写）：基底**可见**的像素锁定不动——内容和
        # 锐度都来自这一个单帧；只有基底看不见的像素（被前板挡住/被人挡）
        # 才从其他时代里"看得见"它的帧补（从新到旧取第一个）。
        # ⚠️ 旧实现"从新到旧全图覆写"是错的：同一窗口的不同时代往往不是
        #    同一内容状态（滚动黑板转走又转回，中间写了新内容），全图覆写
        #    会把几十个时代打成马赛克，成品一团糊（用户报 b01p10_s12 很糊，
        #    该页 46 个时代）。
        yb = pos[base_i] - top
        base_vis = picks[base_i].get("vis")
        if base_vis is not None and 0 <= yb <= sh - H:
            need = ~base_vis                       # 基底没看见的像素
            for i in sorted(rest, key=lambda k: -picks[k]["t"]):
                y = pos[i] - top
                if y < 0 or y + H > sh:
                    continue
                vis = picks[i]["vis"]
                m = need & vis
                if not m.any():
                    continue
                out[yb:yb + H][m] = picks[i]["img"][m]
                need &= ~vis                       # 已补的像素不再重复补
    # 页面活动期间采集的后续视图不参与滑板位移估计：它们与结案帧处于
    # 同一固定面板坐标系，只用于填补基底被遮挡的位置，避免老师残留。
    if supplements:
        yb = pos[base_i] - top
        base_vis = picks[base_i].get("vis")
        if base_vis is not None and 0 <= yb <= sh - H:
            # 人物分割边界常比实际轮廓窄几像素；在隐藏区周围留一圈小
            # 修补带，使用同页无遮挡帧补齐轮廓边缘的残留。
            radius = max(2, int(round(0.024 * W)))
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            hidden = ~base_vis
            need = cv2.dilate(hidden.astype(np.uint8), kernel) > 0
            # 只在遮挡区外沿渐隐，遮挡核心仍完全由无遮挡帧替换；这样
            # 不会留下硬边补丁，也不会把人物混回核心区域。
            outside_dist = cv2.distanceTransform(
                (~hidden).astype(np.uint8), cv2.DIST_L2, 3)
            blend_alpha = np.ones((H, W), np.float32)
            blend_alpha[~hidden] = np.clip(
                1.0 - outside_dist[~hidden] / float(radius), 0.0, 1.0)
            for sample in sorted(supplements, key=lambda p: -p["t"]):
                vis = sample.get("vis")
                if vis is None or vis.shape != (H, W):
                    continue
                m = need & vis
                if m.any():
                    target = out[yb:yb + H]
                    alpha = blend_alpha[m, None]
                    target[m] = np.clip(
                        target[m].astype(np.float32) * (1.0 - alpha)
                        + sample["img"][m].astype(np.float32) * alpha,
                        0, 255).astype(np.uint8)
                    need &= ~vis
    return out.astype(np.uint8), inku


def _cross_cover(ref: np.ndarray, cur: np.ndarray) -> float:
    """跨面板尺度归一覆盖：ref 的墨迹有多少被 cur 的墨迹（膨胀 5px）盖住。

    移黑板会把整块内容从一块面板的区域搬进另一块面板的区域，但两块面板的
    quad 尺寸不同，warp 归一后同一块内容在各自画布里的**比例**不同——平移
    对齐吃不掉尺度差（实测同内容直接比只有 0.29）。逐尺度（0.6~1.6×）缩放
    ref、FFT 对齐、取最高覆盖率。
    离线标定（输出分辨率、9px 核）：真·跨面板 0.79；同板不同 era 真新页
    0.69；跨物理板稠密页 0.64；残影 0.00。门槛 0.75（--page-cross-cover），
    余量 0.04~0.06，是所有合并判据里最紧的一个——标定数据见 README。
    """
    H, W = cur.shape
    dc = cv2.dilate(cur.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    best = 0.0
    for s in np.arange(0.6, 1.65, 0.1):
        rw, rh = max(8, int(W / s)), max(8, int(H / s))
        r = cv2.resize(ref.astype(np.uint8), (rw, rh),
                       interpolation=cv2.INTER_NEAREST) > 0
        if r.sum() < 30:
            continue
        corr = np.fft.irfft2(
            np.fft.rfft2(r.astype(np.float32), s=(H, W))
            * np.conj(np.fft.rfft2(cur.astype(np.float32), s=(H, W))))
        dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
        M = np.float32([[1, 0, dx if dx < W // 2 else dx - W],
                        [0, 1, dy if dy < H // 2 else dy - H]])
        al = cv2.warpAffine(r.astype(np.uint8), M, (W, H),
                            flags=cv2.INTER_NEAREST) > 0
        if al.sum() < 0.8 * r.sum():
            continue                      # 参照页必须基本落在画面内
        best = max(best, int((al & dc).sum()) / max(int(al.sum()), 1))
    return best


def _align_to_ref(ref: np.ndarray, cur: np.ndarray):
    """把 cur 平移对齐到 ref（竖直/水平滑板会把同一内容平移后送回来）。

    FFT 互相关找峰 → warpAffine 平移（不回卷，越界内容丢弃）。峰位移超过
    0.2×边长视为不可信（实测：真滑回 ≤19px，残影误配会出现 60~85px 的大
    位移），只保留 0 平移候选。返回 (对齐后的 cur, (dx, dy))。
    """
    H, W = ref.shape
    rf = ref.astype(np.float32)
    cf = cur.astype(np.float32)
    corr = np.fft.irfft2(np.fft.rfft2(rf) * np.conj(np.fft.rfft2(cf)))
    dy, dx = np.unravel_index(np.argmax(corr), corr.shape)
    if dy > H // 2:
        dy -= H
    if dx > W // 2:
        dx -= W
    cands = [(0, 0)]
    if abs(dx) <= 0.2 * W and abs(dy) <= 0.2 * H:
        cands += [(int(dx), int(dy)), (int(-dx), int(-dy))]
    best = None
    for sx, sy in cands:
        M = np.float32([[1, 0, sx], [0, 1, sy]])
        al = cv2.warpAffine(cur.astype(np.uint8), M, (W, H),
                            flags=cv2.INTER_NEAREST) > 0
        sc = int((al & ref).sum())
        if best is None or sc > best[0]:
            best = (sc, al, (sx, sy))
    return best[1], best[2]


def capture(board: dict, ring: deque, outdir: Path, args, t: float,
            info: dict, logpath: Path, at_end: bool = False,
            final: bool = True) -> None:
    """在选帧窗口里挑一帧最干净最清晰的，合成整板图并落盘。

    final=False → provisional：settle 当下先出一张（entry.status=pending），
                  随后进入定稿宽限期（--final-wait）；
    final=True  → 定稿：用 [t_done−pick_back, 现在] 的全窗口重合成并覆盖，
                  status=final（到时/新落笔/擦板/离场/片尾时触发）。
    """
    t_done = float(info.get("t_done", t))
    lo, hi = t_done - args.pick_back, t
    cands = [r for r in ring if lo <= r["t"] <= hi]
    if not cands:
        cands = list(ring)[-3:]
    if not cands:
        return

    bid = board["id"]
    key = board.get("tag") or f"b{bid:02d}"   # ring 按 tag 存取（id 会因切分重排）

    def score(r: dict) -> float:
        o = r["obs"].get(key)
        if o is None:
            return -1.0
        return page_frame_score(o.vis_frac, r["sharp"].get(key, 0.0))

    best = max(cands, key=score)
    quad = best["quads"].get(key)
    obs = best["obs"].get(key)
    if quad is None or obs is None:
        return

    # 目录：一个 state 一个 id（续写时覆盖同名文件、revision+1）
    state_id = int(info.get("state_id", 0))
    pre_existing = (t_done <= args.start + 10.0 and obs.ink_frac >= 0.03)
    rebased_existing = board.get("rebase_existing_state") == state_id
    entry = next((e for e in board["entries"] if e["state_id"] == state_id), None)
    if entry is None:
        entry = {"board_id": bid, "state_id": state_id, "id": 0,
                 "board_key": f"{bid}#{state_id}", "captures": [],
                 "status": "final" if final else "pending",
                 "origin": ("rebase_existing_ink" if rebased_existing else
                            "preexisting" if pre_existing else "written")}
        board["entries"].append(entry)
    # ⚠️ revision 要在这里就落定：下面"空板不落盘/不如旧图"两条早退分支都要写它，
    #    否则第一次结案就判空板时 KeyError（实测踩过）。
    entry["revision"] = int(info.get("revision", entry.get("revision", 1)))
    story = board.get("tag", f"b{bid:02d}")
    stem = f"{story}_s{state_id:02d}"           # 面板+状态命名，避免互相覆盖
    entry["stem"] = stem                        # 收尾清理要按前缀找同族文件
    entry["id"] = 0                             # 全局序号最后统一按 t_done 分配


    seen = board["accum"].seen_mask()
    ink = board["accum"].ink_mask
    # 判空看「细笔画」而不是墨迹总量：垂在板前的笔、以及板被幕布/另一块板盖住
    # 一截时露出来的白边，都会在空板上刷出大块假墨迹（详见 accum.ink_frac_stroke）。
    vis_best = best["vis"].get(key)
    ink_clean = board["accum"].ink_frac_stroke(vis_best)
    min_ink = (min(args.min_ink, args.edge_rebase_min_ink)
               if rebased_existing else args.min_ink)
    empty = ink_clean < min_ink
    degraded = empty
    why = "empty_board" if empty else None
    # 完整性：墨迹像素中「至少被看清过一帧」的比例。整段被挡的板在这里显形；
    # provisional 阶段不拿它判死（还有宽限期可以等），只在定稿时把关。
    cov = float((seen & ink).sum()) / max(1, int(ink.sum()))
    if final and not degraded and cov < args.min_coverage:
        degraded, why = True, "incomplete"

    # 空板不落盘：一块没写东西的板对下游毫无价值，写出来只会污染 boards/ 目录。
    #   （要留证据就用 --keep-empty；JSON 里无论如何都会记一条 drop_reason=empty_board）
    if empty and not args.keep_empty:
        entry["captures"].append({"t_done": t_done, "t_picked": best["t"],
                                  "revision": entry["revision"],
                                  "vis": round(obs.vis_frac, 3),
                                  "ink": round(obs.ink_frac, 4),
                                  "ink_stroke": round(ink_clean, 4),
                                  "skipped": "empty_board"})
        entry.update({"image": None, "keep": False, "drop_reason": "empty_board",
                      "status": "final" if final else "pending",
                      "t_done": t_done, "ink_frac": round(obs.ink_frac, 4),
                      "ink_frac_stroke": round(ink_clean, 4),
                      "ink_coverage": round(cov, 3),
                      "component": board.get("comp"), "panel": board.get("panel"),
                      "quality_score": round(float(ink_clean), 5)})
        log(f"    ⚠️ 空板（墨迹 {obs.ink_frac:.3f}，细笔画 {ink_clean:.3f} "
            f"< {min_ink}）→ 不落盘，只在板表记一笔", logpath)
        return
    # 同一 state 会反复结案（每次停笔都算一次）。**只留更好的一张**：
    #   新的是好的、旧的不好 → 覆盖；否则比质量分；都不如旧的就不覆盖。
    # 质量分加入完整性项：coverage 低（半张板整段被挡）的候选会被压下去，
    # 宽限期里"露得更全"的那次结案才能赢。
    q = page_revision_score(ink_clean, obs.vis_frac, cov)
    if final:
        # 定稿窗口 ⊇ provisional 窗口 → 分数不会更低；允许并列（≥）以覆盖为终稿
        improves = ((not degraded and not entry.get("keep", False))
                    or q >= entry.get("quality_score", -1.0))
    else:
        improves = ((not degraded and not entry.get("keep", False))
                    or q > entry.get("quality_score", -1.0))
    improves = improves or newer_revision_wins(
        entry["revision"], entry.get("kept_revision"), obs.vis_frac, cov,
        degraded, args.min_coverage)
    # 时代帧也要走合成路径：拼接需要**每个时代**的最佳帧，而不是只有比
    # 全页历史最佳更好的那几个（实测 b01p10_s01 约 20 个时代只收到 2 帧，
    # 板面大半还是丢了）。多时代页的成品最终由收尾 stitch_surface 覆盖，
    # 单帧被"较差"时代帧覆盖无害。
    _eh = board.setdefault("era_hist", {}).setdefault(state_id, [])
    _cur = _eh[-1] if _eh else None
    _era_new = _cur is None or entry["revision"] == 1
    _era_better = (not _era_new) and q > _cur.get("q", -1.0)
    if entry.get("image") and not (improves or _era_new or _era_better):
        entry["status"] = "final" if final else "pending"
        entry["captures"].append({"t_done": t_done, "t_picked": best["t"],
                                  "revision": entry["revision"],
                                  "vis": round(obs.vis_frac, 3),
                                  "ink_cov": round(cov, 3),
                                  "quality": round(q, 5),
                                  "skipped": why or "worse"})
        log(f"    ⚠️ rev={entry['revision']} 不如已留的那张（质量 {q:.4f} ≤ "
            f"{entry.get('quality_score', -1):.4f}，{why or 'ok'}）→ 不覆盖", logpath)
        return
    # 高分辨率：成品 = 结算窗口内的**板本地中值板**
    #   · 老师在窗口里走动 → 被中值抹掉
    #   · 已经写好的字在窗口里静止 → 被中值保留
    #   （只看 ink mask 合成会把"课前就写在板上"的内容当背景吃掉——实测踩过）
    # 成品画布的长宽比取**面板自己的固定画布**（它由面板矩形决定），
    # 不再用 canvas_for(当帧四边形) —— 后者会让同一块面板在不同状态下
    # 输出不同的长宽比（同一面板 156 高 vs 310 高就是这么来的）。
    bw_c, bh_c = board["canvas"]
    # 成品宽度 ≤ out_width，且**不超过面板在选中帧里的原生宽度**——
    # 1080p 里面板往往只有 ~1100–1400px 宽，固定 1600 出口等于把整图
    # 单应放大 1.2~1.4 倍，全图先糊一档（"字体过糊"的第一根因）。
    native_w = 0.5 * (float(np.linalg.norm(quad[1] - quad[0]))
                      + float(np.linalg.norm(quad[2] - quad[3])))
    want_w = native_w if args.out_width <= 0 else min(args.out_width, native_w)
    out_w1 = max(320, int(round(want_w / 8.0)) * 8)  # 8 的倍数，编解码友好
    scale = max(1, int(getattr(args, "out_scale", 1)))
    canvas1 = (out_w1, max(60, int(round(out_w1 * bh_c / bw_c))))
    canvas_out = (out_w1 * scale,
                  max(60, int(round(out_w1 * scale * bh_c / bw_c))))
    Hm = board_homography(quad, canvas_out)
    local_color = warp_to_local(best["frame"], Hm, canvas_out)
    plate = median_plate(board["plate_buf"], canvas_out)
    if args.sharp_composite:
        # 对齐多帧中值合成（治"字体过糊/重影"）：ECC 两轮对齐 + 融合单次重采样，
        # 基底用对齐后的帧重建——单帧内部不可能重影，中值去噪又比任何单帧干净
        # （详见 aligned_median_composite；--out-scale 2 = 真 2× 多帧超分）。
        board_bgr = aligned_median_composite(plate, canvas_out, canvas1,
                                             key, cands, args=args)
    elif plate is None:
        board_bgr = local_color
    else:
        # 旧合成：选中帧为主，瞬时物体/看不见处用中值板填。
        # ⚠️ 中值板是"跨帧中值"，必然比单帧糊一点；而单帧又可能被老师挡住。
        diff = np.abs(local_color.astype(np.int16)
                      - plate.astype(np.int16)).max(axis=2)
        transient = (diff > args.transient_thr).astype(np.uint8)
        transient = cv2.dilate(transient, np.ones((5, 5), np.uint8)) > 0
        board_bgr = local_color.copy()
        board_bgr[transient] = plate[transient]
    if plate is not None:
        vis_pick = best["vis"].get(key)
        if vis_pick is not None:
            board_bgr = fill_hidden_from_history(board_bgr, vis_pick, plate)
    heat = heat_image(board["accum"].seen_mask(), max(1, board["accum"].n_obs), canvas_out)
    # 裁掉"颜色明显不是板面"的边（天花板/时钟/粉笔槽）。
    # ⚠️ 裁剪框**只求一次**，成品 / _src / 热图一起裁 —— 否则会出现
    #    "成品比 _src 少一块"，看起来就像漏切了板（这是上一版的真实 bug）。
    if args.tighten:
        box = tighten_box(board_bgr)
        if box is not None:
            x0, y0, x1, y1 = box
            board_bgr = board_bgr[y0:y1, x0:x1]
            local_color = local_color[y0:y1, x0:x1]
            heat = heat[y0:y1, x0:x1]
    if args.sharpen > 0:
        # 保守 USM：只补一点高频，参数原样写进 boards.json，可复现可回退
        blur = cv2.GaussianBlur(board_bgr, (0, 0), 1.2)
        board_bgr = np.clip(
            board_bgr.astype(np.float32)
            + args.sharpen * (board_bgr.astype(np.float32) - blur),
            0, 255).astype(np.uint8)
    # 成品已是 2× 超分时 OCR 图不再放大（总量仍 ≈ 原生 ×2）
    ocr_bgr = to_ocr_image(board_bgr, args.polarity,
                           scale=(2.0 / scale if scale > 1 else 2.0))


    png_fast = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ink_out = cv2.resize(board["accum"].ink_mask.astype(np.uint8),
                         (board_bgr.shape[1], board_bgr.shape[0]),
                         interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(outdir / "boards" / f"{stem}.png"), board_bgr, png_fast)
    cv2.imwrite(str(outdir / "boards" / f"{stem}_ocr.png"), ocr_bgr, png_fast)
    cv2.imwrite(str(outdir / "boards" / f"{stem}_src.png"), local_color, png_fast)
    cv2.imwrite(str(outdir / "boards" / f"{stem}_revealed.png"), heat, png_fast)
    cv2.imwrite(str(outdir / "boards" / f"{stem}_ink.png"), ink_out * 255, png_fast)

    # 同一页收集代表帧，以及之后补充了新可见像素的帧。收尾时用这些后续视图
    # 修复早期被人/另一块板挡住的区域；历史按 state_id 分开，不能跨擦板借图。
    # The visibility mask must describe the same ring frame as board_bgr; using
    # the current frame here mislabels hidden pixels when best is picked earlier.
    vis_cur = best["vis"].get(key)
    vis_out = (cv2.resize(vis_cur.astype(np.uint8),
                          (board_bgr.shape[1], board_bgr.shape[0]),
                          interpolation=cv2.INTER_NEAREST).astype(bool)
               if vis_cur is not None else None)
    eh = board.setdefault("era_hist", {}).setdefault(state_id, [])
    remember_repair_sample(
        eh, {"img": board_bgr.copy(), "ink": ink_out.astype(bool),
             "vis": vis_out, "q": q, "t": best["t"],
             "sharp": float(best["sharp"].get(key, 0.0))})

    entry.update({
        "t_start": board["state"].t_start,
        "t_last_change": board["state"].t_last_change,
        "t_done": t_done,
        "t_picked": best["t"],
        "image": f"boards/{stem}.png",
        "image_ocr": f"boards/{stem}_ocr.png",
        "image_src": f"boards/{stem}_src.png",
        "image_revealed": f"boards/{stem}_revealed.png",
        "revealed_frac": float((seen & ink).sum()) / max(1, int(ink.sum())),
        "visible_frac_at_pick": round(obs.vis_frac, 3),
        "person_frac_at_pick": round(obs.occ_frac, 3),
        "ink_frac": round(obs.ink_frac, 4),
        "ink_frac_stroke": round(ink_clean, 4),
        "ink_px": int(ink.sum()),
        "tracking_conf_at_pick": round(obs.conf, 3),
        "sharpness": round(best["sharp"].get(key, 0.0), 1),
        "revision": int(info.get("revision", entry.get("revision", 1))),
        "at_end": bool(info.get("at_end", at_end)),
        "origin": entry.get("origin"),
        "component": board.get("comp"),
        "panel": board.get("panel"),
        "edge_box_id": board.get("edge_box_id"),
        "keep": not degraded,
        "drop_reason": why,
        "quality_score": round(max(q, entry.get("quality_score", -1.0)), 5),
        "kept_revision": entry["revision"],
        "status": "final" if final else "pending",
        "ink_coverage": round(cov, 3),
        "out_size": [int(board_bgr.shape[1]), int(board_bgr.shape[0])],
        "sharpen": round(float(args.sharpen), 3),
    })
    entry["captures"].append({"t_done": t_done, "t_picked": best["t"],
                              "revision": entry["revision"],
                              "vis": round(obs.vis_frac, 3)})
    if degraded:
        log(f"    ⚠️ {why}（墨迹 {obs.ink_frac:.3f}/剔除后 {ink_clean:.3f}，"
            f"遮挡 {obs.occ_frac:.2f}）→ keep=false，图仍留下供人工核对", logpath)
    log(f"    → {stem}.png  选中帧 t={best['t']:.1f}s  "
        f"可见 {obs.vis_frac:.2f}  遮挡 {obs.occ_frac:.2f}  "
        f"墨迹 {obs.ink_frac:.3f}  覆盖 {cov:.2f}  "
        f"rev={entry['revision']}  [{entry['status']}]", logpath)


if __name__ == "__main__":
    raise SystemExit(main())

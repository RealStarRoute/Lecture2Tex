#!/usr/bin/env python
"""① 整板采集 v2：先粗扫、后精修（scan → paginate → render）。

旧主线（capture.py）逐帧跑检测器、逐帧跟踪板框/累积/判事件：2 小时课 ~1.5 万帧 × 120ms。
这里换个问法——不问「这一帧里板在哪、发生了什么」，而问「整节课里每块板面有过哪几页、
每页最后一次看清是什么时候」：

1. **校准**（十来帧）：检测器只在全片抽样帧上跑，学出板面颜色和大致位置（ROI）。
2. **粗扫**（1 fps、960 宽、分段并行解码）：每帧几毫秒——按颜色分出 板面 / 粉笔 / 遮挡，
   行剖面切出每块板（几块、什么形状、推拉到哪，都从画面直接读），全帧压成 240 宽的
   墨迹/遮挡网格。整节课变成几百 MB 的小数组。
3. **分页**（只在小数组上算）：每块板的墨迹大面积消失 = 擦板，擦之前 = 一页；
   板被推走/换位后按内容认回原页。
4. **精修**（每页只取几帧原图）：每个像素取「擦板前最后一次没被挡住」的画面。
   机位固定 → 不配准、不多帧平均，不糊。

    python boardscan.py data/2/2.mp4 --outdir data/2_v2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

WS = 960          # 粗扫分辨率（宽）
GRID = 4          # 网格：WS/GRID = 240 宽
SEP = 0.80        # 一行/列里非板面比例 ≥ 它 = 分隔（横梁/边框）
TOPHAT_K = 13
OCC_OPEN = 17        # 遮挡开运算核（粗扫分辨率）
INK_THR = 18
EDGE_SEGS = 8


# ───────────────────────────────────────────────────────────── 1. 校准
def _is_sidebar_ppt_frame(gray: np.ndarray) -> tuple[bool, int | None]:
    """检测「左 PPT + 右全高深色栏目」布局（如信物录播），返回 (是否分栏PPT, 分界列 x)。"""
    H, W = gray.shape[:2]
    col = gray.mean(axis=0).astype(np.float32)
    bx0, bx1 = int(W * 0.60), int(W * 0.85)
    best_drop, best_bx = -1e9, None
    best_right = 255.0
    for bx in range(bx0, bx1):
        left = float(col[max(0, bx - 5):bx].mean())
        right = float(col[bx:].mean())
        drop = left - right
        if drop > best_drop:
            best_drop, best_bx, best_right = drop, bx, right
    return (best_drop > 70.0 and best_right < 120.0), best_bx


def _is_real_blackboard_det(b, gray: np.ndarray, H: int, W: int) -> bool:
    """判断检测框是否为真正的教室黑板（排除投影亮银幕与画中画小窗里的迷你黑板）。"""
    if getattr(b, "label", None) != "blackboard":
        return False
    x0, y0, x1, y1 = [int(v) for v in b.bbox]
    x0, x1 = max(0, x0), min(W, x1)
    y0, y1 = max(0, y0), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return False
    area_frac = ((x1 - x0) * (y1 - y0)) / max(1, H * W)
    if area_frac < 0.03:
        return False
    sub = gray[y0:y1, x0:x1]
    if not sub.size:
        return False
    # 降下的亮白银幕有时会被低置信度误标为 blackboard（实测 gray≈157+），用中位亮度剔除
    return float(np.median(sub)) <= 145.0


def detect_pip_corner(frames: list[np.ndarray]) -> list[int] | None:
    """在全屏 PPT 抽样帧中定位角落悬浮的现场摄像头画中画矩形 [x0, y0, x1, y1]（原图坐标）。

    利用画中画窗口与 PPT 画面之间锐利的 L 形直边梯度（横边 + 竖边均强，且竖边在窗口底/顶
    结束而不贯穿整幅画面），同时支持四角任意位置，零硬编码坐标。
    """
    if not frames:
        return None
    H, W = frames[0].shape[:2]
    if H < 64 or W < 64:
        return None
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames]
    gx_m = np.median([np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)) for g in grays], axis=0)
    gy_m = np.median([np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) for g in grays], axis=0)

    corners = [
        ("top_right",    int(W * 0.60), int(W * 0.86), int(H * 0.14), int(H * 0.42)),
        ("top_left",     int(W * 0.14), int(W * 0.40), int(H * 0.14), int(H * 0.42)),
        ("bottom_right", int(W * 0.60), int(W * 0.86), int(H * 0.58), int(H * 0.86)),
        ("bottom_left",  int(W * 0.14), int(W * 0.40), int(H * 0.58), int(H * 0.86)),
    ]
    best: tuple[float, list[int]] | None = None
    for name, x_lo, x_hi, y_lo, y_hi in corners:
        if x_hi <= x_lo + 4 or y_hi <= y_lo + 4:
            continue
        is_right = "right" in name
        is_top = "top" in name
        if is_top:
            v_prof = gx_m[:y_hi, x_lo:x_hi].mean(axis=0)
            bx = x_lo + int(np.argmax(v_prof))
            h_slice = gy_m[y_lo:y_hi, bx:] if is_right else gy_m[y_lo:y_hi, :bx]
            by = y_lo + int(np.argmax(h_slice.mean(axis=1)))
            bx = x_lo + int(np.argmax(gx_m[:by, x_lo:x_hi].mean(axis=0)))
            v_sc = float(gx_m[:by, bx].mean())
            h_sc = float((gy_m[by, bx:] if is_right else gy_m[by, :bx]).mean())
            c_y0, c_y1 = min(H - 1, by + max(10, int(H * 0.02))), min(H, by + int(H * 0.35))
            box = [bx, 0, W, by] if is_right else [0, 0, bx, by]
        else:
            v_prof = gx_m[y_lo:, x_lo:x_hi].mean(axis=0)
            bx = x_lo + int(np.argmax(v_prof))
            h_slice = gy_m[y_lo:y_hi, bx:] if is_right else gy_m[y_lo:y_hi, :bx]
            by = y_lo + int(np.argmax(h_slice.mean(axis=1)))
            bx = x_lo + int(np.argmax(gx_m[by:, x_lo:x_hi].mean(axis=0)))
            v_sc = float(gx_m[by:, bx].mean())
            h_sc = float((gy_m[by, bx:] if is_right else gy_m[by, :bx]).mean())
            c_y0, c_y1 = max(0, by - int(H * 0.35)), max(1, by - max(10, int(H * 0.02)))
            box = [bx, by, W, H] if is_right else [0, by, bx, H]
        v_cont = float(gx_m[c_y0:c_y1, max(0, bx - 2):min(W, bx + 3)].max(axis=1).mean()) if c_y1 > c_y0 else 0.0
        sc = min(v_sc, h_sc)
        # 必须是局部角落悬浮窗：L 形两边都清晰，且竖边在窗口结束处明显衰减（排除全高侧边栏与左侧缩略图栏）
        if sc > 80.0 and v_cont < 0.50 * v_sc:
            if best is None or sc > best[0]:
                best = (sc, [int(v) for v in box])
    return best[1] if best is not None else None


def erase_pip_region(img: np.ndarray, pip_box: list[int] | None,
                     crop_origin: tuple[int, int] = (0, 0), pad: int = 4) -> np.ndarray:
    """在 PPT 结果图上无缝抹除现场摄像头画中画区域（保留其正下方的 PPT 内容）。"""
    if pip_box is None or img is None or img.size == 0:
        return img
    H, W = img.shape[:2]
    ox, oy = crop_origin
    x0 = max(0, int(pip_box[0]) - ox - pad)
    y0 = max(0, int(pip_box[1]) - oy - pad)
    x1 = min(W, int(pip_box[2]) - ox + pad)
    y1 = min(H, int(pip_box[3]) - oy + pad)
    if x1 <= x0 or y1 <= y0:
        return img
    # 采样紧邻小窗外侧一圈的 PPT 背景色（中位数），避免生硬黑/白块
    ring = 14
    samples = []
    if y1 < H:
        samples.append(img[y1:min(H, y1 + ring), x0:x1].reshape(-1, 3))
    if y0 > 0:
        samples.append(img[max(0, y0 - ring):y0, x0:x1].reshape(-1, 3))
    if x0 > 0:
        samples.append(img[y0:y1, max(0, x0 - ring):x0].reshape(-1, 3))
    if x1 < W:
        samples.append(img[y0:y1, x1:min(W, x1 + ring)].reshape(-1, 3))
    if samples:
        bg = np.median(np.concatenate(samples, axis=0), axis=0).astype(np.uint8)
    else:
        bg = np.array([255, 255, 255], dtype=np.uint8)
    out = img.copy()
    out[y0:y1, x0:x1] = bg
    return out


def calibrate(video: str, det, k: int = 24) -> dict | None:
    """两阶段视频画像校准：
    1. 先判断视频是否含 PPT（纯黑板 / 左右分栏 PPT / 画中画 PiP PPT）；
    2. 对画中画 PPT 定位现场小窗矩形；
    3. 对黑板区域严格排除亮银幕与底部同学/小窗，学习纯净板面 Lab 颜色与黑板 ROI。
    """
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    for i in range(k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / k))
        ok, f = cap.read()
        if ok:
            frames.append(f)
    cap.release()
    if not frames:
        raise SystemExit("校准失败：无法读取视频帧")
    H, W = frames[0].shape[:2]

    all_votes = np.zeros((H, W), np.int32)
    bb_votes = np.zeros((H, W), np.int32)
    all_pix: list[np.ndarray] = []
    bb_pix: list[np.ndarray] = []
    sidebar_frames: list[np.ndarray] = []
    pip_ppt_frames: list[np.ndarray] = []
    bb_frame_count = 0

    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        is_sb, _ = _is_sidebar_ppt_frame(g)
        if is_sb:
            sidebar_frames.append(f)

        m_all = np.zeros((H, W), bool)
        m_bb = np.zeros((H, W), bool)
        per = np.zeros((H, W), bool)
        has_real_bb = False
        for b in det.detect(f):
            if b.is_board:
                m_all |= b.mask
                if _is_real_blackboard_det(b, g, H, W):
                    m_bb |= b.mask
                    has_real_bb = True
            elif b.label == "person":
                per |= b.mask
        all_votes += m_all
        if has_real_bb:
            bb_frame_count += 1
            # 排除黑板框内可能混入的亮银幕像素（gray > 155）
            m_bb &= (g <= 155)
            bb_votes += m_bb
        elif not is_sb and float((g > 175).mean()) >= 0.40:
            pip_ppt_frames.append(f)

        per_d = cv2.dilate(per.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        sel_all = lab[m_all & ~per_d & (th < 12)]
        if len(sel_all):
            all_pix.append(sel_all[::40])
        if has_real_bb:
            sel_bb = lab[m_bb & ~per_d & (th < 12)]
            if len(sel_bb):
                bb_pix.append(sel_bb[::40])

    def _rois_from_votes(v: np.ndarray, min_votes: int, min_area_frac: float) -> list[list[int]]:
        nlab, _, st, _ = cv2.connectedComponentsWithStats((v >= min_votes).astype(np.uint8))
        out_r = []
        for idx in range(1, nlab):
            x, y, w, h, a = st[idx]
            if a > min_area_frac * H * W:
                out_r.append([int(x), int(y), int(x + w), int(y + h)])
        out_r.sort()
        return out_r

    # ── 分支 A：画中画 PiP PPT + 教室板书混合课（如高等代数/2、图 1）──
    if len(sidebar_frames) < 2 and len(pip_ppt_frames) >= 1:
        pip_box = detect_pip_corner(pip_ppt_frames)
        min_bb_v = 2 if bb_frame_count >= 2 else 1
        bb_rois = _rois_from_votes(bb_votes, min_bb_v, 0.03) if bb_frame_count else []
        if bb_rois and bb_pix:
            P = np.concatenate(bb_pix).astype(np.float32)
            med = np.median(P, 0)
            mad = np.median(np.abs(P - med), 0) * 1.4826
            rois = bb_rois
        else:
            # 纯画中画 PPT 课（无教室黑板段）：ROI 设为全幅，板面色在非 PiP 区采样
            rois = [[0, 0, W, H]]
            mask_non_pip = np.ones((H, W), bool)
            if pip_box is not None:
                px0, py0, px1, py1 = pip_box
                mask_non_pip[py0:py1, px0:px1] = False
            ppt_pix = []
            for f in pip_ppt_frames:
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))
                lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
                sel = lab[mask_non_pip & (th < 12)]
                if len(sel):
                    ppt_pix.append(sel[::80])
            if ppt_pix:
                P = np.concatenate(ppt_pix).astype(np.float32)
                med = np.median(P, 0)
                mad = np.median(np.abs(P - med), 0) * 1.4826
            else:
                med = np.array([220.0, 128.0, 128.0], np.float32)
                mad = np.array([15.0, 5.0, 5.0], np.float32)
        return {
            "med": med.tolist(), "mad": mad.tolist(), "rois": rois, "size": [W, H],
            "fps": fps, "n_frames": n,
            "has_ppt": True, "ppt_layout": "pip", "pip_box": pip_box,
            "has_blackboard": bool(bb_rois),
        }

    # ── 分支 B：左右分栏 PPT（如信物）或纯黑板/纯白板课 ──
    use_pure_bb = (len(sidebar_frames) < 2) and (bb_frame_count >= 2) and bool(bb_pix)
    votes = bb_votes if use_pure_bb else all_votes
    pix = bb_pix if use_pure_bb else all_pix

    if not pix:
        if not votes.any():
            return None
        raise SystemExit("校准失败：检出板面但没有可用的颜色样本")
    P = np.concatenate(pix).astype(np.float32)
    med = np.median(P, 0)
    mad = np.median(np.abs(P - med), 0) * 1.4826
    rois = _rois_from_votes(votes, 2, 0.02)

    # 列亮度断崖：PPT 录屏在画面约 75% 处左亮右暗（data/3 系列实测 drop>100）
    col = np.mean([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames], axis=0).mean(axis=0)
    bx0, bx1 = int(W * 0.60), int(W * 0.85)
    best_drop, best_bx = -1e9, None
    for bx in range(bx0, bx1):
        drop = float(col[max(0, bx - 5):bx].mean() - col[bx:].mean())
        if drop > best_drop:
            best_drop, best_bx = drop, bx

    def _recolour(x_end: int) -> None:
        """在前 x_end 列内用低纹理像素重算板面颜色。

        照片栏/黑板样本的 Lab 带宽极宽（data/3/2 实测 mad L=102），带着它
        板面掩码失效、colp 裁边失效、slide 翻页距离被稀释（18~56 分钟整段
        没出页）。裁完栏必须重算。
        """
        nonlocal med, mad
        sel2 = np.concatenate([
            cv2.cvtColor(f, cv2.COLOR_BGR2LAB)[:H, :x_end][
                cv2.morphologyEx(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY),
                                 cv2.MORPH_TOPHAT, np.ones((15, 15), np.uint8))[:H, :x_end] < 12]
            for f in frames], axis=0)
        if len(sel2):
            P2 = sel2[::40].astype(np.float32)
            med = np.median(P2, 0)
            mad = np.median(np.abs(P2 - med), 0) * 1.4826

    if not rois:
        # 兜底一：板面颜色学到了，但投票块都不到 2%（data/3/2 实测：纯 PPT 录屏课
        # 检测器只认出录播画面右栏「教室照片」里的小幕布，0.8%×2；左侧 75% 的
        # PPT 白屏不被当 projection screen）。有断崖按断崖裁栏，否则退回整幅。
        if best_drop > 40 and best_bx:
            rois = [[0, 0, best_bx, H]]
            _recolour(best_bx)
        else:
            rois = [[0, 0, W, H]]
    else:
        # 兜底二：ROI 有，但左侧亮区基本没被覆盖（data/3/15 实测：抽样帧里检出
        # 的是照片里的小黑板，投票把 ROI 钉在黑板条 [657,1260] 上，左侧整片
        # PPT 不在任何 ROI 里——整讲只出 1 页）。断崖存在且最左 30% 画面几乎
        # 没被覆盖时，补一个断崖左侧的全高 ROI；原 ROI 落在断崖右侧的保留，
        # 落在左侧的丢弃（它们钉在照片栏里，是假板）。
        lx = int(W * 0.30)
        covered = sum(max(0, min(r[2], lx) - max(r[0], 0)) for r in rois)
        if best_drop > 40 and best_bx and covered < 0.5 * lx:
            kept = [r for r in rois if r[0] >= best_bx]
            rois = sorted([[0, 0, best_bx, H]] + kept)
            _recolour(best_bx)
    has_ppt_sb = len(sidebar_frames) >= 2
    return {
        "med": med.tolist(), "mad": mad.tolist(), "rois": rois, "size": [W, H],
        "fps": fps, "n_frames": n,
        "has_ppt": has_ppt_sb,
        "ppt_layout": ("sidebar" if has_ppt_sb else None),
        "pip_box": None,
        "has_blackboard": bool(bb_frame_count),
    }


# ───────────────────────────────────────────────────────────── 2. 粗扫
class Feat:
    """一帧的粗扫特征提取器（无状态，可多线程）。"""

    def __init__(self, cal: dict, det=None):
        self.det = det
        self._lock = threading.Lock()
        self.ppt_layout = cal.get("ppt_layout")
        W, H = cal["size"]
        self.s = WS / W
        self.hs = int(round(H * self.s))
        self.med = np.array(cal["med"], np.float32)
        self.mad = np.maximum(np.array(cal["mad"], np.float32), [8, 3, 3])
        pad = 12                                   # 检测器的框常切掉板的上下沿
        self.rois = [[max(0, int(round(r[0] * self.s))), max(0, int(round(r[1] * self.s)) - pad),
                      min(WS, int(round(r[2] * self.s))), min(self.hs, int(round(r[3] * self.s)) + pad)]
                     for r in cal["rois"]]
        self.gh, self.gw = self.hs // GRID, WS // GRID
        self.k_th = np.ones((TOPHAT_K, TOPHAT_K), np.uint8)
        # 「非板面颜色的大块」= 遮挡物。开运算核要比最粗的粉笔笔画大：data/5 的黄粉笔在
        # 960 宽下 5~8px，9×9 去不掉，整片字被当成遮挡、再被填成底色抹掉
        self.k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OCC_OPEN, OCC_OPEN))
        self.k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def masks(self, frame: np.ndarray):
        small = cv2.resize(frame, (WS, self.hs), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
        d = np.abs(lab - self.med)
        board = ((d[..., 1] < 3.5 * self.mad[1]) & (d[..., 2] < 3.5 * self.mad[2])
                 & (d[..., 0] < 3 * self.mad[0]))
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.k_th)
        # 暗笔画 = 底帽：亮底（投影幕/白板）上的深色字。粉笔字是「亮笔画」（tophat），
        # 幻灯片是「暗笔画」（bottom-hat）——两者极性相反，扫描时都存下来，
        # 分页时按这块区域是板书还是幕布选用哪一种。
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.k_th)
        nb = (~board).astype(np.uint8)
        blob = cv2.morphologyEx(nb, cv2.MORPH_OPEN, self.k_occ)
        return small, board, th > INK_THR, blob > 0, g, bh > INK_THR

    def person(self, small: np.ndarray) -> np.ndarray:
        """检测器给的人形掩码（粗扫分辨率，外扩一圈）。颜色判不出穿得和板一个颜色的人
        （data/5 灰板 + 深灰西装：人被当成「没字的板面」→ 字被挡 = 被擦，提前翻页）。"""
        m = np.zeros(small.shape[:2], bool)
        if self.det is None:
            return m
        with self._lock:                       # 检测器（GPU）不并发；解码/特征在各线程里
            dets = self.det.detect(small)
        for b in dets:
            if b.label == "person" and b.mask is not None:
                m |= b.mask
        return cv2.dilate(m.astype(np.uint8), self.k_pad) > 0

    def __call__(self, frame: np.ndarray) -> dict:
        small, board, ink, blob, g, dark = self.masks(frame)
        per_m = self.person(small)
        blob = blob | per_m
        nb = ~board
        sy = np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3))
        prof = []
        for x0, y0, x1, y1 in self.rois:
            sub = nb[y0:y1, x0:x1]
            # 横边剖面：每行纵向梯度在各列上的**中位数**。文字的边稀疏 → 0；贯穿全宽的
            # 板边哪怕只是一道暗沿也 > 0（data/2 实测噪声 4~9、板边 ≥ 100）；人挡不到
            # 一半宽度时不受影响。
            # 宽度分 8 段各取中位数，再取第 3 小的：要 ≥6/8 的宽度上都有这条边。人最多挡
            # 两段；老师画的下划线到不了这个跨度（data/2 右下板一条跨半块板的横线曾被当成板边）。
            sub_e = sy[y0:y1, x0:x1]
            sw = sub_e.shape[1] // EDGE_SEGS
            seg = np.median(sub_e[:, :sw * EDGE_SEGS].reshape(sub_e.shape[0], EDGE_SEGS, sw), axis=2)
            edge = np.minimum(np.partition(seg, 2, axis=1)[:, 2] / 2, 255).astype(np.uint8)
            prof.append((sub.mean(1).astype(np.float32), sub.mean(0).astype(np.float32), edge))
        H4, W4 = self.gh * GRID, self.gw * GRID

        def pool(m):
            return m[:H4, :W4].reshape(self.gh, GRID, self.gw, GRID).sum((1, 3)).astype(np.uint8)

        def pool_mean(m):
            return m[:H4, :W4].reshape(self.gh, GRID, self.gw, GRID).mean((1, 3)).astype(np.uint8)
        # 墨迹 = 亮的细笔画（话筒等暗的固定物不算）
        # 画中画 PPT 混合课的 med/mad 按绿黑板标定，亮白 PPT 帧会被 ~board 全标成 blob；
        # PPT 录屏帧上不存在真人遮挡，因此暗色文字网格（dark）不能被 ~blob 抹零。
        dark_eff = dark if (self.ppt_layout == "pip" and float((g > 175).mean()) >= 0.40) else (dark & ~blob)
        gmean = [float(g[y0:y1, x0:x1].mean()) for x0, y0, x1, y1 in self.rois]
        return {"prof": prof, "ink": pool(ink & ~blob), "dark": pool(dark_eff),
                "occ": pool(blob), "nb": pool(nb), "gmean": gmean, "gray": pool_mean(g)}


def _ffmpeg_decode_segment(video: str, t0: float, t1: float, sample_s: float,
                           w: int, h: int, feat) -> list[tuple[float, dict]] | None:
    """用 ffmpeg 管道按 1/sample_s fps 预缩放到 (w, h) 解码一段视频（比 OpenCV 逐帧快 ~3×，帧率无损）。"""
    import shutil
    import subprocess
    if os.environ.get("BOARDSCAN_USE_FFMPEG", "1") == "0" or not shutil.which("ffmpeg"):
        return None
    dur = max(0.0, t1 - t0)
    if dur <= 0.0:
        return []
    fps_expr = f"1/{sample_s}" if sample_s != 1.0 else "1"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
        "-vf", f"fps={fps_expr},scale={w}:{h}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = int(w) * int(h) * 3
    out: list[tuple[float, dict]] = []
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        idx = 0
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            fr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
            out.append((t0 + idx * sample_s, feat(fr)))
            idx += 1
        rc = proc.wait()
        if rc != 0 or not out:
            return None
        return out
    except Exception:  # noqa: BLE001
        return None


def scan(video: str, cal: dict, sample_s: float = 1.0, workers: int = 4, det=None) -> dict:
    """分段并行解码，每 sample_s 秒取一帧算特征。返回按时间排序的数组。"""
    fps, n = cal["fps"], cal["n_frames"]
    step = max(1, int(round(sample_s * fps)))
    n_samp = n // step
    feat = Feat(cal, det)
    bounds = [(n_samp * k) // workers for k in range(workers)] + [n_samp]
    warm = int(round(2.0 * fps))
    use_ffmpeg = bool(os.environ.get("BOARDSCAN_USE_FFMPEG", "1") != "0" and cal.get("w") and cal.get("h"))

    def work(k: int):
        j0, j1 = bounds[k], bounds[k + 1]
        if use_ffmpeg and j1 > j0:
            t0_seg = (j0 * step) / fps
            t1_seg = (j1 * step) / fps
            ff_rows = _ffmpeg_decode_segment(
                video, t0_seg, t1_seg, sample_s, int(cal["w"]), int(cal["h"]), feat)
            if ff_rows is not None:
                return ff_rows
        cap = cv2.VideoCapture(video)
        idx = max(0, j0 * step - warm)
        if idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        out = []
        while True:
            j, r = divmod(idx, step)
            if j >= j1:
                break
            if r or j < j0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            out.append((idx / fps, feat(fr)))
            idx += 1
        cap.release()
        return out

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(work, range(workers)))
    rows = [x for p in parts for x in p]
    T = np.array([t for t, _ in rows], np.float32)
    return {
        "t": T,
        "ink": np.stack([f["ink"] for _, f in rows]),
        "dark": np.stack([f["dark"] for _, f in rows]),
        "gmean": np.stack([np.array(f["gmean"], np.float32) for _, f in rows]),
        "gray": np.stack([f["gray"] for _, f in rows]),
        "occ": np.stack([f["occ"] for _, f in rows]),
        "nb": np.stack([f["nb"] for _, f in rows]),
        "rowp": [np.stack([f["prof"][i][0] for _, f in rows]) for i in range(len(feat.rois))],
        "colp": [np.stack([f["prof"][i][1] for _, f in rows]) for i in range(len(feat.rois))],
        "edge": [np.stack([f["prof"][i][2] for _, f in rows]) for i in range(len(feat.rois))],
    }


def save_scan(path: Path, cal: dict, sc: dict) -> None:
    d = {"t": sc["t"], "ink": sc["ink"], "dark": sc["dark"], "gmean": sc["gmean"],
         "gray": sc["gray"], "occ": sc["occ"], "nb": sc["nb"], "schema": np.int32(SCAN_SCHEMA)}
    for i, (r, c, sp) in enumerate(zip(sc["rowp"], sc["colp"], sc["edge"])):
        d[f"rowp{i}"], d[f"colp{i}"], d[f"edge{i}"] = r, c, sp
    np.savez_compressed(path, cal=json.dumps(cal), **d)


def load_scan(path: Path) -> tuple[dict, dict]:
    z = np.load(path, allow_pickle=False)
    cal = json.loads(str(z["cal"]))
    k = len(cal["rois"])
    if int(z["schema"]) not in (2, SCAN_SCHEMA):
        raise ValueError("scan.npz 格式太旧，请重新粗扫")
    return cal, {"t": z["t"], "ink": z["ink"], "dark": z["dark"], "gmean": z["gmean"],
                 "gray": (z["gray"] if "gray" in z else None), "occ": z["occ"], "nb": z["nb"],
                 "rowp": [z[f"rowp{i}"] for i in range(k)],
                 "colp": [z[f"colp{i}"] for i in range(k)],
                 "edge": [z[f"edge{i}"] for i in range(k)]}


# ───────────────────────────────────────────────────────────── 3a. 布局分段
EDGE_THR = 20      # 横边剖面（已 /2）≥ 它 = 板边/横梁
PERSIST_S = 15     # 一条线要在前后这么多秒里 ≥60% 的时间都在
MERGE_GAP_S = 40   # 相邻同布局的段，间隔不超过它就并起来
SETTLE = 20        # 换布局后线集合连续这么多个采样不变才算稳定
MIN_EPOCH_S = 8    # 布局稳定至少这么久才算一段（推拉过程中的过渡帧丢掉）
MIN_BAND = 0.12    # 一块板至少占 ROI 高度的比例
BAND_NB_MAX = 0.5  # 板带内部非板面比例的中位数上限（露出来的墙不是板）


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """布尔向量里 True 的连续段 [a, b)。"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _medfilt_t(a: np.ndarray, k: int) -> np.ndarray:
    """沿时间（第 0 轴）的滑动中值。"""
    pad = k // 2
    ap = np.pad(a, ((pad, pad), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(ap, k, axis=0)
    return np.median(win, axis=-1)


def _sep_lines(e: np.ndarray) -> list[tuple[int, int]]:
    """一条横边剖面 → 分隔线 [a, b) 列表（相距 ≤3 行的并成一条）。"""
    out: list[list[int]] = []
    for a, b in _runs(e >= EDGE_THR):
        if out and a - out[-1][1] <= 3:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _match(line: float, pool, tol: float = 3.5) -> bool:
    return any(abs(line - x) <= tol for x in pool)


def layout_epochs(edge: np.ndarray, rowp: np.ndarray, t: np.ndarray) -> list[dict]:
    """把一个 ROI 的时间轴切成「布局不变」的段，每段给出各板的行范围 [y0, y1)。

    变化点：比较每个时刻**前** PERSIST_S 秒与**后** PERSIST_S 秒各自稳定存在的线——
    有线消失且有线出现、或一次变 ≥2 条 = 推拉；只多一条（老师画的长横线）或只少一条
    （被人/讲台挡住）不算。段内只认整段 ≥70% 时间都在的线；板 = 相邻分隔线之间、
    内部是板面颜色的带。
    """
    n, H = edge.shape
    w = PERSIST_S
    on = (edge >= EDGE_THR).astype(np.float32)
    cs = np.concatenate([np.zeros((1, H), np.float32), np.cumsum(on, axis=0)])

    def lines_in(i0: int, i1: int, frac: float) -> list[tuple[int, int]]:
        i0, i1 = max(0, i0), min(n, i1)
        if i1 <= i0:
            return []
        return _sep_lines(((cs[i1] - cs[i0]) / (i1 - i0) >= frac).astype(np.uint8) * EDGE_THR)

    cp = np.zeros(n, bool)
    for i in range(w, n - w):
        before = [(a + b) / 2 for a, b in lines_in(i - w, i, 0.6)]
        after = [(a + b) / 2 for a, b in lines_in(i, i + w, 0.6)]
        lost = sum(not _match(x, after) for x in before)
        new = sum(not _match(x, before) for x in after)
        cp[i] = (lost >= 1 and new >= 1) or lost >= 2 or new >= 2
    def bands_of(i0: int, i1: int, lines) -> list[tuple[int, int]]:
        nbm = np.median(rowp[i0:i1], axis=0)
        cuts = [(0, 0)] + list(lines) + [(H, H)]
        return [(int(a), int(b)) for (_, a), (b, _) in zip(cuts[:-1], cuts[1:])
                if b - a >= MIN_BAND * H and np.median(nbm[a:b]) < BAND_NB_MAX]

    # 相容的相邻段并起来（线集合之间没有「既少又多」的差别：只是粉笔线来去/边被挡住），
    # 并在整段上按多数时间重新定线
    segs: list[list[int]] = []
    for i0, i1 in _runs(~cp):
        if t[i1 - 1] - t[i0] < MIN_EPOCH_S:
            continue
        cur = [(a + b) / 2 for a, b in lines_in(i0, i1, 0.7)]
        if segs:
            p0, p1 = segs[-1]
            prev = [(a + b) / 2 for a, b in lines_in(p0, p1, 0.7)]
            lost = sum(not _match(x, cur) for x in prev)
            new = sum(not _match(x, prev) for x in cur)
            if not (lost >= 1 and new >= 1) and t[i0] - t[p1 - 1] <= MERGE_GAP_S:
                segs[-1][1] = i1
                continue
        segs.append([i0, i1])
    epochs = []
    for i0, i1 in segs:
        epochs.append({"i0": int(i0), "i1": int(i1), "t0": float(t[i0]), "t1": float(t[i1 - 1]),
                       "bands": bands_of(i0, i1, lines_in(i0, i1, 0.5))})

    # 粉笔线：两条紧贴的带合起来正好是这个 ROI 里长期出现的「干净」板高 → 中间那条不是板边
    clean: dict[int, float] = {}
    for e in epochs:
        bs = e["bands"]
        for k, (a, b) in enumerate(bs):
            touch = (k > 0 and a - bs[k - 1][1] <= 2) or (k + 1 < len(bs) and bs[k + 1][0] - b <= 2)
            if not touch:
                clean[b - a] = clean.get(b - a, 0.0) + e["t1"] - e["t0"]
    total = sum(e["t1"] - e["t0"] for e in epochs) or 1.0

    def is_clean_height(h: int) -> bool:
        return sum(d for hh, d in clean.items() if abs(hh - h) <= 3) >= 0.1 * total

    for e in epochs:
        bs, k = list(e["bands"]), 0
        while k + 1 < len(bs):
            (a, b), (c, d) = bs[k], bs[k + 1]
            if c - b <= 2 and is_clean_height(d - a) and not is_clean_height(b - a):
                bs[k:k + 2] = [(a, d)]
            else:
                k += 1
        e["bands"] = bs
    return epochs


# ───────────────────────────────────────────────────────────── 3b. 分页
INK_ON = 2          # 一格（GRID×GRID 像素）里墨迹像素 ≥ 它 = 有字
INK_STRONG = 4      # ≥ 它 = 明显有字（分页的滞回上沿）
OCC_ON = 3          # 一格里遮挡像素 ≥ 它 = 被挡（再外扩一格）
CONFIRM = 3         # 一格要连续这么多次「看清」同一状态才改
ERASE_WINDOW = 20   # 采样：一次擦除在这么长的窗口里累计
ERASE_PART = 0.12   # 窗口里擦掉的格数 ≥ 当前页峰值的这个比例 = 一次擦除（擦一半也算）
ERASE_MIN_CELLS = 60
ERASE_QUIET = 0.03  # 窗口累计擦除 < 峰值的这个比例 = 安静（没在擦）
MIN_PAGE_CELLS = 40 # 一页至少这么多格有字，否则当空板


def slots_of(cal: dict, sc: dict) -> list[dict]:
    """每个 ROI 的每个布局段里的每块板 → 一个「板位」：网格坐标矩形 + 采样下标范围。"""
    feat = Feat(cal)
    out = []
    for r, (x0, y0, x1, y1) in enumerate(feat.rois):
        for e in layout_epochs(sc["edge"][r], sc["rowp"][r], sc["t"]):
            # 左右边框：段内非板面比例高的列裁掉；若教室有左右并排两块独立黑板，全部保留
            cm = np.median(sc["colp"][r][e["i0"]:e["i1"]], axis=0)
            runs = [(a, b) for a, b in _runs(cm < 0.6) if b - a >= 0.3 * len(cm)]
            col_runs = runs if runs else [(0, len(cm))]
            band_id = 0
            for ca, cb in col_runs:
                for a, b in e["bands"]:
                    out.append({"roi": r, "band": band_id, "i0": e["i0"], "i1": e["i1"],
                                "rect": [x0 + ca, y0 + a, x0 + cb, y0 + b]})     # 960 坐标
                    band_id += 1
    return out


def slot_brightness(slot: dict, sc: dict) -> np.ndarray:
    """该板位每个采样时刻的平均灰度（只取它自己的矩形，不拿整块 ROI 平均）。

    一个 ROI 里可能同时有投影幕和粉笔板，整块 ROI 平均会把局部 PPT 拉暗。
    ``gray`` 是粗扫保存的分区平均灰度网格；老缓存没有它时才退回 ROI 平均。
    """
    if sc.get("gray") is not None:
        x0, y0, x1, y1 = slot["rect"]
        gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
        return sc["gray"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1].mean(axis=(1, 2))
    return sc["gmean"][slot["i0"]:slot["i1"], slot["roi"]]


def is_slide_slot(slot: dict, sc: dict) -> bool:
    """这段板位是「投影幕/白板」而不是粉笔黑板吗？

    判据只有一条：该板位自己的平均灰度。投影屏/白板整片是亮的（data/3 实测 200+），
    粉笔黑板是暗底（data/2 实测 40~90）。用「亮底采样占比」而不是平均值，
    这样板写到一半、老师挡住半块时也不会误判。
    """
    g = slot_brightness(slot, sc)
    if len(g) == 0:
        return False
    return float((g >= SLIDE_BRIGHT).mean()) >= SLIDE_BRIGHT_FRAC


def slide_pages(slot: dict, sc: dict) -> list[dict]:
    """按整页画面的突变切分 PPT，取每页切换前的最后完整画面。

    不能按静止段逐段出图：动画展开会产生多个稳定段，每张都像一页。
    这里比较相邻采样的灰度直方图（只统计看得见的格子），直方图明显不同才翻页；
    增加一个要点、展开一行公式这类动画不会改变整页灰度分布，因此不会出半成品。
    """
    if sc.get("gray") is None:
        return slide_pages_stable(slot, sc)
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    gray = sc["gray"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1]
    dark = sc["dark"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= INK_STRONG
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    n = len(t)
    if n == 0:
        return []
    hist = []
    for i in range(n):
        values = gray[i][~occ[i]]
        h = np.histogram(values, bins=16, range=(0, 256))[0].astype(np.float64)
        hist.append(h / max(1.0, h.sum()))
    dist = np.zeros(n, np.float64)
    for i in range(1, n):
        d_hist = 1.0 - np.minimum(hist[i], hist[i - 1]).sum()
        # 纯文字白底 PPT 页间灰度直方图几乎不动（data/3/2 的 18~56 分钟整段
        # dist<0.15，25 次翻页全漏）。补两路「内容网格」信号：翻页的本质是
        # 旧内容消失（missing，data/3/2 翻页实测 0.5+，动画/书写 ≈0）或整页
        # 大幅重组（Jaccard≥0.55，覆盖「新页包含旧页」的展开式翻页；阈值卡
        # 在 data/3/1 动画步进分布之上——0.2~0.5 的小步进不能当翻页，否则
        # data/3/1 实测 46 板会碎成 79 页）。dark 在粗扫时已剔除遮挡。
        missing = float((dark[i - 1] & ~dark[i]).sum()) / max(1, int(dark[i - 1].sum()))
        u = dark[i] | dark[i - 1]
        d_grid = float((dark[i] ^ dark[i - 1]).sum()) / max(1, int(u.sum()))
        dist[i] = max(d_hist, missing, d_grid if d_grid >= 0.55 else 0.0)

    # 大幅变化后下一帧恢复稳定才算翻页，避免镜头抖动/单帧噪声触发。
    bounds = [0]
    for i in range(1, n - 1):
        if dist[i] >= SLIDE_CUT and dist[i + 1] <= SLIDE_CUT * 0.5:
            bounds.append(i)
    bounds.append(n)

    pages: list[dict] = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 2 or t[b - 1] - t[a] < SLIDE_MIN_PAGE_S:
            continue
        pick = b - 1
        content = int(dark[pick].sum())
        if content < MIN_PAGE_CELLS:
            # 翻页瞬间旧页已撤、新页未显（data/3/4 实测 pick 帧 dark=0，整页
            # 6 分钟讲解因此丢失）。本页时段里总有内容放完的稳定帧：取 dark
            # 最多的帧；整段都没内容才算空页。范围必须限在本页对 [a, b) 内，
            # 否则会选到别的页的帧、产生 i1 < i0 的乱序页。
            seg = dark[a:b]
            alt = a + int(np.argmax(seg.sum(axis=(1, 2))) if seg.ndim == 3
                          else np.argmax(seg.sum(axis=1)))
            if int(dark[alt].sum()) < MIN_PAGE_CELLS:
                continue
            pick = alt
            content = int(dark[pick].sum())
        sig = dark[pick]
        page = {"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                "i0": slot["i0"] + a, "i1": slot["i0"] + pick,
                "t0": float(t[a]), "t1": float(t[pick]),
                "cells": content, "cause": "slide", "grid": sig.copy()}
        # 直方图很接近的重复段只留最后一张（回到上一页再展开时不重复截）。
        if pages:
            prev = pages[-1]
            pa, pb = prev["grid"], sig
            changed = float((pa ^ pb).sum()) / max(1, int(pa.sum()), int(pb.sum()))
            missing = float((pa & ~pb).sum()) / max(1, int(pa.sum()))
            if missing <= 0.03 or changed <= SLIDE_MERGE_CHANGE:
                # 图像取最后状态，但**时间起点保留前一段的**：新页包含旧页全部
                # 内容时（data/3/2 的 4783-5111s 推导页 → 5112s 展开页），整段
                # 替换会把旧页几分钟的讲解窗口整个丢掉——⑤ 互证按板窗口对齐
                # 语音，窗口没了这段板书就全没了。
                page["i0"] = prev["i0"]
                page["t0"] = prev["t0"]
                pages[-1] = page
                continue
        pages.append(page)
    return pages


def slide_pages_stable(slot: dict, sc: dict) -> list[dict]:
    """投影课分页：只在「整页稳定显示够久」之后取一帧。

    为什么不按擦除：PPT 翻页是整屏替换、动画是一步步加元素，都没有「擦掉一片字」
    这个动作；按擦除分页会把动画中间态和翻页残影都截进来。这里只看静止：
    连续 SLIDE_SETTLE_S 秒画面几乎不变（变化 ≤ SLIDE_QUIET 格子的比例），
    就在这段静止的末尾取一帧——那时这一页已经放完、动画也走完了。
    """
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    dark = sc["dark"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= INK_STRONG
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    n = len(t)
    if n == 0:
        return []
    cells = dark.shape[1] * dark.shape[2]
    # 相邻两帧的变化率：只比两边都看得见的格子（人挡住的不算「变了」）
    change = np.zeros(n, np.float32)
    for i in range(1, n):
        vis = ~(occ[i] | occ[i - 1])
        if not vis.any():
            change[i] = 1.0
            continue
        change[i] = float((dark[i] != dark[i - 1])[vis].mean())
    quiet = change <= SLIDE_QUIET
    quiet[0] = True if n > 1 else False
    settle_n = max(2, int(round(SLIDE_SETTLE_S / max(1e-6, float(np.median(np.diff(t))) if n > 1 else 1.0))))

    def merge_into(pages: list[dict], start: int, pick: int, content: int) -> None:
        """把动画中间态并到该页最后一次完整显示，而不是每次稳定都新建一页。"""
        sig = dark[pick]
        page = {"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                "i0": slot["i0"] + start, "i1": slot["i0"] + pick,
                "t0": float(t[start]), "t1": float(t[pick]),
                "cells": content, "cause": "slide", "grid": sig.copy()}
        if not pages:
            pages.append(page)
            return
        prev = pages[-1]
        # 只与同一块幕布的上一页合并。连续动画通常只增加内容；若新画面丢掉
        # 了上一页较多内容，就是换页了，不能合并（“定理→证明”属于同页展开）。
        a, b = prev["grid"], sig
        prev_n = int(a.sum())
        missing = float((a & ~b).sum()) / max(1, prev_n)
        changed = float((a ^ b).sum()) / max(1, int(a.sum()), int(b.sum()))
        if prev_n and (missing <= 0.03 or changed <= SLIDE_MERGE_CHANGE):
            # 内容只小幅增删：同页的动画/展开，保留最后一次完整状态；
            # 内容大幅更换才是另一页。不能只看“新增像素”，否则同页改字也会多截。
            pages[-1] = page
            return
        pages.append(page)

    pages: list[dict] = []
    i = 0
    while i < n:
        if not quiet[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and quiet[j + 1]:
            j += 1
        if (j - i + 1) >= settle_n and t[j] - t[i] >= SLIDE_MIN_PAGE_S:
            # 取稳定段的最后一帧，确保是这一页全部展开后的状态；不能为了避开
            # 淡入而往前退几秒，否则可能截到还没出全的半页。
            pick = j
            content = int(dark[pick].sum())
            if content >= MIN_PAGE_CELLS:
                merge_into(pages, i, pick, content)
        i = j + 1
    return pages


def board_pages(slot: dict, sc: dict) -> list[dict]:
    """一个板位（布局不变的一段时间里的一块板）→ 若干快照。

    板书课「宁多勿漏」：只要有明显一批字被擦掉（整板擦或擦一半都算），就在擦之前、
    板上字最多的那一刻出一张快照；快照之间谁是谁的子集交给 dedup 判断。

    投影课（亮底）不按擦除：PPT 翻页是整屏替换、动画是一步步加内容，都没有「擦掉
    一片字」的动作。改成「整页静止够久才取一帧」，见 slide_pages()。
    """
    x0, y0, x1, y1 = slot["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    raw = sc["ink"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1]
    # 滞回：有明显的字（≥INK_STRONG 像素）才算「写上了」，几乎没有墨迹才算「空了」；
    # 淡笔画在压缩噪声下时有时无，夹在中间的不改状态
    ink, blank = raw >= INK_STRONG, raw <= 1
    occ = sc["occ"][slot["i0"]:slot["i1"], gy0:gy1, gx0:gx1] >= OCC_ON
    t = sc["t"][slot["i0"]:slot["i1"]]
    k3 = np.ones((3, 3), np.uint8)
    n = len(t)
    shape = ink.shape[1:]
    state = np.zeros(shape, bool)
    run_on = np.zeros(shape, np.int16)
    run_off = np.zeros(shape, np.int16)
    states = np.zeros((n,) + shape, bool)
    cur = np.zeros(n, np.int32)
    removed = np.zeros(n, np.int32)                # 这一步被确认擦掉的格数
    for i in range(n):
        vis = ~(cv2.dilate(occ[i].astype(np.uint8), k3) > 0)
        on, off = vis & ink[i], vis & blank[i]
        run_on = np.where(on, run_on + 1, np.where(off, 0, run_on))
        run_off = np.where(off, run_off + 1, np.where(on, 0, run_off))
        new = np.where(run_on >= CONFIRM, True, np.where(run_off >= CONFIRM, False, state))
        removed[i] = int((state & ~new).sum())
        state = new
        states[i] = state
        cur[i] = int(state.sum())

    pages = []

    def snap(j: int, i_from: int, cause: str) -> None:
        if cur[j] >= MIN_PAGE_CELLS:
            pages.append({"roi": slot["roi"], "band": slot["band"], "rect": slot["rect"],
                          "i0": slot["i0"] + i_from, "i1": slot["i0"] + j,
                          "t0": float(t[i_from]), "t1": float(t[j]),
                          "cells": int(cur[j]), "cause": cause, "grid": states[j].copy()})

    w = ERASE_WINDOW
    rem = np.convolve(removed, np.ones(w, np.int32))[:n]      # 最近 w 个采样里被擦掉的格数
    last = 0
    i = 0
    while i < n:
        peak = int(cur[last:i + 1].max())
        quiet = max(ERASE_MIN_CELLS // 3, ERASE_QUIET * peak)  # 低于它 = 只是噪声在闪
        if rem[i] >= max(ERASE_MIN_CELLS, ERASE_PART * peak):
            # 这次擦除从哪开始：往回找窗口累计还在噪声水平的最后时刻。
            # rem[s0] 刚越过 quiet，说明第一批真正被擦的字就在 s0 附近（最多往前退 CONFIRM 步），
            # 不再盲目减整个 ERASE_WINDOW（原写法会丢掉擦前最后 19 秒，且导致与上次擦除的
            # last 重叠而产生 i0==i1 的单帧死页）。
            s0 = i
            while s0 > last and s0 > i - 2 * w and rem[s0 - 1] > quiet:
                s0 -= 1
            pre = s0
            while pre > last and pre > s0 - CONFIRM and removed[pre - 1] > 0:
                pre -= 1
            lo, hi = last, max(last + 1, pre)
            j = lo + int(np.argmax(cur[lo:hi]))                 # 擦之前字最多的那一刻
            snap(j, last, "erase")
            # 等这次擦除结束（窗口累计回到噪声水平）再继续检测下一次，
            # 但下一页的起始帧 last 锚定在实际最后一次擦除发生处（而非 20 秒后的卷积尾巴），
            # 避免把擦完后 20 秒的干净帧全部吞掉导致下一页只剩 1 帧。
            k = i
            last_rm = i
            rm_floor = max(2, int(quiet // max(1, w)))
            while k < n and rem[k] > quiet:
                if removed[k] > rm_floor:
                    last_rm = k
                k += 1
            last = min(max(j + 1, last_rm + 1), n - 1)
            i = k
        else:
            i += 1
    if last < n - 1:
        j = last + int(np.argmax(cur[last:]))
        snap(j, last, "end")
        if (j < n - 1 and cur[-1] >= MIN_PAGE_CELLS
                and not np.array_equal(states[j], states[n - 1])):
            snap(n - 1, last, "end")                             # 结尾的状态和字最多时不同，也留一张
    return pages


def paginate_slot(slot: dict, sc: dict) -> list[dict]:
    """按帧区分 PPT 与板书，在同一板位内也避免把 PPT 翻页当擦板。

    整个板位以亮底为主 → 全走幻灯片稳定分页；混合板位 → 连续亮底区间走幻灯片
    分页，其余区间走原来的板书擦除分页。板书课没有亮底帧，行为完全不变。
    """
    if is_slide_slot(slot, sc):
        return slide_pages(slot, sc)
    bright = slot_brightness(slot, sc) >= SLIDE_BRIGHT
    t = sc["t"][slot["i0"]:slot["i1"]]
    if len(t) == 0:
        return []
    settle_n = max(2, int(round(SLIDE_SETTLE_S / max(1e-6, float(np.median(np.diff(t))) if len(t) > 1 else 1.0))))
    slide_runs = [(a, b) for a, b in _runs(bright)
                  if b - a >= settle_n and t[b - 1] - t[a] >= SLIDE_SETTLE_S]
    if not slide_runs:
        return board_pages(slot, sc)
    pages = []
    prev = 0
    for a, b in slide_runs:
        if a > prev:
            sub = dict(slot, i0=slot["i0"] + prev, i1=slot["i0"] + a)
            pages += board_pages(sub, sc)
        sub = dict(slot, i0=slot["i0"] + a, i1=slot["i0"] + b)
        pages += slide_pages(sub, sc)
        prev = b
    if prev < len(t):
        sub = dict(slot, i0=slot["i0"] + prev, i1=slot["i1"])
        pages += board_pages(sub, sc)
    return pages


def layout_modes(cal: dict, sc: dict) -> np.ndarray | None:
    """每一采样帧属于哪种布局：True=投影幕/PPT 模式，False=全教室录像。

    判据是**结构**，不是亮度：PPT 录屏在画面约 75% 处有一道竖直断崖
    （左边幻灯片 / 右边深色栏目）；全教室录像没有这道边，右侧也不是深色。
    这样深色模板的 PPT 也不会被误判成教室（data/3 的 s18/s20 实测）。
    """
    gray = sc.get("gray")
    if gray is None:
        return None
    n, H, W = gray.shape
    col = gray.mean(axis=1).astype(np.float32)          # (n, W) 每列平均亮度
    cs = np.cumsum(col, axis=1)
    best_drop = np.full(n, -1e9, np.float32)
    best_right = np.zeros(n, np.float32)
    bx0, bx1 = int(W * 0.60), int(W * 0.85)
    for bx in range(bx0, bx1):
        left = (cs[:, bx - 1] - cs[:, max(0, bx - 5)]) / max(1, bx - max(0, bx - 5))
        right = (cs[:, W - 1] - cs[:, bx - 1]) / max(1, W - bx)
        drop = left - right
        upd = drop > best_drop
        best_drop[upd] = drop[upd]
        best_right[upd] = right[upd]
    A = (best_drop > 80) & (best_right < 120)
    # 去掉 1~2 帧的抖动，再补上短暂相反判定
    if len(A) > 5:
        for _ in range(2):
            pad = np.r_[A[0], A, A[-1]]
            A = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
    return A


def slide_bbox(page: dict, sc: dict, cal: dict) -> list[int] | None:
    """PPT 页的完整投影幕矩形（960 宽坐标系）。

    取该帧最大的亮底连通块。这样右侧深色栏目、桌面任务栏都不会进裁剪。
    """
    gray = sc.get("gray")
    if gray is None or page["i1"] >= len(gray):
        return None
    img = gray[page["i1"]]
    mask = (img > 150).astype(np.uint8)
    if mask.mean() < 0.05:
        return None
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 0.08 * mask.size:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    pad = 2
    # 右侧栏目 / 小视频窗的起点 = 从右往左一大片持续深色的列。
    # PPT 的真实宽度由这条竖直分界线决定，不能按固定比例裁（data/3 实测
    # PPT 到画面的 75%，按 65% 裁会切掉右边一截）。
    col = img.mean(axis=0)
    boundary = None
    for bx in range(int(gray.shape[2] * 0.45), gray.shape[2]):
        if float(col[bx:].mean()) < 120 and float(col[bx:].std()) < 45:
            boundary = bx
            break
    x_end = ((boundary + pad) if boundary is not None else (x + w + pad)) * GRID
    box = [int(max(0, (x - pad) * GRID)), int(max(0, (y - pad) * GRID)),
           int(min(gray.shape[2] * GRID, x_end)),
           int(min(gray.shape[1] * GRID, (y + h + pad) * GRID))]
    # 深色列搜索可能落到亮块左侧（右侧窄栏帧上实测），框会变成 x1 <= x0——
    # 这样的框渲染出来是空图，直接报失败让调用方丢页。
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def classroom_board_bbox(page: dict, sc: dict, cal: dict,
                         A: np.ndarray | None) -> list[int] | None:
    """全教室录像里的黑板矩形：按深色列剖面找板，排除左侧亮幕布和右边缘。

    投影幕即使偏暗，也往往贴着画面左边、纹理与黑板不同；黑板是一块**居中的
    深色竖条**（data/3 实测板约占画面 35%–65%）。这里按列统计深色占比，
    取不贴边、面积最大的一条；上下再用同样的剖面收紧。幕布挡住时，从同一段
    录像前后 60 秒取更大范围的板边补回。
    """
    gray = sc.get("gray")
    if gray is None:
        return None
    H, W = gray.shape[1], gray.shape[2]
    rx0, ry0, rx1, ry1 = cal["rois"][page["roi"]]
    sx, sy = 960.0 / cal["size"][0], 540.0 / cal["size"][1]
    hx0, hy0 = max(0, int(rx0 * sx) // GRID), max(0, int(ry0 * sy) // GRID)
    hx1, hy1 = min(W, -(-int(rx1 * sx) // GRID)), min(H, -(-int(ry1 * sy) // GRID))
    if hx1 - hx0 < 8 or hy1 - hy0 < 8:
        return None

    def runs(mask: np.ndarray, min_len: int):
        d = np.diff(np.r_[0, mask.astype(np.int8), 0])
        return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))
                if b - a >= min_len]

    def profile_box(i: int):
        img = gray[i]
        dark = (img < 110) & (img > 8)
        # 列：深色占比高的一条竖带。贴画面左右边的幕布/墙不算黑板。
        col = dark[hy0:hy1, hx0:hx1].mean(axis=0)
        cands = [(a + hx0, b + hx0) for a, b in
                 runs(col > 0.55, max(8, int(0.06 * W)))]
        edge = int(0.02 * W)
        inner = [(a, b) for a, b in cands if a > hx0 + edge and b < hx1 - edge]
        pool = inner or cands
        if not pool:
            return None
        a, b = max(pool, key=lambda ab: (ab[1] - ab[0]) *
                   float(col[ab[0] - hx0:ab[1] - hx0].mean()))
        # 行：在选中的竖带里找最长的深色横带
        row = dark[hy0:hy1, a:b].mean(axis=1)
        rr = [(c + hy0, d + hy0) for c, d in
              runs(row > 0.45, max(6, int(0.06 * H)))]
        if not rr:
            return None
        c, d = max(rr, key=lambda cd: cd[1] - cd[0])
        return (a, c, b, d)

    box = profile_box(page["i1"])
    if box is None:
        return None
    bx0, by0, bx1, by1 = box
    # 幕布部分遮挡时，从同段全教室帧里找更完整的板边（同一条竖带才并）
    if A is not None:
        for i in list(range(page["i1"], min(len(gray), page["i1"] + 60), 5)) + \
                 list(range(page["i1"], max(0, page["i1"] - 60), -5)):
            if 0 <= i < len(A) and A[i]:
                continue
            other = profile_box(i)
            if other is None:
                continue
            ox0, oy0, ox1, oy1 = other
            if abs(ox0 - bx0) <= 0.12 * W and abs(ox1 - bx1) <= 0.12 * W:
                bx0, bx1 = min(bx0, ox0), max(bx1, ox1)
                by0, by1 = min(by0, oy0), max(by1, oy1)
    if (bx1 - bx0) < 0.10 * W or (by1 - by0) < 0.08 * H:
        return None
    return [int(bx0 * GRID), int(by0 * GRID), int(bx1 * GRID), int(by1 * GRID)]


def split_classroom_page(p: dict) -> list[dict]:
    """教室黑板是上下两块时，拆成上/下两个板页。

    data/3 的黑板横梁在板面中线附近；两块板各自独立成页，避免上半页的
    板书和下半页的内容被 OCR/提图混在一起。只对“PPT 录屏课里的教室段”
    启用（调用方保证），普通板书课不拆。
    """
    x0, y0, x1, y1 = p["rect"]
    mid = (y0 + y1) // 2
    if mid - y0 < 40 or y1 - mid < 40:
        return [p]
    top = dict(p); bot = dict(p)
    top["rect"] = [x0, y0, x1, mid - 2]
    bot["rect"] = [x0, mid + 2, x1, y1]
    top["roi"] = int(p["roi"]) * 2
    bot["roi"] = int(p["roi"]) * 2 + 1
    top["band"] = int(p.get("band") or 0) * 2
    bot["band"] = int(p.get("band") or 0) * 2 + 1
    return [top, bot]


def is_blank_split_panel(page: dict, sc: dict) -> bool:
    """Reject only panels with no local bright strokes in their interior.

    ``gray`` is already GRID-pooled, so even faint chalk can have only a few
    levels of contrast. A small white top-hat removes smooth illumination rather
    than comparing absolute brightness. Ignore five grid cells of frame/seam
    (20 scan pixels: the frame can extend well inside the estimated crop);
    two contrasting interior cells suffice to keep even very sparse writing.
    Missing, clipped, tiny or substantially occluded observations are uncertain:
    keep them for the later full-resolution filtering instead of losing content.
    """
    gray = sc.get("gray")
    i = page["i1"]
    if gray is None or not 0 <= i < len(gray):
        return False
    x0, y0, x1, y1 = page["rect"]
    h, w = gray.shape[1:]
    a, b, c, d = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    if not (0 <= a < c <= w and 0 <= b < d <= h):
        return False
    border = 5
    if min(d - b, c - a) < 2 * border + 5:
        return False
    interior = np.s_[b + border:d - border, a + border:c - border]
    occ = sc.get("occ")
    if occ is not None and (i >= len(occ) or
                            float((occ[i][interior] >= OCC_ON).mean()) > 0.1):
        return False
    sub = np.ascontiguousarray(gray[i][interior])
    contrast = cv2.morphologyEx(sub, cv2.MORPH_TOPHAT, np.ones((5, 5), np.uint8))
    return int(np.count_nonzero(contrast >= 6)) < 2


def apply_layout_modes(cal: dict, sc: dict, pages: list[dict]) -> list[dict]:
    """按布局模式过滤页面：PPT 页只留左侧投影幕，丢掉右侧栏目。"""
    A = layout_modes(cal, sc)
    if A is None or float(A.mean()) < 0.25:
        return pages                     # 板书课：完全走原来的逻辑
    ppt_video = True
    out = []
    for p in pages:
        i0, i1 = p["i0"], min(p["i1"], len(A) - 1)
        if i1 < i0:
            continue
        frac = float(A[i0:i1 + 1].mean())
        if frac >= 0.5:                  # PPT 模式
            if p["roi"] != 0:
                continue                 # 右侧栏目整列裁掉
            box = slide_bbox(p, sc, cal)
            if box is not None:
                p["rect"] = box
            p["mode"] = "ppt"
        else:
            p["mode"] = "classroom"
            box = classroom_board_bbox(p, sc, cal, A)
            if box is not None:
                p["rect"] = box
            # 空黑板（整段平均墨迹 < MIN_PAGE_CELLS）不是内容。PPT 课里这种段多半
            # 是老师切了全屏课件或过渡画面（drop≈0 被判教室）：黑板上没有字，但
            # 课件有——有亮底大块就按 slide 取课件页，否则整页丢弃，别让空板/假板
            # 流到 OCR 和写稿（data/3/2 实测 4 段假板条墨迹为 0；真板书段 100+ 格，
            # data/3/1 的教室黑板全部有字，不受影响）。
            dark_seg = sc.get("dark")
            if ppt_video and dark_seg is not None:
                x0, y0, x1, y1 = p["rect"]
                ink = float((dark_seg[p["i0"]:p["i1"], y0 // GRID:-(-y1 // GRID),
                                       x0 // GRID:-(-x1 // GRID)] >= INK_STRONG)
                            .mean(axis=0).sum())
                if ink < MIN_PAGE_CELLS:
                    box2 = slide_bbox(p, sc, cal)
                    if box2 is not None:
                        p["rect"] = box2
                        p["mode"] = "ppt"
                        out.append(p)
                    continue
            # 全教室录像里亮着的投影幕不是黑板：裁剪区里深色像素太少就丢掉。
            # PPT 课例外：这多半是老师切了全屏课件（drop≈0 被判教室、课件文字
            # 多到空板判据不触发，data/3/4 实测一页 10 分钟推导被丢）——
            # 有亮底大块就按 slide 取课件页，否则才丢。
            gray = sc.get("gray")
            if gray is not None and p["i1"] < len(gray):
                x0, y0, x1, y1 = p["rect"]
                sub = gray[p["i1"], y0 // GRID:-(-y1 // GRID), x0 // GRID:-(-x1 // GRID)]
                if sub.size and float((sub < 150).mean()) < 0.45:
                    box2 = slide_bbox(p, sc, cal) if ppt_video else None
                    if box2 is not None:
                        p["rect"] = box2
                        p["mode"] = "ppt"
                        out.append(p)
                    continue
            # 一条窄带（例如只有话筒/桌面）不是整板
            if (p["rect"][2] - p["rect"][0]) < 0.15 * 960 or \
                    (p["rect"][3] - p["rect"][1]) < 0.12 * 540:
                continue
            # PPT 录屏课里的教室黑板若是上下叠放两块（纵横比 >= 0.55），拆开各自成页；
            # 宽扁单排横板（如高等代数左右分块黑板，h/w ≈ 0.35）不纵向腰斩。
            # 空白面板（没写字的那半块）不进板表，否则 OCR/提图会拿它当一页。
            if ppt_video:
                rw = max(1, p["rect"][2] - p["rect"][0])
                rh = max(1, p["rect"][3] - p["rect"][1])
                if rh / rw >= 0.55:
                    for q in split_classroom_page(p):
                        if is_blank_split_panel(q, sc):
                            continue
                        out.append(q)
                    continue
            # 裁剪区左边仍是一片亮幕布（没能找到黑板左沿）→ 不要把这页当黑板
            if gray is not None and p["i1"] < len(gray):
                x0, y0, x1, y1 = p["rect"]
                strip = gray[p["i1"], y0 // GRID:-(-y1 // GRID),
                             x0 // GRID:max(x0 // GRID + 1, -(-x1 // GRID) // 6)]
                if strip.size and float(strip.mean()) > 150:
                    continue
        out.append(p)
    return out


def classify_pip_frames(cal: dict, sc: dict) -> np.ndarray:
    """对画中画 PiP PPT 课的每一粗扫帧判别：True = PPT 直接展示帧，False = 教室/其他帧。

    判别时屏蔽已标定的现场摄像头画中画区域（pip_box）与底部 5% 水印/任务栏，
    只看主画面亮底占比与均值（实测 PPT 帧 bright_frac ≥ 0.70 / mean ≈ 217，
    教室帧即便降下银幕 bright_frac ≤ 0.25 / mean ≤ 136，桌面壁纸 bright_frac < 0.05）。
    """
    gray = sc.get("gray")
    n = len(sc["t"])
    if gray is None or n == 0:
        return np.zeros(n, dtype=bool)
    _, gh, gw = gray.shape
    W, H = cal["size"]
    sx, sy = (gw / float(W)), (gh / float(H))
    main_mask = np.ones((gh, gw), dtype=bool)
    main_mask[int(gh * 0.95):, :] = False
    pip_box = cal.get("pip_box")
    if pip_box is not None:
        px0 = max(0, int(np.floor(pip_box[0] * sx)) - 1)
        py0 = max(0, int(np.floor(pip_box[1] * sy)) - 1)
        px1 = min(gw, int(np.ceil(pip_box[2] * sx)) + 1)
        py1 = min(gh, int(np.ceil(pip_box[3] * sy)) + 1)
        main_mask[py0:py1, px0:px1] = False
    if not main_mask.any():
        main_mask[:] = True

    vals = gray[:, main_mask]
    bright_frac = (vals > 175).mean(axis=1)
    main_mean = vals.mean(axis=1)
    is_ppt = (bright_frac >= 0.45) & (main_mean >= 165.0)
    if len(is_ppt) > 5:
        for _ in range(2):
            pad = np.r_[is_ppt[0], is_ppt, is_ppt[-1]]
            is_ppt = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
    return is_ppt


def _split_classroom_subpanels(r_idx: int, rx0: int, ry0: int, rx1: int, ry1: int,
                               sc: dict, is_ppt: np.ndarray) -> list[tuple[int, int, int, int]]:
    """若一个教室黑板 ROI 横跨左右两块并排黑板（中间有固定金属竖框/墙缝），按低分位非板面列剖面拆开。

    用非 PPT 帧 colp 的 25% 分位数（而非中位数）：临时降下的投影银幕在升起时段 colp≈0，
    不会被当成固定竖框；真正的两板中缝在几乎所有教室帧里 colp 都 ≥ 0.60。
    """
    colps = sc.get("colp")
    if not colps or r_idx >= len(colps):
        return [(rx0, ry0, rx1, ry1)]
    cls_mask = ~is_ppt
    if not cls_mask.any():
        return [(rx0, ry0, rx1, ry1)]
    c_cls = colps[r_idx][cls_mask]
    if c_cls.shape[0] == 0 or c_cls.shape[1] < 20:
        return [(rx0, ry0, rx1, ry1)]
    # 仅取低分位（25%）：固定竖框在所有帧都是非板面，临时银幕/老师走动会被滤掉
    p25 = np.percentile(c_cls, 25, axis=0)
    runs = [(a, b) for a, b in _runs(p25 < 0.60) if (b - a) >= 0.25 * len(p25)]
    if len(runs) >= 2:
        return [(rx0 + a, ry0, rx0 + b, ry1) for a, b in runs]
    return [(rx0, ry0, rx1, ry1)]


def _trim_bright_screen_edges(rect: list[int], gray_seg: np.ndarray) -> list[int] | None:
    """裁掉黑板框左右两侧可能侵入的亮白投影银幕（及顶部亮白墙），只保留纯净黑板区域。"""
    if gray_seg is None or gray_seg.size == 0:
        return rect
    x0, y0, x1, y1 = rect
    gx0, gy0 = max(0, x0 // GRID), max(0, y0 // GRID)
    gx1, gy1 = min(gray_seg.shape[2], -(-x1 // GRID)), min(gray_seg.shape[1], -(-y1 // GRID))
    if gx1 <= gx0 + 4 or gy1 <= gy0 + 4:
        return rect
    sub = gray_seg[:, gy0:gy1, gx0:gx1]
    # 每列的亮白占比（降下的投影银幕 gray > 145）
    col_bright = (sub > 145).mean(axis=(0, 1))
    dark_runs = _runs(col_bright < 0.45)
    if not dark_runs:
        return None
    # 取最宽的暗底黑板连续列段（去掉左/右侧亮银幕）
    ca, cb = max(dark_runs, key=lambda ab: ab[1] - ab[0])
    if (cb - ca) < max(8, int(0.35 * (gx1 - gx0))):
        return None
    # 在选中的黑板列段内收紧上下白墙边（row_mean > 150 的亮条裁掉）
    sub_c = sub[:, :, ca:cb]
    row_mean = np.median(sub_c, axis=(0, 2))
    row_runs = _runs(row_mean <= 150.0)
    if row_runs:
        ra, rb = max(row_runs, key=lambda ab: ab[1] - ab[0])
        if (rb - ra) >= max(4, int(0.50 * (gy1 - gy0))):
            y0 = (gy0 + ra) * GRID
            y1 = (gy0 + rb) * GRID
    nx0 = (gx0 + ca) * GRID
    nx1 = (gx0 + cb) * GRID
    if nx1 - nx0 < int(0.15 * WS) or y1 - y0 < int(0.08 * (gray_seg.shape[1] * GRID)):
        return None
    return [int(nx0), int(y0), int(nx1), int(y1)]


def paginate_pip_video(cal: dict, sc: dict) -> list[dict]:
    """画中画 PiP PPT + 教室辅助板书课的统一分页流程：
    1. PPT 直接展示段：屏蔽画中画小窗内的教师/学生走动后跑 slide_pages，输出整幅 PPT + pip_box（渲染时抹除小窗）；
    2. 教室板书段：先按固定竖缝拆开并排双黑板，再对每块子板逐帧过滤「银幕降下覆盖」与「电脑桌面」，
       只在黑板实际露出时段跑 board_pages，并裁掉侧边侵入的亮银幕/白墙，只保留纯净黑板融帧。
    """
    t = sc["t"]
    n = len(t)
    gray = sc.get("gray")
    if n == 0 or gray is None:
        return []
    _, gh, gw = gray.shape
    W, H = cal["size"]
    s = WS / float(W)
    hs = int(round(H * s))
    sx, sy = gw / float(W), gh / float(H)
    pip_box = cal.get("pip_box")
    is_ppt = classify_pip_frames(cal, sc)
    pages: list[dict] = []

    # ── 1. PPT 直接展示段 ──
    ppt_runs = [(a, b) for a, b in _runs(is_ppt)
                if b - a >= 2 and float(t[b - 1] - t[a]) >= SLIDE_MIN_PAGE_S]
    if ppt_runs:
        dark_masked = sc["dark"].copy()
        gray_masked = gray.copy()
        if pip_box is not None:
            px0 = max(0, int(np.floor(pip_box[0] * sx)) - 1)
            py0 = max(0, int(np.floor(pip_box[1] * sy)) - 1)
            px1 = min(gw, int(np.ceil(pip_box[2] * sx)) + 1)
            py1 = min(gh, int(np.ceil(pip_box[3] * sy)) + 1)
            dark_masked[:, py0:py1, px0:px1] = 0
            gray_masked[:, py0:py1, px0:px1] = 220
        # 底部 5% 水印/任务栏也屏蔽，避免滚动时钟/字幕干扰翻页稳定性
        dark_masked[:, int(gh * 0.95):, :] = 0
        sc_ppt = dict(sc, dark=dark_masked, gray=gray_masked, occ=np.zeros_like(sc["occ"]))
        ppt_roi_id = len(cal["rois"]) + 10
        for a, b in ppt_runs:
            slot = {"roi": ppt_roi_id, "band": 0, "i0": a, "i1": b, "rect": [0, 0, WS, hs]}
            for p in slide_pages(slot, sc_ppt):
                if p.get("cells", 0) < MIN_PAGE_CELLS:
                    continue
                p["mode"] = "ppt"
                if pip_box is not None:
                    p["pip_box"] = list(pip_box)
                pages.append(p)

    # ── 2. 教室板书辅助书写段（严格去银幕、去同学、去小窗，只留黑板）──
    if cal.get("has_blackboard", True):
        nb = sc.get("nb")
        panel_id = 0
        for r_idx, r_box in enumerate(cal["rois"]):
            rx0 = max(0, int(round(r_box[0] * s)))
            ry0 = max(0, int(round(r_box[1] * s)))
            rx1 = min(WS, int(round(r_box[2] * s)))
            ry1 = min(hs, int(round(r_box[3] * s)))
            if rx1 - rx0 < int(0.15 * WS) or ry1 - ry0 < int(0.10 * hs):
                continue
            subpanels = _split_classroom_subpanels(r_idx, rx0, ry0, rx1, ry1, sc, is_ppt)
            for px0, py0, px1, py1 in subpanels:
                cur_roi = panel_id
                panel_id += 1
                gx0, gy0 = max(0, px0 // GRID), max(0, py0 // GRID)
                gx1, gy1 = min(gw, -(-px1 // GRID)), min(gh, -(-py1 // GRID))
                if gx1 <= gx0 + 2 or gy1 <= gy0 + 2:
                    continue
                sub_g = gray[:, gy0:gy1, gx0:gx1]
                dark_frac = (sub_g < 145).mean(axis=(1, 2))
                mean_g = sub_g.mean(axis=(1, 2))
                # 只有非 PPT 帧、该子黑板未被亮白银幕盖住、且呈现黑板底色（非电脑桌面）才算露出
                exposed = (~is_ppt) & (dark_frac >= 0.60) & (mean_g <= 140.0)
                if nb is not None:
                    board_frac = (nb[:, gy0:gy1, gx0:gx1] < STATIC_NB).mean(axis=(1, 2))
                    exposed &= (board_frac >= 0.35)
                if len(exposed) > 5:
                    for _ in range(2):
                        pad = np.r_[exposed[0], exposed, exposed[-1]]
                        exposed = (pad[:-2].astype(np.int8) + pad[1:-1] + pad[2:]) >= 2
                for a, b in _runs(exposed):
                    if b - a < 2 or float(t[b - 1] - t[a]) < MIN_EPOCH_S:
                        continue
                    trimmed = _trim_bright_screen_edges([px0, py0, px1, py1], gray[a:b])
                    if trimmed is None:
                        continue
                    bb_slot = {"roi": cur_roi, "band": 0, "i0": a, "i1": b, "rect": trimmed}
                    for p in board_pages(bb_slot, sc):
                        p["mode"] = "classroom"
                        p["valid_range"] = [a, b]
                        rw = max(1, p["rect"][2] - p["rect"][0])
                        rh = max(1, p["rect"][3] - p["rect"][1])
                        if rh / rw >= 0.55:
                            for q in split_classroom_page(p):
                                if not is_blank_split_panel(q, sc):
                                    pages.append(q)
                        else:
                            pages.append(p)
    return pages


def paginate(cal: dict, sc: dict) -> list[dict]:
    if cal.get("ppt_layout") == "pip":
        pages = paginate_pip_video(cal, sc)
        pages.sort(key=lambda p: (p["t1"], p["roi"], p["band"]))
        return pages
    pages = []
    for slot in slots_of(cal, sc):
        pages += paginate_slot(slot, sc)
    pages = apply_layout_modes(cal, sc, pages)
    pages.sort(key=lambda p: (p["roi"], p["t1"], p["band"]))
    return pages


# ───────────────────────────────────────────────────────────── 3c. 去重
MAX_LOST = 0.05      # A 的笔画像素至多这么大比例不在 B 里 = A ⊆ B
LOW_SEEN = 0.6       # 看清的像素不到这个比例 = 低可见度页
LOW_SEEN_MAX_LOST = 0.2
EARLIER_MARGIN = 0.05  # 更早的页要吞掉更晚的页，B 多出来的至少要比 A 多出来的多这么多
LOST_STRIPS = 8
STROKE_BORDER = 18
MIN_STROKE_FRAC = 0.004   # 一页的笔画像素至少占这么大比例，否则当空板

# ── 幻灯片（PPT/投影）模式 ──────────────────────────────────────────────
# 板页课看「哪一批字被擦掉」，投影课不能这么看：翻页是整屏替换、动画是一步步加内容，
# 按「擦除」分页会把动画中间态、翻页残影全截下来（data/3 两小时截出 121 页，大量半页）。
# 投影课只认一件事：**整页静止显示够久** = 这一页已经放完，此时取一帧。
SCAN_SCHEMA = 3          # scan.npz 格式版本（dark/gmean + 分区亮度 gray）
SLIDE_BRIGHT = 170.0     # ROI 平均灰度 ≥ 它 = 亮底（投影幕/白板）
SLIDE_BRIGHT_FRAC = 0.5  # 一个板位里亮底采样占比 ≥ 它 → 整段按幻灯片处理
SLIDE_SETTLE_S = 4.0     # 整页连续不变 ≥ 这么久 = 已放完
SLIDE_QUIET = 0.01       # 相邻两帧变化 ≤ 1% 格子 = 静止（抖动/压缩噪声不算变）
SLIDE_MIN_PAGE_S = 8.0   # 一页至少完整展示 8 s；4~7 s 的淡入淡出稳定段不算一页
SLIDE_MERGE_CHANGE = 0.20  # 相邻稳定画面内容变化 ≤20% = 同页动画，不算翻页
SLIDE_CUT = 0.20        # 整页灰度直方图差异 ≥5% 且连续两帧 = 真正翻页



def strokes(img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """原分辨率图 → 粉笔笔画掩码（亮的细结构；话筒/板擦这类暗的或成块的不算）。

    valid：精修时至少有一帧看清过的像素。一直被人挡着的地方不算——人身上的亮边会被
    当成笔画，让「这页是不是那页的子集」判不准。四周一圈板框也不算。
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(9, int(round(img.shape[1] / 60)) | 1)
    m = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8)) > 35
    b = STROKE_BORDER
    m[:b] = m[-b:] = False
    m[:, :b] = m[:, -b:] = False
    if valid is not None:
        m &= cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return m


def lost_frac(sa: np.ndarray, sb: np.ndarray, dx: int = 0) -> float:
    """a 的笔画有多大比例**不在** b 里（0 = a ⊆ b）。

    机位固定、都是原分辨率裁图：同一块板在两张图里只差一个纵向位移（板被推走/被遮住
    一部分），横向位移 dx 由两张图的裁框给定。先在 1/4 分辨率上搜纵向位移，再在原分辨率
    ±4px 内细化；a 的笔画落在 b 画面外的算丢。
    """
    na = int(sa.sum())
    if na == 0:
        return 0.0
    ha, wa = sa.shape
    hb, wb = sb.shape
    k = np.ones((7, 7), np.uint8)
    bd = cv2.dilate(sb.astype(np.uint8), k)

    def hits(dy: int, ddx: int, A, B) -> int:
        h_a, w_a = A.shape
        h_b, w_b = B.shape
        y0, y1 = max(0, dy), min(h_a, dy + h_b)
        x0, x1 = max(0, ddx), min(w_a, ddx + w_b)
        if y1 <= y0 or x1 <= x0:
            return 0
        return int((A[y0:y1, x0:x1] & B[y0 - dy:y1 - dy, x0 - ddx:x1 - ddx]).sum())

    # 粗搜纵向位移：1/2 分辨率、b 不膨胀（膨胀后密集页对谁都「差不多对得上」，峰不尖）
    q = 2
    As = cv2.resize(sa.astype(np.uint8), (wa // q, ha // q), interpolation=cv2.INTER_AREA) > 0
    Bs = cv2.resize(sb.astype(np.uint8), (wb // q, hb // q), interpolation=cv2.INTER_AREA) > 0
    best = q * max(range(-(Bs.shape[0] - 1), As.shape[0]),
                   key=lambda dy: hits(dy, dx // q, As, Bs))
    # 板上下移动后透视略有变化（横向比例差一点），整张图一个位移对不齐：
    # 分竖条，各自在全局位移附近 ±8px 微调
    B = bd > 0
    got = 0
    for c in range(LOST_STRIPS):
        c0, c1 = c * wa // LOST_STRIPS, (c + 1) * wa // LOST_STRIPS
        strip = np.zeros_like(sa)
        strip[:, c0:c1] = sa[:, c0:c1]
        if not strip.any():
            continue
        got += max(hits(best + dy, dx + ddx, strip, B)
                   for dy in range(-8, 9, 2) for ddx in range(-8, 9, 2))
    return 1.0 - got / na


def _merge_time_spans(spans: list[tuple[float, float]], gap: float = 2.0) -> list[list[float]]:
    """排序并合并重叠或相邻（间隔 ≤ gap 秒）的时间段。"""
    clean = sorted((float(a), float(b)) for a, b in spans if b >= a)
    if not clean:
        return []
    merged = [[round(clean[0][0], 3), round(clean[0][1], 3)]]
    for a, b in clean[1:]:
        if a <= merged[-1][1] + gap:
            merged[-1][1] = round(max(merged[-1][1], b), 3)
        else:
            merged.append([round(a, 3), round(b, 3)])
    return merged


def dedup(pages: list[dict], imgs: list[np.ndarray], valids: list[np.ndarray]) -> list[int]:
    """空板丢掉；同一 ROI 里页 A ⊆ 页 B（B 更全）→ 丢 A。返回保留页的下标。

    推拉前后的同一页、板被遮住时的局部视图、擦到一半的残留，都是别的页的子集。
    宁可多留不可漏：A 只在「A 的字都在 B 里」且「B 比 A 多出来的不少于 A 比 B 多出来的」
    时才丢（两份几乎一样时，留看清像素更多的那份）。笔画数不能直接比——人身上的亮边、
    被挡住没补上的地方都会让它失真。
    """
    # 幻灯片不能按粉笔的亮笔画去重：白底黑字时 tophat 基本为空，动画中间态
    # 因而会被当成不同页。幻灯片直接使用分页时保存的暗色内容网格。
    S = [p.get("grid") if p.get("cause") == "slide" and p.get("grid") is not None
         else strokes(im, v) for p, im, v in zip(pages, imgs, valids)]
    n = [int(m.sum()) for m in S]
    seen = [float(v.mean()) for v in valids]
    N = len(pages)
    keep = [n[i] >= MIN_STROKE_FRAC * S[i].size for i in range(N)]
    for i in range(N):
        if not keep[i]:
            pages[i]["dup_of"] = -1                                     # 空板
    cache: dict[tuple[int, int], float] = {}

    def lost(i: int, j: int) -> float:
        if (i, j) not in cache:
            if pages[i].get("cause") == "slide" or pages[j].get("cause") == "slide":
                # 幻灯片没有黑板推拉造成的纵向位移；直接比较内容网格。
                # 允许上下 ±2 格的小位移，容忍投影轻微抖动。
                a, b = S[i].astype(bool), S[j].astype(bool)
                if a.shape != b.shape:
                    b = cv2.resize(b.astype(np.uint8), (a.shape[1], a.shape[0]),
                                   interpolation=cv2.INTER_NEAREST) > 0
                best = 1.0
                for dy in range(-2, 3):
                    shifted = np.zeros_like(b)
                    if dy < 0:
                        shifted[-dy:] = b[:dy]
                    elif dy > 0:
                        shifted[:-dy] = b[dy:]
                    else:
                        shifted = b
                    inter = int((a & shifted).sum())
                    best = min(best, 1.0 - inter / max(1, int(a.sum())))
                cache[(i, j)] = best
            else:
                dx = int(round((pages[j]["rect"][0] - pages[i]["rect"][0]) * imgs[i].shape[1]
                               / max(1, pages[i]["rect"][2] - pages[i]["rect"][0])))
                cache[(i, j)] = lost_frac(S[i], S[j], dx)
        return cache[(i, j)]

    def better(j: int, i: int) -> bool:
        """B=j 能代替 A=i 吗。

        板书越写越多：同一块板上更晚的那份通常更全，而它新写的字常被还站在板前的
        老师挡着（只按看清的区域比，看不出来）。所以更早的 B 要吞掉更晚的 A，必须
        明显更全；拿不准就两份都留。
        """
        lij = lost(i, j)
        # 大半被人挡着、填了底色的页：露出来的那点字只要基本都在别的页里就不留
        # （data/7：老师整段站在板前写，这一页几乎全是底色；完整版在板推走后另有一张）
        if lij > (MAX_LOST if seen[i] >= LOW_SEEN else LOW_SEEN_MAX_LOST):
            return False
        lji = lost(j, i)
        if lji <= MAX_LOST:                                 # 互相包含 = 同一页（推拉前后）：
            return (seen[j], n[j], j) > (seen[i], n[i], i)  # 留看得最清的那份
        if pages[j]["t1"] >= pages[i]["t1"]:
            return lji > lij
        return lji >= lij + EARLIER_MARGIN

    changed = True
    while changed:
        changed = False
        for i in sorted(range(N), key=lambda k: n[k]):
            if not keep[i]:
                continue
            for j in range(N):
                if i == j or not keep[j] or pages[i]["roi"] != pages[j]["roi"]:
                    continue
                if pages[i].get("mode") != pages[j].get("mode"):
                    continue                      # PPT 页与全教室页互不去重
                # 左右并排独立黑板（水平区间完全不重叠）互不去重
                if (pages[i]["rect"][2] <= pages[j]["rect"][0]
                        or pages[j]["rect"][2] <= pages[i]["rect"][0]):
                    continue
                if n[j] < 0.7 * n[i]:
                    continue
                if better(j, i):
                    keep[i] = False
                    pages[i]["dup_of"] = j
                    pages[i]["dup_lost"] = round(lost(i, j), 3)
                    changed = True
                    break
    kept = [i for i, k in enumerate(keep) if k]
    # 合并被去重归并页的时间窗口到最终保留页，避免下游 ⑤ 语音对齐丢失早先讲解时段
    grouped: dict[int, list[tuple[float, float]]] = {
        k: [(pages[k]["t0"], pages[k]["t1"])] for k in kept
    }
    for i in range(N):
        if keep[i]:
            continue
        cur = pages[i].get("dup_of")
        seen_chain: set[int] = set()
        while isinstance(cur, int) and cur >= 0 and not keep[cur] and cur not in seen_chain:
            seen_chain.add(cur)
            cur = pages[cur].get("dup_of")
        if isinstance(cur, int) and cur in grouped:
            grouped[cur].append((pages[i]["t0"], pages[i]["t1"]))
    for k in kept:
        pages[k]["time_spans"] = _merge_time_spans(grouped[k])
    return kept


# ───────────────────────────────────────────────────────────── 4. 精修
STATIC_NB = 8        # 一格（16 像素）里非板面像素 ≥ 它、且多数时刻如此 = 固定结构
OCC_PAD = 0.012     # 遮挡外扩（占画面宽度）：手、手里拿的书、衣服边
INSET = -6          # 原图像素；负 = 向外留边（带上板框，与真值裁法一致）
MAX_VIEWS = 16      # 一页最多取几帧原图来补被挡住的地方


def pick_views(page: dict, sc: dict) -> list[int]:
    """智能多帧选帧：优先选最新且遮挡最少的干净底帧，再选人物移开最远的帧补齐遮挡区。

    改进要点：
    1. 排除板框/白墙等永久非板面网格（static_grid），避免把白墙误当成永远补不齐的遮挡；
    2. 截止时刻 i1 往往正好是老师走上前准备擦板或学生经过的瞬间；在擦前近邻窗口内
       若存在几乎相同字迹但动态遮挡明显更少的帧，优先以其为底帧（同时保留 i1 补新字）；
    3. 补洞时按「与待补区域距离最远（减少人物阴影/手臂边缘侵入）」贪心挑选，不再只退 2 秒；
    4. 若本页时间窗极短且仍有大块遮挡，允许向紧邻前后未擦除帧借景补洞。
    """
    x0, y0, x1, y1 = page["rect"]
    gx0, gy0, gx1, gy1 = x0 // GRID, y0 // GRID, -(-x1 // GRID), -(-y1 // GRID)
    n_total = len(sc["t"])
    i0 = max(0, min(int(page["i0"]), n_total - 1))
    i1 = max(i0, min(int(page["i1"]), n_total - 1))
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)

    # 识别本页时间段内的静态非板面区域（板框、白墙、横梁），不纳入待补遮挡
    nb_slice = sc.get("nb")
    if nb_slice is not None and len(nb_slice) > i1:
        nb_seg = nb_slice[i0:i1 + 1, gy0:gy1, gx0:gx1]
        static_grid = np.median(nb_seg, axis=0) >= STATIC_NB
    else:
        static_grid = np.zeros((gy1 - gy0, gx1 - gx0), bool)
    board_area = ~static_grid
    if int(board_area.sum()) < 8:
        board_area = np.ones((gy1 - gy0, gx1 - gx0), bool)
    board_cells = int(board_area.sum())

    occ_arr = sc["occ"][:, gy0:gy1, gx0:gx1] >= OCC_ON
    ink_arr = sc["ink"][:, gy0:gy1, gx0:gx1] >= INK_STRONG

    def _occ(idx: int) -> np.ndarray:
        return (cv2.dilate(occ_arr[idx].astype(np.uint8), k3) > 0) & board_area

    def _occ_wide(idx: int) -> np.ndarray:
        return (cv2.dilate(occ_arr[idx].astype(np.uint8), k5) > 0) & board_area

    # 1. 在近邻完成态窗口内挑选最干净的底帧（避免拿正在擦板/人挡正中的 i1 当唯一底帧）
    base = i1
    occ_i1 = _occ(i1)
    occ_i1_cnt = int(occ_i1.sum())
    if occ_i1_cnt > max(4, int(0.02 * board_cells)) and i1 > i0:
        near_lo = max(i0, i1 - 25)
        best_idx = i1
        best_occ = occ_i1_cnt
        ink_i1 = ink_arr[i1]
        for k in range(i1 - 1, near_lo - 1, -1):
            ok_occ = _occ(k)
            cnt = int(ok_occ.sum())
            if cnt >= best_occ:
                continue
            # 校验 k 帧在双方都可见的区域上几乎包含了 i1 的全部字迹
            vis_both = board_area & ~occ_i1 & ~ok_occ
            ref_ink = ink_i1 & vis_both
            ref_n = int(ref_ink.sum())
            if ref_n >= 10:
                missing = int((ref_ink & ~ink_arr[k]).sum())
                if missing > max(6, int(0.05 * ref_n)):
                    continue
            best_occ = cnt
            best_idx = k
        if best_occ < int(0.8 * occ_i1_cnt):
            base = best_idx

    views: list[int] = [base]
    need = board_area & _occ(base)
    # 若换了更早的干净底帧，但 i1 上可能多写了局部新字，把 i1 放进次优先视图以补齐新字
    if base != i1 and (need & ~occ_i1).sum() >= 4:
        views.append(i1)
        need &= occ_i1

    # 2. 在 [i0, i1] 内按「净增益最大 + 尽量远离人物边缘（k5 无遮挡）」贪心选补洞帧
    min_gain = max(4, int(0.005 * board_cells))
    used = set(views)
    # 采样候选池（过长段落按步长抽样，保证速度且覆盖全段）
    span = i1 - i0 + 1
    step = 1 if span <= 180 else max(1, span // 180)
    cand_pool = list(range(i1, i0 - 1, -step))
    if i0 not in cand_pool:
        cand_pool.append(i0)

    while need.any() and len(views) < MAX_VIEWS:
        best_k = None
        best_score = (0, 0, -10**9)
        for k in cand_pool:
            if k in used:
                continue
            ok_occ = _occ(k)
            gain = int((need & ~ok_occ).sum())
            if gain < min_gain:
                continue
            # 优先人物离待补区更远（k5 也不沾边，阴影更少）且时间离 base 更近的帧
            clean_gain = int((need & ~_occ_wide(k)).sum())
            recency = -abs(k - base)
            score = (clean_gain, gain, recency)
            if score > best_score:
                best_score = score
                best_k = k
        if best_k is None:
            break
        views.append(best_k)
        used.add(best_k)
        need &= _occ(best_k)

    # 3. 兜底：若本页窗口很短且仍有较多未覆盖板面，从紧邻前后未擦除帧借景补洞
    if int(need.sum()) >= max(8, int(0.02 * board_cells)) and len(views) < MAX_VIEWS:
        ref_ink_base = ink_arr[base]
        occ_base = _occ(base)
        v_lo, v_hi = page.get("valid_range") or (0, n_total)
        v_lo = max(0, int(v_lo))
        v_hi = min(n_total, int(v_hi))
        extra_cands = list(range(max(v_lo, i0 - 1), max(v_lo - 1, i0 - 31), -2))
        extra_cands += list(range(min(v_hi - 1, i1 + 1), min(v_hi, i1 + 21), 2))
        extra_cands = [k for k in extra_cands if v_lo <= k < v_hi]
        for k in extra_cands:
            if k in used or not need.any() or len(views) >= MAX_VIEWS:
                break
            ok_occ = _occ(k)
            gain = int((need & ~ok_occ).sum())
            if gain < min_gain:
                continue
            vis_both = board_area & ~occ_base & ~ok_occ
            ref_n = int((ref_ink_base & vis_both).sum())
            if ref_n >= 15:
                lost = int((ref_ink_base & vis_both & ~ink_arr[k]).sum()) / ref_n
                if lost > 0.12:
                    continue
            views.append(k)
            used.add(k)
            need &= ok_occ
    return views


def static_mask(page: dict, sc: dict, shape: tuple[int, int], crop: tuple[int, int, int, int],
                scale: float) -> np.ndarray:
    """这一页时间段里绝大多数时刻都不是板面色的地方 = 板框、横梁、话筒等固定结构（原图坐标、裁剪后）。

    它们不是遮挡：当成遮挡再外扩一圈，会把紧贴板沿的第一行字一起抹掉（data/2 实测）。
    """
    H, W = shape
    nb = sc["nb"][page["i0"]:page["i1"] + 1]
    st = (np.median(nb, axis=0) >= STATIC_NB).astype(np.uint8)        # 粗扫网格
    full = cv2.resize(st, (int(round(st.shape[1] * GRID / scale)), int(round(st.shape[0] * GRID / scale))),
                      interpolation=cv2.INTER_NEAREST)
    out = np.zeros((H, W), np.uint8)
    out[:min(H, full.shape[0]), :min(W, full.shape[1])] = full[:H, :W]
    x0, y0, x1, y1 = crop
    return cv2.dilate(out, np.ones((2 * GRID + 1, 2 * GRID + 1), np.uint8))[y0:y1, x0:x1] > 0


def _match_exposure(src: np.ndarray, dst: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """将补洞源帧 src 的亮度/色偏对齐到底帧 dst，消除自动曝光波动导致的拼缝残影。"""
    if int(ref_mask.sum()) < 400:
        return src
    s_px = src[ref_mask].astype(np.float32)
    d_px = dst[ref_mask].astype(np.float32)
    s_med = np.median(s_px, axis=0)
    d_med = np.median(d_px, axis=0)
    gain = np.clip((d_med + 8.0) / (s_med + 8.0), 0.84, 1.20)
    # 轻微偏置补偿暗部漂移
    adj = src.astype(np.float32) * gain
    return np.clip(adj, 0, 255).astype(np.uint8)


def _blend_patch(out: np.ndarray, src: np.ndarray, take: np.ndarray, feather: int = 9) -> None:
    """将 src[take] 羽化融合进 out：内部 100% 保持清晰笔画，仅边界数像素平滑过渡去拼缝。"""
    if not take.any():
        return
    if feather <= 1:
        out[take] = src[take]
        return
    # 仅在 take 区域的外接框内做小半径羽化，兼顾速度与画质
    ys, xs = np.where(take)
    h, w = take.shape
    r = feather
    y0, y1 = max(0, int(ys.min()) - r), min(h, int(ys.max()) + r + 1)
    x0, x1 = max(0, int(xs.min()) - r), min(w, int(xs.max()) + r + 1)
    sub_mask = take[y0:y1, x0:x1].astype(np.float32)
    # 先对 mask 略微扩张 2px 使过渡带落在已填充/待填充交界处，再高斯羽化
    k = 2 * (r // 2) + 1
    alpha = cv2.GaussianBlur(sub_mask, (k, k), 0)
    # 保证核心区域严格为 1.0，不让底帧里的人影渗出来
    eroded = cv2.erode(sub_mask, np.ones((3, 3), np.uint8), iterations=1)
    alpha = np.where(eroded > 0.5, 1.0, np.where(sub_mask > 0.5, np.maximum(alpha, 0.5), alpha * 0.5))
    a3 = alpha[..., None]
    blended = out[y0:y1, x0:x1].astype(np.float32) * (1.0 - a3) + src[y0:y1, x0:x1].astype(np.float32) * a3
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)


def render_page(page: dict, views: list[int], frames: dict[int, np.ndarray], cal: dict,
                person: dict[int, np.ndarray] | None = None,
                sc: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """原分辨率无痕合成：干净底帧优先，被挡区域经曝光对齐+羽化融合由其他帧补齐。

    1. 第一轮用外扩人形+颜色掩码（含人影/手臂安全边）补齐主区域，并在粘贴前匹配曝光
       与边界羽化，消除硬拼缝和半透明暗影；
    2. 第二轮用未外扩人形掩码 + 5px 边界保护从真实帧恢复安全边像素；
    3. 全部帧均不可见的像素保留观测原图，绝不涂抹纯色人影块。
    返回 (图, 看清过的像素掩码)。
    """
    feat = Feat(cal)
    s = 1.0 / feat.s
    H, W = frames[views[0]].shape[:2]
    x0, y0, x1, y1 = [int(round(v * s)) for v in page["rect"]]
    y0, y1 = max(0, y0 + INSET), min(H, y1 - INSET)
    x0, x1 = max(0, x0 + INSET), min(W, x1 - INSET)
    pad = max(18, int(round(max(OCC_PAD, 0.018) * W)))
    pad_per = max(24, int(round(0.026 * W)))
    kpad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
    kpad_per = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_per + 1, 2 * pad_per + 1))
    static = (static_mask(page, sc, (H, W), (x0, y0, x1, y1), feat.s)
              if sc is not None else np.zeros((y1 - y0, x1 - x0), bool))

    out = None
    filled = None
    for i in views:
        f = frames[i]
        crop = f[y0:y1, x0:x1]
        _small, _board, _ink, blob, _g, _dark = feat.masks(f)
        occ = cv2.resize(blob.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        occ[y0:y1, x0:x1][static] = 0
        per = (person[i].astype(np.uint8) if person is not None and i in person
               else np.zeros((H, W), np.uint8))
        # 在整帧上外扩再裁：人在裁框外、手伸进来以及身体旁边的投射阴影也包进去
        per = cv2.dilate(per, kpad_per)[y0:y1, x0:x1] > 0
        occ = (cv2.dilate(occ, kpad)[y0:y1, x0:x1] > 0) | per
        if out is None:
            out, filled = crop.copy(), ~occ
        else:
            take = ~filled & ~occ
            if take.any():
                ref = filled & ~occ & ~static
                crop_adj = _match_exposure(crop, out, ref)
                _blend_patch(out, crop_adj, take, feather=9)
                filled |= take

    # 第二轮：用未外扩人形掩码 + 5px 安全边从真实帧恢复第一轮过度外扩掉的清晰字迹
    if person:
        guard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for i in views:
            if i not in person:
                continue
            raw = cv2.dilate(person[i].astype(np.uint8), guard)[y0:y1, x0:x1] > 0
            take = ~filled & ~raw
            if take.any():
                crop = frames[i][y0:y1, x0:x1]
                ref = filled & ~raw & ~static
                crop_adj = _match_exposure(crop, out, ref)
                _blend_patch(out, crop_adj, take, feather=5)
                filled |= take

    # 所有帧仍不可见的像素保留观测原图，绝不涂抹纯色块；filled=False 仍如实记录给 dedup
    return out, filled


def read_frames(video: str, cal: dict, t: np.ndarray, idx: list[int]) -> dict[int, np.ndarray]:
    cap = cv2.VideoCapture(video)
    out = {}
    for i in sorted(set(idx)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(float(t[i]) * cal["fps"])))
        ok, f = cap.read()
        if ok:
            out[i] = f
    cap.release()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sample-s", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--reuse-scan", action="store_true", help="复用 outdir/scan.npz（调分页用）")
    args = ap.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    from boardloc import load_detector
    det = load_detector(args.device)
    if args.reuse_scan and (out / "scan.npz").exists():
        cal, sc = load_scan(out / "scan.npz")
        deliver(args.video, cal, sc, out, det)
        return 0
    cal = calibrate(args.video, det)
    if cal is None:
        write_board_manifest(out, args.video, [])
        print("[校准] 抽样帧未检出板面，交由流水线生成纯语音讲义", flush=True)
        return 0
    t1 = time.time()
    vtype = (f"ppt_{cal.get('ppt_layout')}" if cal.get("has_ppt") else "blackboard")
    pip_info = f"  PiP {cal.get('pip_box')}" if cal.get("pip_box") else ""
    print(f"[校准] {t1 - t0:.1f}s  类型={vtype}{pip_info}  ROI {cal['rois']}  Lab {np.round(cal['med'])}", flush=True)
    sc = scan(args.video, cal, args.sample_s, args.workers, det)
    t2 = time.time()
    print(f"[粗扫] {t2 - t1:.1f}s  {len(sc['t'])} 帧", flush=True)
    save_scan(out / "scan.npz", cal, sc)
    print(f"[缓存] {time.time() - t2:.1f}s → {out / 'scan.npz'}", flush=True)
    deliver(args.video, cal, sc, out, det)
    return 0


def deliver(video: str, cal: dict, sc: dict, out: Path, det=None) -> list[dict]:
    t0 = time.time()
    pages = paginate(cal, sc)
    views = []
    for p in pages:
        if p.get("mode") == "ppt":
            # PPT 只取“这一页放完”的那一帧原图，绝不做多帧补洞/合成：
            # 动画、翻页过渡会被拼成重影（s08/s10/s21 实测）。
            views.append([min(p["i1"], len(sc["t"]) - 1)])
        else:
            views.append(pick_views(p, sc))
    frames = read_frames(video, cal, sc["t"], [i for v in views for i in v])
    person = {}
    if det is not None:
        for i, f in frames.items():
            m = np.zeros(f.shape[:2], bool)
            for b in det.detect(f):
                if b.label == "person":
                    m |= b.mask
            person[i] = m
    views = [[i for i in v if i in frames] for v in views]
    ok = [k for k, v in enumerate(views) if v]
    pages, views = [pages[k] for k in ok], [views[k] for k in ok]
    # rect 无序（x1<=x0 或 y1<=y0）的页渲染是空图，写盘会崩——直接丢
    okr = [k for k, p in enumerate(pages)
           if p["rect"][2] > p["rect"][0] and p["rect"][3] > p["rect"][1]]
    pages, views = [pages[k] for k in okr], [views[k] for k in okr]
    rend = []
    feat = Feat(cal)
    scale = 1.0 / feat.s
    for p, v in zip(pages, views):
        if p.get("mode") == "ppt" and v:
            f = frames[v[0]]
            H, W = f.shape[:2]
            x0, y0, x1, y1 = [int(round(t * scale)) for t in p["rect"]]
            x0, x1 = max(0, x0), min(W, x1)
            y0, y1 = max(0, y0), min(H, y1)
            crop = f[y0:y1, x0:x1].copy()
            if p.get("pip_box"):
                crop = erase_pip_region(crop, p["pip_box"], crop_origin=(x0, y0))
            rend.append((crop, np.ones(crop.shape[:2], np.uint8)))
        else:
            rend.append(render_page(p, v, frames, cal, person, sc))
    imgs, valids = [r[0] for r in rend], [r[1] for r in rend]
    kept = dedup(pages, imgs, valids)
    if os.environ.get("BOARDSCAN_DEBUG"):           # 去重前的全部页，调去重用
        (out / "raw").mkdir(exist_ok=True)
        for k, (p, im) in enumerate(zip(pages, imgs)):
            cv2.imwrite(str(out / "raw" / f"p{k:03d}.png"), im)
        (out / "raw" / "pages.json").write_text(json.dumps(
            [{"k": k, "roi": p["roi"], "band": p["band"], "t0": p["t0"], "t1": p["t1"],
              "cause": p["cause"], "cells": p["cells"], "dup_of": p.get("dup_of"),
              "lost": p.get("dup_lost"), "kept": k in kept, "image": f"p{k:03d}.png"}
             for k, p in enumerate(pages)], indent=1), encoding="utf-8")
    print(f"[分页] {len(pages)} 页 → 去重后 {len(kept)} 页", flush=True)
    (out / "boards").mkdir(exist_ok=True)
    for old in (out / "boards").glob("*.png"):
        old.unlink()
    rows, count = [], {}
    for k in kept:
        p, v = pages[k], views[k]
        key = (p["roi"], p["band"])
        n = count.get(key, 0)
        count[key] = n + 1
        stem = f"b{p['roi']:02d}e{p['band']:02d}_s{n:02d}"
        cv2.imwrite(str(out / "boards" / f"{stem}.png"), imgs[k])
        rows.append({"stem": stem, "image": f"boards/{stem}.png", "board_id": p["roi"],
                     "mode": p.get("mode"), "t_start": p["t0"], "t_done": p["t1"],
                     "time_spans": p.get("time_spans") or [[round(float(p["t0"]), 3), round(float(p["t1"]), 3)]],
                     "t_picked": float(sc["t"][v[0]]),
                     "cause": p["cause"], "cells": p["cells"], "views": len(v),
                     "rect": p["rect"], "keep": True})
    write_board_manifest(out, video, rows)
    print(f"[分页+精修] {time.time() - t0:.1f}s  {len(rows)} 页", flush=True)
    return rows


def write_board_manifest(out: Path, video: str, rows: list[dict]) -> None:
    try:
        video_ref = Path(os.path.relpath(video, out)).as_posix()
    except ValueError:  # Windows 文件位于不同卷
        video_ref = str(Path(video).absolute())
    (out / "boards.json").write_text(json.dumps(
        {"video": video_ref, "boards": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

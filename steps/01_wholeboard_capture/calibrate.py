"""阶段 ①-1：视频画像校准（板面颜色、ROI、PPT/画中画布局识别）。"""
from __future__ import annotations

import cv2
import numpy as np

from scan_config import WS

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


def calibration_samples(video: str, k: int = 16, *, progress=None):
    """只做 CPU 取帧和等比例缩放，可与模型加载并行。按原顺序在同一个解码器上 seek。"""
    cap = cv2.VideoCapture(video)
    frames = []
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        for i in range(k):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (i + 0.5) / k))
            ok, f = cap.read()
            if ok:
                if not frames:
                    orig_H, orig_W = f.shape[:2]
                    scale = min(1.0, WS / orig_W)
                    target = min(WS, orig_W), max(1, int(round(orig_H * scale)))
                if scale < 1.0:
                    f = cv2.resize(f, target, interpolation=cv2.INTER_AREA)
                frames.append(f)
            if progress:
                progress(i + 1, k)
    finally:
        cap.release()
    if not frames:
        raise SystemExit("校准失败：无法读取视频帧")
    return n, fps, orig_H, orig_W, scale, frames


def calibrate(video: str, det, k: int = 16, *, progress=None, samples=None) -> dict | None:
    """两阶段视频画像校准（降采样到粗扫宽 WS + 批量检测，避免 1080p 逐帧重计算）：
    1. 先判断视频是否含 PPT（纯黑板 / 左右分栏 PPT / 画中画 PiP PPT）；
    2. 对画中画 PPT 定位现场小窗矩形；
    3. 对黑板区域严格排除亮银幕与底部同学/小窗，学习纯净板面 Lab 颜色与黑板 ROI。
    """
    if samples is None:
        samples = calibration_samples(video, k, progress=progress)
    n, fps, orig_H, orig_W, scale, frames = samples
    H, W = frames[0].shape[:2]
    th_k = max(7, int(round(15 * scale)) | 1)
    per_k = max(11, int(round(31 * scale)) | 1)
    sample_step = max(10, int(round(40 * scale * scale)))

    def _to_orig_box(box: list[int] | None) -> list[int] | None:
        if box is None:
            return None
        if scale == 1.0:
            return [int(v) for v in box]
        inv = 1.0 / scale
        return [
            max(0, min(orig_W, int(round(box[0] * inv)))),
            max(0, min(orig_H, int(round(box[1] * inv)))),
            max(0, min(orig_W, int(round(box[2] * inv)))),
            max(0, min(orig_H, int(round(box[3] * inv)))),
        ]

    all_votes = np.zeros((H, W), np.int32)
    bb_votes = np.zeros((H, W), np.int32)
    all_pix: list[np.ndarray] = []
    bb_pix: list[np.ndarray] = []
    sidebar_frames: list[np.ndarray] = []
    sidebar_edges = []
    pip_ppt_frames: list[np.ndarray] = []
    bb_frame_count = 0

    if hasattr(det, "detect_batch"):
        all_dets = det.detect_batch(frames, batch_size=len(frames), compute_occlusion=False)
    else:
        all_dets = [det.detect(f) for f in frames]

    for f, dets in zip(frames, all_dets):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        is_sb, edge = _is_sidebar_ppt_frame(g)
        if is_sb:
            sidebar_frames.append(f)
            sidebar_edges.append(edge)

        m_all = np.zeros((H, W), bool)
        m_bb = np.zeros((H, W), bool)
        per = np.zeros((H, W), bool)
        has_real_bb = False
        for b in dets:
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

        per_d = cv2.dilate(per.astype(np.uint8), np.ones((per_k, per_k), np.uint8)) > 0
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((th_k, th_k), np.uint8))
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
        sel_all = lab[m_all & ~per_d & (th < 12)]
        if len(sel_all):
            all_pix.append(sel_all[::sample_step])
        if has_real_bb:
            sel_bb = lab[m_bb & ~per_d & (th < 12)]
            if len(sel_bb):
                bb_pix.append(sel_bb[::sample_step])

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
            "med": med.tolist(), "mad": mad.tolist(),
            "rois": [_to_orig_box(r) for r in rois],
            "size": [orig_W, orig_H],
            "fps": fps, "n_frames": n,
            "has_ppt": True, "ppt_layout": "pip", "pip_box": _to_orig_box(pip_box),
            "has_blackboard": bool(bb_rois),
        }

    # ── 分支 B：左右分栏 PPT（如信物）或纯黑板/纯白板课 ──
    use_pure_bb = (len(sidebar_frames) < 2) and (bb_frame_count >= 2) and bool(bb_pix)
    votes = bb_votes if use_pure_bb else all_votes
    pix = bb_pix if use_pure_bb else all_pix

    if not pix:
        return None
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
        "med": med.tolist(), "mad": mad.tolist(),
        "rois": [_to_orig_box(r) for r in rois],
        "size": [orig_W, orig_H],
        "fps": fps, "n_frames": n,
        "has_ppt": has_ppt_sb,
        "ppt_layout": ("sidebar" if has_ppt_sb else None),
        "pip_box": None,
        "has_blackboard": bool(bb_frame_count),
        "sidebar_width": (int(round(np.median(sidebar_edges) * orig_W / W))
                          if has_ppt_sb and bb_frame_count >= 2 else None),
    }


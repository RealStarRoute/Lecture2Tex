"""按四边定位 frames.json 选状态代表图。

- frames.json 来自 board_cut/frame_scan.py；
- 柜体 -> 标签由 board_boxes 的 x 重叠匹配；
- 上/下板由面板中心相对柜体中心确定；
- 面板四角 warp 到固定画布；
- 无面板时回退 board_boxes 裁剪。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from boardloc import board_homography, rect_quad  # noqa: E402
from dedup_states import dedup, global_dedup  # noqa: E402
from detect_board import BoardDetector  # noqa: E402
from board_io import load_boxes, nearest_box, stroke_ink  # noqa: E402
from weights import find as find_weights  # noqa: E402

CANVAS = (1000, 260)
#: 候选帧墨迹至少是本状态最满一帧的这么多，才轮到比「有没有人」「清不清楚」。
#: 原来 0.55：data/2 b00e00 第一段 0–1690 s 选中了 390 s 的空板（亮像素墨迹被反光撑到 55% 以上）
MIN_INK_RATIO = 0.85
#: 状态里最满的一帧细笔画墨迹都不到这个 → 空板（擦后残迹/误切），不出图
EMPTY_INK = 0.015


def _ink_frac(img):
    return stroke_ink(img)


def _cabinet_map(boxes, cabinets):
    out = {}
    for tag, rows in boxes.items():
        if not rows:
            continue
        b = rows[len(rows) // 2][1]
        best = (0.0, None)
        for name, cab in cabinets.items():
            inter = max(0.0, min(b[2], cab[2]) - max(b[0], cab[0]))
            frac = inter / max(min(b[2] - b[0], cab[2] - cab[0]), 1.0)
            if frac > best[0]:
                best = (frac, name)
        out[tag] = best[1]
    return out


def _panel_for(frames, cab, t, target_y, cab_box):
    if not frames:
        return None
    ts = [f["t"] for f in frames]
    i = int(np.searchsorted(ts, t))
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(frames):
            d = abs(frames[j]["t"] - t)
            if d <= 0.8 and (best is None or d < best[0]):
                best = (d, frames[j])
    if best is None:
        return None
    rec = best[1]
    panels = rec.get("panels") or []
    if not panels:
        return None
    if len(panels) >= 2:
        # 按目标板框中心选上/下板，适应板面滑动与标签互换
        cents = [float(np.asarray(pq)[:, 1].mean()) for pq in panels]
        idx = int(np.argmin([abs(c - target_y) for c in cents]))
        return np.asarray(panels[idx], np.float32)
    # 只检出一块板时，必须和目标板中心接近，否则不能拿它顶替另一块板
    only = np.asarray(panels[0], np.float32)
    if abs(float(only[:, 1].mean()) - target_y) <= 40.0:
        return only
    return None


def run(states_json, boxes_json, frames_json, tracks_json, video, outdir,
        do_dedup=True):
    base = Path(states_json).parent
    data = json.loads(Path(states_json).read_text(encoding="utf-8"))
    boxes = load_boxes(Path(boxes_json))
    tracks = json.loads(Path(tracks_json).read_text(encoding="utf-8"))
    cabinets = {k: [float(v) for v in r["box"]]
                for k, r in tracks["cabinets"].items()}
    frames = json.loads(Path(frames_json).read_text(encoding="utf-8"))["frames"]
    by_cab = {}
    for f in frames:
        by_cab.setdefault(f["cabinet"], []).append(f)
    for v in by_cab.values():
        v.sort(key=lambda x: x["t"])
    cmap = _cabinet_map(boxes, cabinets)

    det = BoardDetector(weights=find_weights(), device="cuda", verbose=False)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = CANVAS
    out = Path(outdir)
    (out / "states_frame").mkdir(parents=True, exist_ok=True)

    for tag, items in data["boards"].items():
        rows = boxes.get(tag, [])
        cab = cmap.get(tag)
        cab_box = cabinets.get(cab, [0, 0, 1920, 1080])
        for k, s in enumerate(items):
            lo = s["t"]
            hi = s.get("t_end") or (cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps)
            pool = []
            # 只扫区间**最后** 30 分钟：板在擦之前最满。以前扫开头 30 分钟，
            # 写了半小时以上的板（第一段、整课没擦的板）选到的是半成品。
            for t in np.arange(max(lo, hi - 1800), hi + 0.1, 10.0):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, frame = cap.read()
                if not ok:
                    continue
                b = nearest_box(rows, t, 4.0)
                target_y = ((b[1] + b[3]) / 2 if b is not None else
                            (cab_box[1] + cab_box[3]) / 2)
                pq = _panel_for(by_cab.get(cab, []), cab, t, target_y, cab_box)
                if pq is None:
                    # 没有对得上的面板四角 → 退回板框裁剪。以前四边定位模式下直接跳过这一帧：
                    # data/2 右柜下板 5400 s 后滑到柜体框（tracks.json）下沿以外，下沿进不了扫描区，
                    # 只剩上板，下板此后每一帧都被跳过，整块「聚点定理」板丢了。
                    if b is None:
                        continue
                    Hm = board_homography(rect_quad(b[0] - 8, b[1] - 8,
                                                    b[2] + 8, b[3] + 30), (W, H))
                else:
                    Hm = board_homography(pq, (W, H))
                crop = cv2.warpPerspective(frame, Hm, (W, H))
                sharp = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                                            cv2.CV_64F).var())
                pm = np.zeros(frame.shape[:2], np.uint8)
                for b in det.detect(frame):
                    if b.label == "person" and b.mask is not None:
                        pm = np.maximum(pm, b.mask.astype(np.uint8) * 255)
                pmw = cv2.warpPerspective(pm, Hm, (W, H),
                                          flags=cv2.INTER_NEAREST)
                pool.append((_ink_frac(crop), float((pmw > 0).mean()), sharp,
                             t, crop, pmw, pq is not None))
            if not pool:
                s["incomplete"] = True
                s["image_clean"] = None
                continue
            # 板框裁剪只在整段都没有面板四角时用：它带进板沿/边框线，细笔画墨迹虚高，
            # 混在一起比会压过正经的面板裁剪
            if any(x[6] for x in pool):
                pool = [x for x in pool if x[6]]
            max_ink = max(x[0] for x in pool)
            if max_ink < EMPTY_INK:
                s["empty"] = True
                s["image_clean"] = None
                continue
            # 先保证内容接近该状态最满的一帧，再优先无人、清晰
            best = min(pool, key=lambda x: (x[0] < MIN_INK_RATIO * max_ink, x[1], -x[2]))
            _, person, _, t, crop, pmw, used_panel = best
            if pmw.any():
                crop = cv2.inpaint(crop, cv2.dilate(pmw, np.ones((15, 15), np.uint8)),
                                   3, cv2.INPAINT_TELEA)
            # 没给 index 时按顺序编号（以前一律 s00，同板各状态互相覆盖）
            rel = f"states_frame/{tag}_s{s.get('index', k):02d}.png"
            cv2.imwrite(str(out / rel), crop)
            s["image_clean"] = rel
            s["cand_t"] = float(t)
            s["used_frame_quad"] = bool(used_panel)
            s["person_frac"] = person
    if do_dedup:
        for tag, items in data["boards"].items():
            data["boards"][tag] = dedup(items, out, "image_clean")
            for i, s in enumerate(data["boards"][tag]):
                s["index"] = i
        global_dedup(data["boards"], out, "image_clean")
    Path(out / "states.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    cap.release()
    det.model = None
    print("wrote", out / "states.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-dedup", action="store_true")
    a = ap.parse_args()
    run(a.states, a.boxes, a.frames, a.tracks, a.video, a.out,
        do_dedup=not a.no_dedup)

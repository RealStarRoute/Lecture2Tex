#!/usr/bin/env python
"""整板格子时间线：每块板 × 每秒 × 每格的「墨迹量 / 可见度」。

新整板方案的第 2 层（见 采集优化记录-2026-11-10-格子时间线.md）。后面的分段（擦板）和
逐格拼图都只读这张表，不再回头扫视频。

- 板面四角：frame_scan.py 的 frames.json（四边框线），对不上时退回 board_boxes 的板框；
- 每帧 YOLOE 人体掩码（外扩）→ 每格「没被人挡、在画面内」的比例；
- 每格墨迹 = 细笔画（白顶帽）像素占比，与 board_io.stroke_ink 同一口径。

    python cell_timeline.py --video data/2/2.mp4 --boxes data/2_cap9/board_cut/board_boxes.json \\
        --frames data/2_states/frames_v2.json --tracks data/2_cap9/board_cut/tracks.json \\
        --out data/2_cells/cells.npz
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from board_io import load_boxes, nearest_box  # noqa: E402
from boardloc import board_homography, rect_quad  # noqa: E402
from select_state_images import CANVAS, _cabinet_map, _panel_for  # noqa: E402

ROWS, COLS = 10, 40
TOPHAT_K, TOPHAT_THR = 15, 35
#: 人体掩码外扩：YOLOE 掩码贴着轮廓，胳膊、粉笔、板擦常露在外面
PERSON_DILATE = 31

#: 板框 tracks 外扩：板框比面板内沿大一点，直接裁会把边框线算进墨迹
BOX_PAD = (-8, -8, 8, 30)


def _frames(video: str, step: float, w: int, h: int):
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", video, "-vf", f"fps=1/{step}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    k = 0
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            break
        yield k * step, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        k += 1
    proc.wait()


def cell_stats(canvas: np.ndarray, vis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """canvas BGR (H,W)，vis 0/1 (H,W) → (ink, vis) 各 (ROWS, COLS)。

    墨迹只在可见像素上数：人身上的亮衣服、手里的粉笔不能算成板上的字。
    """
    g = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (TOPHAT_K, TOPHAT_K)))
    H, W = g.shape
    ch, cw = H // ROWS, W // COLS
    ink_px = ((th > TOPHAT_THR) & (vis > 0)).astype(np.float32)
    v = vis.astype(np.float32)
    ink_c = ink_px[:ch * ROWS, :cw * COLS].reshape(ROWS, ch, COLS, cw).sum((1, 3))
    vis_c = v[:ch * ROWS, :cw * COLS].reshape(ROWS, ch, COLS, cw).sum((1, 3))
    ink = ink_c / np.maximum(vis_c, 1.0)
    return ink, vis_c / float(ch * cw)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--limit", type=float, default=0.0)
    a = ap.parse_args()

    from detect_board import BoardDetector
    from weights import find as find_weights

    boxes = load_boxes(Path(a.boxes))
    tracks = json.loads(Path(a.tracks).read_text(encoding="utf-8"))
    cabinets = {k: [float(v) for v in r["box"]] for k, r in tracks["cabinets"].items()}
    by_cab: dict[str, list] = {}
    for f in json.loads(Path(a.frames).read_text(encoding="utf-8"))["frames"]:
        by_cab.setdefault(f["cabinet"], []).append(f)
    for v in by_cab.values():
        v.sort(key=lambda x: x["t"])
    cmap = _cabinet_map(boxes, cabinets)
    tags = sorted(boxes)

    cap = cv2.VideoCapture(a.video)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    det = BoardDetector(weights=find_weights(), device="cuda", verbose=False)
    W, H = CANVAS
    ker = np.ones((PERSON_DILATE, PERSON_DILATE), np.uint8)
    ones = np.full((h, w), 255, np.uint8)

    ts: list[float] = []
    ink = {t: [] for t in tags}
    vis = {t: [] for t in tags}
    src = {t: [] for t in tags}            # 0 无 / 1 面板四角 / 2 板框
    centre = {t: [] for t in tags}         # 板框中心 y，判滑动用
    person = []
    t0 = time.time()
    for t, frame in _frames(a.video, a.step, w, h):
        if a.limit and t > a.limit:
            break
        pm = np.zeros((h, w), np.uint8)
        for b in det.detect(frame):
            if b.label == "person" and b.mask is not None:
                pm = np.maximum(pm, b.mask.astype(np.uint8) * 255)
        person.append(float((pm > 0).mean()))
        pm = cv2.dilate(pm, ker)
        avail = cv2.bitwise_and(ones, cv2.bitwise_not(pm))
        ts.append(t)
        for tag in tags:
            cab = cmap.get(tag)
            cab_box = cabinets.get(cab, [0, 0, w, h])
            bx = nearest_box(boxes[tag], t, 4.0)
            target_y = (bx[1] + bx[3]) / 2 if bx is not None else (cab_box[1] + cab_box[3]) / 2
            pq = _panel_for(by_cab.get(cab, []), cab, t, target_y, cab_box)
            if pq is not None:
                Hm, kind = board_homography(pq, (W, H)), 1
            elif bx is not None:
                Hm = board_homography(rect_quad(bx[0] + BOX_PAD[0], bx[1] + BOX_PAD[1],
                                                bx[2] + BOX_PAD[2], bx[3] + BOX_PAD[3]), (W, H))
                kind = 2
            else:
                ink[tag].append(np.zeros((ROWS, COLS), np.float16))
                vis[tag].append(np.zeros((ROWS, COLS), np.float16))
                src[tag].append(0)
                centre[tag].append(np.nan)
                continue
            canvas = cv2.warpPerspective(frame, Hm, (W, H))
            vm = cv2.warpPerspective(avail, Hm, (W, H), flags=cv2.INTER_NEAREST,
                                     borderValue=0)
            ik, vs = cell_stats(canvas, vm > 0)
            ink[tag].append(ik.astype(np.float16))
            vis[tag].append(vs.astype(np.float16))
            src[tag].append(kind)
            centre[tag].append((bx[1] + bx[3]) / 2 if bx is not None else np.nan)
        if len(ts) % 300 == 0:
            print(f"t={t:.0f}s  {len(ts) / (time.time() - t0):.1f} fps", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"t": np.asarray(ts), "person": np.asarray(person, np.float16),
              "tags": np.asarray(tags)}
    for tag in tags:
        arrays[f"{tag}_ink"] = np.stack(ink[tag])
        arrays[f"{tag}_vis"] = np.stack(vis[tag])
        arrays[f"{tag}_src"] = np.asarray(src[tag], np.int8)
        arrays[f"{tag}_cy"] = np.asarray(centre[tag], np.float32)
    np.savez_compressed(out, **arrays)
    print("wrote", out, len(ts), "samples", f"{time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

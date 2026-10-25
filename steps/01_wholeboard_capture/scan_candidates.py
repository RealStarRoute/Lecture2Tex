#!/usr/bin/env python
"""10 秒级状态候选扫描：只记录时间/板号/墨迹/清晰度/框高。"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from board_io import load_boxes, nearest_box, sharpness


def scan(video: str, boxes_path: str, out: str, step: float = 10.0) -> dict:
    boxes = load_boxes(Path(boxes_path))
    tags = sorted(boxes)
    rows = {t: [(r[0], r[1]) for r in boxes[t]] for t in tags}
    w, h = 1920, 1080
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps=1/{step}",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    rec = []
    i = 0
    t0 = time.time()
    while True:
        buf = proc.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        f = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        t = i * step
        for tag in tags:
            box = nearest_box(rows[tag], t, 5.0)
            if box is None:
                continue
            x0, y0, x1, y1 = map(int, (box[0] - 8, box[1] - 8,
                                       box[2] + 8, box[3] + 30))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            c = f[y0:y1, x0:x1]
            if c.size == 0:
                continue
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
            ink = float(((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 90)).mean())
            rec.append({"t": t, "tag": tag, "ink": round(ink, 4),
                        "sharp": round(sharpness(c), 1), "h": y1 - y0})
        i += 1
    proc.stdout.close()
    proc.wait()
    payload = {"video": str(video), "step": step, "candidates": rec}
    Path(out).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"frames={i} records={len(rec)} sec={time.time() - t0:.1f}")
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--step", type=float, default=10.0)
    a = ap.parse_args()
    scan(a.video, a.boxes, a.out, a.step)

#!/usr/bin/env python
"""离线四边黑板框扫描：tracks.json 的柜体 + FrameLocator。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from frame_locator import FrameLocator, FrameSmoother  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cadence", type=float, default=0.5)
    ap.add_argument("--limit", type=float, default=0.0)
    ap.add_argument("--start", type=float, default=0.0)
    args = ap.parse_args()

    tracks = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
    cabinets = {}
    for name, rec in tracks.get("cabinets", {}).items():
        cabinets[name] = [float(v) for v in rec["box"]]

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"打不开视频 {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if args.start > 0:
        # 以前只把 t 加了 start、视频没跳过去：帧 0 被标成 t=start，整段错位
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(args.start * fps)))
    step = max(1, int(round(args.cadence * fps)))
    loc = FrameLocator()
    smoothers = {k: FrameSmoother() for k in cabinets}
    out = []
    idx = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = args.start + idx / fps
        if args.limit and t > args.limit:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            for name, box in cabinets.items():
                res = loc.detect(frame, box)
                sm = smoothers[name].update(res)
                if sm is None:
                    continue
                out.append({
                    "cabinet": name,
                    "t": round(t, 3),
                    "quad": sm.quad.round(2).tolist(),
                    "confidence": round(float(sm.confidence), 3),
                    "visible_edges": sm.visible_edges,
                    "h_lines": sm.h_lines,
                    "panels": [p.round(2).tolist() for p in sm.panels],
                    "incomplete": not ("top" in sm.visible_edges
                                       and "bottom" in sm.visible_edges),
                })
        idx += 1
    cap.release()
    Path(args.out).write_text(json.dumps(
        {"video": str(args.video), "cadence": args.cadence, "frames": out},
        ensure_ascii=False), encoding="utf-8")
    print(f"frames={len(out)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

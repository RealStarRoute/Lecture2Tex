"""Export actual video frames kept by the adaptive selector for inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from adaptive_frames import select_frame_indices
from video_sampling import sampled_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", type=float, default=450)
    ap.add_argument("--end", type=float, default=500)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        ap.error(f"cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    times = np.linspace(args.start, args.end, args.frames)
    valid_times: list[float] = []
    colors: list[np.ndarray] = []
    grays: list[np.ndarray] = []
    for t, ok, frame in sampled_frames(cap, times, fps):
        if not ok or frame is None:
            continue
        valid_times.append(t)
        colors.append(frame)
        grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()

    picked, _ = select_frame_indices(grays, colors=colors)
    args.outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in picked:
        name = f"frame_{i:02d}_{valid_times[i]:07.2f}s.png"
        path = args.outdir / name
        if not cv2.imwrite(str(path), colors[i]):
            raise RuntimeError(f"could not write {path}")
        rows.append({"candidate_index": i, "time_seconds": valid_times[i],
                     "image": name})
    (args.outdir / "manifest.json").write_text(
        json.dumps({"video": str(args.video), "candidate_count": len(grays),
                    "selected_count": len(picked), "selected": rows},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Exported {len(picked)}/{len(grays)} frames to {args.outdir}")
    for row in rows:
        print(row["image"])


if __name__ == "__main__":
    main()

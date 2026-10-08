"""Inspect adaptive frame retention on representative video intervals.

Usage: python bench_adaptive.py VIDEO [START ...]
Each start samples 30 candidates across 50 seconds, like board_lines_batch.
With no START, inspect every 50-second chunk. ADAPTIVE_THRESHOLD overrides 0.10.
"""

from __future__ import annotations

import sys
import time
import os

import cv2
import numpy as np

from adaptive_frames import select_frame_indices
from video_sampling import sampled_frames


def main() -> None:
    path = sys.argv[1]
    starts = [float(x) for x in sys.argv[2:]]
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if not starts:
        starts = list(np.arange(0, duration - 3, 50, dtype=float))
    totals = [0, 0]
    for start in starts:
        stop = min(start + 50, duration)
        candidates = np.linspace(start, stop, 30)
        t0 = time.perf_counter()
        grays = []
        colors = []
        for _, ok, frame in sampled_frames(cap, candidates, fps):
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            grays.append(cv2.resize(gray, (round(w * min(1, 960 / w)),
                                               round(h * min(1, 960 / w))),
                                     interpolation=cv2.INTER_AREA))
            colors.append(cv2.resize(frame, (grays[-1].shape[1], grays[-1].shape[0]),
                                     interpolation=cv2.INTER_AREA))
        decoded = time.perf_counter() - t0
        t0 = time.perf_counter()
        threshold = float(os.environ.get("ADAPTIVE_THRESHOLD", ".10"))
        selected, scores = select_frame_indices(grays, colors=colors,
                                                 change_fraction=threshold)
        selected_time = time.perf_counter() - t0
        print(f"{start:.0f}-{stop:.0f}s: {len(selected)}/{len(grays)} frames; "
              f"decode {decoded:.3f}s, select {selected_time:.3f}s; "
              f"transitions {sum(s >= threshold for s in scores)}")
        totals[0] += len(selected)
        totals[1] += len(grays)
    print(f"TOTAL {totals[0]}/{totals[1]} frames ({totals[0]/totals[1]:.1%} retained)")
    cap.release()


if __name__ == "__main__":
    main()

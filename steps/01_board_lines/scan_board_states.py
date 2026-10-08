"""Scan a video for within-chunk erasures without running the heavy pipeline."""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from adaptive_frames import select_frame_indices
from board_fusion import split_board_states
from video_sampling import sampled_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--chunk", type=float, default=50)
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        ap.error(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    n_chunks = n_states = 0
    for start in np.arange(0, duration - 3, args.chunk):
        stop = min(float(start + args.chunk), duration)
        samples = [(t, frame) for t, ok, frame in sampled_frames(
            cap, np.linspace(start, stop, args.frames), fps)
            if ok and frame is not None]
        if len(samples) < 3:
            continue
        times, frames = zip(*samples)
        grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
        picked, _ = select_frame_indices(grays, colors=frames)
        states = split_board_states([frames[i] for i in picked])
        n_chunks += 1
        n_states += len(states)
        if len(states) > 1:
            ranges = [(round(times[picked[a]], 1), round(times[picked[b - 1]], 1))
                      for a, b in states]
            print(f"{start:.0f}-{stop:.0f}s: {ranges}")
    cap.release()
    print(f"TOTAL {n_chunks} chunks, {n_states} board states")


if __name__ == "__main__":
    main()

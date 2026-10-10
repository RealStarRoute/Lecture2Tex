"""Measure frame sampling methods on a local video (no model required)."""

from __future__ import annotations

import argparse
import hashlib
import time

import cv2
import numpy as np

from video_sampling import sampled_frames


def bench(video: str, seconds: float, sample_fps: float, offset: float) -> None:
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = min(seconds, count / fps - offset)
    targets = np.linspace(offset, offset + duration, max(2, int(duration * sample_fps)))
    cap.release()

    cap = cv2.VideoCapture(video)
    start = time.perf_counter()
    random_ok = 0
    old_hashes = []
    for t in targets:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        random_ok += bool(ok and frame is not None)
        old_hashes.append(hashlib.blake2b(frame, digest_size=8).digest() if ok else None)
    random_s = time.perf_counter() - start
    cap.release()

    cap = cv2.VideoCapture(video)
    start = time.perf_counter()
    sequential_ok = 0
    matches = 0
    for i, (_, ok, frame) in enumerate(sampled_frames(cap, targets, fps)):
        sequential_ok += bool(ok and frame is not None)
        digest = hashlib.blake2b(frame, digest_size=8).digest() if ok else None
        matches += digest == old_hashes[i]
    sequential_s = time.perf_counter() - start
    cap.release()
    print(f"video={video} start={offset:.1f}s duration={duration:.1f}s targets={len(targets)} fps={fps:.3f}")
    print(f"random_seek={random_s:.3f}s valid={random_ok}")
    print(f"sequential_grab={sequential_s:.3f}s valid={sequential_ok}")
    print(f"pixel_identical={matches}/{len(targets)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--fps", type=float, default=1)
    parser.add_argument("--start", type=float, default=0)
    args = parser.parse_args()
    bench(args.video, args.seconds, args.fps, args.start)

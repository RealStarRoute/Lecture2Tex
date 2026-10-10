"""Create a contact sheet of raw frames before and after suspected board resets."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from video_sampling import sampled_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", nargs="+", required=True, metavar="BEFORE,AFTER",
                        help="timestamps around each reset, for example 358,366 629,639")
    args = parser.parse_args()
    pairs = [tuple(float(v) for v in item.split(",")) for item in args.pairs]
    if any(len(pair) != 2 for pair in pairs):
        parser.error("each pair must contain exactly two timestamps")

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        parser.error(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    for pair in pairs:
        images = []
        for t, ok, frame in sampled_frames(cap, pair, fps):
            if not ok:
                raise RuntimeError(f"cannot read {t}")
            frame = cv2.resize(frame, (426, 240), interpolation=cv2.INTER_AREA)
            cv2.putText(frame, f"{t:.0f}s", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
            images.append(frame)
        rows.append(np.hstack(images))
    cap.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), np.vstack(rows)):
        raise RuntimeError(f"cannot write {args.output}")


if __name__ == "__main__":
    main()

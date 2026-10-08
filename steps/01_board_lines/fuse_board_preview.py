"""Fuse the frames exported by export_adaptive_frames.py for visual review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from board_fusion import fuse_board_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("frame_dir", type=Path)
    ap.add_argument("--crop", default=None, help="optional x1,y1,x2,y2 board region")
    args = ap.parse_args()
    manifest = json.loads((args.frame_dir / "manifest.json").read_text(encoding="utf-8"))
    frames = [cv2.imread(str(args.frame_dir / row["image"]))
              for row in manifest["selected"]]
    if any(frame is None for frame in frames):
        ap.error("could not read one or more selected frames")
    fusion = fuse_board_frames(frames)
    median = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    cv2.imwrite(str(args.frame_dir / "board_median.png"), median)
    cv2.imwrite(str(args.frame_dir / "board_fused.png"), fusion.clean)
    cv2.imwrite(str(args.frame_dir / "board_ocr.png"), fusion.ocr)
    cv2.imwrite(str(args.frame_dir / "board_ink_mask.png"), fusion.ink_mask)
    if args.crop:
        x1, y1, x2, y2 = (int(value) for value in args.crop.split(","))
        cv2.imwrite(str(args.frame_dir / "board_fused_crop.png"),
                    fusion.clean[y1:y2, x1:x2])
    print(f"Fused {len(frames)} frames; mode={fusion.mode}")


if __name__ == "__main__":
    main()

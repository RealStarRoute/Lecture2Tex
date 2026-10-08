"""Compare selected-frame and all-candidate board fusion on video chunks."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np

from adaptive_frames import select_frame_indices
from board_fusion import fuse_board_frames, lecturer_masks, split_board_states
from video_sampling import sampled_frames


def ink_pixels(image: np.ndarray) -> int:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return int(((hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 125)).sum())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--starts", type=float, nargs="+", default=[450, 900, 1500])
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        ap.error(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    for start in args.starts:
        times = np.linspace(start, start + 50, 30)
        frames = [frame for _, ok, frame in sampled_frames(cap, times, fps)
                  if ok and frame is not None]
        grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]
        picked, _ = select_frame_indices(grays, colors=frames)
        selected_frames = [frames[i] for i in picked]
        states = split_board_states(selected_frames)
        t0 = time.perf_counter()
        selected = fuse_board_frames(selected_frames)
        dt_selected = time.perf_counter() - t0
        t0 = time.perf_counter()
        all_frames = fuse_board_frames(frames)
        dt_all = time.perf_counter() - t0
        median = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
        masks = lecturer_masks(frames, float(np.median(cv2.cvtColor(
            median, cv2.COLOR_BGR2GRAY))))
        folder = args.outdir / f"{start:04.0f}"
        folder.mkdir(parents=True, exist_ok=True)
        for name, image in [("selected.png", selected.clean), ("all.png", all_frames.clean),
                            ("median.png", median), ("single.png", frames[0])]:
            cv2.imwrite(str(folder / name), image)
        cv2.imwrite(str(folder / "selected_ocr.png"), selected.ocr)
        cv2.imwrite(str(folder / "selected_ink.png"), selected.ink_mask)
        for j, (first, stop) in enumerate(states, 1):
            state = fuse_board_frames(selected_frames[first:stop])
            cv2.imwrite(str(folder / f"state_{j:02d}.png"), state.clean)
            cv2.imwrite(str(folder / f"state_{j:02d}_ocr.png"), state.ocr)
        cv2.imwrite(str(folder / "person_mask_first.png"),
                    masks[0].astype(np.uint8) * 255)
        cv2.imwrite(str(folder / "person_mask_middle.png"),
                    masks[len(masks)//2].astype(np.uint8) * 255)
        cv2.imwrite(str(folder / "person_free_count.png"),
                    np.clip((~np.stack(masks, axis=0)).sum(axis=0) * (255 / len(masks)),
                            0, 255).astype(np.uint8))
        print(f"{start:.0f}s: selected {len(picked)}/{len(frames)}, "
              f"fusion {dt_selected:.3f}s vs {dt_all:.3f}s; "
              f"mode {selected.mode}; "
              f"states {[(round(start + 50*picked[a]/29, 1), round(start + 50*picked[b-1]/29, 1)) for a,b in states]}; "
              f"ink pixels median {ink_pixels(median)}, "
              f"selected {ink_pixels(selected.clean)}, all {ink_pixels(all_frames.clean)}, "
              f"mask {int((selected.ink_mask > 0).sum())}/{int((all_frames.ink_mask > 0).sum())}")
    cap.release()


if __name__ == "__main__":
    main()

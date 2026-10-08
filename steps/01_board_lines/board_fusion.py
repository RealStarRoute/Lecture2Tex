"""Fast multi-frame writing fusion without a lecturer silhouette.

Only observed writing is carried into the clean board. Background texture is
not synthesized, so prolonged occlusion cannot leave a fake body-shaped patch.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BoardFusion:
    clean: np.ndarray
    ocr: np.ndarray
    ink_mask: np.ndarray
    mode: str


def lecturer_masks(frames: list[np.ndarray], board_brightness: float) -> list[np.ndarray]:
    """Mask thick moving objects while keeping thin strokes available."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    skin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    masks = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        foreign = ((gray < board_brightness - 37) |
                   (gray > board_brightness + 52)).astype(np.uint8) * 255
        thick = cv2.morphologyEx(foreign, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(thick, 8)
        solid = np.zeros(gray.shape, np.uint8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] >= 700:
                solid[labels == label] = 255
        solid = cv2.dilate(solid, grow)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        skin = ((hsv[:, :, 0] < 21) & (hsv[:, :, 1] > 35) &
                (hsv[:, :, 2] > 85)).astype(np.uint8) * 255
        skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, skin_kernel)
        n_skin, skin_labels, skin_stats, _ = cv2.connectedComponentsWithStats(skin, 8)
        for label in range(1, n_skin):
            if skin_stats[label, cv2.CC_STAT_AREA] >= 45:
                solid[cv2.dilate((skin_labels == label).astype(np.uint8),
                                 skin_grow) > 0] = 255
        masks.append(solid > 0)
    return masks


def split_board_states(frames: list[np.ndarray], min_frames: int = 4
                       ) -> list[tuple[int, int]]:
    """Split at sustained large erasures or scene cuts, returning index ranges."""
    if len(frames) < 2 * min_frames:
        return [(0, len(frames))]
    median = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    hsv = cv2.cvtColor(median, cv2.COLOR_BGR2HSV)
    roi = _board_roi(median.shape[:2])
    neutral = (hsv[:, :, 1] < 45) & roi
    if neutral.sum() < median.shape[0] * median.shape[1] // 10:
        return [(0, len(frames))]
    brightness = float(np.median(hsv[:, :, 2][neutral]))
    masks = lecturer_masks(frames, brightness)
    counts: list[int] = []
    means: list[float] = []
    kernel = np.ones((13, 13), np.uint8)
    for frame, person in zip(frames, masks):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if brightness < 165:
            response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
            ink = (gray > brightness + 30) & (response > 18)
        else:
            response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            ink = (gray < brightness - 30) & (response > 18)
        valid = ~person & roi
        counts.append(int((ink & valid).sum() * roi.sum() / max(1, valid.sum())))
        means.append(float(np.mean(gray[roi])))
    breaks: list[int] = []
    i = min_frames
    while i <= len(frames) - min_frames:
        before = float(np.median(counts[i - 3:i]))
        after = float(np.median(counts[i:i + 3]))
        erased = before > 500 and after < 0.48 * before
        scene_cut = abs(float(np.median(means[i - 3:i])) -
                        float(np.median(means[i:i + 3]))) > 42
        if (erased or scene_cut) and (not breaks or i - breaks[-1] >= min_frames):
            breaks.append(i)
            i += min_frames
        else:
            i += 1
    if breaks and len(frames) - breaks[-1] < min_frames:
        breaks.pop()
    points = [0, *breaks, len(frames)]
    return list(zip(points[:-1], points[1:]))


def _board_roi(shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    roi = np.ones((h, w), bool)
    roi[:int(h * 0.12), int(w * 0.55):] = False  # broadcast watermark
    roi[int(h * 0.92):] = False                   # player controls and captions
    roi[:, :int(w * 0.01)] = False
    roi[:, int(w * 0.99):] = False
    return roi


def _ink_hues(hsv_frames: list[np.ndarray], responses: list[np.ndarray],
              people: list[np.ndarray], board_brightness: float,
              roi: np.ndarray) -> np.ndarray:
    candidates = []
    for hsv, response, person in zip(hsv_frames, responses, people):
        val = hsv[:, :, 2]
        contrast = (val > board_brightness + 22 if board_brightness < 165
                    else val < board_brightness - 22)
        candidates.append((hsv[:, :, 1] > 65) & contrast &
                          (response > 18) & ~person & roi)
    stable = np.sum(np.stack(candidates, axis=0), axis=0) >= 3
    hist = np.zeros(180, np.int64)
    for hsv, candidate in zip(hsv_frames, candidates):
        hist += np.bincount(hsv[:, :, 0][candidate & stable], minlength=180)
    return (np.flatnonzero(hist >= max(50, int(hist.max() * 0.08)))
            if hist.max() >= 80 else np.array([], dtype=int))


def fuse_board_frames(frames: list[np.ndarray],
                      median_bg: np.ndarray | None = None) -> BoardFusion:
    """Fuse observed writing into a clean board and a high-contrast OCR image."""
    if len(frames) < 3:
        raise ValueError("at least three frames are needed for fusion")
    shape = frames[0].shape
    if any(frame.shape != shape for frame in frames):
        raise ValueError("all frames must have the same shape")
    median = (np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
              if median_bg is None else median_bg)
    hsv_bg = cv2.cvtColor(median, cv2.COLOR_BGR2HSV)
    roi = _board_roi(median.shape[:2])
    neutral = (hsv_bg[:, :, 1] < 45) & roi
    if neutral.sum() < median.shape[0] * median.shape[1] // 10:
        # Colored boards have few low-saturation pixels. Use the robust spatial
        # median instead of failing the entire video chunk.
        neutral = roi
    board_color = np.median(median[neutral], axis=0).astype(np.uint8)
    board_brightness = float(cv2.cvtColor(board_color[None, None, :],
                                           cv2.COLOR_BGR2GRAY)[0, 0])
    people = lecturer_masks(frames, board_brightness)
    h, w = median.shape[:2]
    hsv_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2HSV) for frame in frames]
    bright_board = board_brightness < 165
    morph_op = cv2.MORPH_TOPHAT if bright_board else cv2.MORPH_BLACKHAT
    responses = [cv2.morphologyEx(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                                  morph_op, np.ones((13, 13), np.uint8))
                 for frame in frames]
    hues = _ink_hues(hsv_frames, responses, people, board_brightness, roi)
    allowed_hues = np.zeros(180, bool)
    for hue in hues:
        allowed_hues[(hue + np.arange(-9, 10)) % 180] = True
    best_score = np.zeros((h, w), np.uint16)
    best_color = np.zeros(shape, np.uint8)
    achromatic_votes = np.zeros((h, w), np.uint8)
    colored_votes = np.zeros((h, w), np.uint8)

    for frame, hsv, response, person in zip(frames, hsv_frames, responses, people):
        sat = hsv[:, :, 1].astype(np.uint16)
        val = hsv[:, :, 2].astype(np.uint16)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if bright_board:
            contrast = val > board_brightness + 22
            achromatic = ((sat < 22) & (gray > board_brightness + 25) &
                          (response > 25) & ~person & roi)
            mode_base = "bright"
        else:
            contrast = val < board_brightness - 22
            achromatic = ((sat < 22) & (gray < board_brightness - 25) &
                          (response > 25) & ~person & roi)
            mode_base = "dark"
        achromatic_votes += achromatic.astype(np.uint8)
        colored = ((sat > 40) & contrast & (response > 9) &
                   allowed_hues[hsv[:, :, 0]] &
                   ~person & roi) if hues.size else np.zeros((h, w), bool)
        colored_votes += colored.astype(np.uint8)
        ink = colored | achromatic
        score = sat + np.abs(val.astype(np.int16) - int(board_brightness)).astype(np.uint16)
        use = ink & (score > best_score)
        best_score[use] = score[use]
        best_color[use] = frame[use]

    ink_mask = (colored_votes >= 2) | (achromatic_votes >= 3)
    mode = ("mixed" if hues.size and int((achromatic_votes >= 3).sum()) > 100
            else "colored" if hues.size else mode_base)
    clean = np.empty_like(median)
    clean[:] = board_color
    clean[ink_mask] = best_color[ink_mask]
    binary = np.full((h, w), 255, np.uint8)
    binary[ink_mask] = 0
    ocr = cv2.resize(binary, (2 * w, 2 * h), interpolation=cv2.INTER_NEAREST)
    return BoardFusion(clean=clean, ocr=ocr,
                       ink_mask=ink_mask.astype(np.uint8) * 255, mode=mode)

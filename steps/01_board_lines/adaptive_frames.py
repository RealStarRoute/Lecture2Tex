"""Conservative frame selection before expensive board reconstruction.

The candidate frames have already been decoded for the original fixed-rate
sampler. Keep regular temporal coverage, then add both sides of every local
visual change. Motion or an uncertain scene simply retains more candidates.
"""

from __future__ import annotations

import cv2
import numpy as np


def select_frame_indices(
    grays: list[np.ndarray],
    colors: list[np.ndarray] | None = None,
    min_frames: int = 12,
    change_fraction: float = 0.10,
    preview_width: int = 384,
) -> tuple[list[int], list[float]]:
    """Return selected candidate indices and adjacent-frame change scores.

    A change score is the largest fraction of changed pixels in any 24x24
    preview tile. When saturated board ink is present, its change mask ignores
    most of the teacher's grayscale motion. Other videos use grayscale changes
    conservatively. Large scene changes always retain both boundary frames.
    """
    n = len(grays)
    if n == 0:
        return [], []
    if min_frames < 3:
        raise ValueError("min_frames must be at least 3")
    if not 0.0 <= change_fraction <= 1.0:
        raise ValueError("change_fraction must be between 0 and 1")
    if preview_width < 48:
        raise ValueError("preview_width must be at least 48")
    if colors is not None and len(colors) != n:
        raise ValueError("colors and grays must have equal lengths")
    if n <= min_frames:
        return list(range(n)), [0.0] * max(0, n - 1)

    chosen = set(np.rint(np.linspace(0, n - 1, min_frames)).astype(int).tolist())
    previews: list[np.ndarray] = []
    color_masks: list[np.ndarray] = []
    for gray in grays:
        h, w = gray.shape[:2]
        scale = min(1.0, preview_width / float(w))
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        previews.append(cv2.GaussianBlur(small, (3, 3), 0))
    if colors is not None:
        for color, preview in zip(colors, previews):
            small = cv2.resize(color, (preview.shape[1], preview.shape[0]),
                               interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            color_masks.append((hsv[:, :, 1] > 95) & (hsv[:, :, 2] > 110))
    use_color = bool(color_masks) and np.median(
        [float(mask.mean()) for mask in color_masks]) >= 0.0003

    scores: list[float] = []
    tile = 24
    for i in range(1, n):
        gray_changed = cv2.absdiff(previews[i - 1], previews[i]) > 16
        if use_color and float(gray_changed.mean()) < 0.35:
            changed = np.logical_xor(color_masks[i - 1], color_masks[i])
        else:
            changed = gray_changed
        h, w = changed.shape
        score = 0.0
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                part = changed[y:y + tile, x:x + tile]
                score = max(score, float(part.mean()))
        scores.append(score)
        if score >= change_fraction:
            chosen.update((i - 1, i))

    return sorted(chosen), scores

"""Associate physical sliding boards with newly detected edge boxes."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np


def board_crop(frame: np.ndarray, box: tuple[float, ...]) -> np.ndarray | None:
    """Normalize the writable surface, excluding the bright metal frame."""
    x0, y0, x1, y1 = map(int, map(round, box))
    x0, y0 = max(0, x0 + 8), max(0, y0 + 8)
    x1, y1 = min(frame.shape[1], x1 - 8), min(frame.shape[0], y1 - 8)
    if x1 - x0 < 80 or y1 - y0 < 60:
        return None
    return cv2.resize(frame[y0:y1, x0:x1], (768, 192))


def chalk_features(crop: np.ndarray | None):
    if crop is None:
        return [], None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 100)).astype(np.uint8) * 255
    mask[:8] = mask[-8:] = 0
    mask[:, :8] = mask[:, -8:] = 0
    return cv2.SIFT_create().detectAndCompute(gray, mask)


def chalk_inliers(a, b) -> int:
    """Count geometrically consistent chalk features across two board views."""
    ka, da = a
    kb, db = b
    if da is None or db is None:
        return 0
    pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [m for pair in pairs if len(pair) == 2
            for m, n in [pair] if m.distance < 0.72 * n.distance]
    if len(good) < 4:
        return 0
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pb = np.float32([kb[m.trainIdx].pt for m in good])
    _, inliers = cv2.estimateAffinePartial2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    return int(inliers.sum()) if inliers is not None else 0


class LazyChalk:
    """参考视图的 SIFT 特征，用到时才算（结果与当场算完全相同）。

    remember_board 每个单元约每秒存一张参考图，但特征只在身份有歧义、
    match_scores 比对时才读——data/2 上逐帧算 SIFT 占 ① 主线程 ~10%。
    """
    __slots__ = ("_crop", "_feat")

    def __init__(self, crop: np.ndarray):
        self._crop = crop
        self._feat = None

    def get(self):
        if self._feat is None:
            self._feat = chalk_features(self._crop)
            self._crop = None
        return self._feat


def _feat(ref):
    return ref.get() if isinstance(ref, LazyChalk) else ref


def remember_board(unit: dict, frame: np.ndarray, box: tuple[float, ...],
                   t: float, *, interval_s: float = 5.0) -> None:
    """Keep several recent clean views; preserve them while the box is frozen."""
    refs = unit.setdefault("identity_refs", deque(maxlen=3))
    if refs and t - refs[-1][0] < interval_s:
        return
    crop = board_crop(frame, box)
    if crop is not None:
        refs.append((t, LazyChalk(crop)))


def match_scores(units: list[dict], boxes: list[dict], frame: np.ndarray) -> list[list[int]]:
    current = [chalk_features(board_crop(frame, box["box"])) for box in boxes]
    return [[max((chalk_inliers(_feat(ref), cur) for _, ref in unit.get("identity_refs", ())),
                 default=0) for cur in current] for unit in units]


def decide_assignment(scores: list[list[int]], old_ids: list[str | None],
                      new_ids: list[str], *, min_inliers: int = 12,
                      min_margin: int = 8) -> list[int | None]:
    """Return each new box's physical-unit index; None means identity is uncertain.

    A single strong chalk match determines the complement when two complete
    boards are visible. Edge-pair continuity is only a fallback when the content
    provides no contradictory evidence.
    """
    n_old, n_new = len(old_ids), len(new_ids)
    assigned: list[int | None] = [None] * n_new
    if n_old == 2 and n_new == 2:
        direct = scores[0][0] + scores[1][1]
        crossed = scores[0][1] + scores[1][0]
        winner = max(direct, crossed)
        if (max(max(row) for row in scores) >= min_inliers
                and abs(direct - crossed) >= min_margin
                and abs(direct - crossed) >= 0.2 * winner):
            return [0, 1] if direct > crossed else [1, 0]
    elif n_old and n_new == 1:
        ranked = sorted(range(n_old), key=lambda i: scores[i][0], reverse=True)
        best = scores[ranked[0]][0]
        runner = scores[ranked[1]][0] if len(ranked) > 1 else 0
        if best >= min_inliers and best - runner >= min_margin:
            return [ranked[0]]
    # Retain a known edge pair only if another physical board does not match it
    # more strongly. Never assign two physical boards to the same box.
    for j, box_id in enumerate(new_ids):
        owners = [i for i, old_id in enumerate(old_ids) if old_id == box_id]
        if len(owners) == 1:
            i = owners[0]
            if (scores[i][j] >= max((scores[k][j] for k in range(n_old) if k != i),
                                    default=0) - min_margin
                    and i not in assigned):
                assigned[j] = i
    return assigned


def complete_unique_pair(assignment: list[int | None], scores: list[list[int]],
                         *, min_inliers: int = 12,
                         min_margin: int = 8) -> list[int | None]:
    """Infer the second board only when the first has an unambiguous chalk match."""
    if len(assignment) != 2 or len(scores) != 2 or any(len(row) != 2 for row in scores):
        return assignment
    known = [j for j, owner in enumerate(assignment) if owner is not None]
    if len(known) != 1 or assignment[known[0]] not in (0, 1):
        return assignment
    j = known[0]
    owner = assignment[j]
    other = 1 - owner
    remaining = 1 - j
    # A shared edge or nearby position alone is insufficient: the already
    # matched board must also have distinctive content in its assigned box.
    if (scores[owner][j] >= min_inliers
            and scores[owner][j] - scores[other][j] >= min_margin
            and scores[other][remaining] + min_margin >= scores[owner][remaining]):
        assignment[remaining] = other
    return assignment


def geometry_assignment(units: list[dict], boxes: list[dict],
                        assignment: list[int | None], *,
                        max_distance_fraction: float = 0.35,
                        ambiguity_margin_fraction: float = 0.25
                        ) -> tuple[list[int | None], list[bool]]:
    """Recover an uncertain 2-board identity mapping from continuous motion.

    Geometry is used only when the previous centers make one permutation
    clearly closer, every newly assigned panel is near its previous center,
    and no appearance-based assignment is contradicted. This handles edge
    tracker ID churn while a physical board remains in place; large jumps still
    require chalk-feature evidence.
    """
    reliable = [False] * len(boxes)
    if len(units) != 2 or len(boxes) != 2 or len(assignment) != 2:
        return assignment, reliable
    old_centers = [float(unit.get("edge_center_y", float("nan")))
                   for unit in units]
    if not all(np.isfinite(old_centers)):
        return assignment, reliable
    new_centers = [(float(box["box"][1]) + float(box["box"][3])) / 2
                   for box in boxes]
    heights = [max(1.0, float(box["box"][3]) - float(box["box"][1]))
               for box in boxes]
    permutations = ((0, 1), (1, 0))
    options = []
    for perm in permutations:
        if any(owner is not None and owner != perm[j]
               for j, owner in enumerate(assignment)):
            continue
        distances = [abs(new_centers[j] - old_centers[perm[j]])
                     for j in range(2)]
        normalized = sum(distances[j] / heights[j] for j in range(2))
        options.append((normalized, perm, distances))
    options.sort(key=lambda item: item[0])
    if not options:
        return assignment, reliable
    best = options[0]
    if any(best[2][j] > max_distance_fraction * heights[j]
           for j, owner in enumerate(assignment) if owner is None):
        return assignment, reliable
    if len(options) > 1:
        mean_h = sum(heights) / 2
        if (options[1][0] - best[0]
                < ambiguity_margin_fraction * mean_h / max(mean_h, 1.0)):
            return assignment, reliable
    for j, owner in enumerate(assignment):
        if owner is None:
            assignment[j] = best[1][j]
        reliable[j] = True
    return assignment, reliable

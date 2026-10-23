"""Build only fully bounded sliding-board rectangles from board_cut tracks."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np


def confirm_edge_boxes(candidates: dict, boxes: list[dict], t: float, *,
                       gap_s: float, confirm_s: float,
                       geometry_px: float) -> list[dict]:
    """Confirm stable rectangles across changes in their edge-track IDs."""
    recent = {key: rec for key, rec in candidates.items()
              if t - rec["last"] <= gap_s}
    confirmed = []
    for box in sorted(boxes, key=lambda item: item["box"][1]):
        y0, y1 = box["box"][1], box["box"][3]
        matches = []
        for key, rec in recent.items():
            old_y0, old_y1 = rec["box"][1], rec["box"][3]
            displacement = max(abs(y0 - old_y0), abs(y1 - old_y1))
            if displacement <= geometry_px:
                matches.append((key != box["id"], displacement,
                                -rec["last"], key))
        if matches:
            key = min(matches)[-1]
            first = recent.pop(key)["first"]
        else:
            first = t
        recent[box["id"]] = {"first": first, "last": t, "box": box["box"]}
        if t - first >= confirm_s:
            confirmed.append(box)
    candidates.clear()
    candidates.update(recent)
    return confirmed


class EdgeGate:
    """Interpolate detected horizontal edges and form complete board boxes.

    board_cut supplies horizontal edge tracks. The cabinet's stable left/right
    sides close each rectangle; both horizontal edges must be observed nearby.
    """

    def __init__(self, tracks_path: Path, *, max_gap_s: float = 2.0):
        self.data = json.loads(Path(tracks_path).read_text(encoding="utf-8"))
        self.max_gap_s = float(max_gap_s)
        self.cabinets = {}
        for name, cab in self.data["cabinets"].items():
            x0, y0, x1, y1 = map(float, cab["box"])
            search_y0, search_y1 = (float(cab.get("search_box", cab["box"])[1]),
                                    float(cab.get("search_box", cab["box"])[3]))
            tracks = {}
            for key, points in cab.get("edges", cab["samples"]).items():
                arr = np.asarray(points, dtype=float)
                if len(arr) >= 2:
                    tracks[int(key)] = arr[np.argsort(arr[:, 0])]
            self.cabinets[name] = {
                "box": (x0, y0, x1, y1),
                "search_y": (search_y0, search_y1),
                "expected_h": (y1 - y0) / 2.0,
                "tracks": tracks,
            }

    @staticmethod
    def _at(arr: np.ndarray, t: float, max_gap: float) -> float | None:
        ts = arr[:, 0]
        i = int(np.searchsorted(ts, t))
        if i < len(ts) and abs(float(ts[i]) - t) < 1e-6:
            return float(arr[i, 1])
        if i == 0 or i == len(ts):
            return None
        t0, t1 = float(ts[i - 1]), float(ts[i])
        if t1 - t0 > max_gap or min(t - t0, t1 - t) > max_gap / 2:
            return None
        f = (t - t0) / max(t1 - t0, 1e-9)
        return float(arr[i - 1, 1] * (1 - f) + arr[i, 1] * f)

    def cabinet_for(self, quad: np.ndarray) -> str | None:
        """Match a capture component to its cabinet by horizontal overlap."""
        q = np.asarray(quad).reshape(-1, 2)
        x0, x1 = float(q[:, 0].min()), float(q[:, 0].max())
        best = (0.0, None)
        for name, cab in self.cabinets.items():
            a, _, b, _ = cab["box"]
            inter = max(0.0, min(x1, b) - max(x0, a))
            frac = inter / max(min(x1 - x0, b - a), 1.0)
            if frac > best[0]:
                best = (frac, name)
        return best[1] if best[0] >= 0.35 else None

    def complete_boxes(self, cabinet: str, t: float) -> list[dict]:
        """Return adjacent detected edge pairs with plausible full board height."""
        cab = self.cabinets[cabinet]
        x0, cy0, x1, cy1 = cab["box"]
        search_y0, search_y1 = cab["search_y"]
        h0 = cab["expected_h"]
        ys = []
        for edge_id, arr in cab["tracks"].items():
            y = self._at(arr, t, self.max_gap_s)
            if y is not None and search_y0 - 4 <= y <= search_y1 + 4:
                ys.append((y, edge_id))
        ys.sort()
        # Merge duplicate detections of the same physical line, preserving all IDs.
        lines: list[list[tuple[float, int]]] = []
        for item in ys:
            if lines and item[0] - np.mean([v[0] for v in lines[-1]]) <= 18:
                lines[-1].append(item)
            else:
                lines.append([item])
        # Interior chalk strokes, reflections, or projector seams can create
        # extra horizontal tracks between a board's real top and bottom edges.
        # Pairing only adjacent lines then loses the entire board. Find the
        # best ordered path of plausible board-height pairs, allowing noisy
        # intermediate lines to be skipped. Adjacent panels may share a line.
        line_y = [float(np.mean([v[0] for v in group])) for group in lines]
        candidates: dict[tuple[int, int], float] = {}
        max_h = 1.32 * h0
        for i, ya in enumerate(line_y):
            for j in range(i + 1, len(line_y)):
                height = line_y[j] - ya
                if height > max_h:
                    break
                if 0.70 * h0 <= height <= max_h:
                    candidates[i, j] = abs(height - h0) / h0

        max_boxes = max(1, int((search_y1 - search_y0) / (0.70 * h0)))

        @lru_cache(maxsize=None)
        def best_from(i: int, remaining: int):
            if i >= len(lines) or remaining <= 0:
                return (0, 0.0, ())
            best = best_from(i + 1, remaining)
            for j in range(i + 1, len(lines)):
                cost = candidates.get((i, j))
                if cost is None:
                    continue
                count, rest_cost, rest = best_from(j, remaining - 1)
                option = (count + 1, cost + rest_cost, ((i, j),) + rest)
                if (option[0] > best[0]
                        or (option[0] == best[0]
                            and option[1] < best[1])):
                    best = option
            return best

        selected = best_from(0, max_boxes)[2]
        out = []
        for i, j in selected:
            upper, lower = lines[i], lines[j]
            ya, yb = line_y[i], line_y[j]
            top_ids = sorted(v[1] for v in upper)
            bot_ids = sorted(v[1] for v in lower)
            out.append({
                "id": f"{cabinet}:e{top_ids[0] + 1}-e{bot_ids[0] + 1}",
                "box": (x0, ya, x1, yb),
                "top_edges": top_ids,
                "bottom_edges": bot_ids,
            })
        return out

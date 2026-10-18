"""Candidate regions for whole blackboard OCR.

This module deliberately works with large regions rather than text rows.  It
provides a deterministic overlapping-tile fallback and a tolerant parser for
PaddleOCR-VL's spotting output.  Detection and recognition stay separate so
that region boxes can be inspected before spending model time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Iterable, Sequence

import cv2
import numpy as np


_LOC_RE = re.compile(r"<\|LOC_(\d+)\|>")


@dataclass
class BoardRegion:
    """A candidate region in original-image pixel coordinates."""

    region_id: str
    bbox: tuple[int, int, int, int]
    source: str
    kind: str = "candidate"
    score: float | None = None
    text_hint: str = ""
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def x1(self) -> int:
        return self.bbox[0]

    @property
    def y1(self) -> int:
        return self.bbox[1]

    @property
    def x2(self) -> int:
        return self.bbox[2]

    @property
    def y2(self) -> int:
        return self.bbox[3]

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    def clipped(self, width: int, height: int) -> "BoardRegion":
        x1, y1, x2, y2 = self.bbox
        x1 = max(0, min(max(0, width - 1), x1))
        y1 = max(0, min(max(0, height - 1), y1))
        x2 = max(x1 + 1, min(width, x2))
        y2 = max(y1 + 1, min(height, y2))
        return BoardRegion(
            region_id=self.region_id,
            bbox=(x1, y1, x2, y2),
            source=self.source,
            kind=self.kind,
            score=self.score,
            text_hint=self.text_hint,
            meta=dict(self.meta),
        )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.region_id,
            "bbox": list(self.bbox),
            "source": self.source,
            "kind": self.kind,
        }
        if self.score is not None:
            out["score"] = round(float(self.score), 4)
        if self.text_hint:
            out["text_hint"] = self.text_hint
        if self.meta:
            out["meta"] = self.meta
        return out


def enhance_board(image: np.ndarray, *, clahe: float = 1.5) -> np.ndarray:
    """Enhance chalk strokes while keeping a three-channel image."""

    if image is None or image.size == 0:
        raise ValueError("input board image is empty")
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        bgr = image.copy()

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if clahe > 0:
        l = cv2.createCLAHE(clipLimit=float(clahe), tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return cv2.detailEnhance(out, sigma_s=10, sigma_r=0.15)


def _valid_bbox(
    bbox: Sequence[float | int], width: int, height: int, *, pad: int = 0
) -> tuple[int, int, int, int] | None:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = int(round(x1)) - pad
    y1 = int(round(y1)) - pad
    x2 = int(round(x2)) + pad
    y2 = int(round(y2)) + pad
    x1 = max(0, min(max(0, width - 1), x1))
    y1 = max(0, min(max(0, height - 1), y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    if (x2 - x1) < 8 or (y2 - y1) < 8:
        return None
    return x1, y1, x2, y2


def make_tiles(
    image_shape: Sequence[int],
    *,
    tile_width: int = 720,
    overlap: int = 160,
    include_full: bool = True,
    pad: int = 12,
) -> list[BoardRegion]:
    """Generate overlapping large crops covering the complete board."""

    height, width = int(image_shape[0]), int(image_shape[1])
    if width <= 0 or height <= 0:
        return []
    tile_width = max(256, min(int(tile_width), width))
    overlap = max(0, min(int(overlap), tile_width - 1))
    step = max(1, tile_width - overlap)

    boxes: list[tuple[int, int, int, int, str]] = []
    if include_full:
        boxes.append((0, 0, width, height, "full"))

    starts = list(range(0, max(1, width - tile_width + 1), step))
    last = max(0, width - tile_width)
    if not starts or starts[-1] != last:
        starts.append(last)
    for i, x1 in enumerate(dict.fromkeys(starts)):
        box = (x1, 0, min(width, x1 + tile_width), height)
        if include_full and box == (0, 0, width, height):
            continue
        boxes.append((*box, f"tile_{i+1:02d}"))

    regions: list[BoardRegion] = []
    for i, (x1, y1, x2, y2, label) in enumerate(boxes, 1):
        valid = _valid_bbox((x1, y1, x2, y2), width, height, pad=pad)
        if valid is None:
            continue
        regions.append(
            BoardRegion(
                region_id=f"r{i:03d}",
                bbox=valid,
                source="tile",
                kind="board_tile",
                meta={"tile": label, "overlap": overlap},
            )
        )
    return regions


def expand_region_margins(
    regions: Iterable[BoardRegion],
    image_shape: Sequence[int],
    *,
    pad_x: int = 10,
    pad_top: int = 48,
    pad_bottom: int = 128,
) -> list[BoardRegion]:
    """Add context around spotted boxes after grouping.

    Spotting boxes usually hug the visible strokes.  The bottom row of a
    determinant or a continuation line is often faint and falls just below
    that box, so the lower margin is deliberately larger.  This runs after
    grouping; expanding individual spotting elements before grouping would
    incorrectly fuse neighboring formulas.
    """

    height, width = int(image_shape[0]), int(image_shape[1])
    out: list[BoardRegion] = []
    for region in regions:
        x1 = max(0, region.x1 - max(0, int(pad_x)))
        y1 = max(0, region.y1 - max(0, int(pad_top)))
        x2 = min(width, region.x2 + max(0, int(pad_x)))
        y2 = min(height, region.y2 + max(0, int(pad_bottom)))
        # A box close to a board edge commonly means the spotting polygon
        # ended early, rather than that the formula ended there. Preserve
        # the remaining edge context without expanding interior boxes.
        if region.x1 <= int(width * 0.10):
            x1 = 0
        if region.x2 >= int(width * 0.82):
            x2 = width
        out.append(
            BoardRegion(
                region_id=region.region_id,
                bbox=(x1, y1, x2, y2),
                source=region.source,
                kind=region.kind,
                score=region.score,
                text_hint=region.text_hint,
                meta={**region.meta, "margins": {
                    "left": region.x1 - x1,
                    "top": region.y1 - y1,
                    "right": x2 - region.x2,
                    "bottom": y2 - region.y2,
                }},
            )
        )
    return out


def _decode_loc(value: int, limit: int) -> int:
    return int(round(max(0, min(1000, value)) * limit / 1000.0))


def _spotting_group_size(values: Sequence[int]) -> int:
    """Choose 8-corner or 4-corner parsing for one contiguous LOC run.

    PaddleOCR-VL normally emits four polygon corners (8 numbers). Older
    spotting adapters sometimes emit ``x1,y1,x2,y2`` per item. Eight-value
    runs stay in polygon mode because perspective can make the corners
    unequal; a four-value run is unambiguous.
    """

    # Eight values are the normal polygon form.  Do not infer a rectangle
    # merely because a polygon is skewed by perspective; real board spotting
    # output can have noticeably unequal top and bottom edges.
    if len(values) >= 8 and len(values) % 8 == 0:
        return 8
    if len(values) >= 4 and len(values) % 4 == 0:
        return 4
    return 8 if len(values) >= 8 else 4


def parse_spotting_regions(
    text: str,
    image_shape: Sequence[int],
    *,
    pad: int = 12,
    min_area: int = 256,
) -> list[BoardRegion]:
    """Extract four-coordinate groups from PaddleOCR-VL spotting output."""

    if not text:
        return []
    height, width = int(image_shape[0]), int(image_shape[1])
    matches = list(_LOC_RE.finditer(text))
    if len(matches) < 4:
        return []

    # Coordinates belonging to one spotting item are contiguous. The model
    # normally emits the four corners (8 values): x1,y1,x2,y1,x2,y2,x1,y2.
    # A few versions emit a simple 4-value rectangle, so both forms are kept.
    runs: list[list[re.Match[str]]] = []
    for match in matches:
        if not runs or text[runs[-1][-1].end() : match.start()].strip():
            runs.append([match])
        else:
            runs[-1].append(match)

    regions: list[BoardRegion] = []
    previous_end = 0
    for run in runs:
        run_hint_start = previous_end
        previous_end = run[-1].end()
        values = [int(m.group(1)) for m in run]
        group_size = _spotting_group_size(values)
        groups: list[list[re.Match[str]]] = []
        for start in range(0, len(run) - group_size + 1, group_size):
            groups.append(run[start : start + group_size])
        for group in groups:
            vals = [int(m.group(1)) for m in group]
            if len(vals) >= 8:
                xs, ys = vals[0::2], vals[1::2]
                loc_bbox = (min(xs), min(ys), max(xs), max(ys))
            else:
                loc_bbox = tuple(vals[:4])
            bbox = _valid_bbox(
                (
                    _decode_loc(loc_bbox[0], width),
                    _decode_loc(loc_bbox[1], height),
                    _decode_loc(loc_bbox[2], width),
                    _decode_loc(loc_bbox[3], height),
                ),
                width,
                height,
                pad=pad,
            )
            if bbox is None:
                continue
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < min_area:
                continue
            hint = _LOC_RE.sub("", text[run_hint_start : group[0].start()]).strip()
            regions.append(
                BoardRegion(
                    region_id=f"s{len(regions) + 1:03d}",
                    bbox=bbox,
                    source="spotting",
                    kind="spotting_candidate",
                    text_hint=hint[-160:],
                    meta={"loc": vals},
                )
            )
    return regions


def _iou(a: BoardRegion, b: BoardRegion) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    return inter / float(a.width * a.height + b.width * b.height - inter)


def group_nearby_regions(
    regions: Iterable[BoardRegion],
    *,
    max_vertical_gap: int = 48,
    max_horizontal_gap: int = 16,
) -> list[BoardRegion]:
    """Group spotting line boxes into larger mathematical objects.

    Spotting is an element detector: a matrix normally arrives as one box per
    handwritten row. This connected-components style pass joins boxes with a
    shared column and a small vertical gap, or boxes on the same baseline with
    a small horizontal gap. It does not join distant regions merely because
    they are in the same board column.
    """

    items = list(regions)
    if len(items) < 2:
        return items
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i, a in enumerate(items):
        for j in range(i + 1, len(items)):
            b = items[j]
            x_overlap = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
            y_overlap = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
            min_w = max(1, min(a.width, b.width))
            min_h = max(1, min(a.height, b.height))
            x_gap = max(0, max(a.x1, b.x1) - min(a.x2, b.x2))
            y_gap = max(0, max(a.y1, b.y1) - min(a.y2, b.y2))
            same_column = x_overlap / min_w >= 0.18 and y_gap <= max(
                max_vertical_gap, int(1.5 * min_h)
            )
            # A relative horizontal threshold would incorrectly bridge the
            # 100+ pixel column gaps common on a blackboard. Same-row pieces
            # such as an equals sign are close in absolute pixels.
            same_row = y_overlap / min_h >= 0.25 and x_gap <= max_horizontal_gap
            if same_column or same_row:
                union(i, j)

    clusters: dict[int, list[BoardRegion]] = {}
    for i, item in enumerate(items):
        clusters.setdefault(find(i), []).append(item)
    grouped: list[BoardRegion] = []
    for members in clusters.values():
        if len(members) == 1:
            grouped.append(members[0])
            continue
        hints = " ".join(m.text_hint for m in members if m.text_hint)
        grouped.append(
            BoardRegion(
                region_id=members[0].region_id,
                bbox=(
                    min(m.x1 for m in members),
                    min(m.y1 for m in members),
                    max(m.x2 for m in members),
                    max(m.y2 for m in members),
                ),
                source="spotting",
                kind="spotting_group",
                text_hint=hints[-300:],
                meta={
                    "members": [m.region_id for m in members],
                    "member_records": [
                        {
                            "id": m.region_id,
                            "bbox": (m.x1, m.y1, m.x2, m.y2),
                            "text_hint": m.text_hint or "",
                        }
                        for m in members
                    ],
                },
            )
        )
    return sorted(grouped, key=lambda r: (r.y1, r.x1))


def merge_regions(
    regions: Iterable[BoardRegion],
    *,
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.82,
) -> list[BoardRegion]:
    """Merge duplicate spotting boxes while retaining provenance."""

    items = sorted(regions, key=lambda r: (r.y1, r.x1, -(r.width * r.height)))
    out: list[BoardRegion] = []
    for region in items:
        merged = False
        for j, current in enumerate(out):
            x1 = max(region.x1, current.x1)
            y1 = max(region.y1, current.y1)
            x2 = min(region.x2, current.x2)
            y2 = min(region.y2, current.y2)
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            small = min(region.width * region.height, current.width * current.height)
            contained = inter / float(small) if small else 0.0
            if _iou(region, current) < iou_threshold and contained < containment_threshold:
                continue
            hints = " ".join(v for v in (current.text_hint, region.text_hint) if v)
            out[j] = BoardRegion(
                region_id=current.region_id,
                bbox=(
                    min(region.x1, current.x1),
                    min(region.y1, current.y1),
                    max(region.x2, current.x2),
                    max(region.y2, current.y2),
                ),
                source="+".join(dict.fromkeys(current.source.split("+") + region.source.split("+"))),
                kind=current.kind,
                score=current.score if current.score is not None else region.score,
                text_hint=hints[-240:],
                meta={**current.meta, "merged": True},
            )
            merged = True
            break
        if not merged:
            out.append(region)
    for i, region in enumerate(out, 1):
        region.region_id = f"r{i:03d}"
    return out


def _split_records_recursive(
    records: list[dict],
    cap_area: float,
    *,
    min_gap_y: int = 25,
    min_gap_x: int = 60,
) -> list[list[dict]]:
    """按成员框中心的最大间隙递归二分，直到每块的包络面积达标。

    散文式板书上成员框在 y 向几乎连成一片（行距小、笔迹串行），
    但**列间沟槽**（左右两栏推导之间的空白）和个别行隙依然远大于
    噪声。这里每轮在 x/y 两个方向里选"归一化间隙"最大的方向切一刀，
    归一化是为了抵消列沟天然比行距宽的尺度差。
    """

    if len(records) <= 1:
        return [records]
    x1 = min(r["bbox"][0] for r in records)
    y1 = min(r["bbox"][1] for r in records)
    x2 = max(r["bbox"][2] for r in records)
    y2 = max(r["bbox"][3] for r in records)
    if (x2 - x1) * (y2 - y1) <= cap_area:
        return [records]

    def best_gap(values: list[int]) -> tuple[int, int]:
        ordered = sorted(values)
        gap, cut = 0, None
        for a, b in zip(ordered, ordered[1:]):
            if b - a > gap:
                gap, cut = b - a, (a + b) / 2.0
        return gap, cut

    def balanced_cut(axis: int, minimum_gap: int) -> tuple[int, float | None]:
        """Choose a clean cut that also keeps both child boxes compact.

        The largest center gap can be an internal column gutter inside one
        derivation.  Among usable gaps, minimizing the larger child bbox
        favors the true board-level column split.
        """

        ordered = sorted(
            (((r["bbox"][axis] + r["bbox"][axis + 2]) / 2.0, r) for r in records),
            # ⚠️ 必须只按中心坐标排序：两条记录中心相同（b00e01_s02 实测踩到）
            #    时 sorted 会退回去比较元组第二项 —— dict 和 dict 没有定义 <，
            #    直接 TypeError 崩掉整个板。
            key=lambda t: t[0],
        )
        candidates: list[tuple[int, int, float]] = []
        for i, ((a, _), (b, _)) in enumerate(zip(ordered, ordered[1:])):
            gap = int(round(b - a))
            if gap < minimum_gap:
                continue
            left, right = [item for _, item in ordered[: i + 1]], [item for _, item in ordered[i + 1 :]]
            left_area = (max(x["bbox"][2] for x in left) - min(x["bbox"][0] for x in left)) * (
                max(x["bbox"][3] for x in left) - min(x["bbox"][1] for x in left)
            )
            right_area = (max(x["bbox"][2] for x in right) - min(x["bbox"][0] for x in right)) * (
                max(x["bbox"][3] for x in right) - min(x["bbox"][1] for x in right)
            )
            candidates.append((max(left_area, right_area), -gap, (a + b) / 2.0))
        if not candidates:
            return 0, None
        area, neg_gap, cut = min(candidates)
        return -neg_gap, cut

    y_gap, y_cut = best_gap([(r["bbox"][1] + r["bbox"][3]) / 2.0 for r in records])
    x_gap, x_cut = best_gap([(r["bbox"][0] + r["bbox"][2]) / 2.0 for r in records])
    pick_y = y_gap >= min_gap_y or x_gap < min_gap_x
    if y_gap >= min_gap_y and x_gap >= min_gap_x:
        pick_y = (y_gap / min_gap_y) >= (x_gap / min_gap_x)
    elif y_gap < min_gap_y and x_gap < min_gap_x:
        return [records]  # 没有干净切口，保留原组
    axis = 1 if pick_y else 0
    _, cut = balanced_cut(axis, min_gap_y if pick_y else min_gap_x)
    if cut is None:
        cut = y_cut if pick_y else x_cut
    left = [r for r in records if (r["bbox"][axis] + r["bbox"][axis + 2]) / 2.0 <= cut]
    right = [r for r in records if (r["bbox"][axis] + r["bbox"][axis + 2]) / 2.0 > cut]
    if not left or not right:  # 切不动（理论上不会发生）
        return [records]
    return _split_records_recursive(left, cap_area, min_gap_y=min_gap_y, min_gap_x=min_gap_x) + \
        _split_records_recursive(right, cap_area, min_gap_y=min_gap_y, min_gap_x=min_gap_x)


def split_oversized_groups(
    regions: list[BoardRegion],
    image: np.ndarray,
    *,
    area_frac: float = 0.60,
    band_area_frac: float = 0.50,
) -> list[BoardRegion]:
    """把"整板式"巨组按成员框递归切成可识别的块。

    散文式板书（中文叙述 + 公式串讲）会被逐行链接规则并成一个几乎
    覆盖全板的组，模型一次读不完就重复崩坏。这里对每个超大组用成员
    框中心的间隙做递归二分：优先切列间沟槽（左右两栏推导的空白），
    再切行隙，直到每块包络面积低于 ``band_area_frac`` × 板面积。
    """

    if image is None or image.size == 0:
        return regions
    height, width = image.shape[:2]
    board_area = float(width * height)
    out: list[BoardRegion] = []
    for region in regions:
        records = region.meta.get("member_records") or []
        if (
            not records
            or region.width * region.height <= area_frac * board_area
        ):
            out.append(region)
            continue
        pieces = _split_records_recursive(records, band_area_frac * board_area)
        if len(pieces) <= 1:
            out.append(region)
            continue
        for k, piece in enumerate(pieces, 1):
            px1 = max(0, min(r["bbox"][0] for r in piece) - 2)
            py1 = max(0, min(r["bbox"][1] for r in piece) - 2)
            px2 = min(width, max(r["bbox"][2] for r in piece) + 2)
            py2 = min(height, max(r["bbox"][3] for r in piece) + 2)
            hints = " ".join(r["text_hint"] for r in piece if r["text_hint"])
            out.append(
                BoardRegion(
                    region_id=f"{region.region_id}s{k}",
                    bbox=(px1, py1, px2, py2),
                    source="spotting+split",
                    kind="split_band",
                    text_hint=hints[-240:],
                    meta={
                        "parent": region.region_id,
                        "split": True,
                        "members": [r["id"] for r in piece],
                    },
                )
            )
    # Keep downstream JSON and review images deterministic even when a
    # recursive split produces pieces in different axis orders.
    out.sort(key=lambda r: (r.y1, r.x1, r.y2, r.x2))
    for i, region in enumerate(out, 1):
        region.region_id = f"r{i:03d}"
    return out


def draw_regions(
    image: np.ndarray,
    regions: Sequence[BoardRegion],
    *,
    labels: bool = True,
) -> np.ndarray:
    """Return a debug image with region boxes."""

    out = image.copy()
    colors = {"tile": (255, 170, 0), "spotting": (0, 210, 0)}
    for i, region in enumerate(regions, 1):
        color = colors["spotting"] if "spotting" in region.source else colors["tile"]
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), color, 2)
        if labels:
            cv2.putText(
                out,
                f"{i}:{region.kind}",
                (x1 + 3, max(17, y1 + 17)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
    return out


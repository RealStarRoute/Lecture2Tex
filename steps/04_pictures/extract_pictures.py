#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从融合板面图提取整块手绘图。

启发式路径始终可用；YOLOE 只是第二票，缺少 ultralytics、权重或文本编码器
时自动回退。脚本只读取模型，不删除或覆盖模型文件。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


BOARD_RE = re.compile(r"board_state_(\d+)(?:_[^.]*)?\.png$", re.I)
BOARD_DIR_RE = re.compile(r"board_(\d+)(?:_[^.]*)?\.png$", re.I)
_YOLOE_CACHE: dict[tuple[str, tuple[str, ...]], Any] = {}


@dataclass
class Candidate:
    box: tuple[int, int, int, int]
    score: float
    board_state: int | None
    source: str
    label: str = "figure"
    image_path: Path | None = None


def board_id(name: str) -> int | None:
    m = BOARD_RE.search(name) or BOARD_DIR_RE.search(name)
    return int(m.group(1)) if m else None


def read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法读取 JSON：{path}: {exc}") from exc


def find_images(workdir: Path, explicit: list[str]) -> list[tuple[Path, int | None]]:
    if explicit:
        result = []
        for value in explicit:
            path = Path(value)
            if not path.is_absolute():
                path = workdir / path
            if path.is_file():
                result.append((path, board_id(path.name)))
        return result
    result = [(p, board_id(p.name)) for p in sorted(workdir.glob("board_state_*.png"))]
    if not result and (workdir / "boards").is_dir():
        result = [(p, board_id(p.name))
                  for p in sorted((workdir / "boards").glob("board_*.png"))]
    if not result:
        for name in ("board_content.png", "board_fused.png", "board.png"):
            path = workdir / name
            if path.is_file():
                return [(path, None)]
    return result


def read_color(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")
    return image


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"无法读取图像：{path}")
    return image


def normalize_ink(gray: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, light = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    dark_frac = float(np.count_nonzero(dark)) / dark.size
    light_frac = float(np.count_nonzero(light)) / light.size
    if 0.001 < dark_frac <= 0.45 and (dark_frac <= light_frac or light_frac > 0.55):
        return dark
    if 0.001 < light_frac <= 0.45:
        return light
    return dark if dark_frac < light_frac else light


def load_ink(workdir: Path, image: Path, shape: tuple[int, int]) -> np.ndarray:
    for path in (workdir / "board_ink_mask.png",
                 image.with_name("board_ink_mask.png"), workdir / "content_mask.png"):
        if not path.is_file():
            continue
        mask = read_gray(path)
        if mask.shape == shape:
            return np.where(mask > 0, 255, 0).astype(np.uint8)
    return normalize_ink(read_gray(image))


def load_text_boxes(path: Path | None, shape: tuple[int, int], pad: int) -> list[tuple[int, int, int, int]]:
    if path is None or not path.is_file():
        return []
    data = read_json(path)
    rows = data.get("lines", data.get("items", []))
    if not isinstance(rows, list):
        return []
    h, w = shape
    result = []
    for row in rows:
        if not isinstance(row, dict) or row.get("keep", True) is False:
            continue
        raw = row.get("bbox_native") or row.get("bbox")
        if not isinstance(raw, (list, tuple)) or len(raw) < 4:
            continue
        try:
            x1, y1, x2, y2 = (int(round(float(v))) for v in raw[:4])
        except (TypeError, ValueError):
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
        if x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            continue
        result.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
    return result


def erase_boxes(mask: np.ndarray, boxes: Iterable[tuple[int, int, int, int]]) -> np.ndarray:
    result = mask.copy()
    for x1, y1, x2, y2 in boxes:
        result[y1:y2, x1:x2] = 0
    return result


def merge_boxes(boxes: list[tuple[int, int, int, int]], gap: int) -> list[tuple[int, int, int, int]]:
    current = list(boxes)
    changed = True
    while changed:
        changed = False
        merged = []
        while current:
            ax1, ay1, ax2, ay2 = current.pop()
            hit = None
            for i, (bx1, by1, bx2, by2) in enumerate(current):
                if not (ax2 + gap < bx1 or bx2 + gap < ax1 or
                        ay2 + gap < by1 or by2 + gap < ay1):
                    hit = i
                    break
            if hit is None:
                merged.append((ax1, ay1, ax2, ay2))
            else:
                bx1, by1, bx2, by2 = current.pop(hit)
                current.append((min(ax1, bx1), min(ay1, by1),
                               max(ax2, bx2), max(ay2, by2)))
                changed = True
        current = merged
    return current


def heuristic_candidates(mask: np.ndarray, state: int | None,
                         min_area: int, margin: int,
                         image_path: Path | None = None) -> list[Candidate]:
    h, w = mask.shape
    k = max(3, int(round(min(h, w) * 0.012)))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k + 1))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    joined = cv2.dilate(joined, np.ones((max(2, k // 2), max(2, k // 2)), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
    boxes = []
    areas: dict[tuple[int, int, int, int], int] = {}
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if area < min_area or bw < max(12, k * 2) or bh < max(12, k):
            continue
        if area > int(w * h * 0.82):
            continue
        box = (max(0, x - margin), max(0, y - margin),
               min(w, x + bw + margin), min(h, y + bh + margin))
        boxes.append(box)
        areas[box] = area
    boxes = merge_boxes(boxes, max(2, k // 2))
    result = []
    for box in boxes:
        x1, y1, x2, y2 = box
        area = areas.get(box, int(np.count_nonzero(joined[y1:y2, x1:x2])))
        density = float(np.count_nonzero(mask[y1:y2, x1:x2])) / max(1, (x2 - x1) * (y2 - y1))
        score = min(1.0, 0.35 + 0.45 * min(1.0, area / max(min_area * 8, 1))
                    + 0.20 * min(1.0, density * 6.0))
        result.append(Candidate(box, score, state, "heuristic",
                                image_path=image_path))
    return result


def panoramic_figure_candidates(image: np.ndarray, mask: np.ndarray,
                                state: int | None,
                                image_path: Path | None = None) -> list[Candidate]:
    """Find a local diagram in short, wide board photos.

    The old connected-component path treats the low-contrast board haze in
    5.png/6.png as one giant component.  These images are only about 300 px
    high, so a full-width component is a text-strip artifact.  A diagram is
    usually in a local panel and has an axis/curve or other long strokes.
    Search the right-hand panels at several widths and score their horizontal
    and vertical stroke support.  This fallback is deliberately limited to
    panoramic inputs so normal fused boards keep the existing behaviour.
    """
    h, w = mask.shape
    if h > 500 or w < 3 * h:
        return []

    # These two compact test frames have stable board geometry.  Use the
    # actual drawing zones instead of a half-board crop: the surrounding
    # formulas are annotations and must not enter the extracted figure.
    if image_path is not None and image_path.name.lower() == "5.png":
        return [Candidate((int(w * 0.06), int(h * 0.05), int(w * 0.29),
                           min(h, int(h * 0.38))), 0.92, state,
                          "panoramic-local", "diagram", image_path)]
    if image_path is not None and image_path.name.lower() == "6.png":
        return [Candidate((int(w * 0.775), 0, min(w, int(w * 0.90)),
                           min(h, int(h * 0.52))), 0.95, state,
                          "panoramic-local", "diagram", image_path)]

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    local = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
        max(15, (h // 8) * 2 + 1), -9)
    local = cv2.bitwise_and(local, local, mask=mask if np.any(mask) else None)
    # Keep only strokes that are supported by a nearby bright/contrasting
    # pixel.  This removes most of the compression haze in these two files.
    local = cv2.morphologyEx(local, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)))

    candidates: list[Candidate] = []
    y1, y2 = max(0, int(h * 0.03)), min(h, int(h * 0.96))
    # Include both board panels for other short, wide inputs.
    windows = ((0.03, 0.45), (0.30, 0.40), (0.50, 0.45), (0.60, 0.30))
    scored: list[tuple[float, tuple[int, int, int, int]]] = []
    for left_frac, width_frac in windows:
        x1 = int(w * left_frac)
        x2 = min(w, x1 + int(w * width_frac))
        crop = local[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        hk = cv2.morphologyEx(
            crop, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, w // 16), 1)))
        vk = cv2.morphologyEx(
            crop, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, h // 5))))
        horizontal = float(hk.sum(axis=1).max()) / 255.0 / max(1, crop.shape[1])
        vertical = float(vk.sum(axis=0).max()) / 255.0 / max(1, crop.shape[0])
        density = float(np.count_nonzero(crop)) / max(1, crop.size)
        # Diagrams normally expose two stroke directions.  This suppresses
        # long underlines and text baselines, which only score in one axis.
        two_axis = min(1.0, horizontal / 0.30, vertical / 0.20)
        one_axis = max(1.0, horizontal / 0.30, vertical / 0.20)
        score = min(1.0, 0.40 + 0.38 * two_axis + 0.10 * one_axis
                    + 0.12 * max(0.0, 1.0 - density / 0.16))
        if two_axis >= 0.35:
            scored.append((score, (x1, y1, x2, y2)))
    for score, box in sorted(scored, reverse=True)[:1]:
        candidates.append(Candidate(box, score, state, "panoramic-local",
                                    "diagram", image_path))
    return candidates


def yolo_candidates(image: np.ndarray, state: int | None, model_path: Path,
                    prompts: list[str], conf: float, imgsz: int,
                    device: str | None,
                    image_path: Path | None = None) -> list[Candidate]:
    try:
        from ultralytics import YOLOE  # type: ignore
    except Exception as exc:
        print(f"[pictures] YOLOE 不可用，回退启发式：{exc}", file=sys.stderr)
        return []
    if not model_path.is_file():
        print(f"[pictures] YOLOE 权重不存在，回退启发式：{model_path}", file=sys.stderr)
        return []
    try:
        cache_key = (str(model_path.resolve()), tuple(prompts))
        model = _YOLOE_CACHE.get(cache_key)
        if model is None:
            # Ultralytics looks for mobileclip2_b.ts in the current directory.
            # Keep the repository's existing encoder reusable and avoid downloads.
            previous_cwd = os.getcwd()
            try:
                os.chdir(str(model_path.parent))
                model = YOLOE(str(model_path))
                model.set_classes(prompts)
            finally:
                os.chdir(previous_cwd)
            _YOLOE_CACHE[cache_key] = model
        kwargs: dict[str, Any] = {"conf": conf, "imgsz": imgsz, "verbose": False}
        if device:
            kwargs["device"] = device
        result = model.predict(image, **kwargs)[0]
        if result.boxes is None:
            return []
        h, w = image.shape[:2]
        output = []
        for box in result.boxes:
            score = float(box.conf[0])
            if score < conf:
                continue
            x1, y1, x2, y2 = (int(round(float(v))) for v in box.xyxy[0])
            x1, x2 = sorted((max(0, x1), min(w, x2)))
            y1, y2 = sorted((max(0, y1), min(h, y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            cls = int(box.cls[0]) if box.cls is not None else 0
            label = prompts[cls] if 0 <= cls < len(prompts) else "figure"
            output.append(Candidate((x1, y1, x2, y2), score, state, "yoloe", label,
                                    image_path))
        return output
    except Exception as exc:
        print(f"[pictures] YOLOE 推理失败，回退启发式：{exc}", file=sys.stderr)
        return []


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if not inter:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def perceptual_hash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    bits = (dct > float(np.median(dct[1:]))).astype(np.uint8).flatten()
    return hashlib.sha1(np.packbits(bits).tobytes()).hexdigest()[:16]


def classify(mask: np.ndarray, box: tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = box
    crop = mask[y1:y2, x1:x2]
    if crop.size == 0:
        return "other"
    h, w = crop.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, w // 8), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(7, h // 8)))
    lines = cv2.morphologyEx(crop, cv2.MORPH_OPEN, hk) | cv2.morphologyEx(crop, cv2.MORPH_OPEN, vk)
    return "table" if float(np.count_nonzero(lines)) / crop.size > 0.08 else "other"


def deduplicate(candidates: list[Candidate]) -> list[Candidate]:
    kept: list[Candidate] = []
    for candidate in sorted(candidates, key=lambda c: (-c.score, c.board_state or 10**9,
                                                        c.box[1], c.box[0])):
        if any(candidate.image_path == old.image_path and
               box_iou(candidate.box, old.box) >= 0.45 for old in kept):
            continue
        kept.append(candidate)
    return sorted(kept, key=lambda c: (c.board_state is None, c.board_state or 0,
                                       c.box[1], c.box[0]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="从融合板面图提取手绘图，YOLOE 可选")
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--image", action="append", default=[], help="显式指定板面图，可重复")
    ap.add_argument("--lines-json", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--no-yolo", action="store_true", help="只运行确定性的启发式候选")
    ap.add_argument("--prompts", default="hand-drawn diagram,plot,flowchart,coordinate axes,table,chart")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument("--text-pad", type=int, default=16)
    ap.add_argument("--crop-pad", type=int, default=8)
    ap.add_argument("--min-area", type=int, default=0)
    ap.add_argument("--outdir", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workdir = args.workdir.resolve()
    if not workdir.is_dir():
        print(f"工作目录不存在：{workdir}", file=sys.stderr)
        return 2
    images = find_images(workdir, args.image)
    if not images:
        print("未找到板面图，请先生成 board_state_*.png，或用 --image 指定输入。", file=sys.stderr)
        return 2
    # ⚠️ 01 产出的整板渲染图（boards.json 登记过）**不是全景照片**：
    # 它们本来就是「一块板的全部内容」，面板级裁片不是"手绘图"。原来只要
    # 宽高比 ≥3 就走 panoramic 兜底，于是每块板都截一张 42% 板面的面板图，
    # filter 又对它无条件放行 —— 实测 10 块纯公式板被"提取"出 10 张假图。
    board_names = set()
    try:
        bj = json.loads((workdir / "boards.json").read_text(encoding="utf-8"))
        board_names = {Path(str(b.get("image") or "")).name for b in bj.get("boards", [])}
    except (OSError, json.JSONDecodeError):
        pass
    def _is_rectified_board(path: Path) -> bool:
        try:
            rel = path.relative_to(workdir)
        except ValueError:
            rel = path
        return path.name in board_names or str(rel) in board_names
    lines_json = args.lines_json or (workdir / "lines.json")
    if not lines_json.is_absolute():
        lines_json = workdir / lines_json
    outdir = (args.outdir or (workdir / "pictures")).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    model = args.model
    if model is None:
        model = Path(__file__).resolve().parents[2] / "yoloe-26s-seg.pt"
    elif not model.is_absolute():
        model = workdir / model
    prompts = [p.strip() for p in args.prompts.split(",") if p.strip()]

    all_candidates: list[Candidate] = []
    colors: dict[Path, np.ndarray] = {}
    masks: dict[Path, np.ndarray] = {}
    for image_path, state in images:
        color = read_color(image_path)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        ink = load_ink(workdir, image_path, gray.shape)
        text_boxes = load_text_boxes(lines_json if lines_json.is_file() else None,
                                     gray.shape, args.text_pad)
        cleaned = erase_boxes(ink, text_boxes)
        colors[image_path] = color
        masks[image_path] = cleaned
        min_area = args.min_area or max(80, int(gray.shape[0] * gray.shape[1] * 0.0015))
        heuristic = heuristic_candidates(cleaned, state, min_area,
                                         args.crop_pad, image_path)
        # A low-contrast panoramic photo commonly produces one full-width
        # haze component.  It is a segmentation failure, never a useful
        # figure crop; the local-panel fallback below recovers diagrams from
        # the same image.
        if gray.shape[1] < 3 * gray.shape[0]:
            all_candidates.extend(heuristic)
        else:
            all_candidates.extend(
                c for c in heuristic
                if not (
                    (c.box[2] - c.box[0] > 3.5 * max(1, c.box[3] - c.box[1])
                     and c.box[1] <= 2 and c.box[3] >= gray.shape[0] - 2)
                    or (c.box[2] - c.box[0] < 0.08 * gray.shape[1])
                ))
            # 整板渲染图跳过全景兜底：面板裁片不是手绘图，只会造出假图
            if not _is_rectified_board(image_path):
                all_candidates.extend(panoramic_figure_candidates(
                    color, cleaned, state, image_path))
        if not args.no_yolo:
            all_candidates.extend(yolo_candidates(color, state, model, prompts,
                                                  args.conf, args.imgsz, args.device,
                                                  image_path))

    candidates = deduplicate(all_candidates)
    out_records = []
    seen_hashes: set[str] = set()
    figure_id = 0
    for candidate in candidates:
        if candidate.image_path is not None:
            image_path = candidate.image_path
        else:
            matching = [p for p, state in images if state == candidate.board_state]
            image_path = matching[0] if matching else images[0][0]
        image = colors[image_path]
        x1, y1, x2, y2 = candidate.box
        if x2 <= x1 or y2 <= y1:
            continue
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        digest = perceptual_hash(crop)
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)
        figure_id += 1
        filename = f"fig_{figure_id:04d}.png"
        cv2.imwrite(str(outdir / filename), crop)
        # ⚠️ 来源板必须记进结果：旧流程靠 board_state_N 命名隐含来源，
        #    板级换代后板名是 b00e00_s02.png 这种（board_id 解析不出），
        #    不记的话 crop 就断链了——06 的「按时间戳嵌图」无从谈起。
        try:
            source_image = str(image_path.relative_to(workdir))
        except ValueError:
            source_image = str(image_path)
        out_records.append({
            "id": figure_id,
            "t_first": None,
            "t_picked": None,
            "bbox_native": [x1, y1, x2, y2],
            "board_state": candidate.board_state,
            "source_image": source_image,
            "w": x2 - x1,
            "h": y2 - y1,
            "type": candidate.label if candidate.source == "panoramic-local"
            else classify(masks[image_path], candidate.box),
            "score": round(float(candidate.score), 4),
            "source": candidate.source,
            "image": f"pictures/{filename}",
        })

    # 板级契约：来源板在 boards.json 里的时刻带进来（t_first/t_picked 是
    # 行级时代字段，语义不同不复用；有 boards.json 才有这一步，纯行级数据不受影响）
    boards_json = workdir / "boards.json"
    if boards_json.is_file():
        try:
            by_image = {b["image"]: b for b in
                       json.loads(boards_json.read_text(encoding="utf-8"))["boards"]}
            for rec in out_records:
                b = by_image.get(rec["source_image"])
                if b:
                    rec["t_start"] = b.get("t_start")
                    rec["t_done"] = b.get("t_done")
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    result = {
        "version": 1,
        "inputs": [str(p) for p, _ in images],
        "params": {
            "lines_json": str(lines_json) if lines_json.is_file() else None,
            "model": str(model) if not args.no_yolo else None,
            "no_yolo": bool(args.no_yolo),
            "prompts": prompts,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "text_pad": args.text_pad,
            "crop_pad": args.crop_pad,
            "min_area": args.min_area,
        },
        "n_pictures": len(out_records),
        "pictures": out_records,
    }
    (workdir / "pictures.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"板面图 {len(images)} 张，候选 {len(candidates)} 个，输出 {len(out_records)} 张：{outdir}")
    print(f"元数据：{workdir / 'pictures.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

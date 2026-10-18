"""Whole-board OCR entry point.

Examples
--------
Dry-run region coverage (no model load)::

    python steps/03_ocr/board_ocr.py data/test/big_math_object --dry-run

Recognize large overlapping board crops::

    python steps/03_ocr/board_ocr.py data/test/big_math_object --task auto

Use PaddleOCR-VL spotting boxes when available::

    python steps/03_ocr/board_ocr.py data/test/big_math_object --mode hybrid
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from board_regions import (  # noqa: E402
    BoardRegion,
    draw_regions,
    expand_region_margins,
    group_nearby_regions,
    make_tiles,
    merge_regions,
    parse_spotting_regions,
    split_oversized_groups,
)
from board_structure import recognize_region  # noqa: E402


_API_PROMPTS = {
    "ocr": (
        "你是整块黑板 OCR 引擎。识别这张黑板区域中的全部文字和数学内容，"
        "保持原有阅读顺序；数学表达式使用 LaTeX。只输出识别结果，不要解释。"
    ),
    "formula": (
        "你是数学公式 OCR 引擎。把这张黑板区域中的数学对象完整转换为 LaTeX，"
        "保留矩阵、行列式、方程组、分段函数及上下标结构。只输出 LaTeX，不要解释。"
    ),
}


class APIBoardModel:
    """Board recognizer that keeps local spotting and sends region OCR to API."""

    def __init__(self, *, mode: str, max_new_tokens: int, device: str | None):
        from api_base import APIClient, load_api_config

        self._client = APIClient(load_api_config())
        self._max_tokens = int(max_new_tokens)
        self._spotter = None
        if mode in {"spotting", "hybrid"}:
            from ocr_paddle import PaddleOCRVL

            self._spotter = PaddleOCRVL(device=device, max_new_tokens=max_new_tokens)

    def recognize(
        self,
        image: np.ndarray,
        *,
        task: str = "ocr",
        max_new_tokens: int | None = None,
    ) -> str:
        if task == "spotting":
            if self._spotter is None:
                raise RuntimeError("API 后端的 spotting 需要 --mode tiles，或启用本地 Paddle spotting")
            return self._spotter.recognize(
                image,
                task="spotting",
                max_new_tokens=max_new_tokens or self._max_tokens,
            )
        task_name = task if task in _API_PROMPTS else "ocr"
        text, _ = self._client.chat_image(
            _API_PROMPTS[task_name], image, max_tokens=self._max_tokens
        )
        return text

    def unload(self) -> None:
        if self._spotter is not None:
            self._spotter.unload()


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def _images(value: str) -> list[Path]:
    path = Path(value)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    raise FileNotFoundError(f"image or directory not found: {path}")


def _outdir(input_value: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit)
    path = Path(input_value)
    return (path if path.is_dir() else path.parent) / "board_ocr"


def _region_crop(image, region: BoardRegion):
    h, w = image.shape[:2]
    clipped = region.clipped(w, h)
    return image[clipped.y1 : clipped.y2, clipped.x1 : clipped.x2]


def _region_coverage(regions: list[BoardRegion], image_shape) -> float:
    """Approximate how much of the board is covered by spotting groups."""

    height, width = int(image_shape[0]), int(image_shape[1])
    if not regions or width <= 0 or height <= 0:
        return 0.0
    canvas = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        x1, y1, x2, y2 = region.bbox
        cv2.rectangle(canvas, (x1, y1), (x2, y2), 1, -1)
    return float((canvas > 0).mean())


def _make_regions(
    image,
    *,
    mode: str,
    model: Any | None,
    tile_width: int,
    overlap: int,
    include_full: bool,
    spotting_max_new_tokens: int,
    spotting_raw_override: str | None,
    dry_run: bool,
    split_oversized: bool = True,
) -> tuple[list[BoardRegion], str | None]:
    """Return regions and raw spotting text, using tiles as safe fallback."""

    if mode == "whole":
        return (
            make_tiles(
                image.shape,
                tile_width=max(int(image.shape[1]), 256),
                overlap=0,
                include_full=True,
            )[:1],
            None,
        )
    if mode == "tiles" or dry_run:
        return (
            make_tiles(
                image.shape,
                tile_width=tile_width,
                overlap=overlap,
                include_full=include_full,
            ),
            None,
        )

    spotting_raw: str | None = spotting_raw_override
    spotted: list[BoardRegion] = []
    if spotting_raw_override:
        spotted = parse_spotting_regions(spotting_raw_override, image.shape)
    elif model is not None and mode in {"spotting", "hybrid"}:
        try:
            spotting_raw = model.recognize(
                image,
                task="spotting",
                max_new_tokens=spotting_max_new_tokens,
            )
            spotted = parse_spotting_regions(spotting_raw, image.shape)
        except Exception as exc:  # keep the board run alive and expose error
            spotting_raw = f"[spotting error] {type(exc).__name__}: {exc}"

    if spotted:
        spotted = merge_regions(group_nearby_regions(spotted))
        if split_oversized:
            spotted = split_oversized_groups(spotted, image)
        spotted = expand_region_margins(spotted, image.shape)
        # Recursive splitting can leave pieces whose original boxes barely
        # touch, but whose context margins clearly overlap. Rejoin those
        # pieces after expansion so the same derivation is recognized once.
        spotted = merge_regions(
            spotted,
            iou_threshold=0.25,
            containment_threshold=0.55,
        )
        if mode == "spotting":
            return spotted, spotting_raw
        # Hybrid keeps both object-level boxes and a context/fallback path.
        # Spotting often misses faint lower rows of a determinant, so add
        # overlapping board tiles when its boxes cover too little of the board.
        regions = list(spotted)
        coverage = _region_coverage(spotted, image.shape)
        if include_full and coverage < 0.65:
            regions.append(
                make_tiles(
                    image.shape,
                    tile_width=tile_width,
                    overlap=overlap,
                    include_full=True,
                )[0]
            )
        if coverage < 0.65:
            regions.extend(
                make_tiles(
                    image.shape,
                    tile_width=tile_width,
                    overlap=overlap,
                    include_full=False,
                )
            )
        return regions, spotting_raw

    return (
        make_tiles(
            image.shape,
            tile_width=tile_width,
            overlap=overlap,
            include_full=include_full,
        ),
        spotting_raw,
    )


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="whole blackboard OCR")
    ap.add_argument("images", help="one image or a directory of board images")
    ap.add_argument("--outdir", default=None, help="output directory")
    ap.add_argument(
        "--mode",
        choices=["whole", "tiles", "spotting", "hybrid"],
        default="tiles",
        help="region source; tiles is deterministic and needs no model",
    )
    ap.add_argument(
        "--task",
        choices=["auto", "formula", "ocr"],
        default="auto",
        help="recognition task for each large region",
    )
    ap.add_argument(
        "--ocr-backend",
        choices=["local", "api"],
        default="local",
        help="region recognizer: local PaddleOCR-VL or OpenAI-compatible API",
    )
    ap.add_argument("--tile-width", type=int, default=720)
    ap.add_argument("--overlap", type=int, default=160)
    ap.add_argument(
        "--no-full",
        action="store_true",
        help="skip the complete-board context crop and run overlapping tiles only",
    )
    ap.add_argument("--max-regions", type=int, default=0, help="0 means all")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument(
        "--spotting-max-new-tokens",
        type=int,
        default=768,
        help="generation cap for the spotting pass",
    )
    ap.add_argument(
        "--spotting-raw",
        default=None,
        help="reuse a saved spotting output text file and skip the spotting pass",
    )
    ap.add_argument(
        "--no-split-oversized",
        action="store_true",
        help="keep whole-board groups intact instead of splitting them into row bands",
    )
    ap.add_argument("--device", default=None, help="cuda/cpu; passed to PaddleOCRVL")
    ap.add_argument("--dry-run", action="store_true", help="write tile regions without loading a model")
    ap.add_argument(
        "--detect-only",
        action="store_true",
        help="run spotting and write boxes, but skip recognition",
    )
    ap.add_argument("--save-crops", action="store_true")
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    paths = _images(args.images)
    if not paths:
        print(f"[error] no images found under {args.images}")
        return 2
    outdir = _outdir(args.images, args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model: Any | None = None
    if args.dry_run and args.detect_only:
        print("[error] --dry-run and --detect-only are mutually exclusive")
        return 2
    spotting_raw_override: str | None = None
    if args.spotting_raw:
        if len(paths) != 1:
            print("[error] --spotting-raw currently requires exactly one input image")
            return 2
        raw_path = Path(args.spotting_raw)
        if not raw_path.exists():
            print(f"[error] spotting text not found: {raw_path}")
            return 2
        raw_text = raw_path.read_text(encoding="utf-8")
        try:
            raw_payload = json.loads(raw_text)
        except json.JSONDecodeError:
            raw_payload = None
        if isinstance(raw_payload, dict) and isinstance(raw_payload.get("spotting_raw"), str):
            spotting_raw_override = raw_payload["spotting_raw"]
        else:
            spotting_raw_override = raw_text

    need_model = not args.dry_run and not (
        args.detect_only
        and (spotting_raw_override is not None or args.mode in {"whole", "tiles"})
    )
    if need_model:
        if args.ocr_backend == "api":
            model = APIBoardModel(
                mode=args.mode,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
            )
        else:
            from ocr_paddle import PaddleOCRVL

            model = PaddleOCRVL(
                device=args.device,
                max_new_tokens=args.max_new_tokens,
            )

    started = time.time()
    all_ok = True
    try:
        for index, path in enumerate(paths, 1):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                print(f"[{index}/{len(paths)}] {path.name}: cannot read")
                all_ok = False
                continue
            t0 = time.time()
            regions, spotting_raw = _make_regions(
                image,
                mode=args.mode,
                model=model,
                tile_width=args.tile_width,
                overlap=args.overlap,
                include_full=not args.no_full,
                spotting_max_new_tokens=args.spotting_max_new_tokens,
                spotting_raw_override=spotting_raw_override,
                dry_run=args.dry_run,
                split_oversized=not args.no_split_oversized,
            )
            if args.max_regions > 0:
                regions = regions[: args.max_regions]
            overlay = draw_regions(image, regions)
            overlay_path = outdir / f"{path.stem}.regions.png"
            cv2.imwrite(str(overlay_path), overlay)

            rows: list[dict[str, object]] = []
            crop_dir = outdir / f"{path.stem}.crops"
            if args.save_crops:
                crop_dir.mkdir(parents=True, exist_ok=True)
            for region in regions:
                if args.save_crops:
                    cv2.imwrite(
                        str(crop_dir / f"{region.region_id}.png"),
                        _region_crop(image, region),
                    )
                if args.dry_run or args.detect_only:
                    rows.append(region.to_dict())
                else:
                    rows.append(
                        recognize_region(
                            model,
                            image,
                            region,
                            task=args.task,
                            retry=not args.no_retry,
                            verbose=args.verbose,
                        )
                    )

            payload: dict[str, object] = {
                "schema_version": 1,
                "image": str(path),
                "image_size": [int(image.shape[1]), int(image.shape[0])],
                "model": (
                    "OpenAI-compatible API"
                    if args.ocr_backend == "api" and model is not None
                    else "PaddleOCR-VL-1.6" if model is not None else None
                ),
                "ocr_backend": args.ocr_backend,
                "mode": args.mode,
                "task": args.task if not args.dry_run and not args.detect_only else None,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "n_regions": len(rows),
                "regions": rows,
                "overlay": str(overlay_path),
            }
            if spotting_raw is not None:
                payload["spotting_raw"] = spotting_raw
            output = outdir / f"{path.stem}.board_ocr.json"
            output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[{index}/{len(paths)}] {path.name}: {len(rows)} regions, "
                f"{time.time() - t0:.1f}s -> {output}"
            )
    finally:
        if model is not None:
            model.unload()
    print(f"done: {len(paths)} images in {time.time() - started:.1f}s")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


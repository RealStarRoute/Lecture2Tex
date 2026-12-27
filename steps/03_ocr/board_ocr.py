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
from concurrent.futures import Future
import hashlib
import threading
from datetime import datetime, timezone
import copy
import os
import json
from pathlib import Path
import sys
import time
from typing import Any

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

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
    # 2026-10-28：整板逐行转写。formula 提示词把整块板当「一个数学对象」，
    # 结果满屏 \text{}、偶尔带 \documentclass，且 ⑤ 因 latex 字段整块不拆，
    # 一块板只成 1~2 条证据。board 格式逐行输出、行内 $…$，⑤ 能按行对齐。
    "board": (
        "你是课堂板书转写引擎。图片是一块黑板（可能被竖线分成左右两栏：先左栏从上到下，"
        "再右栏从上到下，两栏之间空一行）。\n"
        "要求：\n"
        "1. 逐字转写板上实际写着的全部内容：中文、英文、编号（①②、eg、证、Thm、Prop 等）、"
        "公式，一个不漏；不补写、不改写、不推导、不总结；看不清的字写 [?]。\n"
        "2. 板上的一行输出为一行。普通文字直接写，数学式写成行内 LaTeX：$...$。"
        "不要输出 \\documentclass、Markdown 代码块、标题或任何解释。\n"
        "3. 细小笔画决定含义，逐个核对：lim 上方有横线是上极限 \\varlimsup，下方有横线是"
        "下极限 \\varliminf；集合花括号写 \\{ \\}；上下标、分式的分子分母、求和/极限的"
        "上下限、绝对值竖线、撇号和帽子按板上原样；圈号数字写 ①②③；"
        "形近字母（m/n、u/v、p/q、1/l、c/C）以板上字形为准。"
    ),
}
# 讲话只许帮着「认字」，不许帮着「改数学」：宽松版提示下，带讲话的终稿会把
# 板上的式子往「讲话/常理」上靠（data/1 实测：n=N+2,N+3 → N+1,N+2、
# limsup ≤ liminf+ε 写反、= 写成 ≤），而不带讲话的首轮反而是对的。
# 收紧后 data/1 TER 2.5% → 2.0%（各 2 次），data/2 留出集持平（3.8 / 3.9%）。
_ASR_HINT = (
    "\n\n参考：老师写这块板时说的话（语音识别，可能有同音错字）。它**只能**帮你认出"
    "潦草、模糊的字形（比如分清 ε 和 e、认出一个术语）。下面这些**只看图、不看讲话**："
    "符号的先后顺序、上下标、数字、等号与不等号的方向、lim 横线在上还是在下。"
    "板上写的数学即使看起来与讲话或常理不符，也照板上原样转写，不要替老师改正；"
    "板上没写的内容不要写进输出：\n"
)


class APIBoardModel:
    """Board recognizer that keeps local spotting and sends region OCR to API."""

    def __init__(self, *, mode: str, max_new_tokens: int, device: str | None,
                 upscale: float = 1.0, think: bool = True, model: str | None = None,
                 pass1: bool = False):
        from api_base import APIClient, load_api_config

        cfg = load_api_config()
        if model:
            cfg["model"] = model
        if not think:
            # 两种写法一起给：DeepSeek/GLM 认 thinking.type，Qwen/Kimi 认 enable_thinking；
            # 实测这家网关上各模型都忽略不认识的那个字段。
            cfg["extra_body"] = {**(cfg.get("extra_body") or {}),
                                 "thinking": {"type": "disabled"}, "enable_thinking": False}
        self._client = APIClient(cfg, board_ocr_pass1=pass1)
        self._max_tokens = int(max_new_tokens)
        # 浅拷贝共享同一轮的请求。跨轮、跨任务不共享，保留独立复读。
        self._requests = {}
        self._request_lock = threading.Lock()
        self._upscale = float(upscale)
        #: 本板的语音上下文（逐板由 main 设置；空串=不给）
        self.context = ""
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
        prompt = _API_PROMPTS[task_name]
        if self.context and task_name == "board":
            prompt += _ASR_HINT + self.context
        if task_name == "board" and getattr(self, "_slide", False):
            image = slide_view(image)
        if self._upscale > 1.0:
            # 板页只有 ~990×210（1080p 画面里的一块板），粉笔的细横线、下标
            # 在 JPEG 压缩后只剩 1~2 像素；先放大再编码，模型更容易看清。
            image = cv2.resize(image, None, fx=self._upscale, fy=self._upscale,
                               interpolation=cv2.INTER_CUBIC)
        opts = {"jpeg_quality": self._jpeg_quality} if hasattr(self, "_jpeg_quality") else {}
        def read():
            text, _ = self._client.chat_image(prompt, image, max_tokens=self._max_tokens, **opts)
            return text

        if task_name != "board":
            return read()
        key = (prompt, self._max_tokens, opts.get("jpeg_quality"), image.shape, image.dtype.str,
               hashlib.sha256(np.ascontiguousarray(image)).digest())
        with self._request_lock:
            pending = self._requests.get(key)
            if pending is None:
                self._requests[key] = pending = Future()
                owner = True
            else:
                owner = False
        if not owner:
            return pending.result()
        try:
            text = read()
            reusable = bool(text and text.strip())
        except BaseException as exc:
            with self._request_lock:
                self._requests.pop(key, None)
            pending.set_exception(exc)
            raise
        if not reusable:
            with self._request_lock:
                self._requests.pop(key, None)
        pending.set_result(text)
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


#: 书写窗之后再多取多少秒的讲话（老师常写完再讲解）
SPEECH_PAD_AFTER_S = 30.0
#: 每板语音上下文上限（字）：太长会稀释图像注意力，也拖慢推理
SPEECH_MAX_CHARS = 1200


def slide_view(image):
    """仅当编辑器的标题栏、四边细框和外部灰底同时成立，才送原像素幻灯片。"""
    h, w = image.shape[:2]
    if h < 1000 or not 1.65 < w/h < 2 or image.ndim != 3 or image.shape[2] != 3:
        return image
    b, g, r = cv2.split(image[:h//30, :w*2//3])
    if np.mean((r > 130) & (g < 120) & (b < 100)) < .55:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def edges(a, start, stop):
        # 中部跨越大部分画布的细框，比两边都暗。编辑区之外还有侧栏和状态栏。
        inner = a[a.shape[0]*3//10:a.shape[0]*7//10:3].astype(np.int16)
        peaks = ((inner[:, 1:-1]+7 < inner[:, :-2]) &
                 (inner[:, 1:-1]+7 < inner[:, 2:])).mean(axis=0)
        ix = np.flatnonzero(peaks > .78)+1
        n = a.shape[1]
        return ([i for i in ix if start[0]*n < i < start[1]*n],
                [i for i in ix if stop[0]*n < i < stop[1]*n])

    left, right = edges(gray, (.19, .36), (.76, .94))
    top, bottom = edges(gray.T, (.14, .22), (.80, .93))
    candidates = left, right, top, bottom
    if not all(candidates) or sum(map(len, candidates)) > 5:
        return image
    # 图表竖线或备注栏也可能形成一条候选细框。存在多余线条或备注栏挤压画布时，
    # 必须恰好有一组四边符合 4:3（允许边框取整误差），并核对外侧灰底的一致性。
    strict = any(len(edge) > 1 for edge in candidates) or left[0] >= .34*w or bottom[0] <= .84*h
    if strict:
        from itertools import product
        frames = [(x, x2, y, y2) for x, x2, y, y2 in product(*candidates)
                  if abs((x2-x) - (y2-y)*4/3) <= 2]
        if len(frames) != 1:
            return image
        x, x2, y, y2 = frames[0]
    else:
        x, x2, y, y2 = left[0], right[0], top[0], bottom[0]
    if not 1.30 < (x2-x)/(y2-y) < 1.37:
        return image
    # 允许右上角有小窗。任何一边没有足够的灰底或连续边框就回退原图。
    background = []
    for a, k, direction, lo, hi in ((gray, x, -1, y, y2), (gray, x2, 1, y, y2),
                                     (gray.T, y, -1, x, x2), (gray.T, y2, 1, x, x2)):
        band = a[lo:hi, k+direction*7].astype(np.int16)
        ink = a[lo:hi, k].astype(np.int16)
        border = (band > 180) & (band < 238) & (band-ink > 7)
        if strict:
            background.append(np.median(band))
            border &= (ink > 120) & (np.abs(band-background[-1]) <= 4)
        if np.mean(border) < (.80 if strict else .72):
            return image
    if strict and max(background) - min(background) > 4:
        return image
    # 一律保留所有候选边界内的像素和外围余量。
    return image[min(top)-5:max(bottom)+6, min(left)-5:max(right)+6]


def native_slides(manifest_path):
    """仅识别明确标为课件的整页，缺失清单时沿用粉笔字放大策略。"""
    if not manifest_path or os.getenv("L2T_GPU_ECONOMY") != "1":
        return set()
    try:
        manifest = json.loads(Path(manifest_path).read_text("utf8"))
        return {b["stem"] for b in manifest["boards"] if b.get("mode") == "ppt"}
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        return set()


def _board_speech(asr_path: str, boards_path: str | None) -> dict[str, str]:
    """板名 → 该板书写期间（t_start … t_done+30s）的讲话文本。

    ASR→OCR 方向的互证：板上一个看不清的「上极限」记号，老师嘴上多半
    正好在念「上极限」。只作辨认参考，提示词里明确禁止抄进输出。
    """
    if not boards_path:
        print("[warn] --asr 需要配 --boards-json 才知道每板的时间窗；已忽略")
        return {}
    segs = json.loads(Path(asr_path).read_text(encoding="utf-8")).get("segments", [])
    boards = json.loads(Path(boards_path).read_text(encoding="utf-8")).get("boards", [])
    out: dict[str, str] = {}
    for b in boards:
        stem = Path(str(b.get("image") or "")).stem
        t0 = b.get("t_start")
        t1 = b.get("t_last_change") or b.get("t_done")
        if not stem or t1 is None:
            continue
        if t0 is None:  # 首页可能没有 t_start：取首次截图前 5 分钟
            caps = [c.get("t_done") for c in b.get("captures", []) if c.get("t_done")]
            t0 = (min(caps) if caps else t1) - 300.0
        text = "".join(s.get("text", "") for s in segs
                       if t0 <= float(s.get("start", 0)) <= float(t1) + SPEECH_PAD_AFTER_S
                       and not s.get("suspect"))
        if text:
            out[stem] = text[:SPEECH_MAX_CHARS]
    return out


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
        choices=["auto", "formula", "ocr", "board"],
        default="auto",
        help="recognition task for each large region; board = 逐行转写+行内$…$（仅 API）",
    )
    ap.add_argument("--api-model", default=None,
                    help="API 后端：覆盖 api_config.json 的 model（模型对比用）")
    ap.add_argument("--no-think", action="store_true",
                    help="API 后端：关闭推理模型的思考（快 ~10×；DeepSeek 用 thinking.type=disabled）")
    ap.add_argument("--upscale", type=float, default=1.0,
                    help="API 后端：送图前放大倍数（板页很小，2 通常更准）")
    ap.add_argument("--asr", default=None,
                    help="asr.json：把该板书写期间的讲话作为辨认参考（需 --boards-json，仅 board 任务）")
    ap.add_argument("--boards-json", default=None, help="boards.json（取每板的书写时间窗）")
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
    ap.add_argument("--workers", type=int, default=1,
                    help="API 后端同时识别几张图（本地后端恒为 1）")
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
                upscale=args.upscale,
                think=not args.no_think,
                model=args.api_model,
                # 无语音上下文也可能是终稿，以流水线的首轮专用输出目录为准。
                pass1=outdir.name == "board_ocr_pass1",
            )
        else:
            from ocr_paddle import PaddleOCRVL

            model = PaddleOCRVL(
                device=args.device,
                max_new_tokens=args.max_new_tokens,
            )

    if args.task == "board" and args.ocr_backend != "api":
        print("[warn] board 任务只有 API 提示词；本地后端退回 ocr 任务")
        args.task = "ocr"
    slides = native_slides(args.boards_json) if args.mode == "whole" else set()
    speech = _board_speech(args.asr, args.boards_json) if args.asr else {}

    def quota_error():
        return getattr(base_model._client, "daily_limit", "") if isinstance(base_model, APIBoardModel) else ""

    def process(index: int, path: Path) -> bool:
        if quota_error():
            return False
        image = cv_image_io.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[{index}/{len(paths)}] {path.name}: cannot read")
            return False
        t0 = time.time()
        model = base_model
        if isinstance(model, APIBoardModel):
            # 每张图一份浅拷贝：context 各管各的，HTTP 客户端共用（urllib 每次单独连）
            model = copy.copy(model)
            model.context = speech.get(path.stem, "")
            if path.stem in slides and min(image.shape[:2]) >= 1000:
                # 1080p 整页直接发送原始采样，不做先放大到 4K 再缩到 2048 的两次插值。
                model._slide = True
                model._upscale = 1.0
                model._jpeg_quality = max(95, int(model._client.cfg["jpeg_quality"]))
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
        cv_image_io.imwrite(str(overlay_path), overlay)

        rows: list[dict[str, object]] = []
        crop_dir = outdir / f"{path.stem}.crops"
        if args.save_crops:
            crop_dir.mkdir(parents=True, exist_ok=True)
        for region in regions:
            if args.save_crops:
                cv_image_io.imwrite(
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
                        whole_board_api=args.ocr_backend == "api" and args.mode == "whole",
                    )
                )

        try:
            image_ref = Path(os.path.relpath(path, outdir)).as_posix()
        except ValueError:  # Windows 文件位于不同卷
            image_ref = str(path.absolute())
        payload: dict[str, object] = {
            "schema_version": 1,
            "image": image_ref,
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
            "overlay": overlay_path.name,
        }
        if spotting_raw is not None:
            payload["spotting_raw"] = spotting_raw
        if quota_error():
            return False
        if args.ocr_backend == "api" and not args.dry_run and not args.detect_only:
            for row in rows:
                candidates = row.get("candidates") or []
                if candidates and all(c.get("error") for c in candidates):
                    print(f"{path.name} 区域识别请求全部失败，未写入板书缓存")
                    return False
        output = outdir / f"{path.stem}.board_ocr.json"
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{index}/{len(paths)}] {path.name}: {len(rows)} regions, "
            f"{time.time() - t0:.1f}s -> {output}"
        )
        return True

    # API 后端每张图 4~15s 几乎全在等网关：并发发出去（data/2 24 张串行 152s）。
    # 本地 Paddle 要占 GPU、检测器有状态，保持串行。
    workers = max(1, args.workers) if (
        isinstance(model, APIBoardModel) and model._spotter is None) else 1
    started = time.time()
    all_ok = True
    base_model = model
    # 复读只对当前 OCR 运行有效。部分重跑或切换后端时不能复用旧的额外读数。
    if not args.dry_run and not args.detect_only and outdir.name != "board_ocr_pass1":
        cached = outdir / "math_views.json"
        if cached.exists():
            cached.replace(outdir / "math_views.previous.json")
    try:
        if workers == 1:
            for index, path in enumerate(paths, 1):
                all_ok &= process(index, path)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for ok in pool.map(process, range(1, len(paths) + 1), paths):
                    all_ok &= ok
        if (need_model and args.ocr_backend == "local" and not args.detect_only
                and outdir.name != "board_ocr_pass1"):
            from math_views import reread
            try:
                report = reread(outdir, base_model, args.boards_json)
                if report:
                    print(f"[数学复读] {report['reads']} 次，{report['elapsed_s']} 秒")
            except Exception as exc:
                print(f"[数学复读] 回退至已有 OCR，{type(exc).__name__}")
    finally:
        if model is not None:
            model.unload()
    print(f"done: {len(paths)} images in {time.time() - started:.1f}s")
    if quota_error():
        print(quota_error(), flush=True)
        return 1
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


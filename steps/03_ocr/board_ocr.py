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
import re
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
from board_structure import latex_diagnostics, recognize_region  # noqa: E402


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

# 仅用于清单确认的整页课件。保留逐行、细笔画和语音限制，避免把投影片当成黑板。
_SLIDE_PROMPT = (
    "课件OCR。逐行逐字转写全部中英文、编号(①②③、eg、证、Thm、Prop)、公式。"
    "原行换行；分栏时先左后右，各自从上到下，栏间空一行。看不清写[?]。"
    "文字原样，数学用行内LaTeX $...$。只输出原文，禁补改、推导、总结、解释、"
    "添加标题、代码块或\\documentclass。"
    "逐字核对m/n、u/v、p/q、1/l、c/C、上下标、分子分母、求和及极限上下限、"
    "绝对值、撇号、帽子；集合用\\{ \\}，lim上横线写\\varlimsup，下横线写\\varliminf。"
)
_SLIDE_HINT = (
    "\n\n以下语音识别可能有同音错字，仅助辨模糊字形(如ε和e、术语)。"
    "数字、符号顺序、上下标、等号与不等号方向、lim横线位置只看图。"
    "图中数学即使有错也照抄，不按讲话或常理改正，不添加图外内容：\n"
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
        slide = task_name == "board" and getattr(self, "_slide", False)
        if slide:
            image = slide_request_view(image)
            prompt = _SLIDE_PROMPT
        if self.context and task_name == "board":
            prompt += (_SLIDE_HINT if slide else _ASR_HINT) + self.context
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


def _editor_overflow_view(image):
    """编辑器右上角的课堂小窗及越界贴图可能打断细框。只裁唯一可核实的画布。"""
    from itertools import product

    h, w = image.shape[:2]
    if not 1.65 < w/h < 2:
        return image
    b, g, r = cv2.split(image[:h//30, :w*2//3])
    if np.mean((r > 130) & (g < 120) & (b < 100)) < .55:
        return image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 与普通文本/表格区分：视频窗的左右、底部必须有相连的双像素暗边。
    dark = gray[:round(.34*h)] < 85
    cols = np.flatnonzero(dark[:h//8].all(axis=0))
    if len(cols) < 4 or not .70*w < cols[0] < .83*w:
        return image
    u = int(cols[0])
    rows = np.flatnonzero(dark[:, u:].all(axis=1))
    if len(rows) < 2:
        return image
    v = int(rows[-1])+1
    if not (1.60 < (w-u)/v < 2.1 and dark[:v, u:u+2].all() and dark[:v, -2:].all()
            and dark[v-2:v, u:].all() and gray[:v, u:].std() > 30):
        return image

    def rails(a, lo, hi, direction):
        # 沿边框全段取样，要求外侧相邻两处的灰底均匀，排除平行坐标轴。
        ix = np.arange(round(lo*a.shape[1]), round(hi*a.shape[1]))
        strip = a[a.shape[0]//6:5*a.shape[0]//6:3].astype(np.int16)
        outside, ink = strip[:, ix+direction*7], strip[:, ix]
        edge = ((np.abs(strip[:, ix+direction]-outside) <= 5) & (ink >= 121)
                & (ink+7 < outside) & (outside >= 185) & (outside <= 227))
        return ix[edge.mean(axis=0) > .38]

    candidates = [rails(gray, .19, .36, -1), rails(gray, .76, .94, 1),
                  rails(gray.T, .14, .22, -1), rails(gray.T, .80, .93, 1)]
    if not all(0 < len(c) <= 4 for c in candidates):
        return image
    frames = [(x, r, y, b) for x, r, y, b in product(*candidates) if abs(3*(r-x)-4*(b-y)) <= 6]
    if len(frames) != 1:
        return image
    x, r, y, b = frames[0]
    if not (x < u < r and y < v < b and r+64 <= w):
        return image
    # 至少三边基本完整，第四边允许图片溢出。四边的背景都必须与左侧相符。
    bg = int(np.median(gray[y:b, x-7]))
    if not 188 <= bg <= 226:
        return image
    scores = []
    for a, k, sg, start, end in ((gray, x, -1, y, b), (gray, r, 1, y, b),
                                 (gray.T, y, -1, x, r), (gray.T, b, 1, x, r)):
        out = a[start:end, k+sg*7].astype(np.int16)
        ink = a[start:end, k].astype(np.int16)
        scores.append(((np.abs(out-bg) <= 4) & (ink >= 121) & (ink+7 < out)).mean())
    if min(scores) <= .44 or sorted(scores)[1] <= .80:
        return image
    left, right = x-64, r+64
    # 不在幻灯片边界硬裁。外扩后若仍有非背景笔画，原样送整屏。
    for band in (image[y-12:b+13, left:left+10], image[b+3:b+13, left:right],
                 image[y-12:y-2, left:u-2], image[v+2:b+13, right-10:right]):
        if not band.size or band.min() < bg-8 or band.max() > bg+8:
            return image
    # 备注窗内可能有授课材料。底部足够放备注或出现文字时保留整行，不尝试认字。
    bottom = (b+24)//16*16
    notes = image[b+13:round(.93*h), w//8:9*w//10]
    if b < .91*h or (notes.size and (notes.min() < bg-8 or notes.max() > bg+8)):
        left, right, bottom = 0, w, h
    return image[(y-8)//16*16:bottom, left//16*16:(right+15)//16*16]


def _compact_blank_band(view, paper):
    """OCR only: shorten a uniform full-width gap above a separate footer."""
    h, w = view.shape[:2]
    # Keep the complete footer (including any handwritten annotations), at
    # least 96 px separation, and every non-paper pixel, even a 1-level mark.
    if h < 800:
        return view
    # The corner sample can differ from the uniform body by a compression
    # level. Check the entire proposed band for a single neutral value.
    flat = view.reshape(h, -1)
    tone = flat[:, 0]
    occupied = (flat.min(1) != flat.max(1)) | (tone < 200)
    bands = np.flatnonzero(np.diff(np.r_[False, ~occupied, False])).reshape(-1, 2)
    for start, stop in reversed(bands.tolist()):
        if not (0 < start and .82*h < stop < h and stop-start >= 192
                and np.ptp(tone[start:stop]) == 0 and abs(int(tone[start])-paper[0]) <= 2):
            continue
        # JPEG macroblocks and the 32px vision grid stay aligned. Do not
        # make extreme panoramas which the provider may downsample again.
        cut = (start+63)//32*32
        removed = min(stop-cut-64, h-max(h//2, (w+2)//3))//32*32
        if removed >= 64:
            return np.concatenate((view[:cut], view[cut+removed:]), axis=0)
    return view


def slide_request_view(image):
    """仅裁整页课件的纯色外边。保留 32 像素余量，按视觉网格和 JPEG 块对齐。"""
    view = slide_view(image)
    h, w = view.shape[:2]
    if (view is not image or view.dtype != np.uint8 or view.ndim != 3 or view.shape[2] != 3
            or min(w, h) < 1000 or max(w, h) > 2048):
        return view
    cropped = _editor_overflow_view(image)
    if cropped is not image:
        return cropped
    color = tuple(map(int, view[0, 0]))
    if min(color) < 200 or max(color) != min(color):
        return view
    # 所有被去掉的像素必须逐通道与左上角完全相同，连单像素浅色标记也不裁。
    x, y, width, height = cv2.boundingRect(cv2.bitwise_not(cv2.inRange(view, color, color)))
    if not width or not height:
        return view

    def inset(gap, size):
        return max(0, min(gap - 32, size // 4)) // 32 * 32

    left, right = inset(x, w), inset(w - x - width, w)
    top, bottom = inset(y, h), inset(h - y - height, h)
    if any((left, right, top, bottom)):
        view = view[top:h-bottom, left:w-right]
    return _compact_blank_band(view, color)


def native_slides(manifest_path):
    """仅识别明确标为课件的整页，缺失清单时沿用粉笔字放大策略。"""
    if not manifest_path or os.getenv("L2T_GPU_ECONOMY") != "1":
        return set()
    try:
        manifest = json.loads(Path(manifest_path).read_text("utf8"))
        return {b["stem"] for b in manifest["boards"] if b.get("mode") == "ppt"}
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        return set()


def _classroom_stems(manifest_path) -> set[str]:
    """仅允许清单里唯一的实拍板名。首轮预览和终稿各自核对模式。"""
    if not manifest_path:
        return set()
    found, allowed = set(), set()
    try:
        for row in json.loads(Path(manifest_path).read_bytes())["boards"]:
            stem = Path(row["image"]).stem
            if stem not in found and row["mode"] == "classroom" and row["stem"] == stem:
                allowed.add(stem)
            else:
                allowed.discard(stem)
            found.add(stem)
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return set()
    return allowed


def _plain_green_panel(image) -> bool:
    """仅确认四边完整、无孔洞、像素平滑的暗绿板，不把 [?] 当做空白证据。"""
    h, w = image.shape[:2]
    if h < 180 or w < 480 or not 2*h <= w <= 5*h:
        return False
    y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # 整张图都要检查，不能裁掉边缘的小字。边框以横/竖直线为主。
    if y.max() > 165 or np.minimum(cv2.absdiff(y, cv2.blur(y, (5, 1))),
                                  cv2.absdiff(y, cv2.blur(y, (1, 5)))).max() > 20:
        return False
    b, g, r = cv2.split(image.astype(np.int16))
    green = ((g-r >= 9) & (g-b >= 1) & (g <= 74)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(green, connectivity=8)
    if n < 2:
        return False
    i = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
    x, top, width, height, area = map(int, stats[i])
    if (width < .90*w or height < .65*h or area < .93*width*height
            or min(x, top, w-x-width, h-top-height) < 2):
        return False
    mask = (labels == i).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:  # 白粉笔、破损或色斑留下的内孔，即使只有一个像素也保留。
        return False
    hull = cv2.convexHull(contours[0])
    if area < .96*cv2.contourArea(hull):
        return False
    panel = cv2.fillConvexPoly(np.zeros_like(mask), hull, 1)
    dist = cv2.distanceTransform(panel, cv2.DIST_L2, 5)
    core = dist >= 9
    # 在原始采样上取最大值，单个笔画不能被大面积空白稀释。凸包覆盖边缘凹陷。
    if (not core.any() or np.any(g[dist >= 3] > 74)
            or cv2.absdiff(image, cv2.medianBlur(image, 11))[dist >= 6].max() > 9
            or cv2.morphologyEx(y, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))[core].max() > 10
            or cv2.absdiff(y, cv2.blur(y, (31, 31)))[dist >= 16].max(initial=0) > 5):
        return False
    return True


def _unreadable_whole(rows, size) -> bool:
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return False
    row = rows[0]
    # 原图直接给出 [?]，或原图空串、增强后仍只有 [?]。错误和有分歧的候选均重读。
    choices = row.get("candidates")
    if choices not in ([{"task": "board", "variant": "original", "text": "[?]"}],
                       [{"task": "board", "variant": "original", "text": ""},
                        {"task": "board", "variant": "enhanced", "text": "[?]"}]):
        return False
    return (row.get("text") == "[?]" and not row.get("latex") and not row.get("needs_review")
            and row.get("bbox") == [0, 0, *size] and row.get("attempts") == len(choices))


def _verified_empty(first: Path, image) -> str | None:
    """旧缓存没有首轮指纹时不复用，同名临时路径也不能证明两轮看过同一张图。"""
    try:
        doc = json.loads(first.read_bytes())
        size = [image.shape[1], image.shape[0]]
        if (doc.get("mode") == "whole" and doc.get("task") == "board"
                and doc.get("ocr_backend") == "api" and doc.get("image_size") == size
                and doc.get("n_regions") == 1 and _unreadable_whole(doc.get("regions"), size)
                and doc.get("classroom_bgr_sha256") == hashlib.sha256(image).hexdigest()
                and _plain_green_panel(image)):
            return doc["classroom_bgr_sha256"]
    except (OSError, ValueError, TypeError, AttributeError, cv2.error):
        pass
    return None


def _strip_speech_echo(rows, speech, first, image):
    """Remove a copied ASR paragraph only for corroborated equation slides.

    Preserve the raw API response in candidates, and all speech in ASR.
    Never use a local similarity threshold on partial text.
    """
    if len(rows) != 1 or len(speech) < 150:
        return
    row = rows[0]
    raw = row.get("text") or ""
    prefix, sep, tail = raw.partition("\n\n")
    if (not sep or "\n" in prefix or prefix.count("？") < 2 or prefix.count("。") < 5
            or len(re.findall(r"[\u4e00-\u9fff]", prefix)) < 150
            or row.get("needs_review") or row.get("latex") or row.get("attempts") != 1
            or not row.get("candidates") or row["candidates"][0].get("text") != raw):
        return
    ref = "".join(speech.split())
    text = re.sub(r"\$([a-zA-Z])_([1-9])\$",
                  lambda m: m[1] + "零一二三四五六七八九"[int(m[2])], "".join(prefix.split()))
    text = re.sub(r"\$([a-zA-Z])\\log\$", r"\1log", text)
    if text != ref:
        # Allow exactly one omitted spoken Chinese character. No added text.
        i = next((j for j, (a, b) in enumerate(zip(text, ref)) if a != b), len(text))
        if len(ref) != len(text)+1 or not "\u4e00" <= ref[i] <= "\u9fff" or ref[i+1:] != text[i:]:
            return
    try:
        doc = json.loads(first.read_bytes())
        if (doc["mode"] != "whole" or doc["task"] != "board" or doc["ocr_backend"] != "api"
                or len(doc["regions"]) != 1 or doc["regions"][0]["needs_review"]
                or doc["slide_bgr_sha256"] != hashlib.sha256(image).hexdigest()):
            return
        prior = "".join(doc["regions"][0]["text"].split())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return
    prior = prior.removesuffix("课堂教学视频受知识产权保护,未经北京大学授权,不得翻录转载,违者追究法律责任!")
    compact = "".join(tail.split())
    if not all(re.fullmatch(r"(?:\$[^$\u4e00-\u9fff]+\$)+", s) for s in (prior, compact)):
        return
    # Require a complete, distinctive formula fragment in both passes.
    fractions = re.findall(r"\\frac\{[^{}]{6,}\}\{[^{}]+\}", compact)
    if not any(f in prior for f in fractions):
        return
    diag = latex_diagnostics(tail)
    if diag["balanced"] and not diag["truncated"] and not diag["repetition"]:
        row.update(text=tail, diagnostics=diag, asr_echo_removed=True)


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


def _parallel_order(paths, outdir):
    """Schedule slow pages early. Timing is a hint only, never a reason to skip a page."""
    def estimate(path):
        try:
            if outdir.name == "board_ocr_pass1":
                return path.stat().st_size
            if outdir.name == "board_ocr":
                data = json.loads((outdir.parent/"board_ocr_pass1"/f"{path.stem}.board_ocr.json").read_bytes())
                value = data.get("recognition_seconds") if isinstance(data, dict) else None
                if type(value) in (float, int) and 0 < value <= 3600:
                    return value
        except (OSError, ValueError, RecursionError):
            pass
        return 0
    return sorted(paths, key=estimate, reverse=True)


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
    classroom = (_classroom_stems(args.boards_json)
                 if args.mode == "whole" and args.ocr_backend == "api" and args.task == "board"
                 and not args.dry_run and not args.detect_only else set())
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
        blank = None
        if path.stem in classroom and outdir.name == "board_ocr" and not args.save_crops:
            first = outdir.parent / "board_ocr_pass1" / f"{path.stem}.board_ocr.json"
            blank = _verified_empty(first, image)
            if blank:
                print(f"{path.name}: 首轮 [?]，同图本地验证空绿板，保留原图与空记录")
                regions = []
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
        if path.stem in slides and isinstance(model, APIBoardModel) and payload["task"] == "board":
            if outdir.name == "board_ocr_pass1" and not model.context:
                payload["slide_bgr_sha256"] = hashlib.sha256(image).hexdigest()
            elif outdir.name == "board_ocr" and model.context:
                first = outdir.parent / "board_ocr_pass1" / f"{path.stem}.board_ocr.json"
                _strip_speech_echo(rows, model.context, first, image)
        if blank:
            payload.update(model=None, local_verification="empty_green_panel_v1",
                           classroom_bgr_sha256=blank)
        elif (path.stem in classroom and outdir.name == "board_ocr_pass1"
              and _unreadable_whole(rows, payload["image_size"])):
            payload["classroom_bgr_sha256"] = hashlib.sha256(image).hexdigest()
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
        if outdir.name == "board_ocr_pass1" and isinstance(model, APIBoardModel):
            payload["recognition_seconds"] = round(time.time()-t0, 3)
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

            if args.mode == "whole" and args.task == "board" and len(paths) > workers:
                paths = _parallel_order(paths, outdir)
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


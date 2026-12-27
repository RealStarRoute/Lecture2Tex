r"""io.py — L2: normalize ASR / board-level / line-level OCR into a common model.

The upstream schemas are still moving, so field names go through aliases.  The
two supported OCR shapes are:

* new: ``boards.json`` + ``board_ocr/<stem>.board_ocr.json``
* old: ``ocr.json`` + ``lines.json``

A missing timestamp stays ``None``; it is never turned into 0.0.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

# 视觉模型对空白/遮挡板的说明，不是板书；不能进 fuse（data/3 曾把
# “图片中未识别到任何板书内容”变成章节标题）。
_OCR_META = re.compile(
    r"(?:图片中|画面中).{0,12}(?:没有|未识别|未检测|无法)|"
    r"无法进行板书|无法看到板书|被大面积遮挡")

ASR_LIST_KEYS = ("segments", "items", "sentences", "utterances", "results",
                 "result", "words", "transcription", "data")
ASR_TEXT_KEYS = ("text", "sentence", "transcript", "content", "utterance")
ASR_START_KEYS = ("start", "start_time", "t_start", "begin", "from")
ASR_END_KEYS = ("end", "end_time", "t_end", "stop", "to")
OCR_TEXT_KEYS = ("latex", "ocr_text", "text", "content", "sentence")
OCR_TIME_KEYS = ("t_picked", "t_first", "t_done", "t", "time", "timestamp",
                 "t_last", "t_start")
OCR_BBOX_KEYS = ("bbox_native", "bbox", "box", "rect")
OCR_BOARD_KEYS = ("board", "board_id", "panel", "board_image", "image")
_SENT_END = tuple("。！？!?；;…")


class InputError(RuntimeError):
    pass


def _first(d: dict, keys: Iterable[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _as_float(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _bbox(v: Any) -> list[float] | None:
    if not isinstance(v, (list, tuple)) or len(v) < 4:
        return None
    try:
        return [float(x) for x in v[:4]]
    except (TypeError, ValueError):
        return None


def _iter_dict_lists(obj: Any, path: str = "") -> Iterator[tuple[str, list]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                yield p, v
            else:
                yield from _iter_dict_lists(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_dict_lists(v, f"{path}[{i}]")


def _find_asr_segments(doc: Any) -> tuple[list[dict], str]:
    if isinstance(doc, list):
        return [x for x in doc if isinstance(x, dict)], ""
    if not isinstance(doc, dict):
        raise InputError("ASR JSON top level is neither object nor list")
    for key in ASR_LIST_KEYS:
        cur: Any = doc
        for part in key.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                break
        if isinstance(cur, list) and any(isinstance(x, dict) for x in cur):
            return [x for x in cur if isinstance(x, dict)], key
    for path, arr in _iter_dict_lists(doc):
        if not arr:
            continue
        sample = arr[0]
        has_text = any(k in sample for k in ASR_TEXT_KEYS)
        has_time = any(k in sample for k in ASR_START_KEYS + ASR_END_KEYS)
        if has_text and has_time:
            return [x for x in arr if isinstance(x, dict)], path
    raise InputError("no ASR segment list with text + start/end found")


def _join_texts(texts: list[str]) -> str:
    out = ""
    for raw in texts:
        t = raw.strip()
        if not t:
            continue
        if out and re.search(r"[A-Za-z0-9]$", out) and re.match(r"[A-Za-z0-9]", t):
            out += " "
        out += t
    return out


@dataclass
class AsrItem:
    idx: int
    start: float
    end: float
    text: str
    path: str = ""
    match_text: str | None = None

    def to_dict(self) -> dict:
        return {"id": f"a{self.idx:05d}", "start": round(self.start, 3),
                "end": round(self.end, 3), "text": self.text, "path": self.path,
                "match_text": self.match_text}


@dataclass
class AsrUnit:
    id: str
    start: float
    end: float
    text: str
    item_ids: list[int]
    # 词库纠正后的文本，只用于匹配（同 OcrLine.match_text）
    match_text: str | None = None

    def to_dict(self) -> dict:
        return {"id": self.id, "start": round(self.start, 3),
                "end": round(self.end, 3), "text": self.text,
                "item_ids": self.item_ids, "match_text": self.match_text}


@dataclass
class OcrLine:
    key: str
    text: str
    latex: str | None
    t: float | None
    t_source: str
    board: str | None
    board_key: str | None
    bbox: list[float] | None
    kind: str | None
    needs_review: bool
    raw_path: str
    # 词库纠正后的文本，**只用于对齐匹配**、不改产物：公式块输出仍取 OCR
    # 原文（「公式保持原文」是互证的原则），但匹配必须用纠正形——否则 OCR
    # 的 `Couchy` / ASR 的「客系列」永远对不上真值 `Cauchy`，真实课上多数行
    # 只能停在 board_only（2026-10-18 实测 13/23）。
    match_text: str | None = None

    teaching: dict = field(default_factory=dict)

    @property
    def is_formula(self) -> bool:
        # ``text`` 里可能只是混排（例如「例1 设 f(x)=x^2+1」），不能仅凭
        # 出现 ``^`` / ``=`` 就判成纯公式——那会把中文整段塞进数学模式。
        return bool(self.latex) or self.kind == "formula"

    def to_dict(self) -> dict:
        return {"key": self.key, "text": self.text, "latex": self.latex,
                "t": None if self.t is None else round(self.t, 3),
                "t_source": self.t_source, "board": self.board,
                "board_key": self.board_key, "bbox": self.bbox,
                "kind": self.kind, "needs_review": self.needs_review,
                "is_formula": self.is_formula, "raw_path": self.raw_path,
                "match_text": self.match_text}


@dataclass
class BoardInfo:
    key: str
    image: str
    t_start: float | None
    t_done: float | None
    lines: list[OcrLine] = field(default_factory=list)
    raw_path: str = ""
    #: 物理面板号（boards.json 的 board_id）：同一面板的先后页才可能「带过来」旧内容
    panel: str | None = None
    #: 去重归并后的多时段列表 [[t0, t1], ...]；空时退回单一 [t_start, t_done]
    time_spans: list[tuple[float, float]] = field(default_factory=list)

    mode: str | None = None

    def to_dict(self) -> dict:
        d = {"key": self.key, "image": self.image, "mode": self.mode,
             "t_start": self.t_start, "t_done": self.t_done,
             "n_lines": len(self.lines), "raw_path": self.raw_path}
        if self.time_spans:
            d["time_spans"] = [[round(a, 3), round(b, 3)] for a, b in self.time_spans]
        return d


@dataclass
class Section:
    id: int
    title: str
    t_start: float
    t_end: float
    lines: list[OcrLine]
    boards: list[str]
    unknown_time: bool = False
    backtrack: float = 2.0
    time_spans: list[tuple[float, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {"id": self.id, "title": self.title,
             "t_start": round(self.t_start, 3),
             "t_end": round(self.t_end, 3), "boards": self.boards,
             "unknown_time": self.unknown_time,
             "backtrack": self.backtrack, "n_lines": len(self.lines)}
        if self.time_spans:
            d["time_spans"] = [[round(a, 3), round(b, 3)] for a, b in self.time_spans]
        return d


@dataclass
class InputBundle:
    workdir: Path
    duration: float
    asr_items: list[AsrItem]
    asr_units: list[AsrUnit]
    asr_granularity: str
    boards: list[BoardInfo]
    lines: list[OcrLine]
    sections: list[Section]
    source_paths: dict[str, str]
    raw_asr: Any
    raw_ocr: Any
    warnings: list[dict] = field(default_factory=list)
    asr_list_path: str = ""


def _warn(warnings: list[dict], code: str, detail: str, **extra: Any) -> None:
    w = {"level": "warn", "code": code, "detail": detail}
    w.update(extra)
    warnings.append(w)


def _make_unit(items: list[AsrItem]) -> AsrUnit:
    return AsrUnit(id="", start=items[0].start, end=items[-1].end,
                   text=_join_texts([x.text for x in items]),
                   item_ids=[x.idx for x in items])


def normalize_asr(doc: Any) -> tuple[list[AsrItem], list[AsrUnit], str, float,
                                     list[dict], str]:
    warnings: list[dict] = []
    segs, list_path = _find_asr_segments(doc)
    # 可疑段（② 标的 suspect：复读机 / 静音幻觉）不进证据单元——它们能把
    # 整篇笔记变成乱码（实测 data/1 的"双射,双射,双射…"与片头广告）。
    # asr.json 里内容仍然保留（不丢数据），这里只是不喂下游，并从审计可见。
    def _looks_suspect(seg: dict) -> bool:
        """可疑判据（与 02_asr 的 suspect_reason 同口径）。

        有 `suspect` 字段就直接用；旧 asr.json 没这个字段时按置信度兜底判——
        片头静音上编出来的「感谢观看/准备/谢谢大家」是 2~5 字、lp<-0.7、
        compression_ratio 只有 0.43~0.57；真实讲课短句 cr 都 ≥0.78，
        所以三个条件同时成立才判可疑，不会误伤「你就说/然后呢」这类。
        """
        # 片头字幕与引流语不能作为教师强调某个词的证据。
        compact = re.sub(r"[\s，。！!、]", "", str(seg.get("text") or ""))
        if (_as_float(seg.get("start")) or 0) < 120 and re.fullmatch(
                r"字幕志愿者[\w·]{1,16}|谢谢观看|请不吝点赞订阅转发打赏支持.{1,24}", compact):
            return True
        if seg.get("suspect"):
            return True
        if "avg_logprob" not in seg or "compression_ratio" not in seg:
            return False
        text = "".join(ch for ch in str(seg.get("text") or "") if ch.strip())
        try:
            lp = float(seg["avg_logprob"])
            cr = float(seg["compression_ratio"])
        except (TypeError, ValueError):
            return False
        return len(text) <= 6 and lp < -0.7 and cr < 0.7

    suspicious = [(i, seg) for i, seg in enumerate(segs) if _looks_suspect(seg)]
    if suspicious:
        _warn(warnings, "asr_suspect_dropped",
              f"剔除 {len(suspicious)} 个可疑转写段（复读/静音幻觉），例："
              + "；".join(f"[{sec.get('start', 0):.0f}s]{sec.get('suspect')} "
                          f"{str(sec.get('text', ''))[:18]!r}"
                          for _, sec in suspicious[:3]))
    segs = [seg for i, seg in enumerate(segs) if not _looks_suspect(seg)]
    rows: list[list[Any]] = []
    for i, seg in enumerate(segs):
        rows.append([i, _as_float(_first(seg, ASR_START_KEYS)),
                     _as_float(_first(seg, ASR_END_KEYS)),
                     str(_first(seg, ASR_TEXT_KEYS) or "").strip(),
                     f"{list_path}[{i}]" if list_path else f"[{i}]"])
    for j, row in enumerate(rows):
        if row[2] is None:
            nxt = next((r[1] for r in rows[j + 1:] if r[1] is not None), None)
            s = row[1]
            row[2] = nxt if nxt is not None and (s is None or nxt > s) else (
                s + 2.0 if s is not None else None)
            if row[2] is None:
                _warn(warnings, "asr_missing_end", f"{row[4]} has no usable end")
    rows = [r for r in rows if r[2] is not None]
    rows.sort(key=lambda r: (r[2], r[0]))
    items: list[AsrItem] = []
    prev_end = 0.0
    for _, s, e, text, path in rows:
        if s is None:
            s = prev_end
        if s > e:
            _warn(warnings, "asr_start_after_end", f"{path} start>end, swapped", path=path)
            s, e = e, s
        s = max(0.0, s)
        if not text:
            _warn(warnings, "asr_empty_text", f"{path} empty, skipped", path=path)
            continue
        if s + 1e-9 < prev_end:
            _warn(warnings, "asr_overlap", f"{path} overlaps previous segment", path=path)
        items.append(AsrItem(len(items) + 1, s, e, text, path))
        prev_end = max(prev_end, e)
    if not items:
        raise InputError("ASR has no non-empty usable segments")
    avg_dur = sum(x.end - x.start for x in items) / len(items)
    avg_chars = sum(len(x.text) for x in items) / len(items)
    punct = sum(x.text.rstrip().endswith(_SENT_END) for x in items) / len(items)
    granularity = "fragment" if (avg_dur < 3.0 or avg_chars < 8 or punct < 0.25) else "sentence"
    units: list[AsrUnit] = []
    if granularity == "sentence":
        for it in items:
            units.append(AsrUnit(f"u{len(units)+1:04d}", it.start, it.end, it.text, [it.idx]))
    else:
        cur: list[AsrItem] = []
        for it in items:
            if cur:
                gap = it.start - cur[-1].end
                span = it.end - cur[0].start
                chars = sum(len(x.text) for x in cur)
                if gap > 1.5 or span >= 15.0 or chars >= 60 or len(cur) >= 12:
                    units.append(_make_unit(cur))
                    cur = []
            cur.append(it)
            if it.text.rstrip().endswith(_SENT_END) and len(it.text.strip()) >= 6:
                units.append(_make_unit(cur))
                cur = []
        if cur:
            units.append(_make_unit(cur))
    for i, u in enumerate(units, 1):
        u.id = f"u{i:04d}"
    duration = _as_float(doc.get("duration") if isinstance(doc, dict) else None)
    if duration is None or duration <= 0:
        duration = max(x.end for x in items)
    return items, units, granularity, float(duration), warnings, list_path


def _ocr_time(d: dict) -> tuple[float | None, str]:
    for k in OCR_TIME_KEYS:
        if k in d and d[k] is not None:
            v = _as_float(d[k])
            if v is not None:
                return v, k
    return None, ""


def _ocr_text(d: dict) -> tuple[str, str | None]:
    latex = d.get("latex")
    if isinstance(latex, str) and latex.strip():
        return latex.strip(), latex.strip()
    for k in OCR_TEXT_KEYS:
        v = d.get(k)
        if isinstance(v, str) and v.strip():
            return v.strip(), None
    return "", None


def _dedupe_tile_regions(regions: list[dict]) -> list[dict]:
    r"""tile 兜底区域去重（与 06_json_to_tex._dedupe_tiles 同一条规则）。

    board_ocr 的 hybrid 模式产出 spotting（语义分组主结果）和 tile（整板/宽条
    兜底框）两类区域；不去重的话同一内容会以两种质量进 fuse 两遍（实测
    b00e00_s00：2 个 spotting + 1 个 572 字符的整板 tile）。规则：tile 被
    spotting 的联合 bbox 盖住 ≥85% 就丢（1/8 尺度掩码算，避免矩形两两相加
    高估重叠）；spotted 一律保留。
    """
    if not regions:
        return regions
    def _bbox4(r: dict) -> list[float] | None:
        v = _first(r, OCR_BBOX_KEYS)
        if not isinstance(v, (list, tuple)) or len(v) < 4:
            return None
        try:
            x1, y1, x2, y2 = (float(v[0]), float(v[1]), float(v[2]), float(v[3]))
        except (TypeError, ValueError):
            return None
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]

    spotted, tiles, rest = [], [], []
    for r in regions:
        if not isinstance(r, dict):
            continue
        box = _bbox4(r)
        if "spotting" in str(r.get("source", "")):
            spotted.append((r, box))
        elif box is not None and "spotting" not in str(r.get("source", "")):
            tiles.append((r, box))
        else:
            rest.append(r)
    if not spotted or not tiles:
        return [r for r, _ in spotted] + [r for r, _ in tiles] + rest
    boxes = [b for _, b in spotted if b] + [b for _, b in tiles]
    if not boxes:
        return [r for r, _ in spotted] + [r for r, _ in tiles] + rest
    scale = 8
    W = int(max(b[2] for b in boxes)) // scale + 1
    H = int(max(b[3] for b in boxes)) // scale + 1
    mask = bytearray(W * H)
    for _, b in spotted:
        if not b:
            continue
        for yy in range(int(b[1]) // scale, int(b[3]) // scale + 1):
            row = yy * W
            for xx in range(int(b[0]) // scale, int(b[2]) // scale + 1):
                mask[row + xx] = 1
    keep = [r for r, _ in spotted]
    for r, b in tiles:
        cells = [(xx, yy)
                 for yy in range(int(b[1]) // scale, int(b[3]) // scale + 1)
                 for xx in range(int(b[0]) // scale, int(b[2]) // scale + 1)]
        cov = (sum(mask[yy * W + xx] for xx, yy in cells) / len(cells)) if cells else 0.0
        if cov < 0.85:
            keep.append(r)
    return keep + rest
_TEXT_CMD_RE = re.compile(r"\\text\{([^{}]*)\}")
_MATH_HINT_RE = re.compile(r"\\(?:frac|sum|prod|int|lim|sqrt|left|right|leq|geq|"
                           r"forall|exists|to|rightarrow|infty|cdots|ldots|"
                           r"alpha|beta|gamma|delta|epsilon|lambda|mu|sigma|"
                           r"partial|nabla|in|subset|cup|cap)|[\^_=<>]")


def _plainify_ocr(s: str) -> str:
    # PaddleOCR-VL sometimes wraps text in \(...\) / \text{...}.  Keep the
    # words and symbols, drop the wrappers, so tokenization sees Chinese.
    s = _TEXT_CMD_RE.sub(r"\1", s)
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\[", "").replace("\\]", "")
    s = s.replace("\\left", "").replace("\\right", "")
    return re.sub(r"\s+", " ", s).strip()


def _looks_like_formula(line: str) -> bool:
    if not line or re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", line):
        return False
    return bool(_MATH_HINT_RE.search(line))


def _split_ocr_region(text: str, latex: str | None,
                      kind: str | None) -> list[tuple[str, str | None, str | None]]:
    # A LaTeX block may contain matrices/environments: never split it.
    if latex or "\n" not in text:
        return [(text, latex, kind)]
    rows = [x.strip() for x in text.splitlines() if x.strip()]
    if len(rows) <= 1:
        return [(text.strip(), None, kind)]
    out: list[tuple[str, str | None, str | None]] = []
    for row in rows:
        if _looks_like_formula(row):
            out.append((row, row, "formula"))
        else:
            out.append((_plainify_ocr(row), None, kind if kind != "formula" else "text"))
    return out


def _is_whole_board_region(region: dict, doc: dict) -> bool:
    box = _bbox(_first(region, OCR_BBOX_KEYS))
    size = doc.get("image_size") if isinstance(doc, dict) else None
    if not box or not isinstance(size, (tuple, list)) or len(size) != 2:
        return False
    w, h = map(_as_float, size)
    return bool(w and h and box[2]-box[0] >= .9*w and box[3]-box[1] >= .9*h)


def _split_whole_board(text: str) -> list[str]:
    """仅在顶层空行、显式换行或独立公式边界分段，环境内部原样保留。"""
    if r"\begin{document}" in text and r"\end{document}" in text:
        text = text.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    parts, buf = [], []
    depth = 0
    def flush():
        value = "\n".join(buf).strip()
        if value:
            parts.append(value)
        buf.clear()
    for line in text.splitlines():
        s = line.strip()
        if depth == 0 and (not s or s.startswith((r"\begin{", r"\[", "$$"))):
            flush()
        if not s and not depth:
            continue
        depth += len(re.findall(r"\\begin(?=\{)|\\\[|\\\(|(?<!\\)\{", s))
        depth -= len(re.findall(r"\\end(?=\{)|\\\]|\\\)|(?<!\\)\}", s))
        if s.count("$$") % 2:
            depth += -1 if depth else 1
        if depth < 0:
            return [text.strip()]
        if not depth and s.endswith("\\\\"):
            buf.append(line.rstrip()[:-2])
            flush()
        else:
            buf.append(line)
            if not depth and (s.endswith((r"\]", "$$")) or re.search(r"\\end\{[^}]+\}$", s)):
                flush()
    if depth:
        return [text.strip()]
    flush()
    return parts


def _region_lines(doc: Any, board: BoardInfo, board_t: float | None,
                  t_source: str, prefix: str) -> list[OcrLine]:
    regions = (doc.get("regions") or doc.get("lines") or []) if isinstance(doc, dict) else (
        doc if isinstance(doc, list) else [])
    regions = [r for r in regions if isinstance(r, dict)]
    regions = _dedupe_tile_regions(regions)
    out: list[OcrLine] = []
    n = 0
    for i, r in enumerate(regions):
        if not isinstance(r, dict):
            continue
        text, latex = _ocr_text(r)
        if not text:
            continue
        if len(text) < 120 and _OCR_META.search(text):
            continue
        # 与 03 collect_board_ocr 保持一致，短题干和 x=? 也有教学含义。
        compact = re.sub(r"\\(?:text|mathrm)\b|[\s\\$\[\]【】()（）{}<>?？,，。.;；:：]", "", text)
        if not compact or (len(text) <= 12 and re.search(r"\[\s*[?？]\s*\]", text)):
            continue
        if board.mode == "classroom" and _is_whole_board_region(r, doc) and latex:
            chunks = [(part, part, r.get("kind")) for part in _split_whole_board(text)]
        else:
            chunks = _split_ocr_region(text, latex, r.get("kind"))
        for line_text, line_latex, line_kind in chunks:
            if not line_text.strip():
                continue
            n += 1
            out.append(OcrLine(
                key=f"{prefix}{n:03d}", text=line_text.strip(), latex=line_latex,
                t=board_t, t_source=t_source, board=board.image,
                board_key=board.key, bbox=_bbox(_first(r, OCR_BBOX_KEYS)),
                kind=line_kind, needs_review=bool(r.get("needs_review")),
                raw_path=f"{board.raw_path}:regions[{i}]"))
    if any(x.bbox for x in out):
        out.sort(key=lambda x: ((x.bbox or [0, 1e12])[1], (x.bbox or [1e12, 0])[0]))
    return out


def _find_board_ocr_file(workdir: Path, image: str,
                         board_ocr_dir: Path | None) -> Path | None:
    image = image.replace("\\", "/")
    stem = Path(image).stem
    cands: list[Path] = []
    if board_ocr_dir is not None:
        cands += [board_ocr_dir / f"{stem}.board_ocr.json",
                  board_ocr_dir / f"{image}.json", board_ocr_dir / f"{stem}.json"]
    cands += [workdir / "board_ocr" / f"{stem}.board_ocr.json",
              workdir / f"{stem}.board_ocr.json"]
    return next((p for p in cands if p.exists()), None)


def _load_boards(workdir: Path, boards_doc: Any, board_ocr_dir: Path | None,
                 warnings: list[dict]) -> tuple[list[BoardInfo], list[OcrLine], list[Any]]:
    raw = boards_doc.get("boards") if isinstance(boards_doc, dict) else boards_doc
    if not isinstance(raw, list):
        raise InputError("boards.json has no boards list")
    boards: list[BoardInfo] = []
    lines: list[OcrLine] = []
    # 保留原始板序。某板 OCR 缺失时，后续证据和 --apply 的派生文件不能错配到前一板。
    docs = [None] * len(raw)
    for bi, b in enumerate(raw):
        if not isinstance(b, dict):
            continue
        image = str(b.get("image") or b.get("file") or b.get("name") or f"board_{bi+1}.png")
        t_done = _as_float(b.get("t_done"))
        t_start = _as_float(b.get("t_start"))
        t_src = "board.t_done" if t_done is not None else ""
        if t_done is None:
            for key, src in (("t_picked", "board.t_picked"), ("t_last", "board.t_last"),
                             ("t", "board.t"), ("time", "board.time")):
                if b.get(key) is not None:
                    t_done = _as_float(b.get(key))
                    t_src = src if t_done is not None else ""
                    if t_done is not None:
                        break
        raw_spans = b.get("time_spans")
        spans: list[tuple[float, float]] = []
        if isinstance(raw_spans, list):
            for sp in raw_spans:
                if isinstance(sp, (list, tuple)) and len(sp) >= 2:
                    a, c = _as_float(sp[0]), _as_float(sp[1])
                    if a is not None and c is not None and c >= a:
                        spans.append((a, c))
        board = BoardInfo(f"B{bi+1:03d}", image, t_start, t_done,
                          raw_path=str(workdir / "boards.json"),
                          panel=None if b.get("board_id") is None else str(b.get("board_id")),
                          time_spans=spans, mode=b.get("mode"))
        oc = _find_board_ocr_file(workdir, image, board_ocr_dir)
        if oc is None:
            _warn(warnings, "board_ocr_missing", f"board {image} has no OCR result", board=image)
        else:
            try:
                docs[bi] = doc = json.loads(oc.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                _warn(warnings, "board_ocr_unreadable", f"{oc}: {exc}", board=image)
                doc = {}
            board.raw_path = str(oc)
            board.lines = _region_lines(doc, board, t_done, t_src, f"{board.key}L")
            lines.extend(board.lines)
        if (not board.lines and b.get("cause") == "mixed_delta"
                and re.fullmatch(r"boards/delta_[0-9]+[.]png", image)
                and (workdir / image).is_file()):
            # 图形可能完全没有文字。保留图片定位锚点，禁止把占位当成 OCR 内容。
            anchor = OcrLine(f"{board.key}L000", "", None, t_done, t_src, image,
                             board.key, None, "image_anchor", True, board.raw_path)
            board.lines.append(anchor)
            lines.append(anchor)
        if t_done is None:
            _warn(warnings, "board_time_unknown", f"board {image} has no t_done", board=image)
        boards.append(board)
    boards.sort(key=lambda x: (x.t_done is None, x.t_done or 0.0, x.key))
    return boards, lines, docs


_FP_DROP = re.compile(r"\\(?:text|mathrm|textbf)\b|[\s$\\{}，。,.、：:；;（）()]")
#: 两行「是同一行」的相似度门槛（同一行在两页上各识别一次，OCR 会有小出入）
CARRY_SIMILARITY = 0.85
#: 太短的行（「证：」「eg①」）不判重复——不同页上本来就会各写一次
CARRY_MIN_CHARS = 6


def _fingerprint(text: str) -> str:
    return _FP_DROP.sub("", text or "")


def _drop_carried_lines(boards: list[BoardInfo]) -> list[OcrLine]:
    r"""去掉「部分擦除续页」从上一页原样带过来的行，返回被去掉的行。

    01 采集把「擦掉右半板、左半板留着继续写」记成同一面板的新一页，新页图
    自然也包含没擦的左半板。逐行 OCR（03 的 board 任务）后，这些行在两页里
    各出现一次 —— 实测 data/1 面板 1 的「Prop Cauchy 列必为有界数列」与整段
    证明在 1#1、1#2 两页重复，讲义里就会讲两遍。

    规则：同一面板（``panel``）按 t_done 先后，后页里与先页某行相似度
    ≥ CARRY_SIMILARITY 的行视为带过来的，丢掉；**先出现的那份保留**，它的
    时间也正是老师实际写下它的时间。boards 需已按时间排序。
    """
    from difflib import SequenceMatcher

    # 每个历史指纹只建一次索引。固定旧行为第二参数，保持 SequenceMatcher 的方向。
    seen: dict[tuple[str | None, str], dict[str, SequenceMatcher]] = {}
    dropped: list[OcrLine] = []
    for b in boards:
        if b.panel is None:
            continue
        prior = seen.setdefault((b.mode, b.panel), {})
        kept: list[OcrLine] = []
        page = []
        for ln in b.lines:
            fp = _fingerprint(ln.text)
            page.append(fp)
            dup = False
            if len(fp) >= CARRY_MIN_CHARS and ln.teaching.get("writing") != "new":
                if fp in prior:
                    dup = True
                else:
                    for matcher in prior.values():
                        matcher.set_seq1(fp)
                        # 长度、字符频次都是实际匹配率的上界，只有两者都达标才做完整比对。
                        if (matcher.real_quick_ratio() >= CARRY_SIMILARITY
                                and matcher.quick_ratio() >= CARRY_SIMILARITY
                                and matcher.ratio() >= CARRY_SIMILARITY):
                            dup = True
                            break
            (dropped if dup else kept).append(ln)
        # 同一页内仍允许重复，续页还要参考已丢弃的近似匹配和标为新写的行。
        for fp in page:
            if fp not in prior:
                prior[fp] = SequenceMatcher(None, "", fp, autojunk=False)
        b.lines = kept
    return dropped


def _load_line_ocr(workdir: Path, ocr_doc: Any,
                   lines_doc: Any | None) -> tuple[list[BoardInfo], list[OcrLine]]:
    rows = ocr_doc.get("lines") if isinstance(ocr_doc, dict) else ocr_doc
    if not isinstance(rows, list):
        raise InputError("ocr.json has no lines list")
    geom: dict[Any, dict] = {}
    if isinstance(lines_doc, dict) and isinstance(lines_doc.get("lines"), list):
        geom = {r.get("id"): r for r in lines_doc["lines"] if isinstance(r, dict)}
    elif isinstance(lines_doc, list):
        geom = {r.get("id"): r for r in lines_doc if isinstance(r, dict)}
    board_times: dict[str, float] = {}
    if isinstance(ocr_doc, dict) and isinstance(ocr_doc.get("boards"), list):
        for b in ocr_doc["boards"]:
            if isinstance(b, dict):
                name = str(b.get("image") or b.get("name") or b.get("id") or "")
                tv = _as_float(_first(b, ("t_done", "t", "time")))
                if name and tv is not None:
                    board_times[name] = tv
    out: list[OcrLine] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or r.get("keep") is False:
            continue
        text, latex = _ocr_text(r)
        if not text:
            continue
        g = geom.get(r.get("id"), {})
        t, src = _ocr_time(r)
        if t is None:
            t, src = _ocr_time(g)
        board = _first(r, OCR_BOARD_KEYS) or _first(g, OCR_BOARD_KEYS)
        board = str(board) if board is not None else None
        if t is None and board in board_times:
            t, src = board_times[board], "board.t"
        out.append(OcrLine(
            key=f"L{r.get('id', i+1)}", text=text, latex=latex, t=t,
            t_source=src, board=board, board_key=board,
            bbox=_bbox(_first(r, OCR_BBOX_KEYS)) or _bbox(_first(g, OCR_BBOX_KEYS)),
            kind=r.get("kind"), needs_review=bool(r.get("needs_review")),
            raw_path=f"ocr.json:lines[{i}]"))
    if not out:
        raise InputError("OCR has no non-empty lines")
    out.sort(key=lambda x: (x.t is None, x.t or 0.0, x.key))
    boards: list[BoardInfo] = []
    seen: dict[str, BoardInfo] = {}
    for ln in out:
        bkey = ln.board or "ALL"
        if bkey not in seen:
            seen[bkey] = BoardInfo(bkey, bkey, None, None, raw_path=str(workdir / "ocr.json"))
            boards.append(seen[bkey])
        seen[bkey].lines.append(ln)
        ln.board_key = bkey
    return boards, out


def _looks_like_title(text: str) -> bool:
    s = text.strip()
    if not s or len(s) > 40:
        return False
    # 「例1 设 f(x)=…」这类标题本身带公式，不能因为出现 = 就否掉。
    if re.match(r"^(例\s*\d|例题|练习|证明|小结|第[一二三四五六七八九十\d]+[节章讲])", s):
        return True
    if re.search(r"[=<>]|\\[A-Za-z]+|\$", s):
        return False
    if s.endswith(("：", ":")):
        return True
    return bool(re.search(r"(定义|定理|性质|例题|小结|引理|推论|第[一二三四五六七八九十\d]+[节章讲])", s))


def _plain_title(text: str, limit: int = 22) -> str:
    r"""从一行 OCR 内容里挤出一个能读的标题（去 LaTeX、去序号、截断）。

    真实课没有「Lecture 8 / Cauchy 准则」这种板首标题时，节标题退化成首行
    内容也比「第N节」有用得多（2026-10-18：data/1 十节全是占位标题，笔记
    读起来像没有小节名）。
    """
    s = text or ""
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    # 环境整段去掉（`\begin{array}{l}` 这种留着会冒出 "array l" 噪声）
    s = re.sub(r"\\(?:begin|end)\{[A-Za-z*]+\}(?:\{[^{}]*\})*", " ", s)
    s = re.sub(r"\\[A-Za-z]+\*?", " ", s)
    s = re.sub(r"[\[\]\(\)\{\}$\\^_&~|]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ，,。.;；:：、")
    s = re.sub(r"^[①②③④⑤⑥⑦⑧⑨⑩0-9.、\s]+", "", s)
    if len(s) > limit:
        s = s[:limit].rstrip() + "…"
    return s


def _section_title(lines: list[OcrLine], idx: int) -> str:
    for ln in lines:
        if _looks_like_title(ln.text):
            return ln.text.strip().rstrip("：:")
    # 没有标题行：退化成首行内容（板内按 (y,x) 排序，首行就是最上面那条）
    for ln in lines:
        plain = _plain_title(ln.text)
        if len(plain) >= 4:
            return plain
    return f"第{idx}节"


def _section_from_lines(lines: list[OcrLine], idx: int, duration: float) -> Section:
    ts = [x.t for x in lines if x.t is not None]
    t0 = min(ts) if ts else duration
    t1 = (max(ts) if ts else duration) + 5.0
    return Section(idx, _section_title(lines, idx), t0, max(t0, min(t1, duration)),
                   list(lines), sorted({x.board for x in lines if x.board}), not ts,
                   backtrack=60.0)


def group_sections(boards: list[BoardInfo], lines: list[OcrLine], duration: float,
                   lookahead: float = 5.0) -> list[Section]:
    sections: list[Section] = []
    if (boards and any(b.lines for b in boards)
            and any(b.t_done is not None or b.t_start is not None for b in boards)):
        bs = sorted(boards, key=lambda b: (b.t_done is None, b.t_done or 0.0, b.key))
        for i, b in enumerate(bs):
            if not b.lines:
                continue
            prev = next((x.t_done for x in reversed(bs[:i]) if x.t_done is not None), None)
            if b.t_done is None:
                t0 = t1 = duration
                unknown = True
                sec_spans: list[tuple[float, float]] = []
            else:
                # t_start is when writing began on this panel; using the
                # previous board's t_done truncates long-lived panels badly.
                t0 = b.t_start if b.t_start is not None else (
                    prev if prev is not None else 0.0)
                t1 = max(t0, min(b.t_done + lookahead, duration))
                unknown = False
                if b.time_spans:
                    sec_spans = [(float(a), float(max(a, min(c + lookahead, duration))))
                                 for a, c in b.time_spans]
                else:
                    sec_spans = [(float(t0), float(t1))]
            sections.append(Section(len(sections)+1, _section_title(b.lines, len(sections)+1),
                                    float(t0), float(t1), list(b.lines), [b.image], unknown,
                                    time_spans=sec_spans))
        return sections
    ordered = sorted(lines, key=lambda x: (x.t is None, x.t or 0.0, x.key))
    cur: list[OcrLine] = []
    for ln in ordered:
        if cur:
            prev_t = next((x.t for x in reversed(cur) if x.t is not None), None)
            gap = (ln.t - prev_t) if (ln.t is not None and prev_t is not None) else 0.0
            if gap > 90.0 or (_looks_like_title(ln.text) and len(cur) >= 2):
                sections.append(_section_from_lines(cur, len(sections)+1, duration))
                cur = []
        cur.append(ln)
    if cur:
        sections.append(_section_from_lines(cur, len(sections)+1, duration))
    return sections


def _audio_sections(units: list[AsrUnit], duration: float,
                    max_len: float = 480.0, gap: float = 8.0) -> list[Section]:
    """无板书（口授课/考试课）时按纯语音切节。

    ⑥ 逐节写稿，一节给一稿；2 小时的语音不能挤成一节（超长会截断），
    也不能 15 秒一节（稿子碎）。按句间自然停顿 >``gap`` 秒处切，切不动
    时长度到 ``max_len`` 的 1.25 倍硬切。
    """
    sections: list[Section] = []
    cur: list[AsrUnit] = []
    cur_len = 0.0
    for u in units:
        if cur:
            gap_len = u.start - cur[-1].end
            if (cur_len >= max_len and gap_len > 1.0) or cur_len >= max_len * 1.25:
                sections.append(_audio_section(sections, cur, duration))
                cur, cur_len = [], 0.0
            elif gap_len > gap and cur_len > max_len * 0.35:
                sections.append(_audio_section(sections, cur, duration))
                cur, cur_len = [], 0.0
        cur.append(u)
        cur_len = u.end - cur[0].start
    if cur:
        sections.append(_audio_section(sections, cur, duration))
    return sections


def _audio_section(existing: list[Section], units: list[AsrUnit],
                   duration: float) -> Section:
    """纯语音节：标题带时间范围，让 ⑥ 的逐节写稿有上下文。"""
    t0, t1 = float(units[0].start), float(units[-1].end)
    idx = len(existing) + 1
    mm0, mm1 = int(t0 // 60), int(t1 // 60)
    return Section(
        id=idx, title=f"第 {idx} 部分（{mm0:02d}:{int(t0) % 60:02d}–{mm1:02d}:{int(t1) % 60:02d}）",
        t_start=round(t0, 3), t_end=round(min(t1, duration), 3),
        lines=[], boards=[], unknown_time=False, backtrack=0.0,
    )


def load_inputs(workdir: str | Path, asr_path: str | Path | None = None,
                ocr_path: str | Path | None = None,
                board_ocr_dir: str | Path | None = None,
                lines_path: str | Path | None = None,
                lookahead: float = 5.0,
                allow_audio_only: bool = False) -> InputBundle:
    wd = Path(workdir)
    if not wd.is_dir():
        raise InputError(f"workdir not found: {wd}")
    ap = Path(asr_path) if asr_path else wd / "asr.json"
    if not ap.exists():
        raise InputError(f"ASR not found: {ap}")
    raw_asr = json.loads(ap.read_text(encoding="utf-8"))
    items, units, gran, duration, warnings, list_path = normalize_asr(raw_asr)
    boards: list[BoardInfo] = []
    lines: list[OcrLine] = []
    raw_ocr: dict = {"boards": [], "board_ocr": []}
    source_paths = {"asr": str(ap)}
    op = Path(ocr_path) if ocr_path else wd / "ocr.json"
    bp = wd / "boards.json"
    bod = Path(board_ocr_dir) if board_ocr_dir else wd / "board_ocr"
    # ⚠️ 时代判定必须 boards.json 优先（2026-10-17 集成实测）：03 的汇总器
    # collect_board_ocr.py 也会在工作目录写 ocr.json（板级聚合，行里没有
    # latex 字段）——若按「ocr.json 存在就走行级路径」分发，板级目录会被
    # 劫持进 _load_line_ocr：全部区域被判成 prose、LaTeX 被转义打烂
    # （实测 169 个 $ 不配对）。boards.json 是板级时代的标志文件，行级
    # 目录（data/4~6）没有它，先查它语义正确。
    if bp.exists():
        raw_ocr = json.loads(bp.read_text(encoding="utf-8"))
        source_paths["boards"] = str(bp)
        boards, lines, board_docs = _load_boards(wd, raw_ocr, bod, warnings)
        raw_ocr = {"boards": raw_ocr["boards"] if isinstance(raw_ocr, dict) else raw_ocr,
                   "board_ocr": board_docs}
        from teaching import annotate
        annotate(wd, boards, raw_ocr["boards"], units)
        carried = _drop_carried_lines(boards)
        if carried:
            gone = {id(x) for x in carried}
            lines = [x for x in lines if id(x) not in gone]
            _warn(warnings, "ocr_carried_lines_dropped",
                  f"去掉 {len(carried)} 行部分擦除续页带过来的重复板书（保留首次出现）",
                  count=len(carried), keys=[x.key for x in carried])
    elif op.exists():
        raw_ocr = json.loads(op.read_text(encoding="utf-8"))
        source_paths["ocr"] = str(op)
        lp = Path(lines_path) if lines_path else wd / "lines.json"
        lines_doc = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else None
        boards, lines = _load_line_ocr(wd, raw_ocr, lines_doc)
    elif bod.is_dir():
        for f in sorted(bod.glob("*.board_ocr.json")):
            b = BoardInfo(f"B{len(boards)+1:03d}",
                          f.name.replace(".board_ocr.json", ".png"), None, None, raw_path=str(f))
            try:
                doc = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                _warn(warnings, "board_ocr_unreadable", f"{f}: {exc}", board=b.image)
                doc = {}
            b.lines = _region_lines(doc, b, None, "", f"{b.key}L")
            _warn(warnings, "board_time_unknown", f"board {b.image} has no boards.json", board=b.image)
            boards.append(b)
            lines.extend(b.lines)
        source_paths["board_ocr"] = str(bod)
        raw_ocr = {"boards": [], "board_ocr": []}
    else:
        if not allow_audio_only:
            raise InputError(f"OCR input not found: {op} / {bp} / {bod}")
    if not lines:
        if not (allow_audio_only and units):
            raise InputError("no OCR lines loaded")
        # 无板书（口授课/考试课）：整份讲义只有语音，按纯语音切节。
        _warn(warnings, "audio_only_lecture",
              "无板书输入，按纯音频切节生成讲义", count=len(units))
        sections = _audio_sections(units, duration)
    else:
        sections = group_sections(boards, lines, duration, lookahead=lookahead)
    if not sections:
        raise InputError("no sections produced")
    bundle = InputBundle(wd, duration, items, units, gran, boards, lines, sections,
                         source_paths, raw_asr, raw_ocr, warnings, list_path)
    unknown = [x for x in lines if x.t is None]
    if unknown:
        _warn(bundle.warnings, "ocr_time_unknown",
              f"{len(unknown)} OCR lines have no timestamp", count=len(unknown))
    for b in boards:
        if not b.lines:
            _warn(bundle.warnings, "board_without_lines", f"board {b.image} has no OCR lines",
                  board=b.image)
    return bundle


def inspect(bundle: InputBundle) -> dict:
    return {
        "workdir": str(bundle.workdir),
        "source": bundle.source_paths,
        "asr": {"list_path": bundle.asr_list_path, "granularity": bundle.asr_granularity,
                "n_items": len(bundle.asr_items), "n_units": len(bundle.asr_units),
                "first_items": [x.to_dict() for x in bundle.asr_items[:5]],
                "first_units": [x.to_dict() for x in bundle.asr_units[:3]]},
        "ocr": {"n_boards": len(bundle.boards), "n_lines": len(bundle.lines),
                "boards": [b.to_dict() for b in bundle.boards[:10]]},
        "sections": [s.to_dict() for s in bundle.sections[:10]],
        "warnings": bundle.warnings,
    }

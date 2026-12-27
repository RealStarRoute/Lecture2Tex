"""混合课逐行证据。只标记可观测的变化，不推断旧字属于哪一讲。"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
from figure_clock import INK_STRONG, OCC_ON, ScanClockCache


def spans(board):
    if board.time_spans:
        return board.time_spans
    if board.t_start is not None and board.t_done is not None:
        return [(board.t_start, board.t_done)]
    return []


def surrounding_slide(slides, start, end):
    left = max(((b, key) for a, b, key in slides if b <= start), default=None)
    right = min(((a, key) for a, b, key in slides if a >= end), default=None)
    if left and right and left[1] == right[1] and max(start-left[0], right[0]-end) <= 30:
        return left[1]
    return None


def observe(cache, rect, box, interval):
    """同一镜头、同一文字框，首尾各两次清晰观测。遮挡不计为空白。"""
    if cache is None or not rect or not box:
        return {}
    grid = cache.map_picture_to_grid(rect, box)
    if not grid:
        return {}
    x, y, X, Y = grid
    # 整板 OCR 无法将少量新笔画归给具体文字。
    if (X-x)*(Y-y)*16 > (rect[2]-rect[0])*(rect[3]-rect[1])*0.55:
        return {}
    a, b = interval
    i, j = np.searchsorted(cache.t, [a-1e-5, b+1e-5])
    if j-i < 4 or np.diff(cache.t[i:j]).max() > 3:
        return {}
    ink = cache.ink[i:j, y:Y, x:X]
    vis = cache.occ[i:j, y:Y, x:X] < OCC_ON
    final = ((ink[-2:] >= INK_STRONG) & vis[-2:]).all(axis=0)
    if final.sum() < 3:
        return {}
    added = final & ((ink[:2] <= 1) & vis[:2]).all(axis=0)
    initial = ((ink[:2] >= INK_STRONG) & vis[:2]).all(axis=0)
    if (initial & final).sum() >= .85 * final.sum() and added.sum() < 3:
        return {"writing": "present_at_start"}
    if added.sum() < 3 or added.sum() < .60 * final.sum():
        return {}
    # 大量原笔迹同步消失可能是推拉黑板、镜头移动或擦写。
    if (initial & ~final).sum() > max(2, .25 * final.sum()):
        return {}
    hits = ((ink[:, added] >= INK_STRONG) & vis[:, added]).mean(axis=1) >= .7
    first = int(np.flatnonzero(hits[:-1] & hits[1:])[0])
    return {"writing": "new", "visible_at": float(cache.t[i+first]),
            "added_cells": int(added.sum())}


def role(line, units, interval, info):
    start, end = interval
    at = info.get("visible_at")
    word = re.sub(r"\s+", "", line.text)
    word = re.sub(r"^\\(?:text|mathrm)\{([^{}]+)\}$", r"\1", word)
    term = bool(re.fullmatch(r"[\w·-]{1,20}", word))
    for u in units:
        if u.end < start-3 or u.start > end+3:
            continue
        if at is not None and (u.end < at-12 or u.start > at+12):
            continue
        spoken = re.sub(r"\s+", "", u.text)
        if len(word) == 1 and term and re.search(
                r"(?:写作|写成|这个字是|这个字读|念作|读作|这个字叫)" + re.escape(word), spoken):
            info.update(role="spelling", asr_id=u.id)
            return
        if len(word) < 2 or word.casefold() not in spoken.casefold():
            continue
        info.setdefault("asr_id", u.id)
        if (at is not None and not line.needs_review and u.end-u.start <= 20 and
                re.search(r"重点|很重要|一定要记住|特别注意", spoken)
                and not re.search(r"不.{0,4}(重要|重点|记住)|不用|无需|不考", spoken)):
            info.update(role="emphasis_candidate", asr_id=u.id)
            return
    if term and "asr_id" in info:
        info["role"] = "spelling"
    elif at is not None:
        info["role"] = "supplement"
    elif "asr_id" in info:
        info["role"] = "referenced"


def annotate(workdir, boards, raw, units):
    slides = [(a, b, p.image) for p in boards if p.mode == "ppt" for a, b in spans(p)]
    mixed = (bool(slides) and any(p.mode == "classroom" for p in boards)) or any(
        isinstance(r, dict) and r.get("cause") == "mixed_delta" for r in raw)
    if not mixed:
        return
    cache = None
    scan_checked = False
    meta = {r.get("image"): r for r in raw if isinstance(r, dict)}
    for board in boards:
        if board.mode not in ("ppt", "classroom"):
            continue
        row = meta.get(board.image, {})
        picked = row.get("t_picked")
        intervals = spans(board)
        interval = next(((a,b) for a,b in intervals if picked is not None and a <= picked <= b),
                        intervals[0] if len(intervals) == 1 and picked is None else None)
        boxes = Counter(tuple(line.bbox or ()) for line in board.lines)
        for line in board.lines:
            info = line.teaching = {"mode": board.mode}
            if board.mode == "ppt":
                continue
            info.update(writing="unknown", role="unverified")
            if not interval:
                continue
            slide = row.get("slide") or surrounding_slide(slides, *interval)
            if slide:
                info["slide"] = slide
            if row.get("cause") == "mixed_delta":
                # 局部框可能包含周边旧字，不能把框内每个字符断言为新增。
                info.update(writing="local_change", evidence="mixed_delta",
                            visible_at=picked, change_window=row.get("change_window"))
                if row.get("inset_motion"):
                    info["inset_motion"] = row["inset_motion"]
            elif line.bbox and row.get("rect") and boxes[tuple(line.bbox)] == 1:
                # 只有可单独定位的板书行需要观察笔画。纯课件和整板共享框不解压扫描矩阵。
                if not scan_checked:
                    cache = ScanClockCache.from_workdir(Path(workdir), mode="classroom")
                    scan_checked = True
                info.update(observe(cache, row.get("rect"), line.bbox, interval))
            role(line, units, interval, info)
            if info.get("evidence") == "mixed_delta":
                refine_role(line, units, interval, info)


def refine_role(line, units, interval, info):
    """语音只为局部书写提供用途线索，不生成或替换公式。"""
    a,b = interval
    nearby = [u for u in units if u.end >= a-12 and u.start <= b+4 and u.end-u.start<=30]
    text = re.sub(r"\s+", "", "".join(u.text for u in nearby))
    tokens = re.findall(r"[一-鿿]{2,12}", line.text)
    related = [s for s in tokens if s in text]
    math = bool(re.search(r"[=≠∈^_]|\\(?:in|frac|neq)\b", line.text))
    info["check_image"] = bool(line.needs_review or not related and "asr_id" not in info)
    if info["role"] == "emphasis_candidate":
        return
    if related and any(text.count(s) >= 3 for s in related) and re.search(
            r"核心|关键|要有|务必|重要|一定要", text) and not re.search(r"不.{0,3}重要", text):
        info.update(role="emphasis_candidate", reason="repeated_term_and_instruction")
    elif math and re.search(r"证明|推导|通过定义|根据定义|由定义|假设.{1,60}假设", text):
        info.update(role="derivation", reason="proof_language")
    elif re.search(r"是不是|是否|请问|大家想|对不对", text) and math:
        info.update(role="question", reason="spoken_question")
    elif related and not math:
        info["role"] = "spelling"
    if info.get("reason"):
        info["context_units"] = [u.id for u in nearby]


def attach_reference_crops(sections, bundle):
    """Keep the actual chalk marks when local OCR has no direct speech corroboration."""
    existing = {b.get("image") for s in sections for b in s["blocks"] if b.get("kind")=="figure"}
    count = 0
    for section in sections:
        result = []
        for block in section["blocks"]:
            result.append(block)
            image = block.get("board")
            hints = list((block.get("teaching") or {}).values())
            if not image or not hints or not all(h.get("check_image") for h in hints):
                continue
            if not re.fullmatch(r"boards/delta_[0-9]+[.]png", image) or not (bundle.workdir / image).is_file():
                continue
            if block.get("kind") == "speech" or any(str(k).startswith("asr:") for k in block.get("sources", [])):
                continue
            block["reference_only"] = True
            if image in existing:
                continue
            existing.add(image)
            count += 1
            roles = {h.get("role") for h in hints}
            caption = ("课堂提问" if "question" in roles else
                       "补充推导" if "derivation" in roles else "补充板书")
            src = "figure:" + Path(image).stem
            result.append(dict(kind="figure", image=image, board=image, text=caption,
                               t=block.get("t"), t_span=block.get("t_span"),
                               time_quality=block.get("time_quality"), src=src, sources=[src]))
        section["blocks"] = result
        if any(b.get("reference_only") for b in result) and not any(
                b.get("kind") not in ("speech", "figure") and not b.get("reference_only") for b in result):
            section["title"] = next((b["text"] for b in result if b.get("kind") == "figure"), "补充板书")
    return count

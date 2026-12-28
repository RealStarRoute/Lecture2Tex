"""Find evidence for potentially omitted explanations. Never rewrite lecture material."""
from __future__ import annotations

import math
import re
from collections import defaultdict
from itertools import combinations


# Deliberately exclude generic words such as 变化, 分布, 系统, 体积 and 温度.
# Match longest first so that a single compound cannot supply both concepts.
_ALIASES = {
    "统计分布": ("占据分布", "布居分布", "粒子数分布", "占据数", "布居数"),
    "能级": ("能量本征值", "能量级", "能谱"),
    "态密度": ("状态密度", "能态密度"),
    "内能": ("内部能量",),
    "热容": ("热容量",),
    "比热容": ("比热",),
    "热传导": ("导热",),
    "热辐射": ("辐射传热",),
    "热对流": ("对流传热",),
    "热导率": ("导热系数", "导热率"),
    "角动量": ("动量矩",),
    "向心加速度": ("法向加速度",),
    "切向加速度": ("切线加速度",),
    "电势差": ("电压", "电位差"),
    "电势能": ("电位能",),
    "磁通量": ("磁通",),
    "感应电动势": ("感生电动势",),
}
_NAMES = {
    alias: name for name, aliases in _ALIASES.items() for alias in (name, *aliases)
}
for _word in (
    "热平衡 熵变 熵增 自由能 混合熵 化学势 热力学第一定律 "
    "热力学第二定律 可逆过程 不可逆过程 微观状态 宏观状态 配分函数 声子 简谐振子 "
    "波函数 波矢 色散关系 群速度 相速度 干涉条纹 衍射光栅 圆偏振 线偏振 "
    "转动惯量 角速度 力矩 动能 势能 动量守恒 机械能 波长 折射率 电场强度 磁感应强度 "
    "电流密度 磁场强度 介电常数 电容 电感 电阻 洛伦兹力 霍尔效应 电磁感应"
).split():
    _NAMES[_word] = _word
_TERM = re.compile("|".join(sorted(_NAMES, key=len, reverse=True)))
_EXPLAIN = re.compile(r"变[化为成]|改变|导致|增[大加]|减[少小]|决定|对应|取决于|守恒|正比|反比|等于|产生|推导|表示")
_MARK = re.compile(r"\\(?:tsmarkcopy|tstamp)\{(\d+):([0-5]\d)(?::([0-5]\d))?\}")


def _terms(text):
    return {_NAMES[word] for word in _TERM.findall(re.sub(r"\s+", "", text))}


def _timed_notes(tex):
    # Untagged equations, headings and follow-up text stay with the preceding anchor.
    stamp = None
    for line, text in enumerate(tex.splitlines(), 1):
        text = re.split(r"(?<!\\)%", text, maxsplit=1)[0]
        pos = 0
        for mark in _MARK.finditer(text):
            if text[pos:mark.start()].strip():
                yield stamp, line, text[pos:mark.start()]
            stamp = 0
            for part in mark.groups():
                if part is not None:
                    stamp = 60 * stamp + int(part)
            pos = mark.end()
        if text[pos:].strip():
            yield stamp, line, text[pos:]


def _speech(fuse):
    seen = set()
    for section in fuse.get("sections", []):
        for block in section.get("blocks", []):
            if block.get("kind") != "speech":
                continue
            src, t = block.get("src"), block.get("t")
            if not src or src in seen or not isinstance(t, (float, int)) or not math.isfinite(t):
                continue
            seen.add(src)
            text = block.get("text") or ""
            span = block.get("t_span")
            end = span[-1] if isinstance(span, (list, tuple)) and span else t
            if not isinstance(end, (float, int)) or not math.isfinite(end) or end < t:
                end = t
            yield t, end, section.get("id"), src, text, _terms(text)


def find_asr_coverage_gaps(fuse: dict, notes_tex: str) -> list[dict]:
    """Return local ASR evidence for review, never a verdict or generated prose.

    Require two technical concepts each repeated in independent utterances over
    at least three speech units, with an explanatory relation. Suppress partial
    coverage and use the entire text if no nearby anchor is available.
    after_line is a one-based navigation hint only (None without an earlier mark).
    """
    if not notes_tex.strip():
        return []
    speech = sorted(_speech(fuse), key=lambda row: row[0])
    notes = list(_timed_notes(notes_tex))
    gaps = []
    for i, first in enumerate(speech):
        if not first[5]:
            continue
        hits = defaultdict(list)
        for j in range(i, min(i + 9, len(speech))):
            row = speech[j]
            if row[0] - first[0] > 40 or (j > i and row[0] - speech[j-1][1] > 12):
                break
            for term in row[5]:
                hits[term].append(j)
            repeated = sorted(k for k, v in hits.items() if len(v) >= 2)
            for a, b in combinations(repeated, 2):
                ids = sorted(set(hits[a] + hits[b]))
                if ids[0] != i or ids[-1] != j or len(ids) < 3:
                    continue
                if not any(_EXPLAIN.search(speech[k][4]) for k in ids):
                    continue
                if any(g["t_span"][1] >= first[0] for g in gaps):
                    continue
                local = [item for item in notes if item[0] is not None
                         and first[0] - 100 <= item[0] <= row[1] + 100]
                body = " ".join(text for _, _, text in local or notes)
                absent = sorted(set(repeated) - _terms(body))
                if a not in absent or b not in absent:
                    continue
                # Some writers give only the occupation / energy differential.
                if {"统计分布", "能级"} & {a, b} and re.search(
                        r"\\sum[^。]{0,90}?(?:\\(?:var)?epsilon|ε)[_ ]", body):
                    continue
                earlier = [(t, line) for t, line, _ in notes if t is not None and t <= first[0]]
                gaps.append({
                    "section_id": first[2], "terms": absent,
                    "t_span": [first[0], row[1]],
                    "sources": [z[3] for z in speech[i:j+1]],
                    "evidence": [z[4] for z in speech[i:j+1]],
                    "after_line": max(earlier)[1] if earlier else None,
                })
    return gaps

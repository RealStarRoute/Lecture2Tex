#!/usr/bin/env python3
"""tex_clean.py —— ⑥ 写稿与公式补录的确定性清洗模块（从 json_to_tex.py 拆分）。

职责：
1. 剥离板书强调下划线（``strip_emphasis_underlines``）与检测空白下划线占位（``has_blank_underline``）；
2. 过滤 OCR 噪声碎片、残缺表格行、黑板量词速记半句与无上下文杂碎（``is_meaningful_formula``）。
"""
from __future__ import annotations

import re

MAX_BACKFILL_PER_SECTION = 3

_STRONG_RELATION_RE = re.compile(
    r"(?:=|<|>|\\neq|\\ne|\\equiv|\\approx|\\le|\\leq|\\ge|\\geq|"
    r"\\iff|\\Rightarrow|\\Leftarrow|\\mapsto|\\xrightarrow|\\begin\{)"
)
_LEADING_DANGLING_OP_RE = re.compile(
    r"^(?:[=+\-]|\\(?:sim|approx|times|cdot|pm|mp|in|notin|subset|subseteq|to|rightarrow)\b)"
)
_QUANTIFIER_RE = re.compile(r"\\(?:exists|forall)\b")
_EQ_PREDICATE_RE = re.compile(
    r"(?:=|<|>|\\neq|\\ne|\\equiv|\\le|\\leq|\\ge|\\geq|\\iff|\\Rightarrow)"
)
_FRAC_ARG = r"(?:[^{}]|\{[^{}]*\})*"
_FRAC_REL = r"(?:=|\\neq|\\ne|\\to|\\rightarrow|\\xrightarrow|\\mapsto|\\longmapsto|\\iff)"
_FRAC_DIVIDER_OCR_RE = re.compile(
    rf"\\(?:d|t)?frac\{{{_FRAC_ARG}{_FRAC_REL}{_FRAC_ARG}\}}"
    rf"|\\(?:d|t)?frac\{{{_FRAC_ARG}\}}\{{{_FRAC_ARG}{_FRAC_REL}{_FRAC_ARG}\}}"
)
_UNDERLINE_CMD_RE = re.compile(r"\\(?:underline|uline|uuline|uwave|underbar)\s*\{")
_BLANK_UNDERLINE_INNER_RE = re.compile(
    r"^(?:\s|\\(?:hspace\*?\{[^{}]*\}|quad|qquad|enspace|thinspace|,|;|!|\s|phantom\{[^{}]*\}))*$"
)
_KEEP_UNDERLINE_INNER = frozenset({r"\lim", r"\int"})


def extract_brace_arg(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """从 ``text[open_brace_idx] == '{'`` 读取配平花括号参数，返回 ``(inner, close_idx)``。"""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    i = open_brace_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1:i], i
        i += 1
    return None


def has_blank_underline(text: str) -> bool:
    """判断文本是否包含空白下划线占位（如 ``\\underline{\\hspace{2cm}}``），多为 OCR 残片。"""
    s = str(text or "")
    for m in _UNDERLINE_CMD_RE.finditer(s):
        res = extract_brace_arg(s, m.end() - 1)
        if res is not None and _BLANK_UNDERLINE_INNER_RE.fullmatch(res[0].strip()):
            return True
    return False


def strip_emphasis_underlines(text: str) -> str:
    """去掉板书强调性下划线（``\\underline{X}`` → ``X``），保留 ``\\underbrace``、
    下极限/下积分（``\\underline{\\lim}`` / ``\\underline{\\int}``）以及空白占位符（供上游拒收）。"""
    s = str(text or "")
    if not _UNDERLINE_CMD_RE.search(s):
        return s
    for _ in range(4):
        out: list[str] = []
        pos = 0
        changed = False
        while pos < len(s):
            m = _UNDERLINE_CMD_RE.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            res = extract_brace_arg(s, m.end() - 1)
            if res is None:
                out.append(s[pos:m.end()])
                pos = m.end()
                continue
            inner, close_idx = res
            inner_s = inner.strip()
            if inner_s in _KEEP_UNDERLINE_INNER or _BLANK_UNDERLINE_INNER_RE.fullmatch(inner_s):
                out.append(s[pos:close_idx + 1])
                pos = close_idx + 1
                continue
            out.append(s[pos:m.start()])
            out.append(inner)
            pos = close_idx + 1
            changed = True
        s = "".join(out)
        if not changed:
            break
    return s


def is_meaningful_formula(raw: str, *, prefix_strip_re: re.Pattern,
                          suffix_strip_re: re.Pattern, formula_tokens_fn) -> bool:
    """过滤 OCR 噪声碎片、残缺表格行、黑板速记半句与无上下文杂碎，只保留完整独立的高价值公式。"""
    s = str(raw or "").strip()
    if not s:
        return False
    if has_blank_underline(s):
        return False
    if r"\hline" in s:
        return False
    if "&" in s and r"\begin{" not in s:
        return False
    if _FRAC_DIVIDER_OCR_RE.search(s):
        return False
    if re.search(r"(?:\||\\mid)\s*=", s):
        return False
    if re.search(r"\\mathbb\{[A-Z]\}(?:_\{?[A-Za-z0-9]+\}?)?[\s$]+\\mathbb\{[A-Z]\}", s):
        return False
    if "\n" not in s and "$$" not in s:
        inline_segs = re.findall(r"(?<!\\)\$([^$]+)(?<!\\)\$", s)
        if len(inline_segs) >= 2:
            outside = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", " ", s).strip()
            if len(re.findall(r"[\u4e00-\u9fff]", outside)) < 3:
                if any(not _STRONG_RELATION_RE.search(seg)
                       or _LEADING_DANGLING_OP_RE.match(seg.strip())
                       for seg in inline_segs):
                    return False
    stripped = suffix_strip_re.sub("", prefix_strip_re.sub("", s))
    inner_head = re.sub(r"^(?:\$\$|\$|\\\[)\s*", "", stripped).strip()
    if _LEADING_DANGLING_OP_RE.match(inner_head):
        return False
    body = re.sub(r"[\$\s\{\}\(\)\[\]\\.,;:，。；：]", "", stripped)
    if len(body) < 3:
        return False
    if re.fullmatch(
        r"\$?\s*(?:\\boxed\{)?[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*-?[0-9]+(?:\.[0-9]+)?\}?\s*\$?",
        stripped,
    ):
        return False
    if _QUANTIFIER_RE.search(stripped) and not _EQ_PREDICATE_RE.search(stripped):
        return False
    if not _STRONG_RELATION_RE.search(stripped):
        return False
    tail_clean = stripped.rstrip("$ ").rstrip()
    if tail_clean.endswith(("=", r"\in", r"\subset", r"\subseteq", "+", "-",
                            r"\to", r"\rightarrow", r"\implies", r"\Rightarrow", r"\iff")):
        return False
    if re.search(r"(?<![A-Za-z])([a-zA-Z])\s*=\s*\1(?:\s*=|\s*\|=)", stripped):
        return False
    if re.fullmatch(r"\$?\s*[a-zA-Z]\s*\\in\s*\\mathbb\{[A-Z]\}(?:\^\{?[^}\s]+\}?)?\s*\$?", stripped):
        return False
    toks = formula_tokens_fn(stripped)
    if len(toks) < 2:
        return False
    return True

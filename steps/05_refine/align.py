r"""align.py — L3: candidate recall, LLM unit selection, phrase clamping.

The LLM never writes a timestamp.  It may only pick ``u0001``-style unit ids
from the candidate list; seconds are computed here.
"""
from __future__ import annotations

import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable

from ingest import AsrItem, AsrUnit, OcrLine, Section

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff"
_TOKEN_RE = re.compile(rf"[a-z]+|\d+(?:\.\d+)?|[{_CJK}]+|[+\-*/=<>^_]+")
_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}
_GREEK = {
    "alpha": ("alpha", "阿尔法"), "beta": ("beta", "贝塔"),
    "gamma": ("gamma", "伽马"), "delta": ("delta", "德尔塔"),
    "epsilon": ("epsilon", "艾普西龙"), "varepsilon": ("epsilon", "艾普西龙"),
    "zeta": ("zeta", "泽塔"), "eta": ("eta", "伊塔"), "theta": ("theta", "西塔"),
    "lambda": ("lambda", "兰姆达"), "mu": ("mu", "缪"), "nu": ("nu", "纽"),
    "xi": ("xi", "克西"), "pi": ("pi", "派"), "rho": ("rho", "柔"),
    "sigma": ("sigma", "西格玛"), "tau": ("tau", "陶"), "phi": ("phi", "斐"),
    "varphi": ("phi", "斐"), "chi": ("chi", "卡"), "psi": ("psi", "普西"),
    "omega": ("omega", "欧米伽"),
    "Gamma": ("gamma", "伽马"), "Delta": ("delta", "德尔塔"),
    "Theta": ("theta", "西塔"), "Lambda": ("lambda", "兰姆达"),
    "Sigma": ("sigma", "西格玛"), "Phi": ("phi", "斐"), "Psi": ("psi", "普西"),
    "Omega": ("omega", "欧米伽"),
}
_LATEX_WORDS = {
    "frac": "分之", "sqrt": "根号", "sum": "求和", "prod": "连乘",
    "int": "积分", "iint": "二重积分", "oint": "环路积分", "lim": "极限",
    "infty": "无穷", "partial": "偏导", "nabla": "梯度", "cdots": "省略号",
    "ldots": "省略号", "dots": "省略号", "to": "趋于", "rightarrow": "趋于",
    "leftarrow": "左箭头", "Rightarrow": "推出", "Leftarrow": "推出",
    "Leftrightarrow": "等价", "mapsto": "映射到", "in": "属于",
    "notin": "不属于", "subset": "包含于", "subseteq": "包含于",
    "supset": "包含", "supseteq": "包含", "cup": "并", "cap": "交",
    "setminus": "差集", "emptyset": "空集", "varnothing": "空集",
    "forall": "任意", "exists": "存在", "neg": "非", "land": "且",
    "lor": "或", "implies": "推出", "iff": "等价", "cdot": "乘",
    "times": "乘", "div": "除以", "pm": "正负", "mp": "负正",
    "le": "小于等于", "leq": "小于等于", "ge": "大于等于", "geq": "大于等于",
    "ne": "不等于", "neq": "不等于", "approx": "约等于", "equiv": "恒等于",
    "sim": "相似", "simeq": "约等于", "propto": "正比于", "ll": "远小于",
    "gg": "远大于", "log": "对数", "ln": "自然对数", "exp": "指数",
    "sin": "正弦", "cos": "余弦", "tan": "正切", "cot": "余切",
    "sec": "正割", "csc": "余割", "arcsin": "反正弦", "arccos": "反余弦",
    "arctan": "反正切", "max": "最大", "min": "最小", "sup": "上确界",
    "inf": "下确界", "det": "行列式", "dim": "维数", "ker": "核",
    "rank": "秩", "pmod": "模", "bmod": "模", "char": "特征",
    "pmatrix": "矩阵", "bmatrix": "矩阵", "vmatrix": "行列式",
    "gcd": "最大公约数", "quad": " ", "qquad": " ", "limits": " ",
    "nolimits": " ", "boxed": " ", "overline": " ", "underline": " ",
}
_EXTRA_ALIASES = {
    "to": ("到", "映射"), "rightarrow": ("到", "映射"), "xrightarrow": ("到", "映射"),
    "subset": ("子集", "包含于"), "subseteq": ("子集", "包含于"),
    "supset": ("超集", "包含"), "supseteq": ("超集", "包含"),
    "forall": ("对于任意", "任意"), "exists": ("存在唯一", "存在"),
    "infty": ("无穷大",), "partial": ("偏导数",),
    "lim": ("极限",), "sum": ("求和",),
    "equiv": ("同余", "等价"), "pmod": ("余数", "同余"),
}
_STOP = set("的了是我我们你们他们这个那个那么所以就是可以一个这里对吧啊呢吧好看这那和与及或在中上下来去把被给都很也还又就才而但如果因为所以然后现在知道")
_TERM_ALIASES = {
    # The board is written in Latin ("Cauchy 列"); the lecture is spoken in
    # Chinese ("柯西列").  Without this bridge the single most important term
    # of the lecture never matches, and only generic words like 准则 can hit.
    "cauchy": "柯西", "riemann": "黎曼", "weierstrass": "魏尔斯特拉斯",
    "cantor": "康托尔", "bolzano": "波尔查诺", "dedekind": "戴德金",
    "abel": "阿贝尔", "dirichlet": "狄利克雷", "heine": "海涅",
    "borel": "波莱尔", "lebesgue": "勒贝格",
    "characteristic": "特征", "char": "特征", "simple": "单域",
    # OCR confusions seen in board captures of this lecture.
    "coudy": "柯西", "coudny": "柯西", "cachy": "柯西", "cauch": "柯西",
}
MAX_LLM_CANDIDATES = 48
PER_LINE_CANDIDATES = 8
MAX_UNITS_PER_LINE = 3


def _cn_number(m: re.Match) -> str:
    s = m.group()
    if any(ch in _CN_UNITS for ch in s):
        total, cur = 0, 0
        for ch in s:
            if ch in _CN_DIGITS:
                cur = _CN_DIGITS[ch]
            elif ch in _CN_UNITS:
                total += (cur or 1) * _CN_UNITS[ch]
                cur = 0
        return str(total + cur)
    return "".join(str(_CN_DIGITS[ch]) for ch in s)


def normalize_text(s: str, is_latex: bool = False) -> str:
    """Normalize spoken / written math into a comparable surface form."""
    s = s or ""
    s = s.translate(str.maketrans("０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
                                  "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"))
    # \frac{a}{b} is spoken as b 分之 a; handle simple nesting.
    for _ in range(2):
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r" \2 分之 \1 ", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r" 根号 \1 ", s)
    s = re.sub(r"\\(?:text|textrm|mathrm|mathbb|mathcal|mathbf|mathit|mathsf|operatorname)\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\b", " ", s)
    s = re.sub(r"\^\s*\{\s*-\s*1\s*\}", " 逆 ", s)
    s = re.sub(r"\^\s*-\s*1\b", " 逆 ", s)
    def power(m: re.Match) -> str:
        exponent = m.group(1) or m.group(2)
        return " " + {"2": "平方", "3": "立方"}.get(exponent, exponent + " 次方") + " "

    s = re.sub(r"\^\s*(?:\{\s*([0-9a-zA-Z]+)\s*\}|([0-9a-zA-Z]))",
               power, s)
    s = s.replace("_", " 下标 ")
    # Match whole commands: replacing \\le before \\leq leaves a bogus q.
    def command(m: re.Match) -> str:
        cmd = m.group()[1:]
        if cmd in _GREEK:
            return " " + " ".join(_GREEK[cmd]) + " "
        if cmd in _LATEX_WORDS:
            return " " + " ".join((_LATEX_WORDS[cmd],) + _EXTRA_ALIASES.get(cmd, ())) + " "
        return " "

    s = re.sub(r"\\[A-Za-z]+", command, s)
    s = re.sub(r"\\[()\[\]]", " ", s)
    s = s.replace("$", " ").replace("{", " ").replace("}", " ")
    s = s.replace("&", " ").replace("\\\\", " ")
    s = re.sub(r"[“”‘’\"'`]", " ", s)
    s = re.sub(r"([\u4e00-\u9fff])([0-9])", r"\1 \2", s)
    s = re.sub(r"([0-9])([\u4e00-\u9fff])", r"\1 \2", s)
    s = re.sub(r"[零〇一二两三四五六七八九十百千]+", _cn_number, s)
    s = s.lower()
    # OCR sometimes spaces a word out ("C a c h y"): collapse runs of
    # single letters before term aliasing.
    # Python treats CJK as \w, so "Cauchy列" has no  after "cauchy".
    # Use ASCII-only lookarounds or the alias silently misses the most
    # common spelling on the board.
    # Join spaced letters only for known terms; x y z are distinct variables.
    s = re.sub(r"(?<![a-z])(?:[a-z] ){2,}[a-z](?![a-z])",
               lambda m: (m.group().replace(" ", "")
                          if m.group().replace(" ", "") in _TERM_ALIASES
                          else m.group()), s)
    for latin, cjk in _TERM_ALIASES.items():
        # No padding spaces: "Cauchy列" must become "柯西列" as one CJK run so
        # its bigrams ("柯西", "西列") line up with the spoken form.
        s = re.sub(rf"(?<![a-z]){latin}(?![a-z])", cjk, s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokens(s: str, is_latex: bool = False) -> set[str]:
    n = normalize_text(s, is_latex)
    out: set[str] = set()
    for m in _TOKEN_RE.finditer(n):
        t = m.group()
        if re.fullmatch(rf"[{_CJK}]+", t):
            if len(t) == 1:
                if t not in _STOP:
                    out.add(t)
            else:
                out.add(t)
                for i in range(len(t) - 1):
                    bg = t[i:i + 2]
                    if not (bg[0] in _STOP and bg[1] in _STOP):
                        out.add(bg)
        else:
            out.add(t)
    return out


def _strong(t: str, formula: bool = False) -> bool:
    if len(t) >= 2 or re.search(rf"[{_CJK}]", t):
        return True
    # 纯符号公式里 f / x / y / 5 都是有效证据；但单独一个符号不足以
    # 证明对齐，score() 还要求至少两个符号 token 同时命中。
    return formula and bool(re.fullmatch(r"[a-z]|\d+(?:\.\d+)?", t))


def build_idf(units: Iterable[AsrUnit]) -> dict[str, float]:
    return _idf_from_tokens([tokens(u.match_text or u.text) for u in units])


def _idf_from_tokens(docs: list[set[str]]) -> dict[str, float]:
    n = max(1, len(docs))
    df: dict[str, int] = {}
    for d in docs:
        for t in d:
            df[t] = df.get(t, 0) + 1
    return {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}


def score(line_tokens: set[str], unit_tokens: set[str],
          idf: dict[str, float] | None = None, formula: bool = False) -> float:
    if not line_tokens or not unit_tokens:
        return 0.0
    inter = line_tokens & unit_tokens
    strong = [t for t in inter if _strong(t, formula)]
    if not strong:
        return 0.0
    if formula and not any(len(t) >= 2 or re.search(rf"[{_CJK}]", t) for t in strong):
        if len(strong) < 2:
            return 0.0
    w = idf or {}
    num = sum(w.get(t, 1.0) for t in inter)
    den = sum(w.get(t, 1.0) for t in line_tokens)
    if den <= 0:
        return 0.0
    cov = num / den
    # one long Chinese term is worth more than several single symbols
    long_bonus = min(0.15, 0.03 * sum(1 for t in strong if len(t) >= 3))
    return min(1.0, cov + long_bonus)


def _real_line_time(line: OcrLine) -> float | None:
    """Per-line timestamp, or None for board-level fallbacks.

    Board OCR is captured once per panel, so every line carries the same
    board capture time.  Treating that as the line own time makes the first
    unmatched line on a panel look like it was written at the very end of
    the window and turns every later match into a fake conflict.
    """
    if line.t is None:
        return None
    if str(line.t_source or "").startswith("board."):
        return None
    return line.t


@dataclass
class AlignedLine:
    line: OcrLine
    t: float | None
    t_span: list[float] | None
    time_quality: str
    raw_t_span: list[float] | None = None
    unit_ids: list[str] = field(default_factory=list)
    score: float = 0.0
    evidence: list[str] = field(default_factory=list)
    warnings: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"line": self.line.to_dict(),
                "t": None if self.t is None else round(self.t, 3),
                "t_span": None if self.t_span is None else [round(x, 3) for x in self.t_span],
                "raw_t_span": None if self.raw_t_span is None
                else [round(x, 3) for x in self.raw_t_span],
                "time_quality": self.time_quality, "unit_ids": self.unit_ids,
                "score": round(self.score, 4), "evidence": self.evidence,
                "warnings": self.warnings}


def candidates_for(section: Section, units: list[AsrUnit],
                   margin: float | None = None) -> list[AsrUnit]:
    if section.unknown_time:
        return []
    back = section.backtrack if margin is None else margin
    spans = section.time_spans or [(section.t_start, section.t_end)]
    picked = [
        u for u in units
        if any(u.end >= s - back and u.start <= e + 2.0 for s, e in spans)
    ]
    return sorted(picked, key=lambda u: (u.start, u.end, u.id))


def _clamp_phrase(line_tokens: set[str], unit: AsrUnit, item_map: dict[int, AsrItem],
                  idf: dict[str, float], formula: bool = False
                  ) -> tuple[float, float, str, list[str]]:
    its = [item_map[i] for i in unit.item_ids if i in item_map]
    if len(its) <= 1:
        return unit.start, unit.end, "unit", [unit.text]
    best: tuple[float, int, int] | None = None
    for a in range(len(its)):
        for b in range(a, min(len(its), a + 8)):
            text = " ".join(x.match_text or x.text for x in its[a:b + 1])
            sc = score(line_tokens, tokens(text), idf, formula=formula)
            if best is None or sc > best[0] + 1e-9:
                best = (sc, a, b)
    assert best is not None
    sc, a, b = best
    if sc >= 0.60:
        return its[a].start, its[b].end, "phrase", [x.text for x in its[a:b + 1]]
    return unit.start, unit.end, "unit", [unit.text]


def _parse_llm_matches(raw: Any, line_keys: set[str],
                       candidate_ids: set[str]) -> tuple[dict[str, list[str]], list[dict]]:
    warnings: list[dict] = []
    out: dict[str, list[str]] = {}
    if not isinstance(raw, dict):
        return {}, [{"level": "warn", "code": "llm_align_not_object",
                     "detail": "LLM align response is not a JSON object"}]
    matches = raw.get("matches", raw)
    if not isinstance(matches, dict):
        return {}, [{"level": "warn", "code": "llm_align_no_matches",
                     "detail": "LLM align response has no matches object"}]
    for k, v in matches.items():
        if k not in line_keys:
            warnings.append({"level": "warn", "code": "llm_align_unknown_line",
                             "detail": f"LLM returned unknown line id {k}"})
            continue
        ids = v if isinstance(v, list) else [v]
        good = list(dict.fromkeys(str(x) for x in ids if str(x) in candidate_ids))
        bad = [str(x) for x in ids if str(x) not in candidate_ids]
        if bad:
            warnings.append({"level": "warn", "code": "llm_align_bad_unit",
                             "detail": f"{k}: ignored out-of-range units {bad}"})
        out[k] = good
    return out, warnings


def _has_support(line_tokens: set[str], unit_tokens: set[str]) -> bool:
    """A generic shared word alone cannot corroborate a multi-token line."""
    strong = [t for t in line_tokens & unit_tokens if _strong(t, True)]
    return bool(strong) and (
        len(strong) >= 2 or len(line_tokens) <= 1
        or (len(strong) == 1 and len(strong[0]) >= 3))


def align_section(section: Section, units: list[AsrUnit], items: list[AsrItem],
                  llm: Any | None = None, idf: dict[str, float] | None = None,
                  min_score: float = 0.30, *,
                  token_index: dict[str, set[str]] | None = None) -> tuple[list[AlignedLine], list[dict]]:
    item_map = {x.idx: x for x in items}
    idf = idf or build_idf(units)
    cands = candidates_for(section, units)
    line_tokens = {ln.key: tokens(ln.match_text or ln.text, bool(ln.latex))
                   for ln in section.lines}
    unit_tokens = token_index if token_index is not None else {
        u.id: tokens(u.match_text or u.text) for u in cands}
    scores: dict[str, list[tuple[float, AsrUnit]]] = {}
    for ln in section.lines:
        scores[ln.key] = sorted(
            ((score(line_tokens[ln.key], unit_tokens[u.id], idf,
                     formula=ln.is_formula), u) for u in cands),
            key=lambda x: (-x[0], x[1].start))
    warnings: list[dict] = []

    # 8192 上下文不是给「整块板所有 ASR 单元」用的。先用确定性分数
    # 给每行召回少量候选，再把候选集缩到 MAX_LLM_CANDIDATES。
    llm_cands = cands
    if llm is not None and len(cands) > MAX_LLM_CANDIDATES:
        keep: set[str] = set()
        for ranked in scores.values():
            for sc, u in ranked[:PER_LINE_CANDIDATES]:
                if sc > 0.10:
                    keep.add(u.id)
        if len(keep) > MAX_LLM_CANDIDATES:
            best_of = {u.id: 0.0 for u in cands}
            for ranked in scores.values():
                for sc, u in ranked:
                    best_of[u.id] = max(best_of[u.id], sc)
            keep = set(sorted(keep, key=lambda x: (-best_of.get(x, 0.0), x))
                       [:MAX_LLM_CANDIDATES])
        llm_cands = [u for u in cands if u.id in keep]
        warnings.append({
            "level": "warn", "code": "llm_candidates_truncated",
            "detail": f"section {section.id}: {len(cands)} candidates -> "
                      f"{len(llm_cands)} for LLM"})
    unit_by_id = {u.id: u for u in llm_cands}

    llm_matches: dict[str, list[str]] = {}
    if llm is not None and llm_cands and hasattr(llm, "select_units"):
        payload = {
            "section": section.to_dict(),
            "lines": [{"id": ln.key, "text": ln.text,
                       "match_text": ln.match_text or ln.text, "is_formula": ln.is_formula}
                      for ln in section.lines],
            "units": [{"id": u.id, "t": [round(u.start, 2), round(u.end, 2)],
                       "text": u.text, "match_text": u.match_text or u.text}
                      for u in llm_cands],
        }
        raw = llm.select_units(payload)
        if raw is not None:
            llm_matches, w = _parse_llm_matches(raw, set(line_tokens), set(unit_by_id))
            warnings.extend(w)

    aligned: list[AlignedLine] = []
    for ln in section.lines:
        ranked = scores[ln.key]
        chosen: list[AsrUnit] = []
        if ln.key in llm_matches:
            # The model may only pick from candidates, but it is still happy to
            # attach a whole passage to one line.  Require a little lexical
            # support for every pick and cap the fan-out per line.
            picked: list[tuple[float, AsrUnit]] = []
            dropped = 0
            for uid in llm_matches[ln.key]:
                u = unit_by_id[uid]
                sc = score(line_tokens[ln.key], unit_tokens[u.id], idf,
                           formula=ln.is_formula)
                if sc >= 0.10 and _has_support(line_tokens[ln.key], unit_tokens[u.id]):
                    picked.append((sc, u))
                else:
                    dropped += 1
            picked.sort(key=lambda x: (-x[0], x[1].start))
            chosen = [u for _, u in picked[:MAX_UNITS_PER_LINE]]
            if dropped:
                warnings.append({
                    "level": "info", "code": "llm_align_weak_picks",
                    "detail": f"{ln.key}: dropped {dropped} LLM pick(s) without "
                              f"lexical support"})
        if not chosen and ranked:
            best, best_unit = ranked[0]
            # 公式的 token 分母里有大量运算符/结构符号，覆盖率天然偏低；
            # 3 个符号命中已经很有说服力，阈值按 0.75 折算。
            threshold = min_score * (0.75 if ln.is_formula else 1.0)
            enough = _has_support(line_tokens[ln.key], unit_tokens[best_unit.id])
            if best >= threshold and enough:
                chosen = [best_unit]
                # include a second unit when it is comparably good (continuation)
                for sc, u in ranked[1:3]:
                    # Keep continuation units close to the first one: without
                    # an upper bound a line can pick units 400 s apart and its
                    # span swallows the whole panel.
                    if (sc >= max(threshold, best * 0.72)
                            and _has_support(line_tokens[ln.key], unit_tokens[u.id])
                            and best_unit.end - 0.5 <= u.start <= best_unit.end + 15.0):
                        chosen.append(u)
        if not chosen:
            real = _real_line_time(ln)
            aligned.append(AlignedLine(
                ln, real, [real, real] if real is not None else None,
                "board_only" if real is not None else "unknown",
                score=ranked[0][0] if ranked else 0.0))
            continue
        chosen.sort(key=lambda u: u.start)
        spans: list[tuple[float, float, str, list[str]]] = []
        for u in chosen:
            s, e, q, ev = _clamp_phrase(line_tokens[ln.key], u, item_map, idf,
                                        formula=ln.is_formula)
            spans.append((s, e, q, ev))
        t0 = min(x[0] for x in spans)
        t1 = max(x[1] for x in spans)
        quality = "phrase" if any(x[2] == "phrase" for x in spans) else "unit"
        aligned.append(AlignedLine(
            line=ln, t=t0, t_span=[t0, t1], time_quality=quality,
            raw_t_span=[t0, t1],
            unit_ids=[u.id for u in chosen],
            score=max(score(line_tokens[ln.key], unit_tokens[u.id], idf,
                            formula=ln.is_formula) for u in chosen),
            evidence=[x for s in spans for x in s[3]]))

    # interpolate unmatched lines between known neighbors, then enforce monotonicity
    for i, a in enumerate(aligned):
        if a.t is not None:
            continue
        prev = next((x for x in reversed(aligned[:i]) if x.t is not None), None)
        nxt = next((x for x in aligned[i + 1:] if x.t is not None), None)
        if prev is not None and nxt is not None and nxt.t > prev.t:
            a.t = round(prev.t + (nxt.t - prev.t) * 0.5, 3)
            a.t_span = [a.t, a.t]
            a.time_quality = "interpolated"
        elif a.t is None and _real_line_time(a.line) is not None:
            real = _real_line_time(a.line)
            a.t = real
            a.t_span = [real, real]

    # Lines before the first match / after the last one still belong to the
    # board.  Anchor them to the section window (board time is not a line
    # time) so the assembled note keeps the writing order.
    first_t = next((x.t for x in aligned if x.t is not None), None)
    for i, a in enumerate(aligned):
        if a.t is not None:
            continue
        prev = next((x for x in reversed(aligned[:i]) if x.t is not None), None)
        if prev is not None:
            a.t = round(prev.t + 0.5, 3)
        elif not section.unknown_time:
            # A leading board-only line may precede every match; keep it
            # before the first match even when the match used the backtrack.
            a.t = min(section.t_start, first_t) if first_t is not None else section.t_start
        if a.t is not None:
            a.t_span = [a.t, a.t]
            if a.time_quality == "unknown":
                a.time_quality = "board_only"

    # ── 跨窗语义重锚：同块黑板跨多节时，局部窗未对上的公式在前后 ±300s 语音里找精确讲解时刻 ──
    # 这样能把「留在旧黑板右下角、实际在几分钟前/后讲过」的公式重标回真正讲解它的句子旁，
    # 避免被 positional_prior 统一挤到本节末尾。
    if not section.unknown_time and units:
        wide_lo = max(0.0, section.t_start - 300.0)
        wide_hi = section.t_end + 300.0
        local_ids = {u.id for u in cands}
        wide_units = [u for u in units
                      if u.id not in local_ids and u.end >= wide_lo and u.start <= wide_hi]
        if wide_units:
            wide_toks = token_index if token_index is not None else {
                u.id: tokens(u.match_text or u.text) for u in wide_units}
            reanchor_thresh = max(min_score + 0.14, 0.48)
            for a in aligned:
                if a.line.teaching.get("evidence") == "mixed_delta":
                    continue  # 已定位的局部变化不跨镜头另找同名术语
                if a.time_quality not in ("board_only", "unknown"):
                    continue
                lt = line_tokens.get(a.line.key) or set()
                if len(lt) < 2:
                    continue
                best_sc, best_u = 0.0, None
                for u in wide_units:
                    if len(lt & wide_toks[u.id]) < 2:
                        continue
                    sc_u = score(lt, wide_toks[u.id], idf, formula=a.line.is_formula)
                    if sc_u > best_sc:
                        best_sc, best_u = sc_u, u
                if best_u is not None and best_sc >= reanchor_thresh:
                    s, e, q, ev = _clamp_phrase(lt, best_u, item_map, idf,
                                                formula=a.line.is_formula)
                    a.t = round(s, 3)
                    a.t_span = [round(s, 3), round(e, 3)]
                    a.raw_t_span = [round(s, 3), round(e, 3)]
                    a.unit_ids = [best_u.id]
                    a.score = best_sc
                    a.time_quality = q
                    a.evidence = list(ev) + ["semantic_reanchor"]
                    a.warnings.append({
                        "level": "info", "code": "semantic_reanchor",
                        "detail": f"{a.line.key}: 局部窗未匹配，跨窗语音语义重标到 "
                                  f"{best_u.id} ({s:.1f}s, score={best_sc:.2f})"})

    # ── 位置先验：词面没对上的行，按阅读顺序在节窗内定位 ──────────────
    # 真实课上板书行与讲稿的**同音误拼**（OCR「Couchy」/ASR「客系列」vs 真值
    # Cauchy）让词面匹配大面积失配，2026-10-18 实测只有 10/23 行拿到 unit 级，
    # 其余停在 board_only（只知道「板写完的时刻」）。板内书写是自上而下的，
    # 没匹配上的行按顺序在 [节起点, 板写完] 内插值定点，再取覆盖该时刻的
    # 候选单元；标 interpolated + warning，t_span 给整段窗口——不假装精确，
    # 但下游能按时间排进笔记，而不是把所有行堆在同一个 t_done 上。
    if not section.unknown_time and cands:
        lo = min(section.t_start, cands[0].start)
        hi = max(cands[0].end, min(section.t_end, cands[-1].end))
        if hi > lo:
            n = len(aligned)
            for i, a in enumerate(aligned):
                if a.time_quality not in ("board_only", "unknown"):
                    continue
                est = lo + (hi - lo) * ((i + 0.5) / max(1, n))
                near = min(cands, key=lambda u: abs(u.start - est))
                a.t = round(near.start, 3)
                a.t_span = [round(lo, 3), round(hi, 3)]
                a.raw_t_span = [round(lo, 3), round(hi, 3)]
                a.time_quality = "interpolated"
                a.evidence = ["positional_prior"]
                a.warnings.append({
                    "level": "info", "code": "positional_prior",
                    "detail": f"{a.line.key}: 词面未匹配，按板内阅读顺序在 "
                              f"{lo:.1f}~{hi:.1f}s 内定位到 {near.id}"})

    prev_t: float | None = None
    for a in aligned:
        if a.t is None:
            continue
        if prev_t is not None and a.t < prev_t:
            raw = a.raw_t_span or a.t_span or [a.t]
            gap = prev_t - a.t
            if gap <= 90.0:
                # Small backtrack: jitter between a line and its neighbour.
                a.warnings.append({"level": "warn", "code": "line_time_conflict",
                                   "detail": f"{a.line.key} matched {raw[0]:.2f}-{raw[-1]:.2f}s "
                                             f"but previous line ends at {prev_t:.2f}s; clamped"})
                a.t = prev_t
                a.t_span = [prev_t, max(prev_t, (a.t_span or [prev_t])[-1])]
                if a.time_quality == "phrase":
                    a.time_quality = "unit"
            else:
                # A minutes-long jump backwards is the teacher returning to an
                # earlier point (or a cross-panel match).  Clamping it would
                # invent a timestamp; keep the evidence time and report it.
                a.warnings.append({"level": "info", "code": "line_time_out_of_order",
                                   "detail": f"{a.line.key} matched {raw[0]:.2f}-{raw[-1]:.2f}s, "
                                             f"{gap:.0f}s before previous line; kept evidence time"})
                if a.time_quality == "phrase":
                    a.time_quality = "unit"
                prev_t = a.t
                continue
        if (not section.unknown_time and a.t > section.t_end
                and "semantic_reanchor" not in (a.evidence or [])):
            a.warnings.append({"level": "warn", "code": "line_time_past_section",
                               "detail": f"{a.line.key} t={a.t:.2f} > section end {section.t_end:.2f}; clamped"})
            a.t = section.t_end
            a.t_span = [min((a.t_span or [a.t])[0], a.t), a.t]
        prev_t = a.t
    return aligned, warnings


def llm_workers() -> int:
    """⑤ 按节并发调 LLM 的线程数（FUSE_LLM_WORKERS，默认 6；1 = 串行）。"""
    try:
        return max(1, int(os.environ.get("FUSE_LLM_WORKERS", "6")))
    except ValueError:
        return 6


def align_all(bundle: Any, llm: Any | None = None,
              min_score: float = 0.30,
              sections: list[Section] | None = None
              ) -> tuple[list[tuple[Section, list[AlignedLine]]], list[dict]]:
    # 词库纠正结束后，IDF、节内召回与跨窗重锚共用同一讲的只读分词结果。
    token_index = {u.id: tokens(u.match_text or u.text) for u in bundle.asr_units}
    idf = _idf_from_tokens(list(token_index.values()))
    out: list[tuple[Section, list[AlignedLine]]] = []
    warnings: list[dict] = []
    ordered = sorted((sections if sections is not None else bundle.sections),
                     key=lambda s: (s.t_start, s.t_end, s.id))

    def _one(sec: Section):
        return align_section(sec, bundle.asr_units, bundle.asr_items, llm, idf, min_score,
                             token_index=token_index)

    # 节与节互不依赖：有真模型时并发调（结果仍按节序收集，产物与串行一致）。
    # data/1 实测 23 次调用串行 7 分钟。
    if llm is not None and getattr(llm, "name", "") == "llm" and len(ordered) > 1:
        with ThreadPoolExecutor(max_workers=llm_workers()) as pool:
            results = list(pool.map(_one, ordered))
    else:
        results = [_one(sec) for sec in ordered]
    for sec, (rows, w) in zip(ordered, results):
        # Sections may overlap when several panels are written at the same
        # time.  Per-section monotonicity is enforced in align_section; a
        # global clamp across overlapping boards would invent false conflicts.
        out.append((sec, rows))
        warnings.extend(w)
        warnings.extend(x for row in rows for x in row.warnings)
    return out, warnings

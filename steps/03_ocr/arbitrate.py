r"""arbitrate.py —— ③c 两轮 OCR 不一致的行，看图仲裁。

为什么
======
③b 终稿带着讲话上下文转写，整体更准（data/1 TER 3.4% → 2.0%），但会把板上的
式子往「讲话 / 数学常理」上靠，而且错得**看起来很对**：

    首轮（对）  特别地，对于 $n=N+2,N+3,\cdots$
    终稿（错）  特别地，对于 $n=N+1,N+2,\cdots$         ← 两次重跑都这样
    首轮（对）  再对 $a_n$ 取下极限得 $\varlimsup a_n \le \varliminf a_n+\varepsilon$
    终稿（错）  再对 $a_n$ 取下极限得 $\varliminf a_n \le \varlimsup a_n+\varepsilon$

这种错下游谁也查不出来：⑥ 的写稿模型以板书为准，四个模型全都照抄了写反的
不等式。两轮读法不一致本身就是信号——只对这些行，把图和两种读法一起给
模型（**不给讲话**），问哪一种与板上一致。每块板最多一次调用，没有分歧的板不调。

规则
====
- 只仲裁「同一行的两种读法」：两轮各自逐行，按相似度配对（≥0.6），完全相同的跳过；
- 只仲裁**数学记号**不同的行（math_tokens）：只差汉字、标点、空白、同义命令的不问；
- 模型只能选 A / B（首版允许它自己写第三种读法，结果编出 ``\boxed{证}``）；
  答不上来、JSON 坏、编号越界 → 保留终稿原样；
- 改动原地写回终稿目录的 ``*.board_ocr.json``，每条仲裁记进 region 的
  ``arbitration`` 字段（两种读法、选择、理由），可追溯。

用法
====
    python steps/03_ocr/arbitrate.py <V>/board_ocr_pass1 <V>/board_ocr --images <V>/boards
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PAIR_SIMILARITY = 0.6

PROMPT = """图片是一块黑板。下面每一处给了同一行板书的两种转写 A 和 B，它们只在个别符号上不同。
请**只看图**，逐处判断哪一种与黑板上实际写的一致。重点核对：数字、上下标、
符号的先后顺序、等号/不等号的方向、lim 的横线在上（上极限 \\varlimsup）还是在下（下极限 \\varliminf）。
不要按数学常理推断老师「应该」写什么——老师写错了也照板上的算。

{items}

只输出 JSON：{{"1": "A", "2": "B", ...}}，每处只能填 "A" 或 "B"。"""


def _lines(doc: dict) -> list[str]:
    out: list[str] = []
    for r in doc.get("regions") or []:
        t = r.get("text") if r.get("text") is not None else r.get("latex") or ""
        out.extend(ln for ln in t.split("\n"))
    return out


def _fp(s: str) -> str:
    return re.sub(r"\s+", "", s)


_SYN = ((r"\leqslant", r"\le"), (r"\leq", r"\le"), (r"\geqslant", r"\ge"),
        (r"\geq", r"\ge"), (r"\ldots", r"\cdots"), (r"\dots", r"\cdots"),
        (r"\rightarrow", r"\to"), (r"\overline{\lim}", r"\varlimsup"),
        (r"\underline{\lim}", r"\varliminf"), (r"\limsup", r"\varlimsup"),
        (r"\liminf", r"\varliminf"), (r"\dfrac", r"\frac"))
_LAYOUT = re.compile(r"\\(?:left|right|limits|displaystyle|quad|qquad|[,;:!]|text|mathrm)"
                     r"(?![A-Za-z])")


def math_tokens(s: str) -> list[str]:
    """一行里决定数学含义的记号序列：命令、字母、数字、运算/关系符。

    忽略普通文字标点、空白和排版命令，保留小数点、导数撇号与数学分组——两轮只差这些的不值得仲裁
    （首版连 ``\\leq``/``\\le``、句号都拿去问，31 处分歧里大半是这种，模型
    反而趁机改坏了 ``$\\square$`` 这类本来对的地方，TER 2.0% → 2.2~2.6%）。
    """
    for a, b in _SYN:
        s = s.replace(a, b)
    # 证毕记号（□ / \\square / \\boxed{…}）不影响数学含义，模型又最爱在这里乱选
    s = re.sub(r"\\boxed\{[^{}]*\}|\\(?:square|Box|blacksquare)(?![A-Za-z])", " ", s)
    s = _LAYOUT.sub(" ", s)
    s = re.sub(r"\\longrightarrow\b", lambda _: r"\to", s)
    s = re.sub(r"\\longleftarrow\b", lambda _: r"\leftarrow", s)
    s = re.sub(r"[（(]([\u4e00-\u9fff，、。 ]+)[）)]", r"\1", s)
    s = re.sub(r"（(?=[\u4e00-\u9fff])|(?<=\$)）(?=[\u4e00-\u9fff])", "", s)
    s = s.replace("（", "(").replace("）", ")").replace("$", "")
    s = re.sub(r"\{\s*\{\s*([a-zA-Z0-9]|\\[a-zA-Z]+)\s*\}\s*\}", r"{\1}", s)
    # 先分词再归并单符号上下标，避免将 {\alpha}x 拼成命令 \alphax。
    # 保留复合上下标边界、导数阶数、小数点与区间端点。
    parts = re.findall(r"\\[A-Za-z]+|[A-Za-z0-9]|[=<>+\-|^_/′'×÷±≤≥≠∓{}]|(?<=\d)\.(?=\d)"
                       r"|[()\[\]]", s)
    result, groups = [], []
    for i, token in enumerate(parts):
        if token == "{":
            scoped = bool(i and parts[i-1] in ("_", "^")
                          and not (i+2 < len(parts) and parts[i+2] == "}"))
            groups.append(scoped)
            if not scoped:
                continue
        if token == "}" and not (groups and groups.pop()):
            continue
        result.append(token)
    return result


SIBLING_SIMILARITY = 0.8   # 兄弟板上的行混着别的内容，配对门槛更高


def _best(cand: list[str], ln: str) -> tuple[str, float]:
    # 固定右串复用索引。两个上界均不会排除更好的候选，平分仍取首个。
    target = _fp(ln)
    matcher = SequenceMatcher(None, "", target)
    best, score = cand[0], 0.
    for line in cand:
        value = _fp(line)
        if value == target:
            return line, 1.
        matcher.set_seq1(value)
        if matcher.real_quick_ratio() > score and matcher.quick_ratio() > score:
            ratio = matcher.ratio()
            if ratio > score:
                best, score = line, ratio
    return best, score


def _notation_tokens(line: str) -> tuple[str, ...]:
    """只消除能逐字符对上的排版差异，不把公式中的 >、- 或竖线当作列表符。"""
    line = line.replace("（", "(").replace("）", ")")
    line = re.sub(r"^\s*[-–•➤>]\s*(?=\*?[\u4e00-\u9fff])", "•", line)
    line = re.sub(r"\\(?:Longrightarrow|implies)\b", r"\\Rightarrow", line)
    # 单个带横线的变量。复合表达式和上下极限的作用范围不在这里归并。
    line = re.sub(r"\\overline\{([a-zA-Z]|\\[a-zA-Z]+)\}", r"\\bar{\1}", line)
    # 单列居中的 array 与 matrix。保留行分隔、外括号、所有单元格及复合上下标。
    line = re.sub(r"\\begin\{array\}\{c\}((?:(?!\\(?:begin|end)\b|&).)*)\\end\{array\}",
                  r"\\begin{matrix}\1\\end{matrix}", line)
    line = re.sub(r"([_^])\{([a-zA-Z0-9])\}", r"\1\2", line)
    # 完整数字按一个 token 比较，1\quad 2 与 12 不能视为同一读数。
    return tuple(x for x in re.findall(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|\S", line)
                 if x not in (r"\quad", r"\qquad"))


def _same_notation(a: str, b: str) -> bool:
    return _notation_tokens(a) == _notation_tokens(b)


def _reflowed(lines: list[str], other: list[str]) -> set[str]:
    """同一板上，完整的唯一长行能与另一轮的连续 2–3 行逐字互证。"""
    rows = [_notation_tokens(x) for x in other if x.strip()]
    runs = Counter(rows)
    for i in range(1, len(rows)):
        runs[rows[i-1] + rows[i]] += 1
        if i >= 2:
            runs[rows[i-2] + rows[i-1] + rows[i]] += 1
    single = set(rows)
    keys = [(line, _notation_tokens(line)) for line in lines if line.strip()]
    counts = Counter(t for _, t in keys)
    return {line for line, t in keys
            if len(t) >= 10 and t not in single and counts[t] == runs[t] == 1}


def _moved_formula(a: str, b: str, current: list[str], previous: list[str]) -> bool:
    """同一独立公式在两轮附到不同编号的条目，不可用另一条目覆盖当前正文。"""
    item = r"(\d{1,2}\)\s*.*?[\u4e00-\u9fff].*?)\s*(\$[^$=]+=[^$]+\$)"
    left, right = re.fullmatch(item, a), re.fullmatch(item, b)
    if not left or not right or not _same_notation(left[2], right[2]):
        return False
    if left[1].split(")", 1)[0] == right[1].split(")", 1)[0]:
        return False
    # 另一个编号的正文也必须分别在两版原文中完整出现，不能只凭公式相似。
    return (sum(_same_notation(x, right[1]) for x in current) == 1
            and sum(_same_notation(x, left[1]) for x in previous) == 1)


def _label_rows(lines: list[str]) -> dict[str, tuple[str, ...]]:
    """图轴标签、并排公式有时被读成多行。运算符或正文连接的片段不能拆。"""
    rows = {}
    for line in lines:
        value = _fp(line)
        if re.fullmatch(r"(?:\(\d+\))?\$[^$]+\$(?:(?:——)?\$[^$]+\$)*", value):
            parts = re.findall(r"(?:\(\d+\))?\$[^$]+\$", value)
            rows[line] = tuple(parts)
    return rows


def _regrouped(lines: list[str], other: list[str]) -> set[str]:
    """只有各子式两边都唯一、字面一致、确实换了分组才免仲裁。"""
    left, right = _label_rows(lines), _label_rows(other)
    counts = Counter(item for line in lines for item in left.get(line, ()))
    sizes = {}
    for line in other:
        parts = right.get(line, ())
        for item in parts:
            sizes[item] = len(parts) if item not in sizes else 0
    return {line for line, parts in left.items()
            if all(counts[x] == 1 and sizes.get(x) and sizes[x] != len(parts) for x in parts)}


def _same_label_group(a: str, b: str) -> bool:
    """不同数量的并排短标签不能整行互换。保留同一标签内数字或符号的争议。"""
    def labels(line):
        if not re.fullmatch(r"\s*(?:0\s+)?(?:\$[^$\n]{1,48}\$\s*)+", line):
            return ()
        return tuple(_fp(v) for v in re.findall(r"\$([^$\n]+)\$", line))

    left, right = labels(a), labels(b)
    if not left or not right:
        return True
    if left == right and a.lstrip().startswith("0") != b.lstrip().startswith("0"):
        return False
    return len(left) == len(right) or not set(left).intersection(right)


def _display_tokens(expr: str) -> tuple[str, ...]:
    """只比较独立数学段的排版。保留数字边界、命令、复合下标及每个撇号。"""
    # 两种单列文字分类表，不能推广到有对齐列、条件或嵌套环境的公式。
    table = re.fullmatch(r"\\left\s*\\\{\s*\\begin\{array\}\{l\}"
                         r"([\s\S]*?)\\end\{array\}\s*\\right\.", expr.strip())
    if table and all(re.fullmatch(r"\s*\\text\s*\{\s*[\u4e00-\u9fff]+\s*\}\s*", row)
                     or ("=" in row and re.fullmatch(r"(?:[a-zA-Z0-9_+\-=()\s]|\\[a-zA-Z]+)+", row))
                     for row in table[1].split(r"\\")):
        expr = r"\begin{cases}" + table[1] + r"\end{cases}"
    expr = re.sub(r"\\Bigg(?=\s*\|\s*_)", r"\\bigg", expr)
    # Only dotted list continuations after a comma, never decimal points.
    expr = re.sub(r"(?<=,)\s*\.\.\.(?=\s*(?:,|\\rightarrow\b|$))", r"\\dots ", expr)
    expr = re.sub(r"(?<!\\)\\ ", " ", expr)
    expr = re.sub(r"_\{\\text\{([A-Z])\}\}", r"_{\\mathrm{\1}}", expr)
    expr = re.sub(r"\^\s*\{\s*\\prime\s*\}", "'", expr)
    expr = re.sub(r"([_^])\s*\{\s*([A-Za-z0-9])\s*\}", r"\1\2 ", expr)
    # x_1' 与 x'_1 都给 x 加撇，x_{1'} 中的撇却属于下标。
    expr = re.sub(r"([A-Za-z])\s*_\s*([A-Za-z0-9])\s*'(?!')", r"\1'_\2 ", expr)
    return tuple(t for t in re.findall(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|\S", expr)
                 if t not in (r"\quad", r"\qquad"))


def _display_equivalent(a: str, b: str) -> bool:
    """整行逐段一致才免第三次看图，不参与两轮 OCR、配对或相邻板页匹配。"""
    if "$" not in a + b:
        if not re.fullmatch(r"[\u4e00-\u9fff（）(),，;；0-9\s]+", a + b) or not re.search(
                r"[\u4e00-\u9fff]", a):
            return False
        widths = str.maketrans("（），；", "(),;")
        return (re.findall(r"\d+|\S", a.translate(widths)) ==
                re.findall(r"\d+|\S", b.translate(widths)))
    # 文本段中的空格可能分隔单词，只支持单字母标号与完整的中文标签。
    if any("$$" in line or re.search(
            r"\\[$^_'%]|\\(?:mbox|verb|hbox)\b|\\text(?!\s*\{\s*(?:[A-Z]|[\u4e00-\u9fff]+)\s*\})",
            line) for line in (a, b)):
        return False
    left, right = a.split("$"), b.split("$")
    def prose(parts):
        # Distinguish words and digit groups while folding full-width punctuation.
        return [re.findall(r"[A-Za-z]+|\d+|\S", s.translate(str.maketrans("（），：", "(),:")))
                for s in parts]
    return (len(left) == len(right) and len(left) % 2 == 1 and
            prose(left[::2]) == prose(right[::2]) and
            all(_display_tokens(x) == _display_tokens(y)
                for x, y in zip(left[1::2], right[1::2])))


def _other_equation(line, candidate, current, previous):
    """A vote can replace only one row. Do not import a neighbouring equation."""
    # A single aligned system is sometimes emitted as a full first formula
    # followed by indented variants. Require BOTH row labels on BOTH reads.
    def tag(value):
        m = re.search(r"\(\s*(?:\\(?:text|mathrm)\{([A-Z]{2,5})\}|([A-Z]{2,5}))\s*\)\s*\$?\s*$", value)
        return (m[1] or m[2]) if m else None

    if r"\phantom" in line and r"\frac" in candidate:
        a, b = tag(line), tag(candidate)
        if a and b and a != b and all(
                sum(tag(v) == key for v in rows) == 1
                for rows in (current, previous) for key in (a,b)):
            return True
    match = re.fullmatch(r"\s*\$([^$]+?)\\q?quad\b([^$]+)\$\s*", line)
    if match and all(re.search(r"=|\\propto\b", x) for x in match.groups()):
        parts = [_notation_tokens("$"+x+"$") for x in match.groups()]
        rows = [_notation_tokens(x) for x in previous if x.strip()]
        if (_notation_tokens(candidate) in parts and all(rows.count(p) == 1 for p in parts)
                and rows.index(parts[1]) == rows.index(parts[0])+1):
            return True
    # A joined pair of full equations cannot replace just one of its two
    # matching lines. Check both left and right sides in order, not substrings.
    if candidate.count("=") == 2 and line.count("=") == 1 and r"\frac" in line:
        match = re.fullmatch(r"\s*\$([^$=]+=[^$=]+?)\\q?quad\b([^$=]+=[^$=]+)\$\s*", candidate)
        if match:
            def key(value):
                return re.sub(r"_\{([A-Za-z])\}", r"_\1", _fp(value))
            pair = tuple(key("$"+x+"$") for x in match.groups())
            if key(line) in pair and pair[0] != pair[1]:
                rows = [key(x) for x in current if x.strip()]
                return all(rows.count(v) == 1 for v in pair) and rows.index(pair[1]) == rows.index(pair[0])+1
    return False


def disputes(pass1: list[str], final: list[str],
             siblings: list[str] | None = None) -> list[tuple[int, str, str]]:
    """终稿每一行的「另一种读法」；数学记号不同的列为分歧 (终稿行号, 终稿, 另一种)。

    另一种读法先找首轮同一行；首轮与终稿一致时，再找**同一面板其他板页**上的同一行
    （部分擦除时旧字会在相邻板页再出现一次，两张图各读一遍就是天然的第二意见）。
    data/1 端到端实测：b01e01_s01 两轮都把上下极限读反（没有分歧可查），
    同一行在 b01e01_s02 上读对了——只比首轮就放过了。
    """
    final_counts = Counter(_fp(x) for x in final if x.strip())
    out = {}
    for source, threshold in ((pass1, PAIR_SIMILARITY), (siblings or [], SIBLING_SIMILARITY)):
        cand = [x for x in source if x.strip()]
        if not cand:
            continue
        counts = Counter(map(_fp, cand))
        if counts == final_counts or (source is pass1 and
                re.findall(r"\\[A-Za-z]+|\S", "\n".join(cand)) ==
                re.findall(r"\\[A-Za-z]+|\S", "\n".join(final))):
            continue
        split = _regrouped(final, cand)
        joined = _regrouped(cand, final)
        if source is pass1:
            split.update(_reflowed(final, cand))
            joined.update(_reflowed(cand, final))
        for i, ln in enumerate(final):
            if i in out or not ln.strip() or _fp(ln) in counts or ln in split:
                continue
            best, r = _best(cand, ln)
            if r < threshold or best in joined:
                continue
            # 另一行已被逐字匹配，不再把它借来顶替本行。确有多份的例外。
            if counts[_fp(best)] <= final_counts[_fp(best)]:
                continue
            if source is pass1 and (_moved_formula(ln, best, final, cand)
                                    or _other_equation(ln, best, final, cand)):
                continue
            if (math_tokens(best) != math_tokens(ln) and _same_label_group(ln, best)
                    and not _same_notation(ln, best)):
                out[i] = (i, ln, best)
    # 保留混合争议整批原始上下文、编号与 A/B 次序，不改变有实质差异的投票。
    if out and all(_display_equivalent(a, b) for _, a, b in out.values()):
        return []
    return [out[i] for i in sorted(out)]


def _sibling_lines(snapshot: dict[str, list[str]], manifest: Path) -> dict[str, list[str]]:
    """PPT 的同一投影面可连续显示完全不同的课件，不能凭板号互证。"""
    try:
        boards = json.loads(manifest.read_text(encoding="utf-8-sig"))["boards"]
        modes = {b["stem"] + ".board_ocr.json": str(b.get("mode")) for b in boards}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        modes = {}
    ppt = {name: {x for x in map(_fp, lines) if len(x) >= 8}
           for name, lines in snapshot.items() if modes.get(name) == "ppt"}
    compact = {name: _fp("".join(snapshot[name])) for name in ppt}
    result = {name: [] for name in snapshot}
    for name in snapshot:
        panel = name.rsplit("_s", 1)[0]
        for other, alternatives in snapshot.items():
            if other == name or other.rsplit("_s", 1)[0] != panel:
                continue
            if name in ppt and other in ppt:
                # 渐显页保留较短页的大段原文。仅复用标题/图例不足以证明同页。
                left, right = compact[name], compact[other]
                common = sum(map(len, ppt[name] & ppt[other]))
                if common < .4 * min(len(left), len(right)):
                    match = SequenceMatcher(None, left, right, autojunk=False)
                    # 异常长的 OCR 结果免做二次方逐字比较，存疑仍保留候选。
                    if match.quick_ratio() < .8 or (max(len(left), len(right)) <= 2048 and match.ratio() < .8):
                        continue
            elif {modes.get(name), modes.get(other)} == {"ppt", "classroom"}:
                continue
            result[name].extend(alternatives)
    return result


def _parse(text: str) -> dict:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        d = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        try:
            d = json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError:
            d = {}
    return d if isinstance(d, dict) else {}


class _VoteCache:
    """仅在同一轮、同一个客户端内共享完全相同的看图请求。"""

    def __init__(self):
        self._lock = Lock()
        self._gates = {}
        self._votes = {}

    def get(self, prompt, image, limit, opts, count, request):
        import numpy as np

        key = (prompt, count, limit, opts.get("jpeg_quality"), image.shape, image.dtype.str,
               hashlib.sha256(np.ascontiguousarray(image)).digest())
        with self._lock:
            gate = self._gates.setdefault(key, Lock())
        # 只串行化同一条请求。异常或漏答时下一个板页仍能自己读图。
        with gate:
            if key not in self._votes:
                votes = request()
                if len(votes) == count:
                    self._votes[key] = votes
                return votes
            return self._votes[key]


def arbitrate_board(client, image, pass1_doc: dict, final_doc: dict,
                    upscale: float = 2.0, max_tokens: int = 2048,
                    siblings: list[str] | None = None, *, native_slide: bool = False,
                    cache: _VoteCache | None = None) -> list[dict]:
    """仲裁一块板；就地改 final_doc，返回仲裁记录。"""
    import cv2

    final_lines = _lines(final_doc)
    items = disputes(_lines(pass1_doc), final_lines, siblings)
    if not items:
        return []
    # A/B 的先后随行号交替，免得模型有「总选 A」的位置偏好时系统性偏向某一轮
    shown = []
    for k, (i, fin, p1) in enumerate(items, 1):
        a, b = (fin, p1) if k % 2 else (p1, fin)
        shown.append((k, i, a, b))
    img = cv_image_io.imread(str(image))
    if img is None:
        return []
    # 仅在已有仲裁请求上替换同尺寸视图。两轮原图均保留，既不新增请求也不改输出上限。
    if re.fullmatch(r"delta_\d+", Path(image).stem):
        from math_views import load, mode, variants
        if mode() in ("smart", "full"):
            manifest = load(Path(image).parent.parent / "boards.json")
            if any(p.get("cause") == "mixed_delta" and p.get("image") == "boards/" + Path(image).name
                   for p in manifest.get("boards", [])):
                try:
                    img = variants(img)["contrast"]
                    final_doc["arbitration_view"] = "contrast"
                except (ValueError, cv2.error):
                    pass
    opts = {}
    if native_slide and min(img.shape[:2]) >= 1000:
        from board_ocr import slide_request_view
        img = slide_request_view(img)
        # 全高清课件和两次转写一样保持原生采样，避免先插值放大再缩回传输上限。
        opts["jpeg_quality"] = max(95, int(client.cfg["jpeg_quality"]))
    elif upscale > 1.0:
        img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    # 一处只需一个键和 A/B。短答防止复述图片耗尽 2048 个 token；显式思考模式不变。
    short = max_tokens == 2048 and os.getenv("L2T_GPU_ECONOMY") == "1"
    pending = shown
    answer = {}
    for attempt in range(2 if short else 1):
        listing = "\n\n".join("第 %d 处\nA: %s\nB: %s" % (k, a, b) for k, _, a, b in pending)
        prompt = PROMPT.format(items=listing)
        limit = max_tokens
        if short:
            limit = min(max_tokens, 144 + 16 * len(pending))
            prompt += "\n只回答编号 " + ",".join(str(t[0]) for t in pending) + "。保持原编号，不解释、不抄题。"
        def request():
            text, _ = client.chat_image(prompt, img, max_tokens=limit, **opts)
            reply = _parse(text)
            votes = {}
            for k, *_ in pending:
                choice = str(reply.get(str(k), "")).strip().upper()
                if choice in ("A", "B"):
                    votes[str(k)] = choice
            return votes

        try:
            if cache is not None and not attempt:
                answer.update(cache.get(prompt, img, limit, opts, len(pending), request))
            else:
                answer.update(request())
        except Exception as exc:
            if not attempt:
                return [{"error": "%s: %s" % (type(exc).__name__, exc)}]
            break  # 追问失败保留已完成的独立判定，缺失项继续使用终稿
        pending = [t for t in pending if str(t[0]) not in answer]
        if not pending:
            break
    records: list[dict] = []
    for k, i, a, b in shown:
        pick = str(answer.get(str(k), "")).strip()
        fin = final_lines[i]
        if pick.upper() == "A":
            chosen = a
        elif pick.upper() == "B":
            chosen = b
        else:
            chosen = fin                  # 答不上来 → 保留终稿
        records.append({"line": i, "final": fin, "pass1": b if a == fin else a,
                        "answer": pick, "chosen": chosen,
                        "changed": _fp(chosen) != _fp(fin)})
        final_lines[i] = chosen
    # 写回（whole 模式只有一个区域；多区域时按行数切回各区域）
    pos = 0
    for r in final_doc.get("regions") or []:
        key = "text" if r.get("text") is not None else "latex"
        n = len((r.get(key) or "").split("\n"))
        mine = [rec for rec in records if pos <= rec.get("line", -1) < pos + n]
        r[key] = "\n".join(final_lines[pos:pos + n])
        if mine:
            r["arbitration"] = mine
        pos += n
    return records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="③c 两轮 OCR 不一致的行，看图仲裁（原地改终稿）")
    ap.add_argument("pass1_dir")
    ap.add_argument("final_dir")
    ap.add_argument("--images", required=True, help="板页主图目录（<V>/boards）")
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--workers", type=int, default=6)
    # 默认关思考：实测在 DeepSeek-V4.1-Flash 上开思考会频繁吃满 8192 token 上限
    # 导致截断空回、耗时 50–70s/板且白烧 ~¥0.4/讲；关思考后 8s 跑完且准确率更稳。
    # 如需对特定模型开思考，可显式传 --think 或设环境变量 ARBITRATE_THINK=1。
    default_think = os.environ.get("ARBITRATE_THINK", "0") == "1"
    ap.add_argument("--think", dest="think", action="store_true", default=default_think,
                    help="仲裁时开启思考模式（默认关闭）")
    ap.add_argument("--no-think", dest="think", action="store_false",
                    help="仲裁时关闭思考模式（默认关闭，保留兼容）")
    args = ap.parse_args(argv)

    from api_base import APIClient, load_api_config
    cfg = load_api_config()
    if args.api_model:
        cfg["model"] = args.api_model
    # 关思考：同 board_ocr --no-think（思考模式会把预算烧完回空串）
    if not args.think:
        cfg["extra_body"] = {**(cfg.get("extra_body") or {}),
                             "thinking": {"type": "disabled"}, "enable_thinking": False}
    client = APIClient(cfg)
    max_tokens = 8192 if args.think else 2048
    sampling = (cfg.get("extra_body") or {}).get("temperature", 0)
    cache = None if args.think or sampling else _VoteCache()

    p1_dir, fin_dir, img_dir = Path(args.pass1_dir), Path(args.final_dir), Path(args.images)
    slides = set()
    if os.getenv("L2T_GPU_ECONOMY") == "1":
        from board_ocr import native_slides
        slides = native_slides(img_dir.parent / "boards.json")
    jobs = []
    for fin in sorted(fin_dir.glob("*.board_ocr.json")):
        p1 = p1_dir / fin.name
        stem = fin.name[:-len(".board_ocr.json")]
        img = img_dir / (stem + ".png")
        if p1.is_file() and img.is_file():
            jobs.append((fin, p1, img))

    # 同一面板（板名 `_s` 之前的前缀，如 b01e01）其他板页的终稿行：先整体快照，
    # 免得并发改写时互相读到半成品
    snapshot = {fin.name: _lines(json.loads(fin.read_text(encoding="utf-8")))
                for fin, _, _ in jobs}

    siblings = _sibling_lines(snapshot, img_dir.parent / "boards.json")

    def _one(job):
        fin, p1, img = job
        fdoc = json.loads(fin.read_text(encoding="utf-8"))
        pdoc = json.loads(p1.read_text(encoding="utf-8"))
        recs = arbitrate_board(client, img, pdoc, fdoc, args.upscale, max_tokens,
                               siblings=siblings[fin.name], native_slide=img.stem in slides,
                               cache=cache)
        if any(r.get("changed") or ("line" in r and fdoc.get("arbitration_view")) for r in recs):
            fin.write_text(json.dumps(fdoc, ensure_ascii=False, indent=2), encoding="utf-8")
        return fin.name, recs

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(_one, jobs))
    n_disp = n_changed = 0
    for name, recs in results:
        for r in recs:
            if "error" in r:
                print("  ⚠️ %s：%s" % (name, r["error"]))
                continue
            n_disp += 1
            if r["changed"]:
                n_changed += 1
                print("  ✎ %s 第 %d 行\n      终稿 %s\n      改为 %s"
                      % (name, r["line"] + 1, r["final"], r["chosen"]))
    print("③c 仲裁：%d 块板，%d 处分歧，改回 %d 处（其余保留终稿）"
          % (len(jobs), n_disp, n_changed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

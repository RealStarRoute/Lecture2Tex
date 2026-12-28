"""Object-level recognition and lightweight LaTeX validation."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable

import cv2
import numpy as np

from board_regions import BoardRegion, enhance_board


_FENCE_RE = re.compile(r"^```(?:latex|tex|math)?\s*|\s*```$", re.I)
_LOC_RE = re.compile(r"<\|LOC_\d+\|>")
_CHATTER_RE = re.compile(
    r"^(?:\\text\{)?\s*(?:以下是|下面是|这是|图中|图片中|Here is|Here's|Below is)"
    r".{0,60}[:：]\s*\}?\s*$", re.I)
# 同一 LaTeX 宏连续出现 6 次以上：模型在复杂区域上的重复崩坏（如 \cdots ×24）。
_REPEAT_RE = re.compile(r"(?:(\\cdots|\\vdots|\\ldots|\\dots|\\ddots|\\\\)\s*){6,}")
_ARRAY_BEGIN_RE = re.compile(r"\\begin\{array\}\{([^{}]*)\}")
# 字面花括号（\left\{ … \right. 里的 \{）不算配对结构，避免平衡误报。
_LITERAL_BRACE_OPEN = re.compile(r"(?<!\\)\\{")
_LITERAL_BRACE_CLOSE = re.compile(r"(?<!\\)\\}")
# CJK 及全角标点（数学模式里裸排会编译失败，需要包进 \text{}）。
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+")
_MATH_HINTS = (
    "\\frac",
    "\\begin",
    "\\left",
    "\\right",
    "\\sum",
    "\\int",
    "\\lim",
    "\\sqrt",
    "\\cdot",
    "^",
    "_",
    "=",
)


@dataclass
class RecognitionCandidate:
    task: str
    text: str
    variant: str = "original"
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "task": self.task,
            "variant": self.variant,
            "text": self.text,
        }
        if self.error:
            out["error"] = self.error
        return out


def clean_text(text: str | None) -> str:
    """Remove wrapper noise without changing mathematical content."""

    if not text:
        return ""
    value = str(text).replace("\r\n", "\n").strip()
    value = _LOC_RE.sub("", value).strip()
    value = _FENCE_RE.sub("", value).strip()
    for prefix in ("Formula Recognition:", "OCR:", "公式识别:"):
        if value.startswith(prefix):
            value = value[len(prefix) :].strip()
    # 对话式模型的开场白（实测 DeepSeek：「\text{以下是图片中数学公式对应的} LaTeX
    # \text{代码：}」）——不删就原样进讲义正文。只认首行、以冒号结尾。
    first, _, rest = value.partition("\n")
    if _CHATTER_RE.match(first.strip()):
        value = rest.strip()
    return value


def _spec_columns(spec: str) -> int:
    """array 列说明里的列数（|、@{}、p{..} 都按实际列算 1）。"""

    n = 0
    i = 0
    while i < len(spec):
        ch = spec[i]
        if ch in "clr":
            n += 1
            i += 1
        elif ch == "p" and i + 1 < len(spec) and spec[i + 1] == "{":
            depth = 1
            j = i + 2
            while j < len(spec) and depth:
                depth += spec[j] == "{"
                depth -= spec[j] == "}"
                j += 1
            n += 1
            i = j
        else:
            i += 1
    return n


def _split_array_rows(body: str) -> list[str]:
    """在**顶层**按 ``\\\\`` 切行：嵌套环境里的 ``\\\\``/``&`` 不算外层的。"""

    rows: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(body):
        if body.startswith("\\begin{", i):
            close = body.find("}", i + 7)
            if close < 0:
                buf.append(body[i:])
                break
            depth += 1
            j = close + 1
            buf.append(body[i:j])
            i = j
            continue
        if body.startswith("\\end{", i):
            close = body.find("}", i + 5)
            if close < 0:
                buf.append(body[i:])
                break
            depth = max(0, depth - 1)
            j = close + 1
            buf.append(body[i:j])
            i = j
            continue
        if depth == 0 and body.startswith("\\\\", i):
            rows.append("".join(buf))
            buf = []
            i += 2
            continue
        buf.append(body[i])
        i += 1
    rows.append("".join(buf))
    return rows


def _count_row_columns(row: str) -> int:
    depth = 0
    n_amps = 0
    i = 0
    while i < len(row):
        if row.startswith("\\begin{", i):
            depth += 1
            close = row.find("}", i + 7)
            if close < 0:
                break
            i = close + 1
            continue
        if row.startswith("\\end{", i):
            close = row.find("}", i + 5)
            if close < 0:
                break
            depth = max(0, depth - 1)
            i = close + 1
            continue
        if depth == 0 and row[i] == "&":
            n_amps += 1
        i += 1
    return n_amps + 1


def _widen_spec(spec: str, needed: int) -> str:
    have = _spec_columns(spec)
    if have >= needed or needed <= 1:
        return spec
    kinds = [c for c in spec if c in "clr"]
    fill = kinds[-1] if kinds else "c"
    return spec + fill * (needed - have)


_PREAMBLE_RE = re.compile(
    r"\\documentclass(?:\[[^\]]*\])?\{[^}]*\}|\\usepackage(?:\[[^\]]*\])?\{[^}]*\}"
    r"|\\(?:begin|end)\{document\}"
)


def clean_board_text(text: str | None) -> str:
    r"""``board`` 任务（逐行转写、行内 ``$…$``）的输出清洗。

    与 :func:`repair_latex` 不同，这里**不**把汉字包进 ``\text{}``——
    board 格式里汉字本来就在数学模式之外。只做三件事：

    1. 去掉模型偶尔吐出的文档导言（实测 data/1 有一块板整段带着
       ``\documentclass{article}\begin{document}``）和代码块围栏；
    2. 行间数学 ``\[…\]`` / ``$$…$$`` / ``\(…\)`` 统一成行内 ``$…$``
       （⑥ 把每条板书放进 ``\item``，只能用行内数学）；
    3. 去掉空行首尾空白，保留行结构（⑤ 按行拆证据）。
    """

    value = clean_text(text)
    value = _PREAMBLE_RE.sub("", value)
    value = re.sub(r"\$\$(.+?)\$\$", r"$\1$", value, flags=re.S)
    value = re.sub(r"\\\[(.+?)\\\]", r"$\1$", value, flags=re.S)
    value = re.sub(r"\\\((.+?)\\\)", r"$\1$", value, flags=re.S)
    lines = [ln.strip() for ln in value.splitlines()]
    out: list[str] = []
    for ln in lines:  # 连续空行折成一个（左右栏分隔）
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip()


def _strip_inline_math_delims(text: str) -> str:
    """display 数学（``\\[...\\]``）内部的 ``\\(``/``\\)`` 是非法嵌套，剥掉。"""

    value = text.strip()
    if value.startswith("\\(") and value.endswith("\\)"):
        return value[2:-2].strip()
    if "\\[" not in value:
        return value
    return value.replace("\\(", "").replace("\\)", "")


def _wrap_cjk_in_text(text: str) -> str:
    """把数学模式里的裸 CJK 片段包进 ``\\text{}``（已有的 \\text{} 段跳过）。"""

    if not _CJK_RE.search(text):
        return text
    protected: list[tuple[int, int]] = []
    i = 0
    while True:
        j = text.find("\\text{", i)
        if j < 0:
            break
        depth = 1
        k = j + len("\\text{")
        while k < len(text) and depth:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        protected.append((j, k))
        i = k
    out: list[str] = []
    pos = 0
    for a, b in protected:
        chunk = text[pos:a]
        out.append(_CJK_RE.sub(lambda m: "\\text{" + m.group(0) + "}", chunk))
        out.append(text[a:b])
        pos = b
    out.append(_CJK_RE.sub(lambda m: "\\text{" + m.group(0) + "}", text[pos:]))
    return "".join(out)


def repair_latex(text: str) -> str:
    """修掉模型输出的硬编译错，保持数学内容不变。

    三步：
      1. 剥掉 display 数学里非法嵌套的 ``\\(``/``\\)``；
      2. 数学模式里的裸 CJK 片段包进 ``\\text{}``；
      3. array 列说明比顶层 ``&`` 数窄时补宽（XeTeX 的 Extra
         alignment tab）。PaddleOCR-VL 常写 ``\\begin{array}{cc}`` 却在
         行里放 3-4 个 ``&``；嵌套环境递归处理、互不影响。
    """

    if not text:
        return ""
    value = _strip_inline_math_delims(text)
    value = _wrap_cjk_in_text(value)
    if "\\begin{array}" not in value:
        return value
    text = value

    out: list[str] = []
    i = 0
    while True:
        m = _ARRAY_BEGIN_RE.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i : m.start()])
        # 找配对的 \end{array}（只数 array 自身的嵌套）
        depth = 1
        j = m.end()
        while depth:
            probe = text.find("\\begin{array}", j)
            endp = text.find("\\end{array}", j)
            if endp < 0:
                break
            if 0 <= probe < endp:
                depth += 1
                j = probe + len("\\begin{array}")
            else:
                depth -= 1
                if depth:
                    j = endp + len("\\end{array}")
                else:
                    j = endp
        if depth:  # 找不到配对：原样保留
            out.append(text[m.start() :])
            break
        spec = m.group(1)
        body = text[m.end() : j]
        rows = _split_array_rows(body)
        needed = max((_count_row_columns(r) for r in rows), default=1)
        wide = _widen_spec(spec, needed)
        repaired_rows = [repair_latex(r) for r in rows]
        out.append(f"\\begin{{array}}{{{wide}}}")
        out.append("\\\\".join(repaired_rows))
        out.append("\\end{array}")
        i = j + len("\\end{array}")
    return "".join(out)


def latex_diagnostics(text: str) -> dict[str, object]:
    """Return deterministic diagnostics used for retry and candidate choice."""

    value = clean_text(text)
    # 字面 \{ \}（如 \left\{ ... \right.）不参与配对统计，否则必假阳性。
    open_curly = value.count("{") - len(_LITERAL_BRACE_OPEN.findall(value))
    close_curly = value.count("}") - len(_LITERAL_BRACE_CLOSE.findall(value))
    braces = {"{": open_curly, "}": close_curly}
    parens = {"(": value.count("("), ")": value.count(")")}
    brackets = {"[": value.count("["), "]": value.count("]")}
    env_open = value.count("\\begin{")
    env_close = value.count("\\end{")
    has_math = any(token in value for token in _MATH_HINTS)
    markers = sum(value.count(token) for token in _MATH_HINTS)
    balanced = (
        braces["{"] == braces["}"]
        and parens["("] == parens[")"]
        and brackets["["] == brackets["]"]
        and env_open == env_close
    )
    truncated = value.endswith(("\\", "{", "(", "[", "=", "+", "-", "→"))
    repetition = bool(_REPEAT_RE.search(value))
    return {
        "length": len(value),
        "has_math": has_math,
        "markers": markers,
        "balanced": balanced,
        "truncated": truncated,
        "repetition": repetition,
        "braces": braces,
        "parentheses": parens,
        "brackets": brackets,
        "environments": {"begin": env_open, "end": env_close},
    }


def infer_kind(text: str, hint: str = "") -> str:
    value = f"{hint} {text}".lower()
    if any(k in value for k in ("cases", "分段", "piecewise")):
        return "piecewise_function"
    if any(k in value for k in ("det", "行列式", "vmatrix", "\\left|")):
        return "determinant"
    if any(k in value for k in ("matrix", "pmatrix", "bmatrix", "矩阵")):
        return "matrix"
    if "\\hline" in value or (value.count("&") >= 2 and value.count("\\\\") >= 1):
        return "matrix"
    if any(k in value for k in ("linear", "system", "方程组", "\\begin{aligned}")):
        return "linear_system"
    if latex_diagnostics(text)["has_math"]:
        return "formula"
    return "text"


def candidate_score(candidate: RecognitionCandidate) -> float:
    value = clean_text(candidate.text)
    if not value:
        return -100.0
    diag = latex_diagnostics(value)
    score = min(20.0, len(value) / 40.0)
    if diag["balanced"]:
        score += 4.0
    else:
        score -= 7.0
    if diag["truncated"]:
        score -= 6.0
    if diag.get("repetition"):
        # 模型崩坏的典型症状：同一宏连写 6+ 次（如 \cdots ×24）。
        score -= 8.0
    if candidate.task == "formula" and diag["has_math"]:
        score += 6.0
    if candidate.task == "ocr" and not diag["has_math"]:
        score += 2.0
    if "<|" in value:
        score -= 12.0
    return score


def choose_candidate(candidates: Iterable[RecognitionCandidate]) -> RecognitionCandidate | None:
    items = [c for c in candidates if clean_text(c.text)]
    if not items:
        return None
    return max(items, key=candidate_score)


def _crop(image: np.ndarray, region: BoardRegion) -> np.ndarray:
    h, w = image.shape[:2]
    r = region.clipped(w, h)
    return image[r.y1 : r.y2, r.x1 : r.x2].copy()


_BOARD_LIST_ITEM = re.compile(
    r"^(?:[\u4e00-\u9fff]{1,8}：[ \t]*)?[1-9][0-9]?\)[ \t]+(?=[\u4e00-\u9fff])", re.M)
_SYMBOL_ITEM = re.compile(
    r"^(?:[\u4e00-\u9fff]{1,8}：[ \t]*)?([1-9][0-9]?)\)[ \t]+"
    r"(?=(?:\$[A-Za-z]\$[ \t]*)?[\u4e00-\u9fff])", re.M)


def _only_list_parentheses(text: str) -> bool:
    """仅排除中文枚举引起的误重读，保留原始证据及其复核标记。"""
    cleaned, count = _BOARD_LIST_ITEM.subn("", text)
    # 单符号开头的说明也可以是条目，但只信连续、从 1 起且至少三条的编号。
    if "$" in text and re.search(r"\)[ \t]+\$[A-Za-z]\$", text):
        numbers = [int(x) for x in _SYMBOL_ITEM.findall(text)]
        if len(numbers) >= 3 and numbers == list(range(1, len(numbers) + 1)):
            cleaned, count = _SYMBOL_ITEM.subn("", text)
    if not count or r"\begin{" in text or not latex_diagnostics(cleaned)["balanced"]:
        return False
    for line in cleaned.splitlines():
        if line.count("$") % 2:
            return False
        for part in line.split("$"):
            depth = 0
            for char in part:
                depth += (char == "(") - (char == ")")
                if depth < 0:
                    return False
            if depth:
                return False
    return True


def recognize_region(
    model: Any,
    image: np.ndarray,
    region: BoardRegion,
    *,
    task: str = "auto",
    retry: bool = True,
    max_retries: int = 1,
    verbose: bool = False,
    whole_board_api: bool = False,
) -> dict[str, object]:
    """Recognize one large region and return serializable diagnostics.

    ``auto`` starts with the mathematical task because the target dataset is
    dominated by matrices, determinants and equation systems.  Plain OCR is
    only used as a fallback when the formula result is empty or structurally
    broken.
    """

    crop = _crop(image, region)
    candidates: list[RecognitionCandidate] = []
    attempts = 0

    def run(task_name: str, pixels: np.ndarray, variant: str) -> None:
        nonlocal attempts
        attempts += 1
        try:
            text = model.recognize(pixels, task=task_name)
            cleaned = (clean_board_text(text) if task_name == "board"
                       else repair_latex(clean_text(text)))
            candidates.append(RecognitionCandidate(task_name, cleaned, variant=variant))
        except Exception as exc:  # model failure is recorded per region
            candidates.append(
                RecognitionCandidate(task_name, "", variant=variant, error=f"{type(exc).__name__}: {exc}")
            )

    if task not in {"auto", "formula", "ocr", "board"}:
        raise ValueError(f"unsupported board recognition task: {task!r}")
    first = "formula" if task == "auto" else task
    run(first, crop, "original")
    best = choose_candidate(candidates)

    def needs_retry() -> bool:
        if best is None:
            return True
        diag = latex_diagnostics(best.text)
        unbalanced = not diag["balanced"]
        if unbalanced and whole_board_api and first == "board" and _only_list_parentheses(best.text):
            unbalanced = False
        return bool(
            diag["truncated"]
            or unbalanced
            or diag.get("repetition")
            or len(clean_text(best.text)) < 2
        )

    if retry and needs_retry() and attempts <= max_retries + 1:
        enhanced = enhance_board(crop)
        run(first, enhanced, "enhanced")
        best = choose_candidate(candidates)

    # A formula result can be valid but still be the wrong task for a text
    # region.  Let OCR compete only after formula attempts are poor.
    if task == "auto" and (best is None or candidate_score(best) < 3.0):
        run("ocr", crop, "original")
        best = choose_candidate(candidates)

    if verbose and best is not None:
        print(f"    {region.region_id} {best.task}/{best.variant}: {best.text[:100]}")

    selected = (best.text if best and best.task == "board"
                else clean_text(best.text) if best else "")
    diag = latex_diagnostics(selected)
    return {
        "id": region.region_id,
        "bbox": list(region.bbox),
        "source": region.source,
        "kind": infer_kind(selected, region.text_hint),
        "task": best.task if best else None,
        "variant": best.variant if best else None,
        "text": selected,
        "latex": selected if best and best.task == "formula" else None,
        "diagnostics": diag,
        "needs_review": (
            best is None
            or not bool(diag["balanced"])
            or bool(diag["truncated"])
            or bool(diag.get("repetition"))
            or candidate_score(best) < 3.0
        ),
        "attempts": attempts,
        "candidates": [c.to_dict() for c in candidates],
    }


# -*- coding: utf-8 -*-
"""在临时副本 notes.annotated.tex 中为未消解的校验疑点添加红色下划线与红色问号标注。

设计原则：
1. 绝不修改正式 notes.tex：所有红色标注仅写入 notes.annotated.tex，供 ⑦ 编译出带标红的 PDF；
2. 仅标注 content_review.json 中未消解的 confirmed_errors（不标 pending）；
3. 行内安全文本优先用 \\lreviewmark{N}{原文片段}（红色下划线 + 红色上标 ?N），
   行间公式 / 环境 / 复杂行安全回退为块后红色横线与 ?N 提示 \\lreviewblock{N}，确保零编译报错；
4. 文末自动附加「内容校验待确认疑点清单」页，列出每一处 ?N 的行号、类型、原文片段、原因与复核线索；
5. 写入 .review_annotated.json 侧车元数据，供客户端展示「⚠ N 处待确认」角标与一键清除红标重编干净版 PDF。
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ANNOTATION_META_NAME = ".review_annotated.json"
ANNOTATED_TEX_NAME = "notes.annotated.tex"

_PREAMBLE_MACROS = (
    "% --- Lecture2Tex content review markers (temporary annotated build) ---\n"
    r"\providecommand{\lreviewmark}[2]{"
    r"\CJKunderline[format=\color{red!80!black}]{#2}"
    r"\textsuperscript{\textcolor{red!85!black}{\textbf{?#1}}}}"
    "\n"
    r"\providecommand{\lreviewblock}[1]{"
    r"\par\nopagebreak\vspace{-4pt}\noindent"
    r"{\color{red!80!black}\rule{\linewidth}{0.9pt}}"
    r"\par\nopagebreak\vspace{-6pt}\noindent\hfill"
    r"{\footnotesize\textcolor{red!85!black}{\textbf{?#1（上方公式/段落待确认，见文末清单）}}}"
    r"\par\medskip}"
    "\n"
)

_BLOCK_ENVS = frozenset({
    "equation", "equation*",
    "align", "align*", "alignat", "alignat*",
    "gather", "gather*", "multline", "multline*",
    "flalign", "flalign*", "eqnarray", "eqnarray*",
    "split", "cases", "dcases", "array",
    "matrix", "pmatrix", "bmatrix", "vmatrix", "Bmatrix", "Vmatrix",
    "tabular", "tabular*", "tabularx", "longtable",
    "figure", "figure*", "table", "table*",
    "tikzpicture", "verbatim", "lstlisting", "minted",
})

_UNSAFE_LINE_PREFIXES = (
    r"\section", r"\subsection", r"\subsubsection", r"\paragraph", r"\subparagraph",
    r"\chapter", r"\title", r"\author", r"\date", r"\maketitle",
    r"\caption", r"\begin", r"\end", r"\label", r"\includegraphics",
    r"\adjustbox", r"\documentclass", r"\usepackage", r"\newcommand",
    r"\renewcommand", r"\providecommand", r"\definecolor", r"\centering",
    r"\hline", r"\toprule", r"\midrule", r"\bottomrule",
    "$$", r"\[", r"\]", "%",
)

_UNSAFE_INLINE_TOKENS = (
    r"\\", r"\par", r"\begin{", r"\end{", r"\item", r"\footnote",
    r"\caption", r"\section", r"\subsection", r"\subsubsection",
    r"\label{", r"\ref{", r"\eqref{", r"\cite{", r"\href{", r"\url{",
    r"\includegraphics", r"\adjustbox", r"\textcolor", r"\color",
    r"\textbf", r"\emph", r"\textit", r"\texttt", r"\underline",
    "$$", r"\[", r"\]", "&",
)

_BEGIN_ENV_RE = re.compile(r"\\begin\{([^}]+)\}")
_END_ENV_RE = re.compile(r"\\end\{([^}]+)\}")
_USEPKG_XCOLOR_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bxcolor\b[^}]*\}")
_USEPKG_FNTEF_RE = re.compile(r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\bxeCJKfntef\b[^}]*\}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_UNICODE_MATH_MAP: dict[str, str] = {
    # 小写希腊字母
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
    "ε": r"\varepsilon", "ϵ": r"\epsilon", "ζ": r"\zeta", "η": r"\eta",
    "θ": r"\theta", "ϑ": r"\vartheta", "ι": r"\iota", "κ": r"\kappa",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi",
    "π": r"\pi", "ϖ": r"\varpi", "ρ": r"\rho", "ϱ": r"\varrho",
    "σ": r"\sigma", "ς": r"\varsigma", "τ": r"\tau", "υ": r"\upsilon",
    "φ": r"\varphi", "ϕ": r"\phi", "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega",
    # 大写希腊字母
    "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda",
    "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma", "Υ": r"\Upsilon",
    "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
    # 黑板粗体
    "ℝ": r"\mathbb{R}", "ℂ": r"\mathbb{C}", "ℚ": r"\mathbb{Q}",
    "ℤ": r"\mathbb{Z}", "ℕ": r"\mathbb{N}", "𝔽": r"\mathbb{F}",
    "ℍ": r"\mathbb{H}", "ℙ": r"\mathbb{P}",
    # 关系与运算符
    "≠": r"\neq", "≤": r"\le", "≥": r"\ge", "⩽": r"\leqslant", "⩾": r"\geqslant",
    "≈": r"\approx", "≡": r"\equiv", "≢": r"\not\equiv", "∼": r"\sim", "≃": r"\simeq",
    "≅": r"\cong", "∝": r"\propto", "±": r"\pm", "∓": r"\mp", "×": r"\times",
    "÷": r"\div", "·": r"\cdot", "⋅": r"\cdot", "∘": r"\circ", "∗": r"\ast",
    "⊕": r"\oplus", "⊗": r"\otimes", "∞": r"\infty", "∂": r"\partial", "∇": r"\nabla",
    "∑": r"\sum", "∏": r"\prod", "∫": r"\int", "∮": r"\oint",
    "∈": r"\in", "∉": r"\notin", "∋": r"\ni", "⊂": r"\subset", "⊃": r"\supset",
    "⊆": r"\subseteq", "⊇": r"\supseteq", "⊊": r"\subsetneq", "⊋": r"\supsetneq",
    "∪": r"\cup", "∩": r"\cap", "∅": r"\emptyset", "∖": r"\setminus",
    "∀": r"\forall", "∃": r"\exists", "∄": r"\nexists", "¬": r"\neg",
    "∧": r"\wedge", "∨": r"\vee", "⇒": r"\Rightarrow", "⇐": r"\Leftarrow",
    "⇔": r"\Leftrightarrow", "→": r"\to", "←": r"\leftarrow", "↔": r"\leftrightarrow",
    "↦": r"\mapsto", "↪": r"\hookrightarrow", "∣": r"\mid", "∤": r"\nmid",
    "⊥": r"\perp", "∥": r"\parallel", "∠": r"\angle", "°": r"^{\circ}",
    "−": "-", "∗": r"\ast", "ℓ": r"\ell",
    # 常见上标
    "⁰": r"^{0}", "¹": r"^{1}", "²": r"^{2}", "³": r"^{3}", "⁴": r"^{4}",
    "⁵": r"^{5}", "⁶": r"^{6}", "⁷": r"^{7}", "⁸": r"^{8}", "⁹": r"^{9}",
    "⁺": r"^{+}", "⁻": r"^{-}", "ⁿ": r"^{n}",
}


def _consume_sqrt(s: str, i: int) -> tuple[str, int]:
    """解析根号 √ 及其紧随参数：√(x+1) / √{x+1} / √2 / √x → \\sqrt{...}。"""
    n = len(s)
    j = i + 1
    if j < n and s[j] in "({":
        open_ch = s[j]
        close_ch = ")" if open_ch == "(" else "}"
        depth = 0
        k = j
        while k < n:
            if s[k] == open_ch:
                depth += 1
            elif s[k] == close_ch:
                depth -= 1
                if depth == 0:
                    inner = convert_unicode_math(s[j + 1:k], in_math=True)
                    return r"\sqrt{" + inner + "}", k + 1
            k += 1
    # 单个变量/数字/希腊字母（如 √2、√d_i、√α）
    if j < n:
        m = re.match(r"(?:[A-Za-z0-9]+(?:_[A-Za-z0-9{}]+)?|[" + "".join(re.escape(c) for c in _UNICODE_MATH_MAP) + r"])", s[j:])
        if m:
            inner = convert_unicode_math(m.group(0), in_math=True)
            return r"\sqrt{" + inner + "}", j + len(m.group(0))
    return r"\sqrt{}", j


def convert_unicode_math(text: str, *, in_math: bool = False) -> str:
    """上下文感知的 Unicode 数学符号转换：区分文本环境与数学环境。

    - 在已有数学环境（``$...$``、``$$...$$``、``\\[...\\]``、``\\(...\\)``）内直接转为
      LaTeX 命令，**绝不**重复包裹 ``$...$``；
    - 在文本环境内按需包裹 ``$...$``；
    - 正确处理带参数的 ``√``（如 ``√(x+1)`` → ``$\\sqrt{x+1}$``，数学环境内为 ``\\sqrt{x+1}``）。
    """
    if not text:
        return ""
    out: list[str] = []
    i = 0
    n = len(text)
    math_delim: str | None = "$" if in_math else None

    while i < n:
        ch = text[i]
        # 跳过已转义字符
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if not in_math:
                if math_delim is None and nxt in "([":
                    math_delim = r"\)" if nxt == "(" else r"\]"
                    out.append(text[i:i + 2])
                    i += 2
                    continue
                if math_delim in (r"\)", r"\]") and text[i:i + 2] == math_delim:
                    math_delim = None
                    out.append(text[i:i + 2])
                    i += 2
                    continue
            out.append(text[i:i + 2])
            i += 2
            continue

        # 跟踪 $ / $$ 定界符（仅当未由调用方强制 in_math 时）
        if not in_math and ch == "$":
            if i + 1 < n and text[i + 1] == "$":
                if math_delim is None:
                    math_delim = "$$"
                elif math_delim == "$$":
                    math_delim = None
                out.append("$$")
                i += 2
                continue
            if math_delim is None:
                math_delim = "$"
            elif math_delim == "$":
                math_delim = None
            out.append("$")
            i += 1
            continue

        cur_in_math = in_math or (math_delim is not None)
        if ch == "√":
            cmd, next_i = _consume_sqrt(text, i)
            out.append(cmd if cur_in_math else f"${cmd}$")
            i = next_i
            continue

        if ch in _UNICODE_MATH_MAP:
            cmd = _UNICODE_MATH_MAP[ch]
            if cur_in_math:
                # 防止 \alpha 后紧跟字母粘连
                need_space = cmd.startswith("\\") and (i + 1 < n) and text[i + 1].isalpha()
                out.append(cmd + (" " if need_space else ""))
            else:
                out.append(f"${cmd}$")
            i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def _tex_escape(s: str, *, max_len: int = 0) -> str:
    """将任意文本安全转义为 LaTeX 正文，防止 LLM 评审文案触发编译语法错误或 Unicode 缺字。"""
    text = str(s or "").replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text).strip()
    if max_len > 0 and len(text) > max_len:
        text = text[: max_len - 1].rstrip() + "…"
    replacements = {
        "\\": r"\textbackslash{}",
        "{": r"\{",
        "}": r"\}",
        "$": r"\$",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    escaped = "".join(replacements.get(ch, ch) for ch in text)
    # 转义后所有原始 $ 已成 \$，此时按纯文本环境将裸 Unicode 数学/希腊符安全转为 $...$
    return convert_unicode_math(escaped, in_math=False)


def _strip_comment(line: str) -> str:
    """返回一行中未转义 % 之前的代码部分。"""
    escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "%":
            return line[:i]
    return line


def _balanced_braces_and_math(text: str) -> bool:
    """检查片段中的 {} 是否配平且未转义 $ 成对，避免拆断命令或数学模式。"""
    depth = 0
    dollars = 0
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
        elif ch == "$":
            dollars += 1
    return depth == 0 and (dollars % 2 == 0)


def _is_safe_inline_snippet(snippet: str) -> bool:
    s = snippet.strip()
    if len(s) < 2:
        return False
    if "\n" in s or "\r" in s:
        return False
    # 含行内数学 $...$ 时，xeCJKfntef 的 \CJKunderline 可能影响复杂数学公式盒或断行，
    # 保守起见含 $ 的片段一律走块级红线标注意外零风险；纯中文/英文正文走精准行内红下划线。
    if "$" in s:
        return False
    for tok in _UNSAFE_INLINE_TOKENS:
        if tok in s:
            return False
    return _balanced_braces_and_math(s)


def _compute_line_contexts(lines: list[str]) -> list[dict[str, Any]]:
    """逐行扫描 LaTeX 环境栈与行间数学状态（1-based 索引对应 lines[i]）。"""
    contexts: list[dict[str, Any]] = []
    env_stack: list[str] = []
    in_dollar_display = False
    in_bracket_display = False
    in_adjustbox = False
    adjustbox_depth = 0

    for raw in lines:
        code = _strip_comment(raw)
        stripped = code.strip()
        starts_in_block = (
            any(e in _BLOCK_ENVS for e in env_stack)
            or in_dollar_display
            or in_bracket_display
            or in_adjustbox
        )
        line_envs_before = list(env_stack)

        # 更新环境栈
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", code):
            kind, name = m.group(1), m.group(2).strip()
            if kind == "begin":
                env_stack.append(name)
            else:
                for k in range(len(env_stack) - 1, -1, -1):
                    if env_stack[k] == name:
                        env_stack.pop(k)
                        break

        # 更新 $$...$$ 状态（计数未转义 $$ 出现次数）
        dd_count = len(re.findall(r"(?<!\\)\$\$", code))
        if dd_count % 2 == 1:
            in_dollar_display = not in_dollar_display

        # 更新 \[ ... \] 状态
        if re.search(r"(?<!\\)\\\[", code):
            in_bracket_display = True
        if re.search(r"(?<!\\)\\\]", code):
            in_bracket_display = False

        # 更新 \adjustbox{...}{...} 状态（常见跨行大图/长公式包装）
        if not in_adjustbox and r"\adjustbox" in code:
            in_adjustbox = True
            adjustbox_depth = 0
        if in_adjustbox:
            escaped = False
            for ch in code:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == "{":
                    adjustbox_depth += 1
                elif ch == "}":
                    adjustbox_depth -= 1
            if adjustbox_depth <= 0 and "}" in code:
                in_adjustbox = False
                adjustbox_depth = 0

        ends_in_block = (
            any(e in _BLOCK_ENVS for e in env_stack)
            or in_dollar_display
            or in_bracket_display
            or in_adjustbox
        )
        is_block_line = starts_in_block or ends_in_block or bool(
            re.search(r"(?<!\\)\$\$|(?<!\\)\\\[|(?<!\\)\\\]", code)
        )
        contexts.append({
            "in_block": is_block_line,
            "ends_in_block": ends_in_block,
            "envs_before": line_envs_before,
            "envs_after": list(env_stack),
            "stripped": stripped,
        })
    return contexts


def _find_target_line(lines: list[str], tex_line: int, quote: str,
                      doc_start_idx: int, doc_end_idx: int) -> int | None:
    """将 1-based tex_line 映射到正文 0-based 索引，必要时在 ±3 行内按 quote 精确定位。"""
    n = len(lines)
    if n == 0 or doc_end_idx <= doc_start_idx:
        return None
    q = str(quote or "").strip()
    if tex_line and 1 <= tex_line <= n:
        base = tex_line - 1
        if doc_start_idx < base < doc_end_idx:
            if q and q in lines[base]:
                return base
            if q:
                for delta in (-1, 1, -2, 2, -3, 3):
                    cand = base + delta
                    if doc_start_idx < cand < doc_end_idx and q in lines[cand]:
                        return cand
            return base
    # 若 tex_line 缺失或越界，尝试全文按 quote 搜索
    if len(q) >= 4:
        for i in range(doc_start_idx + 1, doc_end_idx):
            if q in lines[i]:
                return i
    return None


def _find_block_anchor(idx: int, contexts: list[dict[str, Any]], doc_end_idx: int) -> int:
    """若目标行位于块级环境（公式/表格/图/adjustbox）内，向下找到该块结束行作为安全锚点。"""
    cur = idx
    while cur < doc_end_idx - 1 and contexts[cur]["ends_in_block"]:
        cur += 1
    return cur


def _try_inline_mark(line: str, quote: str, mark_num: int, ctx: dict[str, Any]) -> str | None:
    """尝试在行内精准套红下划线与 ?N；任一安全条件不满足即返回 None 改走块级回退。"""
    if ctx["in_block"]:
        return None
    code = _strip_comment(line)
    stripped = code.strip()
    if not stripped:
        return None
    for pref in _UNSAFE_LINE_PREFIXES:
        if stripped.startswith(pref):
            return None
    # 避免把已经加过标红的行嵌套二次加标导致语法破坏
    if r"\lreviewmark{" in code:
        return None

    q = str(quote or "").strip()
    candidates: list[str] = []
    if q:
        candidates.append(q)
        # 去掉模型引用时偶尔带上的列表前缀
        q_no_item = re.sub(r"^\\item\s*", "", q).strip()
        if q_no_item and q_no_item != q:
            candidates.append(q_no_item)

    for cand in candidates:
        if not _is_safe_inline_snippet(cand):
            continue
        pos = code.find(cand)
        if pos >= 0:
            wrapped = rf"\lreviewmark{{{mark_num}}}{{{cand}}}"
            return line[:pos] + wrapped + line[pos + len(cand):]
    return None


def _inject_preamble(preamble: str) -> str:
    """确保导言区加载 xcolor、xeCJKfntef 与红标宏定义。"""
    additions: list[str] = []
    if not _USEPKG_XCOLOR_RE.search(preamble):
        additions.append(r"\usepackage{xcolor}")
    if not _USEPKG_FNTEF_RE.search(preamble):
        additions.append(r"\usepackage{xeCJKfntef}")
    if r"\lreviewmark" not in preamble:
        additions.append(_PREAMBLE_MACROS.rstrip("\n"))
    if not additions:
        return preamble
    sep = "\n" if preamble.endswith("\n") else "\n\n"
    return preamble + sep + "\n".join(additions) + "\n"


def _build_appendix(items: list[dict[str, Any]]) -> str:
    """生成文末「内容校验待确认疑点清单」分页。"""
    n = len(items)
    lines = [
        "",
        "% --- Lecture2Tex content review appendix (temporary annotated build) ---",
        r"\clearpage",
        r"\section*{内容校验待确认疑点清单}",
        r"\addcontentsline{toc}{section}{内容校验待确认疑点清单}",
        (
            r"{\small\color{black!70}"
            f"本讲义在自动内容校验阶段检测到以下 \\textbf{{{n}}} 处尚未自动消解的疑点，"
            r"已在正文对应位置以\textcolor{red!80!black}{红色下划线与红色问号（?1\textasciitilde ?"
            f"{n}"
            r"）}标出。原 \texttt{notes.tex} 源码保持干净未改动；核对无误或修订后，"
            r"可在客户端一键「消除红标并重编干净版 PDF」。\par}"
        ),
        r"\medskip",
        r"\begin{enumerate}",
    ]
    for it in items:
        idx = it["index"]
        tex_line = it.get("tex_line") or 0
        cat_label = _tex_escape(it.get("category_label") or it.get("category") or "待确认疑点")
        section = _tex_escape(it.get("section") or "", max_len=80)
        quote = _tex_escape(it.get("quote") or "", max_len=160)
        reason = _tex_escape(it.get("reason") or "", max_len=320)
        check = _tex_escape(it.get("check") or "", max_len=240)

        loc_parts = []
        if tex_line > 0:
            loc_parts.append(f"第 {tex_line} 行")
        if section:
            loc_parts.append(section)
        loc_str = " · ".join(loc_parts) if loc_parts else "正文待确认位置"

        lines.append(
            r"  \item[\textcolor{red!85!black}{\textbf{?"
            + str(idx)
            + r"}}] \textbf{"
            + loc_str
            + r"}（"
            + cat_label
            + "）"
        )
        if quote:
            lines.append(rf"    \par\noindent\textbf{{原文片段}}：\texttt{{{quote}}}")
        if reason:
            lines.append(rf"    \par\noindent\textbf{{疑点说明}}：{reason}")
        if check:
            lines.append(rf"    \par\noindent\textbf{{复核线索}}：{check}")
        lines.append(r"    \vspace{4pt}")
    lines.append(r"\end{enumerate}")
    lines.append("")
    return "\n".join(lines)


def clear_annotation_artifacts(work_dir: Path) -> None:
    """删除临时红标源码与侧车元数据（不影响干净原稿 notes.tex）。"""
    work = Path(work_dir)
    for name in (ANNOTATED_TEX_NAME, ANNOTATION_META_NAME):
        p = work / name
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def annotate_lecture(
    work_dir: Path,
    *,
    out_tex: Path | None = None,
    state: str = "errors",
) -> dict[str, Any]:
    """读取 work_dir/notes.tex 与 content_review.json，生成带红标的临时 TeX 与侧车清单。

    绝不修改 work_dir/notes.tex。若没有 confirmed_errors，则清理旧标红产物并返回 count=0。
    """
    work = Path(work_dir)
    notes_path = work / "notes.tex"
    report_path = work / "content_review.json"
    target_tex = Path(out_tex) if out_tex else (work / ANNOTATED_TEX_NAME)

    if not notes_path.is_file():
        raise FileNotFoundError(f"找不到讲义源码：{notes_path}")
    if not report_path.is_file():
        raise FileNotFoundError(f"找不到内容校验报告：{report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    confirmed = report.get("confirmed_errors") or []
    if not isinstance(confirmed, list) or not confirmed:
        clear_annotation_artifacts(work)
        return {"annotated": False, "count": 0, "out_tex": None, "meta_path": None}

    raw_bytes = notes_path.read_bytes()
    notes_sha = _sha256_bytes(raw_bytes)
    if state == "manual" and (report.get("status") != "errors"
                              or (report.get("notes") or {}).get("sha256") != notes_sha):
        raise ValueError("校验报告已过期，请重新校验")
    tex_text = raw_bytes.decode("utf-8", errors="replace")

    begin_match = re.search(r"\\begin\{document\}", tex_text)
    end_match = re.search(r"\\end\{document\}", tex_text)
    if not begin_match or not end_match or end_match.start() <= begin_match.end():
        raise ValueError("notes.tex 缺少完整的 \\begin{document} ... \\end{document} 结构")

    lines = tex_text.splitlines()
    doc_start_idx = tex_text[: begin_match.start()].count("\n")
    doc_end_idx = tex_text[: end_match.start()].count("\n")

    contexts = _compute_line_contexts(lines)
    # 按行号升序排序，保证正文中 ?1, ?2, ... 顺序与文末清单一致
    ordered_errors = sorted(
        enumerate(confirmed),
        key=lambda pair: (
            int(pair[1].get("tex_line") or pair[1].get("line") or 10**9),
            pair[0],
        ),
    )

    out_lines = list(lines)
    block_marks_after: dict[int, list[int]] = {}
    recorded_items: list[dict[str, Any]] = []

    for mark_num, (_, err) in enumerate(ordered_errors, start=1):
        tex_line = int(err.get("tex_line") or err.get("line") or 0)
        quote = str(err.get("quote") or "").strip()
        target_idx = _find_target_line(lines, tex_line, quote, doc_start_idx, doc_end_idx)
        mode = "appendix_only"
        anchor_line = tex_line

        if target_idx is not None:
            marked = _try_inline_mark(out_lines[target_idx], quote, mark_num, contexts[target_idx])
            if marked is not None:
                out_lines[target_idx] = marked
                mode = "inline"
                anchor_line = target_idx + 1
            else:
                anchor_idx = _find_block_anchor(target_idx, contexts, doc_end_idx)
                block_marks_after.setdefault(anchor_idx, []).append(mark_num)
                mode = "block"
                anchor_line = anchor_idx + 1

        recorded_items.append({
            "index": mark_num,
            "tex_line": tex_line,
            "anchor_line": anchor_line,
            "mode": mode,
            "section": str(err.get("section") or ""),
            "subsection": str(err.get("subsection") or ""),
            "category": str(err.get("category") or ""),
            "category_label": str(err.get("category_label") or err.get("category") or "待确认疑点"),
            "quote": quote,
            "reason": str(err.get("reason") or ""),
            "check": str(err.get("check") or ""),
            "confidence": str(err.get("confidence") or ""),
        })

    # 按行组装正文：导言区注入宏，正文行后追加块级红线，\end{document} 前追加文末清单
    preamble_raw = "\n".join(out_lines[:doc_start_idx])
    preamble_new = _inject_preamble(preamble_raw)

    body_out: list[str] = []
    for i in range(doc_start_idx, doc_end_idx):
        body_out.append(out_lines[i])
        if i in block_marks_after:
            nums = block_marks_after[i]
            label = ", ?".join(str(x) for x in nums)
            body_out.append(rf"\lreviewblock{{{label}}}")

    appendix = _build_appendix(recorded_items)
    tail_out = "\n".join(out_lines[doc_end_idx:])

    final_tex = preamble_new + "\n".join(body_out) + "\n" + appendix + tail_out + "\n"
    target_tex.write_text(final_tex, encoding="utf-8")

    meta = {
        "schema_version": 1,
        "notes_sha256": notes_sha,
        "state": str(state or "errors"),
        "count": len(recorded_items),
        "annotated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "items": recorded_items,
    }
    meta_path = work / ANNOTATION_META_NAME
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "annotated": True,
        "count": len(recorded_items),
        "out_tex": str(target_tex),
        "meta_path": str(meta_path),
        "inline_count": sum(1 for x in recorded_items if x["mode"] == "inline"),
        "block_count": sum(1 for x in recorded_items if x["mode"] == "block"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="为 content_review.json 中未消解的 confirmed_errors 生成带红标的临时 notes.annotated.tex"
    )
    ap.add_argument("work_dir", type=Path, help="讲次工作目录（含 notes.tex 与 content_review.json）")
    ap.add_argument("--out", type=Path, default=None, help="输出标注版 TeX 路径（默认 <work_dir>/notes.annotated.tex）")
    ap.add_argument("--state", default="errors", help="校验状态词（写入 .review_annotated.json）")
    ap.add_argument("--clear", action="store_true", help="清理临时标红源码与侧车元数据后退出")
    args = ap.parse_args(argv)

    if args.clear:
        clear_annotation_artifacts(args.work_dir)
        return 0

    try:
        res = annotate_lecture(args.work_dir, out_tex=args.out, state=args.state)
    except Exception as exc:
        print(f"❌ 生成红标 TeX 失败：{exc}", file=sys.stderr)
        return 1

    if res["annotated"]:
        print(
            f"  ⚠️ 已在临时副本中标注 {res['count']} 处待确认疑点"
            f"（行内红下划线 {res['inline_count']} 处，块级红线 {res['block_count']} 处）"
            f" -> {res['out_tex']}"
        )
    else:
        print("  ℹ️ 无未消解 confirmed_errors，跳过标红")
        if args.state == "manual":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# -*- coding: utf-8 -*-
"""纯语音总结 Markdown → Lecture2TeX 风格 LaTeX（含可点击时间戳）→ PDF。

排版规范与仓库 steps/06_json_to_tex/notes.tex 保持一致：
- ctexart (11pt, margin=2.5cm)、amsmath/amssymb/amsthm/mathtools、adjustbox、hyperref、fancyhdr；
- 正文顶部附目录与黄色「时间戳用法」提示条；
- 时间戳使用 Lecture2TeX 同款 \\tsmarkcopy{mm:ss}{正文} 与蓝色 \\scriptsize[mm:ss] 标签；
- 编译复用 steps/07_tex_to_pdf/tex_to_pdf.py（tectonic + 安全兜底）。
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from .config import ROOT

REPO_ROOT = ROOT.parent
TEX_TO_PDF_SCRIPT = REPO_ROOT / "steps" / "07_tex_to_pdf" / "tex_to_pdf.py"

_STX, _ETX = "\x02", "\x03"

# 与 steps/06_json_to_tex/build_tex_boards.py 保持一致的时间戳宏与版式导言
_PREAMBLE_TPL = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\setcounter{MaxMatrixCols}{32}
\DeclareMathOperator{\rank}{rank}
\usepackage{geometry}
\usepackage{graphicx}
\usepackage{adjustbox}
\usepackage{booktabs}
\setlength{\emergencystretch}{3em}
\sloppy
\geometry{margin=2.5cm}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{ocgx2}
\usepackage{zref-savepos}
\usepackage{eso-pic}
\hypersetup{hidelinks}
\newcounter{tsstamp}
\makeatletter
\newcommand{\tstamp}[2]{%
  \stepcounter{tsstamp}%
  \edef\ts@id{ts-\thetsstamp}%
  \zsavepos{\ts@id}%
  \switchocg{\ts@id}{%
    \colorbox{blue!10}{\footnotesize\,\,\textcolor{blue!55!black}{#1}}}%
  \expandafter\gdef\csname ts@text@\ts@id\endcsname{#2}%
  \begingroup\edef\x{\endgroup
    \noexpand\AddToShipoutPictureFG*{\noexpand\ts@draw{\ts@id}}}\x
  \,\,%
}
\newcommand{\ts@draw}[1]{%
  \setlength{\@tempdima}{\zposx{#1}sp}%
  \ifdim\@tempdima>.55\paperwidth \setlength{\@tempdima}{.55\paperwidth}\fi
  \put(\strip@pt\dimexpr\@tempdima-2em\relax,%
       \strip@pt\dimexpr\zposy{#1}sp-6pt\relax){%
    \begin{ocg}{#1}{#1}{0}%
    \makebox[0pt][l]{\raisebox{-\height}{\fcolorbox{black!30}{yellow!8}{%
      \parbox[t]{.4\paperwidth}{\footnotesize\csname ts@text@#1\endcsname}}}}%
    \end{ocg}}}
\makeatother
\newcommand{\tsmarkcopy}[2]{%
  \href{javascript:app.clipboard.setString('#1')}{#2\,\,{\textcolor{blue!55!black}{\scriptsize[#1]}}}}
\newcommand{\tsmark}[3]{%
  \hyperlink{#1}{#3\,\,{\textcolor{blue!55!black}{\scriptsize[#2]}}}}
\newcommand{\tsbadge}[1]{%
  \,\,{\href{javascript:app.clipboard.setString('#1')}{\textcolor{blue!55!black}{\scriptsize[#1]}}}}

\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\tiny\color{gray} <<PROVENANCE>>}
\newtheorem{definition}{定义}[section]
\newtheorem{theorem}{定理}[section]
\newtheorem{lemma}{引理}[section]
\newtheorem{corollary}{推论}[section]
\newtheorem{proposition}{命题}[section]
\newtheorem{example}{例}[section]
\newtheorem{remark}{注}[section]
\newtheorem{exercise}{练习}[section]
\newtheorem{problem}{问题}[section]
\newtheorem{claim}{断言}[section]
\title{<<TITLE>>}
\author{<<AUTHOR>>}
\date{}
\begin{document}
\maketitle

{\small\tableofcontents}\medskip

\noindent\colorbox{yellow!20}{\parbox{\dimexpr\linewidth-2\fboxsep}{\small\textbf{时间戳用法：}点击正文句子或句末蓝色时间戳 \textcolor{blue!55!black}{\scriptsize[mm:ss]}，即可复制或精准定位对应视频时刻。}}

<<BODY>>

\end{document}
"""

# 常见 Unicode 数学/希腊符号 → 安全 LaTeX（避免 XeTeX/ctex 缺字框）
_UNICODE_MATH_MAP: dict[str, str] = {
    "∈": r"\in", "∉": r"\notin", "∀": r"\forall", "∃": r"\exists",
    "∅": r"\emptyset", "≠": r"\neq", "≤": r"\le", "≥": r"\ge",
    "≈": r"\approx", "≡": r"\equiv", "±": r"\pm", "∓": r"\mp",
    "×": r"\times", "÷": r"\div", "·": r"\cdot", "∘": r"\circ",
    "→": r"\to", "←": r"\leftarrow", "↔": r"\leftrightarrow",
    "⇒": r"\Rightarrow", "⇐": r"\Leftarrow", "⇔": r"\Leftrightarrow",
    "↦": r"\mapsto", "⊆": r"\subseteq", "⊂": r"\subset",
    "⊇": r"\supseteq", "⊃": r"\supset", "∪": r"\cup", "∩": r"\cap",
    "∞": r"\infty", "∑": r"\sum", "∏": r"\prod", "∫": r"\int",
    "√": r"\sqrt{}", "∂": r"\partial", "∇": r"\nabla",
    "⊥": r"\perp", "∥": r"\parallel", "∠": r"\angle", "°": r"^\circ",
    "ℝ": r"\mathbb{R}", "ℂ": r"\mathbb{C}", "ℚ": r"\mathbb{Q}",
    "ℤ": r"\mathbb{Z}", "ℕ": r"\mathbb{N}", "𝔽": r"\mathbb{F}",
    "ℵ": r"\aleph", "ℓ": r"\ell",
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
    "ε": r"\varepsilon", "ϵ": r"\epsilon", "ζ": r"\zeta", "η": r"\eta",
    "θ": r"\theta", "ι": r"\iota", "κ": r"\kappa", "λ": r"\lambda",
    "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi", "π": r"\pi",
    "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau", "υ": r"\upsilon",
    "φ": r"\varphi", "ϕ": r"\phi", "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega",
    "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda",
    "Ξ": r"\Xi", "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi",
    "Ψ": r"\Psi", "Ω": r"\Omega",
    "⁰": r"^{0}", "¹": r"^{1}", "²": r"^{2}", "³": r"^{3}", "⁴": r"^{4}",
    "⁵": r"^{5}", "⁶": r"^{6}", "⁷": r"^{7}", "⁸": r"^{8}", "⁹": r"^{9}",
    "⁻": r"^{-}", "⁺": r"^{+}",
    "₀": r"_{0}", "₁": r"_{1}", "₂": r"_{2}", "₃": r"_{3}", "₄": r"_{4}",
    "₅": r"_{5}", "₆": r"_{6}", "₇": r"_{7}", "₈": r"_{8}", "₉": r"_{9}",
}
_UNICODE_PROSE_RE = re.compile("[" + "".join(re.escape(k) for k in _UNICODE_MATH_MAP) + "]")

# 时间戳：支持 05:30、1:05:30、05:30-12:10、[00:00]-[00:05] 等
_TS_ATOM = r"\d{1,2}:\d{2}(?::\d{2})?"
_TS_SPAN = rf"{_TS_ATOM}(?:\s*[-–—~至]\s*{_TS_ATOM})?"
_TS_TRAIL_RE = re.compile(
    rf"""^(?P<body>.+?)\s*
    (?:
        [（(]\s*(?:\[?(?P<t1>{_TS_ATOM})\]?(?:\s*[-–—~至]\s*\[?(?P<t2>{_TS_ATOM})\]?)?)\s*[）)]
        |
        \[(?P<b1>{_TS_ATOM})(?:\s*[-–—~至]\s*(?P<b2>{_TS_ATOM}))?\](?:\s*[-–—~至]\s*\[(?P<b3>{_TS_ATOM})\])?
    )
    \s*(?P<punct>[。；;！？!?\.])?\s*$""",
    re.X,
)
_TS_LEAD_RE = re.compile(
    rf"""^\s*
    (?:
        [（(]\s*\[?(?P<p1>{_TS_ATOM})\]?(?:\s*[-–—~至]\s*\[?(?P<p2>{_TS_ATOM})\]?)?\s*[）)]
        |
        \[(?P<t1>{_TS_ATOM})(?:\s*[-–—~至]\s*(?P<t2>{_TS_ATOM}))?\](?:\s*[-–—~至]\s*\[(?P<t3>{_TS_ATOM})\])?
    )
    \s*(?P<body>.+)$""",
    re.X,
)
_PROMPT_HINT_RE = re.compile(
    r"[（(]\s*(?:按主题分节[^）)]*|摘录原话中的金句[^）)]*)\s*[）)]\s*$"
)
_DUP_SUBNUM_RE = re.compile(r"^\d+[.、]\s+")
_TS_INLINE_RE = re.compile(
    rf"""(?:
        [（(]\s*\[?(?P<p1>{_TS_ATOM})\]?(?:\s*[-–—~至]\s*\[?(?P<p2>{_TS_ATOM})\]?)?\s*[）)]
        |
        \[(?P<b1>{_TS_ATOM})(?:\s*[-–—~至]\s*(?P<b2>{_TS_ATOM}))?\](?:\s*[-–—~至]\s*\[(?P<b3>{_TS_ATOM})\])?
    )""",
    re.X,
)

_FENCE_RE = re.compile(r"```([^\n]*)\n([\s\S]*?)```")
_DISPLAY_DOLLAR_RE = re.compile(r"\$\$([\s\S]+?)\$\$")
_DISPLAY_BRACKET_RE = re.compile(r"\\\[([\s\S]+?)\\\]")
_INLINE_PAREN_RE = re.compile(r"\\\((.+?)\\\)")
_INLINE_DOLLAR_RE = re.compile(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{3,}[-:\s|]*\|?\s*$")
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*)$")
_UL_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_OL_RE = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")
_HR_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$")

_ENV_TOPLEVEL_RE = re.compile(r"\\begin\{(?:align|align\*|gather|gather\*|equation|equation\*|eqnarray|multline|multline\*)\}")


def _escape_tex_prose(text: str) -> str:
    """转义普通文本中的 LaTeX 特殊字符，跳过占位符 \\x02...\\x03。"""
    if not text:
        return ""
    parts = re.split(rf"({_STX}[A-Z]+\d+{_ETX})", text)
    out: list[str] = []
    for part in parts:
        if part.startswith(_STX) and part.endswith(_ETX):
            out.append(part)
            continue
        s = part
        s = s.replace("\\", r"\textbackslash{}")
        s = s.replace("{", r"\{").replace("}", r"\}")
        s = s.replace("%", r"\%").replace("#", r"\#").replace("&", r"\&")
        s = s.replace("_", r"\_").replace("^", r"\textasciicircum{}")
        s = s.replace("~", r"\textasciitilde{}")
        s = _UNICODE_PROSE_RE.sub(lambda m: "$" + _UNICODE_MATH_MAP[m.group(0)] + "$", s)
        out.append(s)
    return "".join(out)


def _clean_math(expr: str) -> str:
    """清理数学公式中的 Unicode 符号，确保 XeTeX/tectonic 稳定编译。"""
    s = expr.strip()
    s = _UNICODE_PROSE_RE.sub(lambda m: _UNICODE_MATH_MAP[m.group(0)] + " ", s)
    # 避免公式内部残留中文标点导致字体告警
    s = s.replace("，", ", ").replace("；", "; ").replace("。", ". ")
    return s


def _join_broken_inline_math(text: str, max_join: int = 4) -> str:
    """把被硬换行拆开的单行 $...$ 拼回一行（与 mdrender.py 同策略）。"""
    lines = text.split("\n")
    out: list[str] = []
    buf: str | None = None
    joined = 0
    for ln in lines:
        if buf is not None:
            buf += ln
            joined += 1
            if buf.count("$") % 2 == 0 or joined >= max_join:
                out.append(buf)
                buf, joined = None, 0
        elif ln.count("$") % 2 == 1 and "$$" not in ln:
            buf, joined = ln, 0
        else:
            out.append(ln)
    if buf is not None:
        out.append(buf)
    return "\n".join(out)


def _format_ts_label(t1: str, t2: str | None = None) -> str:
    return f"{t1}-{t2}" if t2 else t1


def _render_display_math(expr: str) -> str:
    cleaned = _clean_math(expr)
    if not cleaned:
        return ""
    if _ENV_TOPLEVEL_RE.search(cleaned):
        return f"\n{cleaned}\n"
    if r"\tag{" in cleaned:
        return f"\n\\begin{{equation}}\n{cleaned}\n\\end{{equation}}\n"
    return (
        "\n\\begin{center}\n"
        "\\adjustbox{max width=\\linewidth}{$\\displaystyle\n"
        f"{cleaned}\n"
        "$}\n"
        "\\end{center}\n"
    )


def _convert_inline(raw: str, tokens: dict[str, str], *, in_heading: bool = False) -> str:
    """将行内 Markdown（粗体、斜体、行内代码、内嵌时间戳、公式占位符）转为 LaTeX。"""
    if not raw:
        return ""
    local_slots: dict[str, str] = {}

    def _stash(tex_frag: str) -> str:
        key = f"{_STX}INL{len(local_slots)}{_ETX}"
        local_slots[key] = tex_frag
        return key

    s = raw
    # 1) 行内代码 `code`
    def _code_repl(m: re.Match) -> str:
        inner = _escape_tex_prose(m.group(1))
        return _stash(f"\\texttt{{{inner}}}")
    s = re.sub(r"`([^`\n]+)`", _code_repl, s)

    # 2) 内嵌时间戳 → Lecture2TeX 同款蓝色徽章
    def _ts_inline_repl(m: re.Match) -> str:
        t1 = m.group("p1") or m.group("b1")
        t2 = m.group("p2") or m.group("b2") or m.group("b3")
        label = _format_ts_label(t1, t2)
        if in_heading:
            return _stash(f"\\texorpdfstring{{\\tsbadge{{{label}}}}}{{ [{label}]}}")
        return _stash(f"\\tsbadge{{{label}}}")
    s = _TS_INLINE_RE.sub(_ts_inline_repl, s)

    # 3) 粗体 **...** 与斜体 *...*（递归处理内部，不破坏占位符）
    def _bold_repl(m: re.Match) -> str:
        inner = _convert_inline(m.group(1), tokens, in_heading=in_heading)
        return _stash(f"\\textbf{{{inner}}}")
    s = re.sub(r"\*\*(.+?)\*\*", _bold_repl, s)

    def _italic_repl(m: re.Match) -> str:
        inner = _convert_inline(m.group(1), tokens, in_heading=in_heading)
        return _stash(f"\\textit{{{inner}}}")
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", _italic_repl, s)

    # 4) 普通文本转义
    s = _escape_tex_prose(s)

    # 5) 回填局部占位符，再回填全局公式占位符
    for k, v in local_slots.items():
        s = s.replace(k, v)
    for k, v in tokens.items():
        if k in s:
            s = s.replace(k, v)
    return s


_THEOREM_ENV_MAP = {
    "定义": "definition",
    "定理": "theorem",
    "引理": "lemma",
    "推论": "corollary",
    "命题": "proposition",
    "例": "example",
    "例题": "example",
    "注": "remark",
}
_THEOREM_PARA_RE = re.compile(
    r"^\*\*(?P<kind>定义|定理|引理|推论|命题|例题|例|注)"
    r"(?:[（(](?P<name>[^）)]+)[）)])?\*\*\s*[：:]\s*(?P<body>.+)$"
)


def _convert_prose_paragraph(raw: str, tokens: dict[str, str]) -> str:
    """将连续自然段中的句级时间戳转为 Lecture2TeX 同款 \\tsmarkcopy{mm:ss}{句子}。"""
    s = raw.strip()
    if not s:
        return ""
    matches = list(_TS_INLINE_RE.finditer(s))
    if not matches:
        return _convert_inline(s, tokens)
    # 单个句首时间戳（如 （04:37-07:03）正文）直接转成句末 \tsmarkcopy；若只有时间戳则输出 \tsbadge
    if len(matches) == 1 and matches[0].start() == 0:
        m0 = matches[0]
        t1 = m0.group("p1") or m0.group("b1")
        t2 = m0.group("p2") or m0.group("b2") or m0.group("b3")
        label = _format_ts_label(t1, t2)
        rest = s[m0.end():].strip()
        if not rest:
            return f"\\tsbadge{{{label}}}"
        return f"\\tsmarkcopy{{{label}}}{{{_convert_inline(rest, tokens)}}}"
    chunks: list[str] = []
    pos = 0
    for m in matches:
        t1 = m.group("p1") or m.group("b1")
        t2 = m.group("p2") or m.group("b2") or m.group("b3")
        label = _format_ts_label(t1, t2)
        seg = s[pos:m.start()].strip()
        end = m.end()
        # 吸收紧跟在时间戳后的单句标点，归到正文末尾再挂蓝色时间戳
        if end < len(s) and s[end] in "。；;！？!?.":
            punct = s[end]
            end += 1
            if seg and not seg.endswith(("。", "；", ";", "！", "!", "？", "?", ".")):
                seg += punct
        if seg:
            chunks.append(f"\\tsmarkcopy{{{label}}}{{{_convert_inline(seg, tokens)}}}")
        else:
            chunks.append(f"\\tsbadge{{{label}}}")
        pos = end
    tail = s[pos:].strip()
    if tail:
        chunks.append(_convert_inline(tail, tokens))
    return " ".join(chunks)


def _render_paragraph_or_theorem(raw: str, tokens: dict[str, str]) -> str:
    """识别 **定义/定理/例（名称）**：... 并输出原生 amsthm 环境；否则输出连续讲义自然段。"""
    s = raw.strip()
    m_th = _THEOREM_PARA_RE.match(s)
    if m_th:
        env = _THEOREM_ENV_MAP[m_th.group("kind")]
        name = (m_th.group("name") or "").strip()
        body_tex = _convert_prose_paragraph(m_th.group("body").strip(), tokens)
        if name:
            name_tex = _convert_inline(name, tokens, in_heading=True)
            # 防止可选参数里出现裸 ] 截断 \begin{env}[...]
            if "]" in name_tex:
                name_tex = "{" + name_tex + "}"
            return f"\\begin{{{env}}}[{name_tex}]\n{body_tex}\n\\end{{{env}}}"
        return f"\\begin{{{env}}}\n{body_tex}\n\\end{{{env}}}"
    return _convert_prose_paragraph(s, tokens)


def _convert_sentence_with_ts(raw: str, tokens: dict[str, str]) -> str:
    """将带句首/句末时间戳的条目转成 Lecture2TeX 同款 \\tsmarkcopy{mm:ss}{正文}。"""
    s = raw.strip()
    if not s:
        return ""
    # 情况 1：句首 [00:05] 正文 或 （04:37-07:03）正文
    m_lead = _TS_LEAD_RE.match(s)
    if m_lead:
        t1 = m_lead.group("p1") or m_lead.group("t1")
        t2 = m_lead.group("p2") or m_lead.group("t2") or m_lead.group("t3")
        label = _format_ts_label(t1, t2)
        body = _convert_inline(m_lead.group("body").strip(), tokens)
        return f"\\tsmarkcopy{{{label}}}{{{body}}}"
    # 情况 2：句末 正文（12:03-15:40）。 或 正文 [12:03]
    m_trail = _TS_TRAIL_RE.match(s)
    if m_trail:
        t1 = m_trail.group("t1") or m_trail.group("b1")
        t2 = m_trail.group("t2") or m_trail.group("b2") or m_trail.group("b3")
        label = _format_ts_label(t1, t2)
        body_raw = m_trail.group("body").rstrip()
        punct = m_trail.group("punct") or ""
        if punct and not body_raw.endswith(("。", "；", ";", "！", "!", "？", "?", ".")):
            body_raw += punct
        body = _convert_inline(body_raw, tokens)
        return f"\\tsmarkcopy{{{label}}}{{{body}}}"
    return _convert_prose_paragraph(s, tokens)


def _split_md_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _render_table(head: list[str], rows: list[list[str]], tokens: dict[str, str]) -> str:
    ncols = max(len(head), max((len(r) for r in rows), default=0))
    if ncols <= 0:
        return ""
    col_spec = "l" * ncols
    def _fmt_row(cells: list[str], bold: bool = False) -> str:
        padded = cells + [""] * (ncols - len(cells))
        rendered = []
        for c in padded[:ncols]:
            txt = _convert_inline(c, tokens)
            rendered.append(f"\\textbf{{{txt}}}" if bold and txt else txt)
        return " & ".join(rendered) + r" \\"

    lines = [
        r"\begin{center}",
        r"\adjustbox{max width=\linewidth}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        _fmt_row(head, bold=True),
        r"\midrule",
    ]
    for r in rows:
        lines.append(_fmt_row(r))
    lines.extend([r"\bottomrule", r"\end{tabular}%", "}", r"\end{center}"])
    return "\n".join(lines)


def markdown_to_lecture_tex(
    md_text: str,
    *,
    title: str = "课堂纯语音总结",
    model: str = "",
    duration_text: str = "",
    style_label: str = "",
) -> str:
    """将 summary.md 转为与 Lecture2TeX 视觉风格一致的完整 .tex 源码。"""
    src = (md_text or "").replace("\r\n", "\n").strip()
    tokens: dict[str, str] = {}
    blocks: dict[str, str] = {}

    def _put_block(tex_code: str) -> str:
        key = f"{_STX}BLK{len(blocks)}{_ETX}"
        blocks[key] = tex_code
        return f"\n{key}\n"

    def _put_inline(tex_code: str) -> str:
        key = f"{_STX}MTH{len(tokens)}{_ETX}"
        tokens[key] = tex_code
        return key

    # 1) 摘走代码围栏
    def _fence_repl(m: re.Match) -> str:
        code = m.group(2).rstrip("\n")
        return _put_block("\\begin{verbatim}\n" + code + "\n\\end{verbatim}")
    src = _FENCE_RE.sub(_fence_repl, src)

    # 2) 摘走块级公式 $$...$$ 与 \[...\]
    src = _DISPLAY_DOLLAR_RE.sub(lambda m: _put_block(_render_display_math(m.group(1))), src)
    src = _DISPLAY_BRACKET_RE.sub(lambda m: _put_block(_render_display_math(m.group(1))), src)

    # 3) 修复跨行单 $ 公式，摘走行内公式 $...$ 与 \(...\)
    src = _join_broken_inline_math(src)
    src = _INLINE_PAREN_RE.sub(lambda m: _put_inline("$" + _clean_math(m.group(1)) + "$"), src)
    src = _INLINE_DOLLAR_RE.sub(lambda m: _put_inline("$" + _clean_math(m.group(1)) + "$"), src)

    # 4) 逐行解析 Markdown 结构
    lines = src.split("\n")
    out: list[str] = []
    list_stack: list[tuple[int, str]] = []   # [(indent, "itemize"|"enumerate")]
    in_quote = False
    cur_section = ""
    one_liner_buf: list[str] = []
    para_buf: list[str] = []
    prose_bullets: list[str] = []      # 内容脉络下兜底去点合并为连续自然段

    def _flush_prose_bullets() -> None:
        nonlocal prose_bullets
        if not prose_bullets:
            return
        # 每 2-3 句（或约 220 字）合成一个自然段，兼顾连贯性与阅读呼吸感
        group: list[str] = []
        g_chars = 0
        for item in prose_bullets:
            tex_seg = _convert_sentence_with_ts(item, tokens)
            group.append(tex_seg)
            g_chars += len(item)
            if len(group) >= 3 or g_chars >= 220:
                out.append(" ".join(group))
                out.append("")
                group, g_chars = [], 0
        if group:
            out.append(" ".join(group))
            out.append("")
        prose_bullets = []

    def _flush_para() -> None:
        nonlocal para_buf
        if not para_buf:
            return
        joined = " ".join(x.strip() for x in para_buf if x.strip())
        para_buf = []
        if not joined:
            return
        if cur_section == "一句话总结":
            one_liner_buf.append(_convert_prose_paragraph(joined, tokens))
        else:
            out.append(_render_paragraph_or_theorem(joined, tokens))
            out.append("")

    def _flush_one_liner() -> None:
        nonlocal one_liner_buf
        if not one_liner_buf:
            return
        content = "\n\n".join(one_liner_buf)
        one_liner_buf = []
        out.append(
            "\\noindent\\fcolorbox{blue!30}{blue!4}{\\parbox{\\dimexpr\\linewidth-2\\fboxsep-2\\fboxrule}{"
            + content
            + "}}\n"
        )

    def _close_lists(target_indent: int = -1) -> None:
        while list_stack and list_stack[-1][0] > target_indent:
            _, env = list_stack.pop()
            out.append(f"\\end{{{env}}}")

    def _close_quote() -> None:
        nonlocal in_quote
        if in_quote:
            out.append(r"\end{quote}")
            in_quote = False

    i = 0
    prev_was_block = False
    while i < len(lines):
        raw_ln = lines[i]
        stripped = raw_ln.strip()

        # 块占位符（展示公式 / 代码块）
        if stripped in blocks:
            _flush_para()
            _flush_prose_bullets()
            _close_quote()
            out.append(blocks[stripped])
            prev_was_block = True
            i += 1
            continue

        # 空行
        if not stripped:
            _flush_para()
            _close_quote()
            i += 1
            continue

        # 分隔线
        if _HR_RE.match(stripped):
            _flush_para()
            _flush_prose_bullets()
            _close_lists()
            _close_quote()
            out.append(r"\medskip\noindent\rule{\linewidth}{0.4pt}\medskip")
            i += 1
            continue

        # 标题
        m_h = _HEADING_RE.match(stripped)
        if m_h:
            _flush_para()
            _flush_prose_bullets()
            _flush_one_liner()
            _close_lists()
            _close_quote()
            lvl = len(m_h.group(1))
            htext = m_h.group(2).strip()
            htext = _PROMPT_HINT_RE.sub("", htext).strip()
            if lvl >= 3:
                htext = _DUP_SUBNUM_RE.sub("", htext).strip()
            if lvl <= 2:
                cur_section = re.sub(r"[（(\[].*$", "", htext).strip()
            # 提取标题末尾时间戳，用 \texorpdfstring 防止书签告警
            m_ht = _TS_TRAIL_RE.match(htext)
            if m_ht:
                t1 = m_ht.group("t1") or m_ht.group("b1")
                t2 = m_ht.group("t2") or m_ht.group("b2") or m_ht.group("b3")
                label = _format_ts_label(t1, t2)
                head_tex = (
                    _convert_inline(m_ht.group("body").strip(), tokens, in_heading=True)
                    + f"\\texorpdfstring{{\\tsbadge{{{label}}}}}{{ [{label}]}}"
                )
            else:
                head_tex = _convert_inline(htext, tokens, in_heading=True)
            cmd = {1: "section", 2: "section", 3: "subsection", 4: "subsubsection"}[lvl]
            out.append(f"\\{cmd}{{{head_tex}}}")
            i += 1
            continue

        # Markdown 表格
        if i + 1 < len(lines) and "|" in stripped and _TABLE_SEP_RE.match(lines[i + 1]):
            _flush_para()
            _flush_prose_bullets()
            _close_lists()
            _close_quote()
            head = _split_md_table_row(stripped)
            j = i + 2
            rows: list[list[str]] = []
            while j < len(lines) and "|" in lines[j] and lines[j].strip():
                rows.append(_split_md_table_row(lines[j]))
                j += 1
            out.append(_render_table(head, rows, tokens))
            i = j
            continue

        # 引用块 > ...
        if stripped.startswith(">"):
            _flush_para()
            _flush_prose_bullets()
            _close_lists()
            if not in_quote:
                out.append(r"\begin{quote}")
                in_quote = True
            q_body = stripped.lstrip(">").strip()
            if q_body:
                out.append(_convert_sentence_with_ts(q_body, tokens))
            i += 1
            continue

        # 列表（支持嵌套 itemize / enumerate；内容脉络下的平铺无序条自动去点成连贯自然段）
        m_ul = _UL_RE.match(raw_ln)
        m_ol = _OL_RE.match(raw_ln) if not m_ul else None
        if m_ul or m_ol:
            _flush_para()
            _close_quote()
            m_li = m_ul or m_ol
            assert m_li is not None
            indent = len(m_li.group(1).replace("\t", "    "))
            env = "itemize" if m_ul else "enumerate"
            item_text = m_li.group(2).strip()
            if cur_section == "内容脉络" and env == "itemize" and indent == 0 and not list_stack:
                # 看看下一行非空行是不是缩进子项：若不是，则去点成连续讲解自然段
                nxt = i + 1
                while nxt < len(lines) and not lines[nxt].strip():
                    nxt += 1
                next_is_sub = False
                if nxt < len(lines):
                    nm = _UL_RE.match(lines[nxt]) or _OL_RE.match(lines[nxt])
                    if nm and len(nm.group(1).replace("\t", "    ")) > 0:
                        next_is_sub = True
                if not next_is_sub:
                    if _THEOREM_PARA_RE.match(item_text):
                        _flush_prose_bullets()
                        out.append(_render_paragraph_or_theorem(item_text, tokens))
                        out.append("")
                    else:
                        prose_bullets.append(item_text)
                    i += 1
                    continue
            _flush_prose_bullets()
            while list_stack and list_stack[-1][0] > indent:
                _, old_env = list_stack.pop()
                out.append(f"\\end{{{old_env}}}")
            if not list_stack or list_stack[-1][0] < indent:
                out.append(f"\\begin{{{env}}}")
                list_stack.append((indent, env))
            elif list_stack[-1][1] != env:
                _, old_env = list_stack.pop()
                out.append(f"\\end{{{old_env}}}")
                out.append(f"\\begin{{{env}}}")
                list_stack.append((indent, env))
            out.append(f"  \\item {_convert_sentence_with_ts(item_text, tokens)}")
            i += 1
            continue

        # 普通段落行（若刚接在列表项内的展示公式后面，则保持在当前列表项内）
        _flush_prose_bullets()
        if list_stack and not prev_was_block and not raw_ln.startswith(("  ", "\t")):
            _close_lists()
        prev_was_block = False
        para_buf.append(stripped)
        i += 1

    _flush_para()
    _flush_prose_bullets()
    _flush_one_liner()
    _close_lists()
    _close_quote()

    body = "\n".join(out).strip()
    # 兜底回填任何残留块/行内占位符
    for k, v in blocks.items():
        if k in body:
            body = body.replace(k, v)
    for k, v in tokens.items():
        if k in body:
            body = body.replace(k, v)

    # 标题、作者与页脚溯源信息
    title_tex = _escape_tex_prose(title or "课堂纯语音总结")
    author_parts = ["Lecture2TeX 纯语音总结"]
    if style_label:
        author_parts.append(style_label)
    if duration_text:
        author_parts.append(f"时长 {duration_text}")
    if model:
        author_parts.append(f"{model} 生成")
    author_tex = _escape_tex_prose(" · ".join(author_parts))

    prov_parts = ["Lecture2TeX Audio Summary"]
    if model:
        prov_parts.append(f"LLM {model}")
    prov_parts.append(time.strftime("%Y-%m-%d %H:%M"))
    prov_tex = _escape_tex_prose(" | ".join(prov_parts))

    return (
        _PREAMBLE_TPL
        .replace("<<TITLE>>", title_tex)
        .replace("<<AUTHOR>>", author_tex)
        .replace("<<PROVENANCE>>", prov_tex)
        .replace("<<BODY>>", body)
    )


def _find_tectonic() -> str | None:
    exe = "tectonic.exe" if os.name == "nt" else "tectonic"
    for cand in (
        os.environ.get("TECTONIC"),
        str(Path.home() / "bin" / exe),
        str(Path.home() / ".local" / "bin" / exe),
        str(REPO_ROOT / "tools" / "bin" / exe),
        str(ROOT / "bin" / exe),
        "/tmp/tectonic",
    ):
        if cand and Path(cand).is_file() and (os.name == "nt" or os.access(cand, os.X_OK)):
            return cand
    return shutil.which("tectonic") or shutil.which(exe)


def compile_summary_pdf(
    tex_path: Path,
    out_dir: Path | None = None,
    on_log: Callable[[str], None] = lambda m: None,
) -> Path | None:
    """调用仓库 steps/07_tex_to_pdf/tex_to_pdf.py 编译 summary.tex → summary.pdf。

    若当前环境缺少 tectonic 且无法通过 WSL 调用，则返回 None 并记录告警（不丢弃 summary.md）。
    """
    tex_abs = Path(tex_path).resolve()
    target_dir = Path(out_dir).resolve() if out_dir else tex_abs.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = target_dir / (tex_abs.stem + ".pdf")

    if not TEX_TO_PDF_SCRIPT.is_file():
        on_log(f"未找到编译脚本 {TEX_TO_PDF_SCRIPT}，跳过 PDF 生成")
        return None

    env = dict(os.environ)
    extra_bins = [str(Path.home() / "bin"), str(Path.home() / ".local" / "bin")]
    cur_path = env.get("PATH", "")
    parts = [p for p in cur_path.split(os.pathsep) if p]
    for b in reversed(extra_bins):
        if Path(b).is_dir() and b not in parts:
            parts.insert(0, b)
    env["PATH"] = os.pathsep.join(parts)

    from . import ondemand
    ondemand.ensure("tex", on_log)
    local_tectonic = _find_tectonic()
    use_wsl = (os.name == "nt" and not local_tectonic and bool(shutil.which("wsl.exe")))
    if not local_tectonic and not use_wsl:
        on_log("未检测到 tectonic，已保留 summary.tex（跳过 PDF 编译）")
        return None

    if use_wsl:
        from . import pipeline as pipelinemod
        prefix = pipelinemod._wsl_prefix(REPO_ROOT)
        w_script = pipelinemod._wsl_path(TEX_TO_PDF_SCRIPT, prefix)
        w_tex = pipelinemod._wsl_path(tex_abs, prefix)
        w_out = pipelinemod._wsl_path(target_dir, prefix)
        cmd = [
            *prefix, "bash", "-lc",
            f'export PATH="$HOME/bin:$HOME/.local/bin:$PATH"; '
            f'PY="${{PYTHON:-$HOME/venvs/scinote/bin/python}}"; '
            f'[ -x "$PY" ] || PY="$(command -v python3)"; '
            f'"$PY" "{w_script}" "{w_tex}" --outdir "{w_out}"',
        ]
    else:
        cmd = [sys.executable, str(TEX_TO_PDF_SCRIPT), str(tex_abs), "--outdir", str(target_dir)]
        if local_tectonic:
            env["TECTONIC"] = local_tectonic

    on_log("正在按 Lecture2TeX 模板编译总结 PDF …")
    run_kw: dict = dict(capture_output=True, text=True, encoding="utf-8", errors="replace",
                        env=env, timeout=300)
    if os.name == "nt":
        run_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    res = subprocess.run(cmd, **run_kw)
    if res.returncode != 0 or not pdf_path.is_file():
        tail = "\n".join(((res.stdout or "") + "\n" + (res.stderr or "")).strip().splitlines()[-8:])
        on_log(f"总结 PDF 编译失败（已保留 summary.md / summary.tex）：\n{tail}")
        return None
    on_log(f"总结 PDF 已生成：{pdf_path.name}（{pdf_path.stat().st_size / 1024:.0f} KB）")
    return pdf_path


def build_summary_pdf(
    md_text: str,
    out_dir: Path,
    *,
    title: str = "课堂纯语音总结",
    model: str = "",
    duration_text: str = "",
    style_label: str = "",
    on_log: Callable[[str], None] = lambda m: None,
) -> tuple[Path, Path | None]:
    """一站式生成 summary.tex 与 Lecture2TeX 风格 summary.pdf。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_src = markdown_to_lecture_tex(
        md_text,
        title=title,
        model=model,
        duration_text=duration_text,
        style_label=style_label,
    )
    tex_path = out_dir / "summary.tex"
    tex_path.write_text(tex_src, encoding="utf-8")
    on_log(f"已生成 Lecture2TeX 风格源码：{tex_path.name}")
    pdf_path = compile_summary_pdf(tex_path, out_dir, on_log=on_log)
    return tex_path, pdf_path

"""⑥ JSON→TeX 文档导言区模板常量。"""
from __future__ import annotations

# ═══════════════════════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════════════════════
PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\usepackage{extarrows}
\usepackage{mathdots}
\usepackage{bm}
\usepackage{booktabs}
\usepackage{cancel}
\setcounter{MaxMatrixCols}{32}
\DeclareMathOperator{\rank}{rank}
\usepackage{geometry}
\usepackage{enumitem}
\usepackage{graphicx}
\usepackage{adjustbox}
\setlength{\emergencystretch}{3em}
\sloppy
\geometry{margin=2.5cm}
\usepackage{xcolor}
%(ts_macros)s
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\tiny\color{gray} %(provenance)s}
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
\title{%(title)s}
\author{%(author)s}
\date{}
\begin{document}
\maketitle
"""


def render_preamble(
    *,
    title: str,
    author: str,
    provenance: str,
    ts_macros: str,
    body: str = "",
    extra_lines: tuple[str, ...] = (),
) -> str:
    """统一渲染导言区（单节试编译与整篇组装共用，彻底消除导言区漂移）。"""
    header = PREAMBLE % {
        "title": title,
        "author": author,
        "provenance": provenance,
        "ts_macros": ts_macros,
    }
    inject: list[str] = []
    if r"\begin{tikzpicture}" in (body or ""):
        inject.append(r"\usepackage{tikz}")
    for ln in extra_lines:
        if ln and ln not in inject:
            inject.append(ln)
    if inject:
        header = header.replace(
            r"\begin{document}",
            "\n".join(inject) + "\n" + r"\begin{document}",
            1,
        )
    return header



"""⑥ JSON→TeX 文档导言区模板常量。"""
from __future__ import annotations

# ═══════════════════════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════════════════════
PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm,mathtools}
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



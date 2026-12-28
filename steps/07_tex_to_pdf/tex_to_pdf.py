#!/usr/bin/env python3
r"""TeX to PDF —— 用本地 Tectonic 编译，并检查成稿。

默认在临时编译副本上修正已知的命令和排版问题，保留原稿与校验指纹。
不调用模型。只有显式传入 --in-place 才允许将预检改动写回源码。

用法：
    python steps/07_tex_to_pdf/tex_to_pdf.py data/1              # 编译 data/1/notes.tex
    python steps/07_tex_to_pdf/tex_to_pdf.py data/1/notes.tex    # 指定文件
    python steps/07_tex_to_pdf/tex_to_pdf.py data/1 --outdir data/1/build

退出码：0=成功；1=编译失败；2=输入/引擎问题。
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_tectonic(explicit: str | None = None) -> str | None:
    """显式 $TECTONIC → <repo>/tools/bin/tectonic(.exe) → ~/bin/tectonic → /tmp/tectonic → PATH。"""
    repo_bin = Path(__file__).resolve().parents[2] / "tools" / "bin" / (
        "tectonic.exe" if os.name == "nt" else "tectonic"
    )
    for c in (explicit or os.environ.get("TECTONIC"),
              str(repo_bin),
              str(Path.home() / "bin/tectonic"), "/tmp/tectonic"):
        if c and Path(c).is_file() and (os.name == "nt" or os.access(c, os.X_OK)):
            return c
    return shutil.which("tectonic")


def pick_tex(target: Path) -> Path:
    """接受 .tex 文件或工作目录；目录默认 notes.tex。"""
    if target.is_file():
        return target
    if target.is_dir():
        p = target / "notes.tex"
        if p.is_file():
            return p
        cands = sorted(target.glob("*.tex"))
        if len(cands) == 1:
            return cands[0]
        raise SystemExit("❌ %s 里没有 notes.tex（找到 %d 个 .tex，请显式指定）"
                         % (target, len(cands)))
    raise SystemExit("❌ 找不到 %s" % target)


def _errors_from_log(log: Path, limit: int = 10) -> list[str]:
    if not log.is_file():
        return []
    bad = []
    for line in log.read_text(errors="ignore").splitlines():
        if re.match(r"^!", line):
            bad.append(line)
    return bad[:limit]


# 只认**错误**：tectonic 把警告也写成 ``warning: notes.tex:90: Underfull \hbox``，
# 原来的 ``\.tex:(\d+):`` 连警告一起抓，autoheal 每轮把一批只是排版不满的行
# （节标题、空行）注释掉——data/1 实测 1 处真错误带走了 13 行，含 3 个 \section。
_ERR_LINE = re.compile(r"^error: .*?\.tex:(\d+):|^l\.(\d+)")


_STRUCT_LINE = re.compile(r"^\s*\\(begin|end)\{[^}]*\}\s*(\[[^\]]*\])?\s*$")


def _wrap_formula_lists(src):
    """定宽表格中的化学式列表只在项目间允许断行，保留上下标和原始顺序。"""
    def table(m):
        def split(cell):
            parts = re.split(r",\s*\\,\s*", cell[1])
            if len(parts) < 3 or not all(re.fullmatch(r"[A-Za-z0-9_+^{}()-]+", x) for x in parts):
                return cell[0]
            return r"\(\mathrm{" + r",}\)\allowbreak\(\mathrm{\, ".join(parts) + r"}\)"
        return re.sub(r"\\\(\\mathrm\{([^&\n]+?)\}\\\)", split, m[0])
    return re.sub(r"\\begin\{tabular\}[^\n]*?p\{[^\n]*?\n.*?\\end\{tabular\}", table, src, flags=re.S)


def _preserve_line(line):
    """仅在临时排版副本保留无法排版的短正文，拒绝吞掉结构、外部资源或整段。"""
    if (not line.strip() or len(line) > 180 or "%" in line or "^^" in line
            or re.search(r"\\(?:begin|end|input|include|section|subsection|chapter|item|label|def|newcommand|write|openout|usepackage|catcode)|\\[\[\]]", line)):
        return None
    escape = dict(zip("\\{}$&#_^~", [r"\textbackslash{}", r"\{", r"\}", r"\$", r"\&",
                                      r"\#", r"\_", r"\textasciicircum{}", r"\textasciitilde{}"]))
    return r"\par\noindent [排版异常，保留原文] " + "".join(escape.get(c,c) for c in line) + r"\par"


def _preserve_at(lines, index):
    """Never insert a paragraph into a display. Preserve a standalone faulty equation verbatim."""
    replacement = _preserve_line(lines[index])
    if not replacement:
        return None
    if (index and index+1 < len(lines) and lines[index-1].strip()==r"\["
            and lines[index+1].strip()==r"\]"):
        return r"\vcenter{\hbox{\parbox{.97\linewidth}{\raggedright\small " + replacement + "}}}"
    return replacement


def _bad_lines(output: str) -> list[int]:
    """从 tectonic/XeTeX 输出里抠出出错的行号（只要错误，不要警告）。"""
    nums: list[int] = []
    for line in (output or "").splitlines():
        m = _ERR_LINE.search(line)
        if m:
            n = int(m.group(1) or m.group(2))
            if n and n not in nums:
                nums.append(n)
    return nums


def _drop_empty_lists(src: str) -> str:
    """把「一个 \\item 都不剩」的 itemize/enumerate 整段注释掉。

    autoheal 逐行注释 \\item 时，如果整段都被注释，LaTeX 会报
    ``Something's wrong--perhaps a missing \\item``——错误信息指向 \\end{itemize}，
    已经和真正的原因无关了（data/3 实测：5 个助教邮箱的 \\item 全被注释，
    真正的原因是前面有一张图找不到）。空列表没有任何信息量，直接注释掉。
    """
    import re as _re

    lines = src.split("\n")
    out: list[str] = []
    i = 0
    pat = _re.compile(r"^\s*\\begin\{(itemize|enumerate)\}").match
    end_pat = _re.compile(r"^\s*\\end\{(itemize|enumerate)\}").match
    while i < len(lines):
        m = pat(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        env = m.group(1)
        j = i + 1
        has_item = False
        while j < len(lines):
            if end_pat(lines[j]):
                break
            stripped = lines[j].lstrip()
            if stripped.startswith("\\item"):
                has_item = True
            j += 1
        if j >= len(lines):
            out.append(lines[i])
            i += 1
            continue
        if has_item:
            out.extend(lines[i:j + 1])
        else:
            print("  🔧 去掉空列表 %s（%d 行）" % (env, j - i + 1))
            out.extend("% [autoheal-empty] " + ln for ln in lines[i:j + 1])
        i = j + 1
    return "\n".join(out)


def _rescue_display_tags(src: str) -> str:
    r"""把单行与多行 ``$$…\tag{…}$$`` 换成 equation 环境。

    amsmath 的 ``\tag`` 只在 equation/align 这类编号环境里合法，直接写在
    ``$$…$$``（plain TeX 显示数学）里报 Undefined control sequence——autoheal
    会把整条公式注释掉，一讲里 12 条推导公式就这样没了（data/3/7 实测，
    data/3/5 丢 2 条）。``\tag`` 在 equation 环境里是合法的，换个定界符就能
    无损保住全部公式与编号。
    """
    import re as _re

    pat = _re.compile(r"^\$\$(.*)\\tag\{([^}]*)\}\$\$$")
    healed_pat = _re.compile(r"^% \[autoheal\] (\$\$(.*)\\tag\{([^}]*)\}\$\$)$")
    out = []
    for ln in src.split("\n"):
        s = ln.strip()
        m = pat.match(s)
        if m:
            out.append("\\begin{equation}%s\\tag{%s}\\end{equation}"
                       % (m.group(1).strip(), m.group(2).strip()))
            continue
        h = healed_pat.match(s)
        if h:  # autoheal 已经注释掉的同类行：撤销注释并转换（根因已知且可修）
            m2 = pat.match(h.group(1))
            if m2:
                out.append("\\begin{equation}%s\\tag{%s}\\end{equation}"
                           % (m2.group(1).strip(), m2.group(2).strip()))
                continue
        out.append(ln)
    text = "\n".join(out)
    # 多行 $$\n...\tag{...}\n$$（且不含 \\ 多行对齐环境冲突）→ equation 环境
    multi_pat = _re.compile(r"(?m)^\$\$\s*\n(.*?\\tag\{[^}]*\}.*?)\n\s*\$\$\s*$", _re.S)

    def _sub_multi(m):
        inner = m.group(1).strip()
        if r"\begin{align" in inner or r"\begin{gather" in inner or r"\\" in inner:
            return m.group(0)
        return f"\\begin{{equation}}\n{inner}\n\\end{{equation}}"

    return multi_pat.sub(_sub_multi, text)


# 不改注释、转义符号、行内代码和逐字排印的代码示例。
_LITERAL = (r"\\[\\%]|%[^\n]*|\\string\s*\\[A-Za-z@]+|\\verb\*?(?P<sep>[^a-zA-Z\s])[^\n]*?(?P=sep)"
            r"|\\begin\{(?P<env>verbatim\*?|Verbatim|lstlisting|minted|comment)\}.*?\\end\{(?P=env)\}")
_POWER = r"(?:\{[+\-−]?[0-9]+\}|[+\-−]?[0-9]+)"
_SCIENCE_TOKENS = re.compile(
    _LITERAL
    + r"|\\(?:ensuremath|texttt|url|path|href|label|includegraphics|ref)\s*\{(?:[^{}]|\{[^{}]*\})*\}"
    + r"|\\(?:begin|end)\{(?:equation|align|alignat|gather|multline|displaymath|math|eqnarray)\*?\}"
    + r"|\\[()[\]$]|\$\$?"
    + r"|(?<![a-zA-Z0-9_.:/\\])(?P<value>[+\-−]?[0-9]+(?:\.[0-9]+)?)[ \t]*×[ \t]*10\^"
    + rf"(?P<power>{_POWER})(?:[ \t]*(?P<unit>kg|cm|mm|nm|km|ms|s|m|K|Hz|Pa|W|J|V|A|N|C|mol)"
    + rf"(?:\^(?P<unit_power>{_POWER}))?)?(?![a-zA-Z0-9_^])", re.S)


def _repair_scientific_notation(src: str) -> str:
    """把课件转写到行文里的 8×10^9 s^{-1} 放回行内数学，保留时间戳和版式。"""
    if "×" not in src or "10^" not in src:
        return src
    closers = {"$": "$", "$$": "$$", r"\(": r"\)", r"\[": r"\]"}
    end = ""

    def power(value):
        return "^{" + value.strip("{}").replace("−", "-") + "}"

    def fix(m):
        nonlocal end
        token = m[0]
        if end:
            if token == end:
                end = ""
        elif token in closers:
            end = closers[token]
        elif token.startswith(r"\begin{") and not m["env"]:
            end = token.replace(r"\begin", r"\end", 1)
        elif m["value"]:
            number = m["value"].replace("−", "-") + r"\times10" + power(m["power"])
            if m["unit"]:
                number += r"\,\mathrm{" + m["unit"] + "}"
                if m["unit_power"]:
                    number += power(m["unit_power"])
            return r"\ensuremath{" + number + "}"
        return token

    return _SCIENCE_TOKENS.sub(fix, src)


_TEXT_TOKENS = re.compile(_LITERAL + r"|\\texttt\s*\{|\\[a-zA-Z@]+|\\.|\$\$|[{}$]", re.S)
_ARROWS = {r"\to", r"\rightarrow", r"\leftarrow", r"\leftrightarrow",
           r"\Rightarrow", r"\Leftarrow", r"\Leftrightarrow", r"\mapsto"}


def _repair_texttt_arrows(src: str) -> str:
    r"""外层即使是展示公式，\texttt 的参数仍在文本模式。只包裹裸箭头。"""
    if r"\texttt" not in src:
        return src
    delimiters = {"$": "$", "$$": "$$", r"\(": r"\)", r"\[": r"\]"}
    depth = 0
    math_end = ""
    pending = []
    edits = []
    for token in _TEXT_TOKENS.finditer(src):
        cmd = token[0]
        if cmd.startswith(r"\texttt") and cmd.endswith("{"):
            depth += 1
        elif not depth:
            continue
        elif cmd == "{":
            depth += 1
        elif cmd == "}":
            depth -= 1
            if not depth:
                # 不改未配平的参数。嵌套宏（包括 \ensuremath）保留原样。
                if not math_end:
                    edits.extend(pending)
                pending = []
                math_end = ""
        elif depth == 1:
            if math_end:
                if cmd == math_end:
                    math_end = ""
            elif cmd in delimiters:
                math_end = delimiters[cmd]
            elif cmd in _ARROWS:
                pending.append(token)
    if not edits:
        return src
    parts = []
    pos = 0
    for token in edits:
        parts.extend((src[pos:token.start()], r"\ensuremath{" + token[0] + "}"))
        pos = token.end()
    return "".join(parts) + src[pos:]


_CENTERED_TABLE = re.compile(
    _LITERAL + r"|(?P<before>(?:(?P<float>\\centering\b)|\\begin\{center\})\s*(?:\\(?:small|footnotesize)\s*)?)"
    r"(?P<table>\\begin\{tabular\}(?:\[[tbc]\])?\s*\{[lcr| ]+\}"
    r"(?P<body>(?:(?!\\(?:begin|end)\{).)*?)\\end\{tabular\})"
    r"(?P<after>(?(float)(?=\s*\\(?:end\{table\*?\}|caption\b|label\b))|\s*\\end\{center\}))", re.S)


def _comparison_table(body: str) -> str:
    """Keep a wide symbol matrix in the original orientation, with numbered column keys."""
    lines = [row.strip() for row in body.splitlines() if row.strip()]
    if not (6 <= len(lines) <= 15 and lines[0] == r"\toprule"
            and lines[-1] == r"\bottomrule"):
        return ""
    mid = 2 if lines[2] == r"\midrule" else 3
    if lines[mid] != r"\midrule" or len(lines) < mid + 4:
        return ""
    data = lines[1:mid] + lines[mid+1:-1]
    if any(not row.endswith(r"\\") or r"\&" in row or r"\\" in row[:-2] for row in data):
        return ""
    rows = [[cell.strip() for cell in row[:-2].split("&")] for row in data]
    if mid == 3:
        second = rows.pop(1)
        if len(second) != len(rows[0]) or second[0] or not all(second[1:]):
            return ""
        rows[0] = [a + (" " if a.isascii() and b.isascii() and a and b else "") + b
                   for a, b in zip(rows[0], second)]
        del lines[2]
    grouped = (len(rows[0]) >= 9 and rows[0][0] and not rows[0][1]
               and rows[1][0] and any(not row[0] for row in rows[2:]))
    offset = 2 if grouped else 1
    titles, labels = rows[0][:offset], rows[0][offset:]
    n = len(labels)
    columns = (r"p{.12\linewidth}p{.33\linewidth}" if grouped else r"p{.36\linewidth}")
    if grouped and any(len(row) != n+2 or len(row[0]) > 12 or not row[1]
                       or len(row[1])>60 or re.search(r"\\(?:multicolumn|multirow)\b",row[1])
                       for row in rows[1:]):
        return ""
    if (not 7 <= n <= 16 or sum(map(len,labels)) < 36
            or any(not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9（）()、·—/ -]{1,26}",x)
                   for x in [titles[0] or " ", *labels])
            or (not grouped and any(len(row)!=n+1 or not row[0] or len(row[0])>60 for row in rows[1:]))
            or any(not re.fullmatch(r"\\\((?:\\(?:checkmark|times|bigcirc|circ)|[+0-9-])\\\)|[+0-9-]",x)
                   for row in rows[1:] for x in row[offset:])):
        return ""
    # A single minipage keeps the key and matrix together. Do not shrink the glyphs.
    result = [r"\begin{minipage}{\linewidth}\centering\setlength{\tabcolsep}{0pt}",
              r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+columns+"c"*n+r"@{}}",
              lines[0], " & ".join([*titles,*map(str,range(1,n+1))])+r" \\", *lines[2:],
              r"\end{tabular*}\par\smallskip\raggedright\footnotesize"]
    for i, label in enumerate(labels, 1):
        item = r"\textbf{"+str(i)+r"}~"+label
        if len(label) <= 16:
            item = r"\mbox{"+item+"}"
        result.append(item + (r"\hspace{1em}\allowbreak{}%" if i < n else ""))
    return "\n".join(result+[r"\end{minipage}"])


def _short_count_table(table):
    """Keep the count table together, reading down each group. Leave other tables alone."""
    lines = table.strip().splitlines()
    if (not 24 <= len(lines) <= 32 or lines[:2] != [r"\begin{tabular}{lrrr}",r"\toprule"]
            or lines[2] != r"个人票数（降序） & \(W\) & \(n_0\) & \(n_0 W\) \\"
            or lines[3] != lines[-4] or lines[3] != r"\midrule"
            or lines[-2:] != [r"\bottomrule",r"\end{tabular}"]):
        return table
    rows = lines[4:-4]
    if (len(rows)%2 or not re.fullmatch(r"合计（"+str(len(rows))+r" 种） & \d+ & & \d+ \\\\",lines[-3])
            or not all(re.fullmatch(r"\\\(\d+(?:,\d+){1,6}\\\) & \d+ & \d+ & \d+ \\\\",s) for s in rows)):
        return table
    half = len(rows)//2
    out = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{lrrr@{\qquad}lrrr}",lines[1],
           lines[2][:-2]+"& "+lines[2],lines[3]]
    out.extend(a[:-2]+"& "+b for a,b in zip(rows[:half],rows[half:]))
    out.extend([lines[-4],r"\multicolumn{4}{l}{} & "+lines[-3],*lines[-2:]])
    return "\n".join(out) + "%\n"*half


_FRACTION_TABLE = re.compile(
    _LITERAL + r"|(?P<opening>\\\[\s*\\begin\{array\}\s*\{[lcr| ]+\})"
    r"(?P<rows>(?:(?!\\(?:begin|end)\{).)*?)(?P<closing>\\end\{array\}\s*\\\])", re.S)


def _space_fraction_rows(src: str) -> str:
    """Give display fractions headroom and depth without breaking vertical rules."""
    if r"\begin{array}" not in src or r"\dfrac" not in src:
        return src

    def pad(m):
        body = m["rows"]
        if (not body or r"\hline" not in body or "&" not in body
                or re.search(r"%|\\(?:rule|multicolumn|noalign|cline|omit|cr|verb)\b|\\\\\*|\\\\\s*\[-",body)):
            return m[0]
        # A positive row skip only increases the default strut depth. It
        # may already be consumed in full by a display-style denominator.
        rows = re.split(r"(\\\\(?:\[[0-9.]+(?:pt|em|ex)\])?)",body)
        for i in range(0,len(rows),2):
            if re.search(r"\\dfrac\b",rows[i]) and "&" in rows[i]:
                prefix = re.match(r"\s*(?:\\hline\b\s*)*",rows[i]).end()
                if rows[i][prefix:prefix+1] != "[":
                    rows[i] = rows[i][:prefix]+r"\rule[-1.14em]{0pt}{2.60em}"+rows[i][prefix:]
        return m["opening"]+"".join(rows)+m["closing"]

    return _FRACTION_TABLE.sub(pad,src)


def _fit_centered_tables(src: str) -> str:
    r"""让 TeX 实测普通居中表格的宽度。保持窄表原尺寸，超宽过多仍由质检拦截。"""
    if r"\begin{tabular}" not in src or not re.search(
            r"(?m)^[^%\n]*\\usepackage(?:\[[^]]*\])?\{[^}]*\bgraphicx\b", src):
        return src

    def fit(m):
        if not m["table"] or re.search(
                r"\\(?:resizebox|scalebox|adjustbox|label|footnote|caption|verb)\b|(?<!\\)%",
                m["body"]):
            return m[0]
        if matrix := _comparison_table(m["body"]):
            return m["before"] + matrix + m["after"]
        # 只排印一次，保留原始行号。先进入水平模式以沿用 center 的居中对齐。
        compact = (r"\setlength{\tabcolsep}{3pt}" if m["float"]
                   and re.search(r"\{[clr| ]{5,}\}", m["table"].splitlines()[0]) else "")
        table = m["table"] if "right=68mm" in src else _short_count_table(m["table"])
        return (m["before"] + r"\leavevmode\begingroup" + compact + r"\setbox0=\hbox{" + table + r"}"
                r"\ifdim\wd0>\linewidth\ifdim\wd0>1.35\linewidth\box0"
                r"\else\resizebox{\linewidth}{!}{\copy0}\fi\else\box0\fi\endgroup" + m["after"])

    return _CENTERED_TABLE.sub(fit, src)


_FLOW = re.compile(
    _LITERAL + r"|\\\[(?P<flow>\s*\\text\{[^{}\\%\n]+\}"
    r"(?:\s*\\(?:to|rightarrow)\s*\\text\{[^{}\\%\n]+\}){2,}\s*[.。]?\s*)\\\]", re.S)


def _fit_text_flows(src: str) -> str:
    r"""限制连续文字箭头的宽度，排除带编号、嵌套或多行推导的公式。"""
    if r"\usepackage{adjustbox}" not in src:
        return src
    return _FLOW.sub(lambda m: m[0] if not m["flow"] else
                     r"\[\adjustbox{max width=\linewidth}{$\displaystyle " + m["flow"] + r"$}\]", src)


def _ctex_symbols(src: str) -> str:
    """默认中文模板中让圈号使用中文字体，给缺字的勾选、暂停标识提供等价字形。"""
    preamble, begin, body = src.partition(r"\begin{document}")
    if not begin or not re.search(r"(?m)^\s*\\documentclass(?:\[[^]]*\])?\{ctexart\}", preamble):
        return src
    if re.search("[①②③④⑤⑥⑦⑧⑨⑩]", body) and r"\xeCJKDeclareCharClass" not in preamble:
        preamble += r'\ifdefined\xeCJKDeclareCharClass\xeCJKDeclareCharClass{CJK}{"2460 -> "2469}\fi'
    glyphs = {"⏸": r"\mbox{\rule{.18em}{.7em}\kern.14em\rule{.18em}{.7em}}"}
    if re.search(r"\\usepackage\{[^}]*\bamssymb\b", preamble):
        glyphs["✓"] = r"\ensuremath{\checkmark}"
    body = re.sub(_LITERAL + r"|[✓⏸]", lambda m: glyphs.get(m[0], m[0]), body, flags=re.S)
    return preamble + begin + body


def _repair_stamped_scripts(src: str) -> str:
    """恢复逐行校订丢失的行内定界符，只处理无其他标记的中文正文。"""
    if r"\tsmarkcopy{" not in src:
        return src
    def prose(text):
        if not re.search("[一-龥]", text) or any(c in text for c in "$%&~#"):
            return text
        if re.search(r"\\(?!((?:overline|mathrm|frac|dfrac|alpha|beta|Delta|pi|gamma|omega|sqrt)(?![a-zA-Z])))", text):
            return text
        def wrap(m):
            expr = m[0].strip()
            if not expr or not re.search(r"[_^\\]", expr):
                return m[0]
            if expr.count("{") != expr.count("}") or expr.count("(") != expr.count(")"):
                return m[0]
            return m[0].replace(expr, r"\(" + expr + r"\)")
        return re.sub(r"[a-zA-Z0-9_\\^{}()=+*/., \-]+", wrap, text)

    def repair(m):
        if m["prefix"]:
            return m["prefix"] + prose(m["prose"]) + "}"
        if m["plain"]:
            return prose(m["plain"])
        return m[0]
    return re.sub(_LITERAL + r"|\\\[.*?\\\]|\\\(.*?\\\)|\$\$.*?\$\$|\$[^$\n]*\$"
                  r"|\\begin\{(?P<mathenv>align\*?|equation\*?|gather\*?|multline\*?)\}.*?\\end\{(?P=mathenv)\}"
                  r"|(?P<prefix>\\tsmarkcopy\{\d+(?::\d{2}){1,2}\}\{)"
                  r"(?P<prose>(?:[^{}\n]|\{[^{}\n]*\})*)\}"
                  r"|^(?P<plain>(?:[一-龥]|\\overline\{)[^%\n]*)$", repair, src, flags=re.S | re.M)


def _sanitize_known_latex(src: str) -> str:
    r"""无损修复已知的 LLM 生成 LaTeX 常见小缺陷（绝不删正文）：
    1. 未加载 textcomp 符号：\textcelsius / \textdegree / \textmu → \ensuremath{...}
    2. 孤立的 \end{cases} <公式>$（前面无未闭合 \begin{cases}）→ 剥离孤立 \end{cases}
       并保留其中的推导公式（覆盖 data/3/10 实测唯一 autoheal 行）。
    """
    import re as _re

    # 已生成的旧稿有时将行间公式定界符单独当成一句，导致两端不在同一组。
    # 编译副本仅展开只含定界符的时间戳。保留正常句子、公式、代码块和源文件。
    if r"\tsmark" in src:
        src = re.sub(
            _LITERAL + r"|\\(?:tsmarkcopy|tsmark\{[^{}\n]*\})\{\d+(?::\d{2}){1,2}\}"
            r"\{(?P<delimiter>[ \t]*\\[\[\]][ \t]*)\}",
            lambda m: m["delimiter"] or m[0], src, flags=re.S)
    text = _repair_stamped_scripts(_repair_scientific_notation(src))
    for old, new in (
        (r"\textcelsius", r"\ensuremath{^{\circ}\mathrm{C}}"),
        (r"\textdegree", r"\ensuremath{^{\circ}}"),
        (r"\textmu", r"\ensuremath{\mu}"),
        (r"\textohm", r"\ensuremath{\Omega}"),
        (r"\textpm", r"\ensuremath{\pm}"),
        (r"\texttimes", r"\ensuremath{\times}"),
        (r"\textdiv", r"\ensuremath{\div}"),
        (r"\textminus", r"\ensuremath{-}"),
        (r"\textperthousand", "‰"),
    ):
        if old in text:
            text = _re.sub(_re.escape(old) + r"(?![A-Za-z])", lambda _m, rep=new: rep, text)
    for uni, rep in (
        ("℃", r"\ensuremath{^{\circ}\mathrm{C}}"),
        ("℉", r"\ensuremath{^{\circ}\mathrm{F}}"),
    ):
        if uni in text:
            text = text.replace(uni, rep)

    # A prose number or range followed by a unit and an orphan inline closer.
    # Keep the range in text mode so "--" remains a dash, not two minus signs.
    if text.count(r"\)") == text.count(r"\(") + 1:
        unit = _re.compile(r"(?<=\d)(?:\\ |\\,|[ \t]+)(\\mathrm\{[a-zA-Z]{1,8}\}\\\))")
        for match in unit.finditer(text):
            before = text[:match.start(1)]
            if (before.count(r"\(") == before.count(r"\)")
                    and before.count("$") % 2 == 0
                    and "%" not in before.rsplit("\n", 1)[-1]):
                text = before + r"\(" + text[match.start(1):]
                break

    # 独立的单字母下标向量可能由校对补丁引入。仅处理中文行文里被标点
    # 包围的完整符号，用 ensuremath 保留原有下标；不匹配路径、宏参数或标识符。
    text = _re.sub(r"(?m)([，；。即为是指：]\s*)([a-zA-Z]_(?:[0-9]|\{[0-9]+\}))(?=[，；。！？、])",
                   lambda m: m[1] + r"\ensuremath{" + m[2] + "}", text)
    orphan_cases = _re.compile(
        r"^\s*(?:%\s*\[autoheal\]\s*)?\\end\{cases\}\s*([^$\n]+?)\$\s*$"
    )
    depth = 0
    out: list[str] = []
    for ln in text.split("\n"):
        if depth <= 0:
            m = orphan_cases.match(ln)
            if m:
                body = m.group(1).strip()
                out.append("$$%s$$" % body if body else "% [sanitized empty \\end{cases}]")
                continue
        if not ln.lstrip().startswith("%"):
            depth += len(_re.findall(r"\\begin\{cases\}", ln))
            depth -= len(_re.findall(r"\\end\{cases\}", ln))
            if depth < 0:
                depth = 0
        out.append(ln)
    return "\n".join(out)


_DATE_TAG_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:_\d+)?$")


def resolve_pdf_name(tex: Path, pdf_name: str | None = None) -> str:
    """确定输出的 PDF 文件名：notes.tex 默认按讲次目录日期（或当天日期）命名。"""
    if pdf_name:
        clean = Path(str(pdf_name).strip()).name
        if clean:
            return clean if clean.lower().endswith(".pdf") else f"{clean}.pdf"
    if tex.stem in ("notes", "notes.annotated"):
        parent = tex.parent
        candidates = [parent.name]
        if parent.name in ("_audio_notes", "audio-only") and parent.parent != parent:
            candidates.append(parent.parent.name)
        for cand in candidates:
            if _DATE_TAG_RE.match(cand):
                return f"{cand}.pdf"
        return f"{datetime.date.today().strftime('%Y-%m-%d')}.pdf"
    return f"{tex.stem}.pdf"


_LOCAL_FIG_NOT_FOUND_RE = re.compile(
    r"file\s+[`'\"]?(?:[^`'\"]*(?:pictures/|boards/)|\S+\.(?:png|jpg|jpeg|pdf|eps|svg))[`'\"]?\s+not\s+found",
    re.I,
)


def _is_tex_resource_error(output: str) -> bool:
    """判断报错是否属于缺 TeX 宏包/字体/网络资源（排除本地插图缺失，避免缺图触发联网重试）。"""
    low = (output or "").lower()
    if _LOCAL_FIG_NOT_FOUND_RE.search(output or ""):
        # 若只是本地插图找不到，且没有真正的字体/宏包错误，不应联网重试
        if not any(tok in low for tok in (
            "not loadable", "tfm", "font not found", "failed to download",
            "could not resolve", "network", ".sty' not found", ".clo' not found", ".cls' not found",
        )):
            return False
    return any(token in low for token in (
        "not loadable", "tfm", "font not found", "file not found",
        "failed to download", "could not resolve", "network",
        ".sty' not found", ".clo' not found", ".cls' not found",
    ))


# 可安全放入 \hbox{$\displaystyle ...$} 的内部数学环境（不含顶层对齐/编号环境如 align、split）。
_INNER_MATH_ENVS = frozenset({
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix",
    "matrix*", "pmatrix*", "bmatrix*", "Bmatrix*", "vmatrix*", "Vmatrix*", "smallmatrix*",
    "psmallmatrix", "bsmallmatrix", "Bsmallmatrix", "vsmallmatrix", "Vsmallmatrix",
    "psmallmatrix*", "bsmallmatrix*", "Bsmallmatrix*", "vsmallmatrix*", "Vsmallmatrix*",
    "cases", "dcases", "rcases", "drcases",
    "cases*", "dcases*", "rcases*", "drcases*",
    "aligned", "alignedat", "gathered",
    "array", "subarray",
})

_FORBIDDEN_DISPLAY_MATH = re.compile(
    r"[%$]|\\(?:tag|label|verb|adjustbox|resizebox|scalebox|refstepcounter|footnote|intertext|shortintertext)\b"
    r"|\\(?:begin|end)\b(?!\{)"
)
_INNER_ENV_TOKEN = re.compile(r"\\(begin|end)\{([^}\n]+)\}|\\\\")


def _can_hbox_display_math(body: str) -> tuple[bool, bool]:
    """检查展示公式体是否可安全放入 \\hbox{$\\displaystyle ...$} 测量并按行宽缩放。"""
    if _FORBIDDEN_DISPLAY_MATH.search(body):
        return False, False
    stack: list[str] = []
    has_inner_env = False
    for m in _INNER_ENV_TOKEN.finditer(body):
        kind = m.group(1)
        if kind is None:
            # 裸 \\ 仅在内部数学环境（矩阵、cases、aligned 等）内合法
            if not stack:
                return False, False
            continue
        env = m.group(2).strip()
        if kind == "begin":
            if env not in _INNER_MATH_ENVS:
                return False, False
            stack.append(env)
            has_inner_env = True
        else:
            if not stack or stack[-1] != env:
                return False, False
            stack.pop()
    if stack:
        return False, False
    return True, has_inner_env


def _wrap_equality_chain(body: str) -> str:
    """只在普通等式链的顶层等号前换行，保留源码字符和物理行号。"""
    if body.count("=") < 2 or re.search(
        r"[&#]|\\(?:begin|end|left|right|middle|not|overset|underset|stackrel|mathrel|def|let)\b"
        r"|\\[\\{}=]|[=<>:!]=|=[=>]", body
    ):
        return body
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = []
    equals = []
    for i, ch in enumerate(body):
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in ")]}":
            if not stack or stack.pop() != ch:
                return body
        elif ch == "=" and not stack:
            equals.append(i)
    if stack or len(equals) < 2 or any(
        not body[a + 1:b].strip() for a, b in zip([-1] + equals, equals + [len(body)])
    ):
        return body
    # 首个等式保持完整。按源码长度估计二至三行的断点，实际宽度仍由 TeX 测量和质检。
    rows = 3 if len(equals) >= 4 else 2
    cuts = {min(equals[1:], key=lambda i: abs(i * rows - len(body) * k))
            for k in range(1, rows)}
    for i in sorted(cuts, reverse=True):
        body = body[:i] + r"\\ &\quad{}" + body[i:]
    # 空组避免 mathtools 在探测 optional 参数时提前读入首个 &。
    return r"\begin{aligned}{}&" + body + r"\end{aligned}"


_INLINE_BLOCK = re.compile(
    r"(?m)^([ \t]*)\\\[((?:(?!\\\]|\\\[)[^\n])*(?:\n(?:(?!\\\]|\\\[)[^\n])*){0,4})\\\][ \t]*(?=\n|$)")
_KEEP_DISPLAY = re.compile(
    r"[&#%$]|\\\\|\\[\[\]()]|\\(?:begin|end|tag|label|ref|boxed|displaystyle|dfrac|"
    r"sum|prod|int|iint|oint|lim|limits|overset|underset|stackrel|text|quadquad|"
    r"binom|substack|vphantom|rule|color|newcommand|def|tsmark\w*)(?![a-zA-Z])")
_KEEP_LEAD = re.compile(r"定理|命题|引理|定义|关键|结论|答案|最终|综上|通解|主公式|证毕|"
                        r"\\(?:section|subsection|paragraph|begin|end|item|includegraphics|label)\b")


# Only the single-image block emitted by figure_render.figure_tex. Never reflow
# custom floats, board/redraw pairs, or tables containing images.
_SINGLE_ART = re.compile(
    r"(?m)^\\begin\{center\}\s*"
    r"\\includegraphics\[width=\.(?:55|34)\\linewidth,height=\.22\\textheight,keepaspectratio\]"
    r"\{(?P<path>(?:\.\./)?pictures/[^{}\n%]+)\}\s*"
    r"\\\\\[2pt\]\{\\small(?P<caption>\\textbf\{图 \d+\}\\quad [^\n%]*?)\}"
    r"(?P<label>\\label\{fig:\d+\})?\s*\\end\{center\}[ \t]*$"
)
_DETAILED_ART = re.compile(
    r"板书|手绘|受力|电路|光路|结构式|坐标系|分解|推导|截图|表格|相图|多条|三条|多个能级|"
    r"三维|分布曲线|实验数据|误差|读数|尺寸|刻度|几何|角度|题图|原图|关键|"
    r"\\(?:frac|dfrac|sum|int|begin|includegraphics|input|caption|footnote|verb)\b|="
)


def _art_kind(m):
    if (m["path"].endswith("_levels.png")
            or m["path"].endswith("_curve.png") and "单粒子概率随能量" in m["caption"]):
        return ""  # verified panels with numeric labels, never side sketches
    caption = m["caption"].split(r"\tstamp", 1)[0].split(r"\quad ", 1)[1]
    if (not caption.strip() or len(caption.replace(r"\mathrm", "").removeprefix("$PPT$：").removeprefix("PPT：")) > 52 or _DETAILED_ART.search(caption)
            or caption.count("$") > 8 or r"\includegraphics" in m["caption"]):
        return ""
    for kind, pattern in (("curve", "曲线|趋势图"), ("particles", "粒子|分子|方框|聚合物链|链状结构|体积扩大|体积膨胀"),
                          ("diagram", "示意|示例图|示范图|草图|示范照片|箭头")):
        if re.search(pattern, caption):
            return kind
    return ""


def _art_lead(text):
    """A short self-contained prose line immediately introducing this figure."""
    m = re.search(r"(?m)^[ \t]*(?P<item>\\item[ \t]+)?(?P<line>\S[^\n]{8,260})\s*\Z", text)
    if not m:
        return None
    line = m["line"]
    if (not re.search(r"[一-鿿]", line) or line.count("{") != line.count("}")
            or line.count("$") % 2 or re.search(r"[%&]|\\\\|\\[\[\]]", line.replace(r"\%", ""))
            or re.search(r"\\(?!tsmarkcopy\b|tsmark\b|mathrm\b|textbf\b|emph\b|sim\b|[()]|,)[a-zA-Z]+", line)
            or line.startswith("[") or line.endswith(("：", ":"))):
        return None
    return m


# Measure the image *with its caption* in TeX. Shape only the lines that
# still intersect the right-hand box, including across paragraph boundaries.
# Keep both boxes together. Near a page break use ordinary breakable prose
# and a centered panel instead of moving the whole block to the next page.
_FLOW_DEFS = r"""
\newbox\jxPanel
\newbox\jxProse
\newbox\jxEquation
\newcommand{\jxFlowMath}[1]{
  \setbox\jxEquation=\hbox{$\displaystyle #1$}
  \dimen0=\dimexpr\ht\jxPanel+\dp\jxPanel-\ht\jxProse-\dp\jxProse\relax
  \setbox\jxProse=\vbox{\unvbox\jxProse\vskip 3pt
    \hsize=\linewidth
    \ifdim\dimen0>0pt \advance\hsize by -\jxInset\fi
    \hbox to\hsize{\hfil\box\jxEquation\hfil}\vskip 3pt}}
\newdimen\jxInset
\newcommand{\jxFlowPara}[1]{
  \dimen0=\dimexpr\ht\jxPanel+\dp\jxPanel-\ht\jxProse-\dp\jxProse\relax
  \count255=0
  \ifdim\dimen0>0pt
    \advance\dimen0 by \baselineskip
    \count255=\dimen0 \divide\count255 by \baselineskip
  \fi
  \edef\jxLines{\the\count255}
  \setbox\jxProse=\vbox{\unvbox\jxProse
    \rightskip=0pt plus 1.5em\relax\vskip2pt\noindent
    \ifnum\jxLines>0\relax\hangindent=-\jxInset\hangafter=-\jxLines\relax\fi
    \strut #1\strut\par}}
\newcommand{\jxFlow}[4]{\par\addvspace{5pt}\begingroup
  \jxInset=\dimexpr#1\linewidth+1em\relax
  \setbox\jxPanel=\vbox{\hsize=#1\linewidth\linewidth=\hsize\parindent=0pt #2\par}
  \setbox\jxProse=\vbox{\hsize=\dimexpr\linewidth-\jxInset\relax\linewidth=\hsize #3}
  \let\jxPlace\relax
  #4
  \dimen0=\dimexpr\ht\jxPanel+\dp\jxPanel-\ht\jxProse-\dp\jxProse\relax
  \ifdim\ht\jxProse>.58\textheight \dimen0=\baselineskip\fi
  \ifinner\else
    \ifdim\pagegoal<\maxdimen
      \ifdim\dimexpr\pagegoal-\pagetotal\relax>5\baselineskip
        \ifdim\dimexpr\pagegoal-\pagetotal\relax<\dimexpr\ht\jxProse+\dp\jxProse+4pt\relax
          \dimen0=\baselineskip
        \fi
      \fi
    \fi
  \fi
  \ifdim\dimen0>.45\baselineskip
    \typeout{JX centered at \the\inputlineno}
    \def\jxFlowPara##1{\noindent ##1\par}
    \def\jxFlowMath##1{\[##1\]}
    \def\jxPlace{\par\smallskip\centerline{\box\jxPanel}\smallskip}
    #3#4
  \else
    \typeout{JX wrapped at \the\inputlineno}
    \noindent\hbox to\linewidth{\rlap{\vtop{\vskip0pt\box\jxProse}}
      \hfil\vtop{\vskip0pt\box\jxPanel}}\par
  \fi\endgroup\smallskip}
"""

# Only complete paragraphs with simple inline math may follow an illustration.
# Do not consume environments, manual breaks, display equations or headings.
_FLOW_TEXT = re.compile(
    r"\\(?!(?:tsmarkcopy|tsmark|textbf|emph|mathrm|text|alpha|beta|gamma|delta|"
    r"theta|pi|bar|overline|times|cdot|le|ge|infty|partial|ln|log|sqrt|frac|Delta|quad|qquad|sim)\b|[(),])|[%&]"
)


def _flow_text(line):
    return (8 <= len(line) <= 320 and re.search(r"[一-鿿]", line)
            and not _FLOW_TEXT.search(line.replace(r"\%", "")) and line.count("{") == line.count("}")
            and line.count("$") % 2 == 0 and line.count(r"\(") == line.count(r"\)")
            and not line.startswith("[") and not line.endswith(("：", ":")))


# Keep a short numeric tuple with the phrase that introduces it, never
# leaving "another distribution is..." at the bottom of a column.
_FLOW_TUPLE = re.compile(
    r"\s*\\begin\{center\}\s*\\adjustbox\{max width=\\linewidth\}"
    r"\{\$\\displaystyle\s*([()\d., \\]{1,60})\s*\$\}\s*\\end\{center\}"
)


def _flow_tail(body, end, budget):
    paragraphs = []
    # _inline_steps pads shortened displays with empty comment lines.
    for _ in range(5):
        follow = re.compile(r"(?:[ \t]*\n)(?:[ \t]*%?[ \t]*\n)*[ \t]*([^\n]+)").match(body, end)
        if not follow:
            break
        text = follow[1].strip()
        pos = follow.end()
        if len(text) > budget or not _flow_text(text):
            # Take a whole timestamped sentence from a long paragraph only
            # when the remaining text begins at its own timestamp.
            first, boundary, _ = text.partition(r"}\tsmarkcopy{")
            if not boundary or not first.startswith(r"\tsmarkcopy{"):
                break
            text = first + "}"
            if len(text) > budget or not _flow_text(text):
                break
            pos = follow.start(1) + len(follow[1]) - len(follow[1].lstrip()) + len(text)
        if text.endswith(("如下", "为", "分布", "故", "于是", "可得")):
            numbers = _FLOW_TUPLE.match(body, pos)
            if not numbers:
                break
            text += r"\enspace\(" + numbers[1].strip().replace(r",\ ", r",\allowbreak\ ") + r"\)"
            pos = numbers.end()
        paragraphs.append(text)
        budget -= len(text)
        end = pos
    return paragraphs, end


def _flow_equalities(body, pos):
    """Keep short, unnumbered display equations with the explanation of the diagram."""
    extra = []
    for _ in range(2):
        m = re.compile(r"\s*\\\[\s*([^%&\[\]]{3,65}?)\s*\\\]").match(body,pos)
        if not m:
            break
        eq = m[1]
        if ("=" not in eq or eq.count("{") != eq.count("}") or
                re.search(r"\\(?!(?:frac|eta|gamma|quad|qquad|Delta)\b|[,;!])",eq)
                or not re.fullmatch(r"[\w\\{}^=+.,()/\s-]+",eq,re.ASCII)
                or len(re.sub(r"\\(?:frac|eta|gamma|Delta)\b|[\s{}_]","",eq)) > 32):
            break
        pos = m.end()
        extra.append(r"\[" + " ".join(eq.split()) + r"\]")
        text, until = _flow_tail(body,pos,230)
        if not text:
            break
        extra.extend(text)
        pos = until
    return extra, pos


def _bind_caption(match):
    """Keep the image, clickable timestamp and caption on the same page."""
    inner = match[0].split(r"\begin{center}",1)[1].rsplit(r"\end{center}",1)[0]
    caption_text = match["caption"].split(r"\tstamp",1)[0]
    if ("PPT：" in caption_text and re.search(r"单摆示意|气缸剖面|图示意一般热机循环|内燃机气缸|热量转化为功",caption_text)
            and not re.search(r"测量|刻度|读数|公式|尺寸|\\frac|=",caption_text)):
        inner = inner.replace(r"height=.22\textheight",r"height=.155\textheight",1)
    if match["path"].endswith("_levels.png"):
        inner = inner.replace(r"width=.55\linewidth,height=.22\textheight",
                              r"width=.78\linewidth,height=.39\textheight",1)
    if match["path"].endswith("_curve.png") and "单粒子概率随能量" in match["caption"]:
        inner = inner.replace(r"height=.22\textheight",r"height=.32\textheight",1)
    if ("板书" in match["caption"] and match["path"].endswith(".png")
            and re.search("坐标系|函数|曲线|点与区间|图像|_axis", match[0])):
        inner = inner.replace("height=.22", "height=.15", 1)
    if (match["path"].endswith(".png") and "板书：" in match["caption"]
            and re.search("集合|开球|邻域", match["caption"])
            and re.search("示意|内部点|边界点", match["caption"])
            and not re.search(r"测量|刻度|读数|公式|证明|\\frac|=", match["caption"])):
        inner = inner.replace(r"height=.22\textheight", r"height=.15\textheight", 1)
    # Keep source order even at page breaks. A wide slide often hits the width
    # limit before the nominal height, so compare against the actual art box.
    cap = match["caption"].split(r"\tstamp",1)[0]
    if (r"height=.22\textheight" in inner and len(cap)<=80 and "PPT" in cap
            and not re.search(r"表格|刻度|读数|电路|题图|测量|尺寸|推导|\\frac|=", cap)):
        inner = inner.replace(r"height=.22\textheight", r"height=\jxArtLimit",1)
        if (match["caption"].count(r"\tstamp") <= 1 and
                not re.search(r"公式|表达式|数据|分布曲线|微元|子图|坐标系|光路|结构式|受力|板书|手绘", cap)):
            art, sep, caption = inner.partition(r"\\[2pt]")
            # Reserve a line for the caption plus interline glue. Only the
            # picture is boxed, so labels and clickable times are emitted once.
            inner = (r"\leavevmode\begingroup\setbox0=\hbox{" + art.strip() + "}"
                     r"\ifdim\jxArtSpace<\ht0 \ifdim\jxArtSpace>.80\ht0 "
                     r"\resizebox{!}{\jxArtSpace}{\copy0}\else\box0\fi\else\box0\fi"
                     r"\endgroup" + sep + caption)
        return (r"\par\smallskip\begingroup\def\jxArtLimit{.22\textheight}"
                + r"\def\jxArtSpace{\maxdimen}"
                + r"\ifinner\else\ifdim\pagegoal<\maxdimen"
                + r"\edef\jxArtSpace{\the\dimexpr\pagegoal-\pagetotal-20pt\relax}"
                + r"\dimen0=\dimexpr\pagegoal-\pagetotal-27pt\relax"
                + r"\ifdim\dimen0>.186\textheight\ifdim\dimen0<.22\textheight"
                + r"\edef\jxArtLimit{\the\dimen0}\fi\fi\fi\fi"
                + r"\noindent\begin{minipage}{\linewidth}\centering"
                + inner + r"\end{minipage}\par\endgroup\smallskip")
    return (r"\par\smallskip\noindent\begin{minipage}{\linewidth}\centering"
            + inner + r"\end{minipage}\par\smallskip")


def _simple_chalk_caption(caption):
    # Count simple point and interval labels as printed, not by TeX source length.
    text = caption.split(r"\quad ")[-1].strip()
    text = re.sub(r"\$(?:x_0(?:\s*(?:[+-]|\\pm)\s*\\delta)?|\\delta|\\beta)\$",
                  lambda m: "x±δ" if len(m[0]) > 8 else "x", text)
    return ("板书" in text and len(text) <= 32
            and not re.search(r"[$=]|受力|电路|推导|公式|多个|三维|函数|曲线|几何|坐标系", text)
            and re.search("示意|数轴|点与区间|草图|箭头", text) is not None)


def _plot_prose(before, caption):
    """A single short derivation explaining the axes of its accompanying plot."""
    cap = caption.split(r"\tstamp", 1)[0]
    if ("PPT：" not in cap or len(cap) > 96 or caption.count(r"\tstamp") != 1
            or not re.search("图|曲线", cap.split(r"\quad")[-1])
            or re.search(r"表格|电路|光路|测量|尺寸|刻度|方程组|子图|读数|\\frac|=", cap)):
        return None
    titles = list(re.finditer(r"(?m)^\\subsection\{[^{}\n]+\}[ \t]*(?=\r?$)", before))
    if not titles:
        return None
    start = titles[-1].end()
    text = before[start:].strip()
    if (not 230 <= len(text) <= 760 or "横轴" not in text or "纵轴" not in text
            or not re.search(r"斜率|截距|拟合", text)
            or re.search(r"下图|图[中示]|图\s*\d|\n\s*\n|\\(?:ref|label|begin|end)\b", text)):
        return None
    # TeX pads inline displays with comment lines. Keep each original prose
    # run together, and only wrap a short standalone equation without tags.
    lines = [s.strip() for s in text.splitlines() if s.strip() not in ("", "%")]
    chunks = []
    while lines:
        if lines[0] == r"\[":
            if len(lines) < 3 or lines[2] != r"\]" or not re.fullmatch(
                    r"[A-Za-z0-9_^={}()+*/., -]{3,22}", lines[1]):
                return None
            if lines[1].count("{") != lines[1].count("}"):
                return None
            chunks.append(r"\[" + lines[1] + r"\]")
            lines = lines[3:]
        else:
            line = lines.pop(0)
            if not _flow_text(line):
                return None
            if chunks and not chunks[-1].endswith(r"\]"):
                chunks[-1] += line
            else:
                chunks.append(line)
    if len(chunks) == 3 and chunks[1].startswith(r"\["):
        return start, chunks
    return None


def _compact_figures(src):
    """Flow text around related diagrams, preserving source order and anchors."""
    pre, sep, body = src.partition(r"\begin{document}")
    if (not sep or "{ctexart}" not in pre or r"\includegraphics" not in body
            or "right=68mm" in pre or r"\jxFlow" in pre):
        return src
    # Keep a short paragraph introducing an enumerated set of possibilities
    # with its compact display. Do not strand just “只有” on the next page.
    short_group = re.compile(
        r"(?m)^\\paragraph\{[^{}%\n]{1,20}\}\s*\n"
        r"(?P<intro>\\tsmarkcopy[^\n]{1,150}?(?:只有|如下|分别为|如下所示)[：:]?\})\s*"
        r"\\\[\s*\\begin\{gathered\}(?P<rows>[()\d., \t\\]{1,130})\\end\{gathered\}\s*\\\]")
    body = short_group.sub(
        lambda m: r"\begin{samepage}" + m[0] + r"\end{samepage}"
        if _flow_text(m["intro"]) and m["rows"].count(r"\\") <= 3 else m[0], body)

    # Paired captions have limited width. Drop redundant drawing boilerplate,
    # preserving the diagram description, math and clickable time.
    body = re.sub(r"(\\textbf\{图 \d+\}\\quad 板书：)(?:黑板手绘示意图：|手绘的 )(?=[^\n]*\\tstamp\{)",
                  r"\1", body)

    def art(m, height, *, keep_caption=False):
        cap = m["caption"]
        if not keep_caption:
            cap = cap.replace(r"\quad $PPT$：", r"\enspace ").replace(
                r"\quad PPT：", r"\enspace ")
        return (r"\centering\includegraphics[width=.98\linewidth,height=" + height
                + r"\textheight,keepaspectratio]{" + m["path"] + r"}\par\vskip 2pt"
                + r"{\small " + cap + "}" + (m["label"] or ""))

    def vector_pair(pair):
        # Measure the actual wide and tall board fragments. Limit the taller
        # sketch to the other's height unless that would shrink it excessively.
        parts = [r"\par\smallskip\begingroup\dimen0=.19\textheight\relax"]
        for view in pair:
            parts.append(r"\setbox0=\hbox{\includegraphics[width=.47\linewidth,height=.19\textheight,"
                         r"keepaspectratio]{" + view["path"] + r"}}\ifdim\ht0<\dimen0 \dimen0=\ht0\fi")
        parts.append(r"\ifdim\dimen0<.11\textheight \dimen0=.11\textheight\fi"
                     r"\edef\jxPairLimit{\the\dimen0}\noindent ")
        parts.append(gallery(pair, ".19").replace(r"height=.19\textheight", r"height=\jxPairLimit"))
        return "".join(parts) + r"\par\endgroup\smallskip"

    def gallery(figs, height, *, keep_caption=False):
        rows = []
        for j in range(0, len(figs), 2):
            pair = figs[j:j+2]
            width = ".48" if len(pair) == 2 else ".98"
            rows.append(r"\hfill".join(
                r"\begin{minipage}[t]{" + width + r"\linewidth}\vspace{0pt}"
                + art(m, height, keep_caption=keep_caption) + r"\end{minipage}" for m in pair))
        return r"\par\vskip 6pt ".join(rows)

    def flow(width, panel, lines, initial="", *, split=0):
        # A zero-width marker identifies where the centered fallback belongs.
        # Reuse the measured image box so captions and anchors are emitted once.
        parts = [(r"\jxFlowMath{" + line[2:-2] if line.startswith(r"\[") else
                  r"\jxFlowPara{" + line) + "}" for line in lines]
        parts.insert(split, r"\jxPlace")
        text = "".join(parts)
        return r"\jxFlow{" + width + "}{" + panel + "}{" + initial + "}{" + text + "}"

    def pad(old, new):
        return new + "\n" * max(0, old.count("\n") - new.count("\n"))

    # Many small pictures attached to consecutive list items: keep native
    # list numbering, with a single gallery rather than one tall row per item.
    def list_flow(match):
        content = match[0]
        figures = list(_SINGLE_ART.finditer(content))
        if not (2 <= len(figures) <= 6 and all(_art_kind(f) for f in figures)):
            return None
        plain = _SINGLE_ART.sub("", content)
        lines = [s.strip() for s in plain.splitlines()[1:-1] if s.strip()]
        if (not 2 <= len(lines) <= 8 or len(plain) > 650
                or not all(s.startswith(r"\item ") and _flow_text(s[6:]) for s in lines)):
            return None
        tail, end = _flow_tail(body, match.end(), 270)
        # Keep the text-to-picture correspondence visible after grouping.
        marked = []
        for item in content.split(r"\item ")[1:]:
            refs = [re.search(r"图 (\d+)", f["caption"])[1] for f in _SINGLE_ART.finditer(item)]
            prose = _SINGLE_ART.sub("", item).split(r"\end{enumerate}")[0].strip()
            if refs and not re.search(r"图\s*\d", prose):
                prose += r"\nobreak\enspace{\scriptsize\color{black!60}图 " + "、".join(refs) + "}"
            marked.append(r"\item " + prose)
        listing = r"\begin{enumerate}\setlength{\itemsep}{4pt}" + " ".join(marked) + r"\end{enumerate}"
        panel = gallery(figures, ".076" if len(figures) > 2 else ".11")
        return pad(body[match.start():end], flow(".435", panel, tail, listing)), end

    edits = []
    for match in re.finditer(r"(?ms)^\\begin\{enumerate\}[ \t]*$.*?^\\end\{enumerate\}[ \t]*$", body):
        result = list_flow(match)
        if result is not None:
            edits.append((match.start(), result[1], result[0]))
    for start, end, replacement in reversed(edits):
        body = body[:start] + replacement + body[end:]

    matches = list(_SINGLE_ART.finditer(body))
    # Three short, named comparisons can share one row. Require the same
    # slide and an exact one-to-one name match; retain each explanation.
    comparisons = []
    for index, first in enumerate(matches[:-2]):
        trio = matches[index:index+3]
        if comparisons and first.start() <= comparisons[-1][1]:
            continue
        names, stamps, columns = set(), set(), []
        for j, figure in enumerate(trio):
            a = trio[j-1].end() if j else max(0, first.start()-200)
            intro = re.search(r'(?m)^(\\tsmarkcopy\{[0-9:]+\}\{“([^“”{}\\]{1,10})”：[^%\n]{4,72}\})\s*\Z',
                              body[a:figure.start()])
            cap = figure["caption"]
            time = re.search(r'\\tstamp\{([0-9:]+)\}',cap)
            if (not intro or not time or not _flow_text(intro[1])
                    or not figure["path"].endswith("_slide.png")
                    or "“"+intro[2]+"”" not in cap or "曲线" not in cap
                    or len(cap.split(r"\tstamp")[0])>65
                    or re.search(r"刻度|公式|读数|\\frac|表格|子图|数据",cap)
                    or (j and body[a:a+intro.start()].strip())):
                break
            if j==0:
                begin = a+intro.start()
            names.add(intro[2])
            stamps.add(time[1])
            columns.append(r"\begin{minipage}[t]{.318\linewidth}\vspace{0pt}"
                           +art(figure, ".145")+r"\par\smallskip\raggedright "
                           +intro[1]+r"\end{minipage}")
        if len(names)==3 and len(stamps)==1:
            end = trio[-1].end()
            row = r"\par\smallskip\noindent"+r"\hfill".join(columns)+r"\par\smallskip"
            comparisons.append((begin,end,pad(body[begin:end],row)))
    for start, end, replacement in reversed(comparisons):
        body = body[:start]+replacement+body[end:]
    if comparisons:
        matches = list(_SINGLE_ART.finditer(body))
    kinds = [_art_kind(m) for m in matches]
    out, cursor, i = [], 0, 0
    while i < len(matches):
        m, kind = matches[i], kinds[i]
        i += 1
        start, end = m.span()
        before = body[cursor:start]
        lead = _art_lead(before)
        plot = _plot_prose(before, m["caption"])
        if plot:
            offset, lines = plot
            tail, until = _flow_tail(body, end, 175)
            if (len(tail) == 1 and tail[0].endswith(("。", "。}"))
                    and re.match(r"\s*\\(?:sub)*section\{", body[until:])):
                row = flow(".36", art(m, ".165", keep_caption=True),
                           lines + tail, split=len(lines))
                out.extend((before[:offset], pad(body[cursor+offset:until], "\n" + row)))
                cursor = until
                continue
        # Only group diagrams whose adjacent explanations come from the verified
        # occupation table. Each explanation stays with its own image and links.
        if i < len(matches) and "能级占据图，蓝点对应" in m["caption"]:
            other = matches[i]
            details = []
            for fig in (m, other):
                para = re.match(r"\s*(\\tsmarkcopy\{[\d:]+\}\{按能量从高到低读出[^\n]+)", body[fig.end():])
                if (not para or "能级占据图，蓝点对应" not in fig["caption"]
                        or not _flow_text(para[1]) or len(para[1]) > 210
                        or not para[1].endswith(r"\)。}")):
                    break
                details.append((fig.end()+para.end(), para[1]))
            if len(details)==2 and not body[details[0][0]:other.start()].strip():
                end = details[1][0]
                panels = [r"\begin{minipage}[t]{.48\linewidth}\vspace{0pt}\begingroup"
                          + art(fig, ".145") + r"\par\endgroup\smallskip\noindent "
                          + detail[1] + r"\end{minipage}" for fig,detail in zip((m,other),details)]
                row = r"\par\smallskip\noindent " + r"\hfill".join(panels) + r"\par\smallskip"
                out.extend((before, pad(body[start:end], row)))
                cursor = end
                i += 1
                continue
        if i+1 < len(matches):
            trio = matches[i-1:i+2]
            # A complete contact sheet plus two enlarged examples. Preserve the
            # sheet's width and give the two narrow ladders the remaining space.
            if (m["path"].endswith("_levels.png") and "占据方案" in m["caption"]
                    and len({f["path"] for f in trio}) == 3
                    and all(not body[a.end():b.start()].strip() for a,b in zip(trio,trio[1:]))
                    and all("能级分布示意图" in f["caption"] and len(f["caption"]) < 140 for f in trio)
                    and all("蓝点" in f["caption"] and "纵轴" in f["caption"] for f in trio[1:])
                    and len({tuple(re.findall(r"\\tstamp\{([\d:]+)\}", f["caption"])) for f in trio}) == 1
                    and m["caption"].count(r"\tstamp{") == 1):
                end = trio[-1].end()
                panels = [r"\begin{minipage}[t]{" + width + r"\linewidth}\vspace{0pt}"
                          + art(f, ".226") + r"\end{minipage}"
                          for f,width in zip(trio,(".47",".25",".25"))]
                row = r"\par\smallskip\noindent " + r"\hfill".join(panels) + r"\par\smallskip"
                out.extend((before, pad(body[start:end], row)))
                cursor = end
                i += 2
                continue
            if (all("晶格" in f["caption"] and "PPT：" in f["caption"] for f in trio)
                    and all(not body[a.end():b.start()].strip() for a,b in zip(trio,trio[1:]))
                    and len({f["caption"].split(r"\tstamp{")[-1].split("}")[0] for f in trio})==1
                    and all(r"\tstamp{" in f["caption"] and len(f["caption"])<140 for f in trio)):
                end = trio[-1].end()
                row = r"\par\smallskip\noindent " + r"\hfill".join(
                    r"\begin{minipage}[t]{.32\linewidth}\vspace{0pt}" + art(f,".15")
                    + r"\end{minipage}" for f in trio) + r"\par\smallskip"
                out.extend((before, pad(body[start:end], row)))
                cursor = end
                i += 2
                continue
        if i < len(matches) and not body[end:matches[i].start()].strip():
            # The same axes or two views of one device can share a row.
            # Never shrink a table or a diagram with measured values to do so.
            other = matches[i]
            pair = [f["caption"].split(r"\tstamp",1)[0].split(r"\quad ",1)[-1] for f in (m,other)]
            clocks = [re.findall(r"\\tstamp\{([\d:]+)\}", f["caption"]) for f in (m,other)]
            ladders = all(c.startswith("PPT：") and len(c) < 65 and "能级" in c
                          and "蓝色圆点" in c and "E$" in c
                          and not re.search(r"数据|表格|读数|曲线|公式|=|\\(?:frac|sum)",c)
                          for c in pair)
            # The verified probability table and its scatter plot describe the
            # same data. The recalculated values in the caption remain full size.
            chart_pair = (all(f["path"].endswith("_context.png") for f in (m,other))
                          and "概率" in pair[0] and "散点图" in pair[0]
                          and pair[1].startswith("PPT：按权重复算，能级")
                          and max(map(len,pair)) < 65)
            if (len(clocks[0]) == 1 and clocks[0] == clocks[1] and m["path"] != other["path"]
                    and (ladders or chart_pair)):
                end = other.end()
                row = (r"\par\smallskip\noindent "
                       + gallery([m,other], ".22", keep_caption=True) + r"\par\smallskip")
                out.extend((before, pad(body[start:end], row)))
                cursor = end
                i += 1
                continue
            # Verified ladders repeat at both video times. Keep each caption and
            # both links verbatim, and never pair different axes or clock orders.
            if len(set(clocks[0])) == 2 and len(clocks[0]) == 2 and clocks[0] == clocks[1]:
                levels = [re.fullmatch(
                    r"PPT：能级占据示意图，纵轴(?:刻度|标度为) (\$\d+\$ 至 \$\d+E\$)，"
                    r"蓝点表示粒子，微观态数 \\\(W=\d+\\\)。\s*", c) for c in pair]
                if all(levels) and levels[0][1] == levels[1][1] and m["path"] != other["path"]:
                    end = other.end()
                    row = (r"\par\smallskip\noindent "
                           + gallery([m,other], ".18", keep_caption=True) + r"\par\smallskip")
                    out.extend((before, pad(body[start:end], row)))
                    cursor = end
                    i += 1
                    continue
            force_pair = (len(clocks[0]) == 1 and clocks[0] == clocks[1]
                          and all("受力" in c and "斜面" in c for c in pair))
            if (all(c.startswith("PPT：") and len(c) <= (76 if force_pair else 52) and
                    not re.search(r"表格|刻度|读数|数据|推导|电路|光路|(\d+[.]\d+)|=|\\(?:frac|sum)", c)
                    for c in pair)
                    and (force_pair or all(re.match(r"PPT：\$[a-zA-Z]-[a-zA-Z]\$",c) for c in pair)
                         and pair[0][:9] == pair[1][:9]
                         or (len(pair[0])>11 and pair[0][:10]==pair[1][:10]
                             and all(re.search("示意|活塞|箭头|移动|气缸",c) for c in pair)))):
                end = other.end()
                row = r"\par\smallskip\noindent " + gallery([m,other], ".18") + r"\par\smallskip"
                out.extend((before, pad(body[start:end], row)))
                cursor = end
                i += 1
                continue
        if not kind and i < len(matches) and not kinds[i]:
            gap = body[end:matches[i].start()]
            # Adjacent, briefly captioned sketches captured together may share a row.
            caps = [fig["caption"].split(r"\tstamp", 1)[0] for fig in (m, matches[i])]
            stamps = [re.search(r"\\tstamp\{((?:\d+:)?\d{1,2}:\d\d)\}", f["caption"])
                      for f in (m, matches[i])]
            seconds = [sum(int(n)*60**j for j,n in enumerate(reversed(st[1].split(":"))))
                       for st in stamps if st]
            # Pair nearby chalk graphs only across a short, self-contained
            # explanation of the same function family. Never cross a heading,
            # list, figure reference, theorem, or an unfinished derivation.
            functions = (len(seconds) == 2 and abs(seconds[0]-seconds[1]) <= 90
                         and all("板书" in c and re.search("函数|反[正余]弦|反正切", c)
                                 and len(c) <= 60 for c in caps)
                         and 0 < len(gap) <= 360 and re.search("函数|反[正余]弦|反正切", gap)
                         and re.fullmatch(r"(?:\s*\\tsmarkcopy\{[\d:]+\}\{[^\n]+\}\s*)+"
                                          r"(?:\\\[[^%\[\]]+\\\]\s*"
                                          r"(?:\\tsmarkcopy\{[\d:]+\}\{[^\n]+\}\s*)+)?", gap)
                         and not re.search(r"图|如下|[%&]|\\(?:begin|end|label|ref|item|\w*section)\b", gap)
                         and gap.count("{") == gap.count("}"))
            # Two adjacent vector sketches of one example sometimes share a
            # caption even though one crop contains the working, not the graph.
            # Keep both views and timestamps; label the pair by its common subject.
            if (not gap.strip() and len(seconds)==2 and abs(seconds[0]-seconds[1])<=90
                    and all(f["path"].endswith("_vec.pdf") for f in (m,matches[i]))
                    and all("板书：" in c and len(c)<=64 and not re.search("证明|推导|受力|电路|公式",c) for c in caps)):
                subjects = [re.findall(r"\$([^$\n]{2,22})\$", c) for c in caps]
                same_graph = (all("函数" in c and "图像" in c for c in caps) and subjects[0]
                              and subjects[0]==subjects[1] and re.fullmatch(r"y=[x0-9^+|()-]+",subjects[0][0]))
                same_triangle = (all("直角三角形" in c for c in caps) and subjects[0]==subjects[1]
                                 and len(subjects[0]) == 2 and re.fullmatch(r"[a-z],[a-z],[a-z]",subjects[0][0])
                                 and re.fullmatch(r"\\(?:alpha|beta|theta)|heta",subjects[0][1]))
                if same_graph or same_triangle:
                    pair = []
                    for j,f in enumerate((m,matches[i])):
                        group = f.groupdict()
                        subject = "$"+subjects[0][0]+"$" if same_graph else "直角三角形"
                        prefix = group["caption"].partition(r"\quad ")[0]
                        stamp = group["caption"][group["caption"].index(r"\tstamp"):]
                        group["caption"] = prefix + r"\quad " + subject + "相关板书（"+"一二"[j]+"） " + stamp
                        pair.append(group)
                    end = matches[i].end()
                    row = vector_pair(pair)
                    out.extend((before, pad(body[start:end], row)))
                    cursor = end
                    i += 1
                    continue
            if functions or (not gap.strip() and len(seconds) == 2 and abs(seconds[0]-seconds[1]) <= 15
                    and all(_simple_chalk_caption(cap) for cap in caps)):
                end = matches[i].end()
                # Fit adjacent chalk diagrams as one row. Reserve two caption
                # lines; never scale the text, duplicate a link or split the pair.
                pair = gallery([m, matches[i]], ".15").replace(
                    r"height=.15\textheight", r"height=\jxChalkLimit")
                row = (r"\par\smallskip\begingroup\def\jxChalkLimit{.15\textheight}"
                       r"\ifinner\else\ifdim\pagegoal<\maxdimen "
                       r"\dimen0=\dimexpr\pagegoal-\pagetotal-36pt\relax "
                       r"\ifdim\dimen0>.12\textheight\ifdim\dimen0<.15\textheight "
                       r"\edef\jxChalkLimit{\the\dimen0}\fi\fi\fi\fi "
                       r"\noindent " + pair + r"\par\endgroup\smallskip")
                out.extend((before, pad(body[start:end], gap + row)))
                cursor = end
                i += 1
                continue
        if not kind and "剖面结构图" in m["caption"] and "_context.png" in m["path"]:
            tail, until = _flow_tail(body, end, 420)
            if (len(tail) >= 2 and "剖面" in tail[0] and not _DETAILED_ART.search(m["caption"])):
                extra, until = _flow_equalities(body, until)
                first = [lead["line"]] if lead and not lead["item"] and _flow_text(lead["line"]) else []
                if first:
                    start = cursor + lead.start("line")
                row = flow(".30", art(m, ".15"), first + tail + extra, split=len(first))
                out.extend((body[cursor:start], pad(body[start:until], row)))
                cursor = until
                continue
        if not kind:
            # A labelled distribution plot can sit beside a sequence of short
            # explanations at its original height. Keep other detailed art separate.
            if (lead and not lead["item"] and "分布曲线" in m["caption"] and "板书" not in m["caption"]
                    and "图" in lead["line"] and len(_flow_tail(body, end, 480)[0]) >= 3):
                kind = "plot"
            else:
                continue
        if kind == "diagram" and (not lead or not lead["item"]):
            # A direct explanation may *follow* the illustration. TeX measures
            # both blocks; if prose runs short it centers the art in place.
            tail, until = _flow_tail(body, end, 500)
            if tail and re.match(r"(?:\\tsmarkcopy\{[\d:]+\}\{)?(?:如?图中|图示)", tail[0]):
                first = [lead["line"]] if lead and _flow_text(lead["line"]) else []
                if first:
                    start = cursor + lead.start("line")
                extra, until = _flow_equalities(body, until)
                row = flow(".39", art(m, ".115"),
                           first + tail + extra, split=len(first))
                out.extend((body[cursor:start], pad(body[start:until], row)))
                cursor = until
                continue
        is_item = bool(lead and lead["item"])
        figs = [m]
        lines = []
        if lead and (is_item or re.search(r"图|示意|如[下右]|模型|棋盘", lead["line"])):
            start = cursor + lead.start("line")
            lines.append(lead["line"])
        if i < len(matches) and kinds[i] == kind:
            other = matches[i]
            gap = body[end:other.start()]
            second = _art_lead(gap)
            if not gap.strip() or (kind == "curve" and not is_item and lines and second and not second["item"]
                                   and not gap[:second.start()].strip() and "图" in second["line"]):
                if gap.strip():
                    lines.append(second["line"])
                figs.append(other)
                i += 1
                end = other.end()
        if lines:
            budget = 480 if kind == "plot" else 590 - sum(map(len, lines))
            tail, end = _flow_tail(body, end, budget)
            split = len(lines)
            lines = [s.replace("如下图所示", "如图所示") for s in lines] + tail
            if len(figs) == 2:
                row = flow(".50", gallery(figs, ".125"), lines, split=split)
            elif kind == "plot":
                row = flow(".40", art(m, ".22"), lines, split=split)
            else:
                height = {"particles": ".10", "diagram": ".11"}.get(kind, ".14")
                row = flow(".36" if kind == "curve" else ".30", art(m, height), lines, split=split)
        elif len(figs) == 2:
            row = r"\par\smallskip\noindent " + gallery(figs, ".15") + r"\par\smallskip"
        else:
            continue
        if is_item:
            row = r"\begin{minipage}[t]{\linewidth}" + row + r"\end{minipage}"
        out.extend((body[cursor:start], pad(body[start:end], row)))
        cursor = end
    if not edits and not out:
        return pre + sep + body
    return pre + " ".join(_FLOW_DEFS.splitlines()) + sep + "".join(out) + body[cursor:]


def _lecture_layout(src: str, tex: Path) -> str:
    """Apply the same front matter to original and recoloured lecture PDFs."""
    if not (tex.name in ("notes.tex", "notes.annotated.tex") or tex.name.startswith("_styled_")):
        return src
    pre, sep, body = src.partition(r"\begin{document}")
    if not sep or "{ctexart}" not in pre or r"\maketitle" not in body:
        return src
    folder = tex.parent.parent if tex.parent.name == "build" else tex.parent
    try:
        info = json.loads((folder / "pku_meta.json").read_text("utf-8-sig"))
        if not isinstance(info, dict):
            info = {}
    except (ValueError, OSError):
        info = {}

    def clean(value):
        return " ".join(value.split())[:100] if isinstance(value, str) else ""

    def literal(text):
        special = {"\\": r"\textbackslash{}", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
        return "".join(special.get(c, "\\" + c if c in "#$%&_{}" else c) for c in text)

    teacher = clean(info.get("teacher"))
    course = clean(info.get("course_name")) or clean(info.get("course"))
    when = clean(info.get("date")) or clean(info.get("lecture_date")) or folder.name
    date = re.match(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d:\d\d))?", when)
    numbered = folder.name.isdigit() and folder.parent.parent.name in ("data","课程资料")
    if not course and (info or numbered or re.fullmatch(r"\d{4}-\d\d-\d\d", folder.name)):
        parent = folder.parent.name
        if parent not in ("data", "课程资料") and (teacher or "-" in parent or folder.parent.parent.name in ("data", "课程资料")):
            course = parent.removesuffix("-" + teacher).removesuffix("-" + teacher + "等") if teacher else parent
    details = [f"第 {folder.name} 讲"] if numbered and not date else []
    if date:
        year, month, day, hour = date.groups()
        details.append(f"{year} 年 {int(month)} 月 {int(day)} 日" + ("  " + hour if hour else ""))
    period = re.search(r"第\s*\d+(?:\s*[-–~至]\s*\d+)?\s*节", clean(info.get("title")))
    if period:
        details.append(period[0])
    if teacher:
        details.append(teacher)
    subject = re.search(r"(?m)^\\title\{([^{}\\%#$&_^~]+)\}", pre)
    topic = subject[1].strip() if course and subject else ""
    if topic == course or re.match(r"^\d|^第\s*\d+讲", topic):
        topic = ""
    heading = literal(course) or r"\@title"
    meta = r"\quad\textperiodcentered\quad ".join(map(literal, details))
    sections = len(re.findall(r"(?m)^\s*\\section\s*\{", body))
    subs = len(re.findall(r"(?m)^\s*\\subsection\s*\{", body))
    depth = 2 if not sections or sections + subs <= 27 else 1
    count = sections + (subs if depth == 2 else 0)
    # XeTeX: a single rectangular annotation stays independent of a body
    # timestamp link spanning a page break. Nested bann/eann links lose both.
    front = r"""
\usepackage{geometry,xcolor,fancyhdr,hyperref}
\geometry{top=18mm,headheight=21pt,headsep=4mm}
\providecolor{jxAccent}{HTML}{982531}
\IfFontExistsTF{STXingkai}{\newCJKfontfamily\jxWordmark{STXingkai}}{
\IfFontExistsTF{Xingkai SC}{\newCJKfontfamily\jxWordmark{Xingkai SC}}{\newcommand{\jxWordmark}{\kaishu}}}
\pagestyle{fancy}\fancyhf{}
\setlength{\headwidth}{\textwidth}
\fancyhead[L]{{\color{jxAccent}\Large\jxWordmark 记学}}
\newsavebox{\jxDownload}
\AtBeginDocument{\sbox{\jxDownload}{\footnotesize\color{black!65}下载记学\enspace http://59.110.126.113/}}
\fancyhead[C]{\leavevmode\hbox{\ifdefined\XeTeXversion
\special{pdf:ann width \the\wd\jxDownload\space height \the\ht\jxDownload\space depth \the\dp\jxDownload\space
<< /Type /Annot /Subtype /Link /Border [0 0 0] /A << /S /URI /URI (http://59.110.126.113/) >> >>}\usebox{\jxDownload}
\else\href{http://59.110.126.113/}{\usebox{\jxDownload}}\fi}}
\fancyhead[R]{\small\color{jxAccent}\thepage}
\renewcommand{\headrule}{\color{jxAccent!55}\hrule height .45pt}
\makeatletter
\renewcommand{\maketitle}{\par\begingroup\raggedright
{\LARGE\bfseries HEADING\par}
TOPIC\vskip 6pt{\normalsize\color{black!72}DETAILS\par}\endgroup}
\let\jxContents\tableofcontents
\renewcommand{\tableofcontents}{\begingroup
\value{tocdepth}=DEPTH\relax\setlength{\parskip}{0pt}
\renewcommand*\l@section{\vskip GAPpt\@dottedtocline{1}{0pt}{2em}}
\renewcommand*\l@subsection{\@dottedtocline{2}{2em}{3em}}
\jxContents\endgroup\clearpage}
\makeatother
"""
    if "jxAccent" not in pre:
        front += r"\geometry{left=13mm,right=13mm,bottom=13mm}\linespread{.94}" + "\n"
    front = (front.replace("DEPTH", str(depth)).replace("GAP", "1" if count > 36 else "6")
             .replace("TOPIC", r"\vskip 6pt{\large\color{jxAccent}" + literal(topic) + r"\par" + "}" if topic else "")
             .replace("DETAILS", meta).replace("HEADING", heading))
    if count and r"\tableofcontents" not in body:
        body = body.replace(r"\maketitle", r"\maketitle" + "\n" + r"{\small\tableofcontents}", 1)
    # Keep diagnostics after the preamble aligned with the original source.
    return pre + " ".join(front.splitlines()) + sep + body


_LEGACY_DISPLAY = re.compile(
    r"(?m)^\\begin\{center\}\n\\adjustbox\{max width=\\linewidth\}\{\$\\displaystyle\n"
    r"([^$\n%]+)\n\$\}\n\\end\{center\}[ \t]*$")
_KEY_RESULT = re.compile(
    r"定律|原理|公理|恒等式|公式|法则|关系式|核心|重要|重点|本质|答案|总结|"
    r"判据|充要|必有|等价条件|永远不会|不等式|守恒定律|主要结果|正是|必要条件|统一写成|分布函数|分布简化为|思考题")
_STEP_CUE = re.compile(
    r"令|代入|若记|取值|限制在|取自区间|设|其中|即|于是|此时|可写成|可得|展开|代回|整理|"
    r"两边|分别|从而|有[，：:]?$|得[，：:]?$|情形|个数|微观态数|对数|条件|守恒|化为|分配方式|则内能|平均值为")


def _collapse_stamped_repeats(src):
    """Merge adjacent identical displays only with the same stamped explanation."""
    if r"\tsmarkcopy{" not in src or r"\begin{verbatim" in src:
        return src
    pair = re.compile(
        r"(?m)^\\\[\n(?:(?!\\[\[\]]|\\tsmark)[^\n%]{1,360}\n){1,8}\\\]\n"
        r"\\tsmarkcopy\{[\d:]{4,8}\}\{[^{}\\%\n]{10,180}。\}")
    last = None
    parts, pos = [], 0
    for match in pair.finditer(src):
        if (last and last[0] == match[0] and len(match[0]) > 82
                and not re.search(r"\\(?:label|tag|begin|end|ref|input|def|write|stepcounter)\b", match[0])
                and re.fullmatch(r"\\tsmarkcopy\{[\d:]+\}\{[^%\n]{1,320}。\}\n", src[last.end():match.start()])
                and src.startswith(r"\tsmarkcopy{",match.end())):
            parts.append(src[pos:match.start()].rstrip("\n"))
            pos = match.end()
        last = match
    return "".join(parts) + src[pos:]


def _reading_stamps(src):
    """Keep each text link, but only print a repeated time once per short run."""
    pre, sep, body = src.partition(r"\begin{document}")
    href = r"\href{javascript:app.clipboard.setString('#1')}{#2"
    if not sep or href not in pre or r"\jxReplayText" in pre:
        return src
    pre = pre.replace(href + r"\,\,", href + r"\nobreak\,\,")
    pre += r"\newcommand{\jxReplayText}[2]{" + href + "}}"
    last = None
    anchor = -1000
    def stamp(m):
        nonlocal last, anchor
        if not m[1]:
            last = None
        elif last == m[1] and m.start() - anchor < 580:
            return m[0].replace(r"\tsmarkcopy", r"\jxReplayText")
        else:
            last, anchor = m[1], m.start()
        return m[0]
    body = re.sub(r"\\tsmarkcopy\{(\d+(?::\d\d){1,2})\}(?=\{)|"
                  r"\\(?:\w*section|item|tstamp|begin|end|clearpage|newpage)\b|%[^\n]*",
                  stamp, body)
    # 两幅同帧子图合并后，保留两个来源编号，但图注只排一次同一时间。
    body = re.sub(r"\\tstamp\{([\d:]+)\}\{图 · \1 · (figure:fig\\_\d+)\}\\allowbreak[ \t]+"
                  r"\\tstamp\{\1\}\{图 · \1 · (figure:fig\\_\d+)\}\\allowbreak",
                  lambda m: rf"\tstamp{{{m[1]}}}{{图 · {m[1]} · {m[2]}、{m[3]}}}\allowbreak", body)
    # 图号回指用 TeX 的显式空格「\ 」。只换掉普通空格会产生换行命令 \\ 和裸字 nobreak。
    body = re.sub(r"(?<![\\ ])\\? +(?=\\tstamp\{[\d:]+\}\{图)", lambda _: r"\nobreak\,", body)
    return pre + sep + body


def _inline_steps(src):
    """Set short working steps inside their sentences, leaving key results on display."""
    head, sep, body = src.partition(r"\begin{document}")
    if not sep or not (r"\[" in body or r"\adjustbox" in body):
        return src
    lines = body.split("\n")
    blocked = set()
    stack = []
    for i, line in enumerate(lines):
        # Test the enclosing environment, not an old display's own center.
        if any(name not in ("proof", "solution", "enumerate", "itemize", "example") for name in stack):
            blocked.add(i)
        for kind, name in re.findall(r"\\(begin|end)\{([^}]+)\}", re.split(r"(?<!\\)%", line)[0]):
            if kind == "begin":
                stack.append(name)
            elif stack and stack[-1] == name:
                stack.pop()
    cursor = index = 0
    displays = sorted([*_INLINE_BLOCK.finditer(body), *_LEGACY_DISPLAY.finditer(body)],
                      key=lambda match: match.start())
    for m in displays:
        index += body.count("\n", cursor, m.start())
        cursor = m.start()
        formula = m[1 if m.re is _LEGACY_DISPLAY else 2].strip()
        last = index + m[0].count("\n")
        if (not index or index in blocked or not formula or len(formula) > 85
                or _KEEP_DISPLAY.search(formula) or formula.count("=") > 2
                or formula.count(r"\frac") > 2 or formula.count("{") != formula.count("}")
                or re.search(r"\\(?:underbrace|overbrace|propto|iff|Longrightarrow)\b", formula)):
            continue
        k = index - 1
        if k and not lines[k].strip():
            k -= 1
        lead = lines[k].rstrip()
        if (not lead or "%" in lead or lead.endswith(r"\\") or _KEEP_LEAD.search(lead)
                or not re.search(r"[一-鿿]", lead) or lead.count("{") != lead.count("}")
                or re.search(r"[。！？]\}?\Z", lead) or _KEY_RESULT.search(lead)):
            continue
        # Never concatenate a quantified condition and its consequence as if
        # they were factors (e.g. "对每个 n≥1" followed by "x_n∉I_n").
        if re.search(r"(?:\\\)|(?<!\\)\$)\s*\}?\Z", lead):
            continue
        # A step cue permits a slightly longer expression. Never flow a
        # tagged display, a multi-step identity, or an isolated final inequality.
        working = _STEP_CUE.search(lead[-48:].rstrip("}"))
        assignment = bool(re.fullmatch(
            r"[^=,]{1,20}=[^=,]{1,20},\s*\\q?quad\s*[^=,]{1,20}=[^=,]{1,20},?", formula))
        # A factorial product in a denominator is not a short working step.
        # Keep the left side and the whole quotient together on display.
        if re.search(r"\\frac\{[^{}]*\}\{[^{}]*![^{}]*![^{}]*\}", formula):
            continue
        if formula.count(r"\frac") == 2:
            # Only two flat, small fractions (e.g. a substitution), never
            # nested fractions, differential identities, or long derivations.
            # Paired interval delimiters do not add any mathematical content.
            flat = re.sub(r"\\(?:left|right)\b|\\[,!]", "", formula)
            if (not working or formula.count("=") > 1 or len(flat) > 49
                    or len(re.findall(r"\\frac\{[^{}]{1,9}\}\{[^{}]{1,9}\}", formula)) < 2
                    or re.search(r"\\frac\{d[^{}]*\}\{d[^{}]*\}\s*=\s*\\frac", formula)):
                continue
        if not working and not assignment and (formula.count("=") > 1 or re.search(r"\\(?:geq?|leq?)\b", formula)):
            continue
        width = re.sub(r"\\(?:mathrm|mathbf|mathit|overline|bar|vec)\b", "", formula)
        width = re.sub(r"\\(?:sin|cos|tan|log|exp)(?![a-zA-Z])", "abc", width)
        width = re.sub(r"\\(?:left|right|frac)\b|[\s{}_^]", "", width)
        if len(re.sub(r"\\[a-zA-Z]+", "x", width)) > (33 if working else 24):
            continue
        if not working and not assignment and len(lead) > 70 and len(formula) > 30:
            continue
        inline = r"\(" + " ".join(formula.splitlines()) + r"\)"
        # Move the math inside the existing time link when the final macro
        # occupies the end of the sentence, including nested math braces.
        marker = re.split(r"\\tsmarkcopy\{\d+(?::\d+)+\}", lead)
        if len(marker) > 1 and re.fullmatch(r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}", marker[-1]):
            lines[k] = lead[:-1] + inline + "}"
        else:
            lines[k] = lead + inline
        for j in range(k + 1, last + 1):
            lines[j] = "%"
    return head + sep + "\n".join(lines)


def _split_unit_substitution(body):
    """Split a long explicit substitution before the numerical evaluation, not inside a unit."""
    if (len(body)<190 or body.count(r"\mathrm")<4 or body.count(r"\times")<5
            or body.count("=")+body.count(r"\approx")!=2 or "%" in body or "&" in body
            or _can_hbox_display_math(body)!=(True,False)):
        return body
    parts = re.split(r"(=|\\approx\b)",body)
    if len(parts)!=5 or parts[1]!="=":
        return body
    lhs, _, value, relation, result = parts
    if not (re.match(r"\s*(?:\\frac\{\d|\d)",value)
            and re.match(r"\s*\d",result) and re.search(r"\d",value)
            and lhs.strip() and len(lhs)<100 and len(result)<100):
        return body
    for part in (lhs, value, result.replace(r"\not\ll", r"\ll")):
        if (part.count("{")!=part.count("}") or part.count(r"\left")!=part.count(r"\right")
                or re.search(r"\\(?:not|def|let|overset|underset|stackrel|mathrel)\b|\\\Z|[<>!:]\Z", part.rstrip())):
            return body
    return (r"\begin{aligned}{}&" + lhs + r"\\&\quad{}=" + value +
            r"\\&\quad{}" + relation + result + r"\end{aligned}")


def _numeric_quotient_chain(body):
    """Only flat, repeated numeric sums. A fraction contributes its wider row."""
    if body.count("=") < 3 or body.count(r"\frac") < 2:
        return False
    sums = re.findall(r"\\frac\{((?:\d|[ +\-]|\\cdot)+)\}\{\d+\}", body)
    if len(sums) < 2 or any(x.count("+") < 4 for x in sums[:2]):
        return False
    # Plus signs receive binary-operator spacing. Use a conservative threshold
    # so small sums and nested fractions keep their original layout.
    return sum(len(x.replace(r"\cdot", "*").replace(" ", "")) +
               x.count("+") + .4*x.count(r"\cdot") for x in sums) >= 65


def _attach_display_closer(src):
    """Keep a lone full-width closing parenthesis with a preceding display."""
    def attach(m):
        if (m["lead"].count("（") != m["lead"].count("）")+1
                or "%" in m[0] or _can_hbox_display_math(m["math"]) != (True,False)):
            return m[0]
        return m["lead"] + m["start"] + m["math"].rstrip() + r"\mbox{）}" + m["math"][len(m["math"].rstrip()):] + r"\]" + m["gap"]
    return re.sub(r"(?m)^(?P<lead>[^\n]*（[^\n]*)(?P<start>\n[ \t]*\\\[)"
                  r"(?P<math>(?:(?!\\\[|\\\]|\n\s*\n)[\s\S]){1,500})\\\](?P<gap>\n[ \t]*)）[ \t]*$", attach, src)


def _split_display_steps(body):
    """Keep every relation, constrain breaks to balanced source rows of a long derivation."""
    if (len(body)<160 or not re.search(r"(?m)^\s*=",body)
            or re.search(r"[%&#$]|\\[\\{}]|\\(?:begin|end|middle|def|let|tag|label|not)\b",body)
            or _can_hbox_display_math(body)!=(True,False)):
        return body
    rows = body.split("\n")
    cuts = []
    for n, row in enumerate(rows):
        if not row.strip():
            continue
        # Do not move a relation out of a group, radical, denominator or paired delimiter.
        stack = []
        for ch in re.sub(r"\\(?:left|right)\b", "",row):
            if ch in "([{":
                stack.append({"(":")","[":"]","{":"}"}[ch])
            elif ch in ")]}" and (not stack or stack.pop()!=ch):
                return body
        if stack or row.count(r"\left")!=row.count(r"\right"):
            return body
        if re.match(r"^\s*=(?![=>])\s*\S",row):
            cuts.append(n)
    if not 2<=len(cuts)<=6 or not re.search(r"=|\\approx\b", "\n".join(rows[:cuts[0]])):
        return body
    for n in cuts:
        rows[n] = r"\\&\quad{}"+rows[n]
    return r"\begin{aligned}{}&" + "\n".join(rows) + r"\end{aligned}"


def _reference_repeated_integrals(src):
    """Refer to a nearby identical table, retaining the second lecture timestamp."""
    if ("高斯积分" not in src or r"\begin{document}" not in src
            or re.search(r"\\begin\{(?:verbatim|lstlisting|minted)\}", src)):
        return src
    group = re.compile(
        r"(?m)^(\\tsmarkcopy\{[\d:]+\}\{[^{}%\n]{0,35}高斯积分[^{}%\n]{0,32}[为：]\})\n"
        r"((?:\\\[\n(?:[a-zA-Z0-9\\_,.{}^ +*/()=-]{1,160}\n){2,4}\\\]\n){2,3})"
        r"(?=\\tsmarkcopy\{[\d:]+\}\{其中 \\\(\\alpha>0\\\))")
    last = None
    def compact(m):
        nonlocal last
        table = re.sub(r"\s+", "", m[2]).rstrip()
        if (re.search(r"\\(?!(?:int|infty|sqrt|frac|pi|alpha|qquad)(?![a-zA-Z])|[][ ,])", m[2])
                or table.count(r"\int") != 4 or table.count("=") != 8
                or not all("g_"+str(i)+r"=\int" in table for i in range(4))):
            return m[0]
        key = table.replace(r".\]", r",\]")
        previous, last = last, (key, m.end())
        if (not previous or previous[0] != key or m.start()-previous[1] > 1500
                or re.search(r"\\(?:def|newcommand|renewcommand|clearpage|newpage|input)\b",
                             src[previous[1]:m.start()]) or "下列高斯积分" not in m[1] or not m[1].endswith("：}")):
            return m[0]
        lead = m[1].replace("下列高斯积分", r"上文的高斯积分 \(g_0\) 至 \(g_3\)")
        return lead[:-2]+"。}" + "%\n"*m[0].count("\n")
    return group.sub(compact, src)


def _pair_moments(src):
    """Pair consecutive indexed integral identities only when both fit at full size."""
    pre, sep, body = src.partition(r"\begin{document}")
    if not sep or r"\int" not in body:
        return src
    display = r"\\\[\s*([a-zA-Z])_(\d)\s*(=[^\n%$&]{6,150})\s*\\\]"
    def pair(m):
        a, i, left, b, j, right = m.groups()
        if a != b or int(j) != int(i)+1:
            return m[0]
        boxes = []
        for var, n, rhs in [(a,i,left), (b,j,right)]:
            if (not rhs.startswith(r"=\int") or rhs.count("=") != 2
                    or not re.fullmatch(r"[-a-zA-Z0-9., +*/^_{}()=\\]+", rhs)
                    or re.search(r"\\(?!(?:int|infty|sqrt|frac|pi|alpha|beta|gamma|sigma|exp)(?![a-zA-Z])|[, ])", rhs)
                    or rhs.count("{") != rhs.count("}")):
                return m[0]
            boxes.append(r"\hbox{$\displaystyle "+var+"_"+n+rhs.strip()+"$}")
        out = (r"\begingroup\setbox0="+boxes[0]+r"\setbox2="+boxes[1]
               + r"\ifdim\dimexpr\wd0+\wd2+3em\relax<\linewidth"
               + r"\[\box0\qquad\box2\]\else\[\box0\]\[\box2\]\fi\endgroup")
        return out + "%\n" * m[0].count("\n") + "%"
    # Only match literal standalone displays, outside examples showing source code.
    if re.search(r"\\begin\{(?:verbatim|lstlisting|minted)\}", body):
        return src
    return pre+sep+re.sub("(?m)^"+display+r"[ \t]*\n"+display+r"[ \t]*$", pair, body)


def _prewrap_long_chains(src):
    """Split wide flat chains before the first TeX pass. Keep source line numbers."""
    if not re.search(r"(?m)^[^%\n]*\\usepackage(?:\[[^]]*\])?\{[^}]*\b(?:amsmath|mathtools)\b", src):
        return src
    def wrap(m):
        body = m[1]
        # Parallel labelled cases are independent statements. Use the existing
        # separators as row breaks before XeTeX has to reject an overwide line.
        if body.count(r"\qquad") >= 2 and len(body) > 128 and not re.search(
                r"[%&]|\\\\|\\(?:begin|end|label|tag|left|right|verb)\b",body):
            parts = body.split(r"\qquad")
            if (all(re.match(r"\s*\\text\{[^{}\n]{2,30}[：:]\}", x)
                    and "=" in x and x.count("{")==x.count("}") for x in parts)
                    and all(x.rstrip().endswith((";","；")) for x in parts[:-1])):
                return (r"\[\begin{aligned}&"+(r"\\ &").join(parts)+r"\end{aligned}\]")
        split = _split_unit_substitution(body)
        if split == body:
            split = _split_display_steps(body)
        if split != body:
            return r"\[" + split + r"\]"
        if (_numeric_quotient_chain(body) and "%" not in body
                and _can_hbox_display_math(body) == (True, False)):
            return r"\[" + _wrap_equality_chain(body) + r"\]"
        if (body.count("=") < 2 or len(body) < 190 or "%" in body
                or _can_hbox_display_math(body) != (True, False)):
            return m[0]
        # Long TeX source may be a very narrow stack of nested fractions.
        # Estimate visible horizontal content only on essentially flat rows.
        if re.search(r"\\(?:[dt]?frac\s*\{|stackrel|sum|prod|text|substack|sqrt)", body):
            return m[0]
        visible = re.sub(r"\\(?:sin|cos|tan|log|exp)\b", "abc", body)
        visible = re.sub(r"\\(?:[Bb]igg?[lr]?|frac)\b", "", visible)
        visible = re.sub(r"\\[a-zA-Z]+", "x", visible)
        if len(re.sub(r"[\s{}_^]", "", visible)) < 78:
            return m[0]
        return r"\[" + _wrap_equality_chain(body) + r"\]"
    return re.sub(r"(?ms)^\\\[((?:(?!\\\]|\\\[).){1,3000})\\\][ \t]*$", wrap, src)


def _wrap_numeric_rows(body):
    """Recover missing row breaks only for comma-separated parenthesized integers."""
    rows = body.strip().splitlines()
    if (len(rows)<4 or rows[0].strip()!=r"\begin{aligned}" or rows[-1].strip()!=r"\end{aligned}"):
        return body
    for i,row in enumerate(rows[1:-1],1):
        if not re.fullmatch(r"\s*&\s*\(\d+\)(?:,\s*(?:\\[, ]\s*)?\(\d+\)){1,9}[,.]?\s*",row):
            return body
        if i<len(rows)-2:
            if not row.rstrip().endswith(","):
                return body
            rows[i] = row.rstrip() + r"\\"
    return "\n".join(rows)


def _fit_review_copy(src: str, overflow_lines: set[int] | None = None) -> str:
    """只在编译稿出现严重越界时用于一次重排，保留原文、疑点及编号。"""
    if r"\begin{document}" not in src:
        return src
    src = src.replace(r"\begin{document}", r"\begin{document}\emergencystretch=3em ", 1)
    if not re.search(r"(?m)^[^%\n]*\\usepackage(?:\[[^]]*\])?\{[^}]*\bgraphicx\b", src):
        return src
    can_align = re.search(r"(?m)^[^%\n]*\\usepackage(?:\[[^]]*\])?\{[^}]*\b(?:amsmath|mathtools)\b", src)

    def fit(m):
        body = m["body"]
        ok, has_inner_env = _can_hbox_display_math(body)
        if not ok:
            return m[0]
        if (has_inner_env and overflow_lines and body.count("&") >= 2 and
                any(src.count("\n", 0, m.start())+1 <= n <= src.count("\n", 0, m.start("right"))+1
                    for n in overflow_lines)):
            body = _wrap_numeric_rows(body)
        if (can_align and overflow_lines and not has_inner_env and body.count("=") >= 2
                and src.count("\n", 0, m.start("right")) + 1 in overflow_lines):
            body = _wrap_equality_chain(body)
        # 普通展示公式维持 1.2 倍行宽上限；含矩阵/cases/aligned 等内部环境按 1.35 倍上限（同宽表）缩放。
        limit = "1.35" if has_inner_env else "1.2"
        return (m["left"] + r"\begingroup\setbox0=\hbox{$\displaystyle " + body +
                r"$}\ifdim\wd0>\linewidth\ifdim\wd0>" + limit + r"\linewidth\box0"
                r"\else\resizebox{\linewidth}{!}{\copy0}\fi\else\box0\fi\endgroup" + m["right"])

    pattern = (r"(?m)^(?P<left>[ \t]*(?:(?P<bracket>\\\[)|(?P<eqstar>\\begin\{equation\*\})|\$\$))"
               r"(?P<body>(?:\\\\|(?!\\\[|\\\]|\\begin\{equation\*\}|\\end\{equation\*\}|\$|\n[ \t]*\n)[\s\S]){1,4000}?)"
               r"(?P<right>(?(bracket)\\\]|(?(eqstar)\\end\{equation\*\}|\$\$)))[ \t]*$")
    return re.sub(pattern, fit, src)


def _repair_exponent_fraction(src):
    """A missing denominator causes a fatal TeX error. Require an exact local witness."""
    bad = re.compile(r"e\^\{(-?\\frac\{[^{}\n]{1,40}\})\}(\{[a-zA-Z]{1,6}\})")
    def fix(match):
        correct = "e^{" + match[1] + match[2] + "}"
        return correct if correct in src[max(0,match.start()-650):match.start()] else match[0]
    return bad.sub(fix,src)


def _tail_layout(src):
    """Use a little more of A4 only for full-width lecture copies, never the annotation margin."""
    pre, sep, body = src.partition(r"\begin{document}")
    if not sep or r"\jxDownload" not in pre or "right=68mm" in pre or "left=10mm" in pre:
        return src
    # No change to font size, leading, figures, or contents. Leave 11 mm printable margins.
    body = re.sub(r"(\\setlength\{\\(?:above|below)display(?:short)?skip\}\{)2pt",r"\g<1>1.5pt",body)
    if "% jixue:dense" in pre:
        # Use space before headings and around panels, not inside prose or equations.
        pre = pre.replace("beforeskip=5pt", "beforeskip=4pt").replace("beforeskip=7pt", "beforeskip=6pt")
        body = r"\setlength{\smallskipamount}{2pt plus 1pt minus .5pt}" + body
    return (pre + r"\geometry{left=11mm,right=11mm,top=17mm,bottom=11mm}\setlength{\headwidth}{\textwidth}"
            + sep + body)


def _fit_short_tail(src, tex, pdf, log, exe, timeout):
    """Keep the first successful build unless a second, verified build saves its nearly empty last page."""
    import tempfile
    trial = _tail_layout(src)
    if trial == src:
        return
    try:
        import pymupdf as fitz
        with fitz.open(stream=pdf.read_bytes(),filetype="pdf") as original:
            if len(original) < 6 or original[-1].get_images() or original[-1].get_xobjects():
                return
            last = original[-1]
            bounds = [b[3] for b in last.get_text("blocks") if b[3] > 42]
            if not bounds or max(bounds) > 0.28 * last.rect.height:
                return
            with tempfile.TemporaryDirectory(dir=pdf.parent) as tmp:
                path = Path(tmp)
                with tempfile.NamedTemporaryFile(dir=tex.parent, prefix="jx_tail_", suffix=".tex",
                                                 mode="w", encoding="utf8", delete=False) as stream:
                    candidate = Path(stream.name)
                    stream.write(trial)
                try:
                    cmd = [exe, "-X", "compile", str(candidate), "--outdir", str(path),
                           "--only-cached", "--keep-logs"]
                    if subprocess.run(cmd, capture_output=True, timeout=min(18,timeout),cwd=tex.parent).returncode:
                        return
                finally:
                    candidate.unlink(missing_ok=True)
                tmp_pdf = path/(candidate.stem+".pdf")
                tmp_log = tmp_pdf.with_suffix(".log")
                report = tmp_log.read_text("utf8",errors="ignore")
                if any(float(v)>5 for v in re.findall(r"Overfull \\[hv]box \(([\d.]+)pt too",report)):
                    return
                with fitz.open(tmp_pdf) as other:
                    if len(other) != len(original)-1 or not _same_lecture(original,other):
                        return
                tmp_pdf.replace(pdf)
                tmp_log.replace(log)
                print("  合并末页短段，保留正文字号和行距")
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.TimeoutExpired):
        return


def _same_lecture(original, other):
    """Check text away from the header and TOC, figures (including vector PDFs), and timestamp links."""
    from collections import Counter

    def signature(doc):
        text, images, links = Counter(), Counter(), Counter()
        for i in range(1,len(doc)):
            p = doc[i]
            for b in p.get_text("blocks"):
                # A superscript at the top of a page may start above 42pt.
                # Exclude only blocks *entirely* within the running header.
                if b[3] > 42:
                    text.update(re.sub(r"[\s\-‐]", "", b[4]))
            images.update(im["digest"] for im in p.get_image_info(hashes=True))
            images.update("form" for x in p.get_xobjects() if not x[2])
            links.update(l["uri"] for l in p.get_links() if l.get("uri") and l["uri"] != "http://59.110.126.113/")
        # A single timestamp crossing a line or page produces several rectangles.
        return text,images,set(links)
    return signature(original) == signature(other)


def compile_tex(tex: Path, outdir: Path, engine: str | None = None,
                keep_logs: bool = True, timeout: int = 600,
                autoheal: bool = True, max_heal: int = 25,
                pdf_name: str | None = None,
                in_place: bool = False) -> tuple[int, Path | None, str]:
    r"""编译一个 .tex；返回 (退出码, pdf 路径, 引擎路径/错误说明)。

    默认 ``in_place=False``：所有预检无损修复仅写入 ``outdir`` 下的临时编译副本
    （工作目录仍为 ``tex.parent`` 以保持相对插图路径有效），**绝不原地改动源 ``notes.tex``**。
    """
    exe = find_tectonic(engine)
    if not exe:
        return 2, None, ("找不到 tectonic：设 $TECTONIC，或放到 ~/bin/tectonic，"
                         "或 apt/官方安装后加入 PATH")
    outdir.mkdir(parents=True, exist_ok=True)
    # 清掉上次残留的中间文件：上一次 autoheal 把源码改坏时写出的 .aux/.toc 会被
    # 这次读进来，报出和当前源码无关的错误（data/3 实测：l.14 书签里的中文报
    # Undefined control sequence，删掉旧 build/ 就好了）。
    for pat in ("*.aux", "*.toc", "*.out", "*.xdv", "*.bbl", "*.blg"):
        for stale in outdir.glob(pat):
            try:
                stale.unlink()
            except OSError:
                pass
    orig_src = tex.read_text(encoding="utf-8")
    src = orig_src
    if not in_place:
        src = _wrap_formula_lists(_repair_exponent_fraction(src))
        src = _inline_steps(_prewrap_long_chains(_attach_display_closer(src)))
    if not in_place:
        src = _lecture_layout(src, tex)
    # Repair repeated plain-table column mismatches without deleting any cells.
    import importlib.util
    helper = Path(__file__).resolve().parents[1] / "06_json_to_tex" / "table_safety.py"
    spec = importlib.util.spec_from_file_location("_table_safety", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repaired = module.repair_tabular_columns(src)
    if repaired != src:
        src = repaired
    fig_helper = Path(__file__).resolve().parents[1] / "06_json_to_tex" / "figure_numbering.py"
    if fig_helper.is_file():
        fspec = importlib.util.spec_from_file_location("_figure_numbering", fig_helper)
        fmod = importlib.util.module_from_spec(fspec)
        fspec.loader.exec_module(fmod)
        synced = fmod.renumber_and_sync_figures(src)
        if synced != src:
            src = synced
            print("  🔧 插图全局顺排并同步紧邻图号引用")
    rescued = _rescue_display_tags(src)
    if rescued != src:
        src = rescued
        print("  🔧 $$…\\tag{}$$ → equation 环境（无损保留公式与编号）")
    sanitized = _sanitize_known_latex(src)
    if sanitized != src:
        src = sanitized
        print("  🔧 预检无损修复已知 LaTeX 命令/孤立环境")

    arrows = _repair_texttt_arrows(src)
    if arrows != src:
        print(r"  🔧 将 \texttt 中的裸箭头放入数学模式")
        src = arrows
    fitted = _fit_centered_tables(_space_fraction_rows(src))
    if fitted != src:
        print("  🔧 调整表格宽度或分式行距")
        src = fitted

    typeset = _ctex_symbols(_fit_text_flows(src))
    if typeset != src:
        print("  🔧 适配文本流程图宽度与中文模板符号")
        src = typeset

    original_layout = None
    if not in_place and (tex.name in ("notes.tex", "notes.annotated.tex") or tex.name.startswith("_styled_")):
        compact = _compact_figures(_reference_repeated_integrals(_collapse_stamped_repeats(src)))
        compact = _SINGLE_ART.sub(_bind_caption, compact)
        compact = _pair_moments(_reading_stamps(compact))
        if compact != src:
            original_layout, src = src, compact
    compile_target = tex
    tried_layout = False
    temp_compile_copy: Path | None = None
    if src != orig_src:
        if in_place:
            tex.write_text(src, encoding="utf-8")
        else:
            # 放在 tex.parent 下保证相对路径（pictures/... 与 \graphicspath{{../}}）完全一致，编译后清理
            temp_compile_copy = tex.parent / f".compile_{os.getpid()}_{tex.name}"
            temp_compile_copy.write_text(src, encoding="utf-8")
            compile_target = temp_compile_copy
    desktop = os.environ.get("L2T_AUTO_PDF") == "1" and not in_place
    if desktop:
        autoheal = True
        max_heal = 2
        timeout = min(70, timeout)
    healed: list[int] = []
    last_out = ""
    # 先只用本地宏包缓存编译：tectonic 默认每次都联网核对宏包索引，经代理时实测在
    # 一份 3 页讲义上卡了 ~3.5 分钟（本身编译 5 秒）。缓存缺东西才联网重试一次。
    online = False
    try:
        for _round in range(max_heal + 2 + int(original_layout is not None)):
            cmd = [exe, "-X", "compile", str(compile_target), "--outdir", str(outdir)]
            if not online:
                cmd.append("--only-cached")
            if keep_logs:
                cmd.append("--keep-logs")
            try:
                # cwd 必须是 tex 所在目录：正文里的 pictures/fig_xxx_vec.pdf 是相对
                # teX 写的，继承调用方的 cwd（仓库根）会让所有图都找不到（data/3 实测）
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                   cwd=str(tex.parent))
            except subprocess.TimeoutExpired:
                return 1, None, "编译超时（%ss）" % timeout
            except OSError as exc:
                return 2, None, "启动失败：%s" % exc
            last_out = ((r.stdout or "") + (r.stderr or "")).strip()
            pdf = outdir / (compile_target.stem + ".pdf")
            if compile_target != tex:
                comp_log = outdir / (compile_target.stem + ".log")
                std_log = outdir / (tex.stem + ".log")
                if comp_log.is_file():
                    try:
                        os.replace(comp_log, std_log)
                    except OSError:
                        pass
            if original_layout is not None:
                log = outdir / (tex.stem + ".log")
                bad_fit = keep_logs and log.is_file() and any(
                    float(width) > 5 for width in re.findall(
                        r"Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\)",
                        log.read_text("utf8", errors="ignore")))
                if not r.returncode and not bad_fit and pdf.is_file() and r"\jxFlow{" in src:
                    import pdf_check
                    bad_fit = pdf_check.wrap_collision(pdf)
                if r.returncode or bad_fit:
                    print("  图文并排未通过试排，恢复原图尺寸重新编译")
                    src, original_layout = original_layout, None
                    compile_target.write_text(src, encoding="utf8")
                    continue
            resource_error = _is_tex_resource_error(last_out)
            if r.returncode != 0 and not online and (resource_error or (not _bad_lines(last_out) and not _LOCAL_FIG_NOT_FOUND_RE.search(last_out))):
                online = True          # 缺字体也带源码行号；先补资源，不可注释正文
                continue
            if r.returncode != 0 and resource_error:
                break                  # 资源仍不可用：失败退出，不删内容
            if r.returncode == 0 and pdf.is_file():
                log = outdir / (tex.stem + ".log")
                if ((tex.name in ("notes.tex", "notes.annotated.tex") or tex.name.startswith("_styled_"))
                        and not in_place and not tried_layout
                        and keep_logs and log.is_file()):
                    overflows = re.findall(
                        r"Overfull \\hbox \(([\d.]+)pt too wide\)(?: detected at line (\d+))?",
                        log.read_text("utf8", errors="ignore"))
                else:
                    overflows = []
                if any(float(n) >= 30 for n, _ in overflows):
                    tried_layout = True
                    refit = _fit_review_copy(src, {int(line) for n, line in overflows if line and float(n) >= 30})
                    if refit != src:
                        print("  讲义存在严重越界，在副本上重新断行并适配独立公式，再次质检")
                        src = refit
                        temp_compile_copy = tex.parent / f".compile_{os.getpid()}_{tex.name}"
                        temp_compile_copy.write_text(src, encoding="utf-8")
                        compile_target = temp_compile_copy
                        continue
                if healed:
                    print("  🔧 临时处理 %d 行无法排版的源码：%s"
                          % (len(healed), ", ".join(map(str, healed[:10]))))
                if desktop and keep_logs and not healed and not tried_layout:
                    _fit_short_tail(src, tex, pdf, log, exe, timeout)
                target_pdf = outdir / resolve_pdf_name(tex, pdf_name)
                if target_pdf != pdf:
                    os.replace(pdf, target_pdf)
                    pdf = target_pdf
                return 0, pdf, exe
            if not autoheal:
                break
            lines = src.split("\n")
            body_start = next((i for i, ln in enumerate(lines)
                               if ln.lstrip().startswith("\\begin{document}")), 0) + 1
            bad = [n for n in _bad_lines(last_out)
                   if n not in healed and n > body_start
                   and not (1 <= n <= len(lines) and _STRUCT_LINE.match(lines[n - 1]))]
            if not bad:
                break
            if desktop:
                if len(set(bad)) != 1 or len(healed) >= 2 or not 1 <= bad[0] <= len(lines):
                    break
                replacement = _preserve_at(lines,bad[0]-1)
                if not replacement:
                    break
            for n in set(bad):
                if 1 <= n <= len(lines) and not lines[n - 1].lstrip().startswith("%"):
                    lines[n - 1] = replacement if desktop else "% [autoheal] " + lines[n - 1]
                    healed.append(n)
            src = _drop_empty_lists("\n".join(lines))
            if in_place:
                tex.write_text(src, encoding="utf-8")
            else:
                if temp_compile_copy is None:
                    temp_compile_copy = tex.parent / f".compile_{os.getpid()}_{tex.name}"
                temp_compile_copy.write_text(src, encoding="utf-8")
                compile_target = temp_compile_copy
    finally:
        if temp_compile_copy is not None:
            try:
                temp_compile_copy.unlink(missing_ok=True)
            except OSError:
                pass
    tail = last_out.splitlines()[-8:]
    return 1, None, "\n".join(tail)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="⑧ TeX to PDF：本地编译，不改内容")
    ap.add_argument("target", help="notes.tex 或它所在的工作目录")
    ap.add_argument("--outdir", default=None,
                    help="PDF 输出目录（默认 <tex 所在目录>/build）")
    ap.add_argument("--pdf-name", default=None,
                    help="输出 PDF 文件名（默认对 notes.tex 按日期命名 YYYY-MM-DD.pdf）")
    ap.add_argument("--engine", default=None, help="tectonic 可执行文件路径")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--no-logs", action="store_true", help="不保留 .log")
    ap.add_argument("--autoheal", action="store_true", help="编译失败时允许注释报错行重试")
    ap.add_argument("--in-place", action="store_true", help="允许预检修复写回原 .tex（默认只读，写到 outdir 副本）")
    args = ap.parse_args(argv)

    tex = pick_tex(Path(args.target))
    tex = tex.resolve()                # compile_tex 以 tex.parent 为 cwd
    outdir = Path(args.outdir) if args.outdir else (tex.parent / "build")
    outdir = outdir.resolve()          # compile_tex 会以 tex.parent 为 cwd
    print("⑧ TeX to PDF")
    print("  输入：%s" % tex)
    print("  输出：%s" % outdir)
    import tempfile
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outdir) as tmp:
        return _compile_checked(tex, outdir, Path(tmp), args)


def _compile_checked(tex, outdir, stage, args):
    rc, pdf, info = compile_tex(tex, stage, args.engine,
                                keep_logs=not args.no_logs,
                                timeout=args.timeout, autoheal=args.autoheal,
                                pdf_name=args.pdf_name, in_place=args.in_place)
    for logfile in stage.glob("*.log"):
        logfile.replace(outdir / logfile.name)
    if rc != 0:
        print("  ❌ 编译失败（退出码 %d）" % rc, file=sys.stderr)
        if info:
            print(info, file=sys.stderr)
        log = outdir / (tex.stem + ".log")
        for line in _errors_from_log(log):
            print("    " + line, file=sys.stderr)
        return 1 if rc != 2 else 2
    print("  引擎：%s" % info)
    print("  ✅ %s (%.1f KB)" % (pdf, pdf.stat().st_size / 1024))
    # 编译后轻量确定性质量检查（零模型调用，写入 <outdir>/pdf_check.json）
    try:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import pdf_check as _PC  # noqa: PLC0415
        chk = _PC.check_compiled_pdf(
            tex,
            pdf,
            log_path=None if args.no_logs else outdir / (tex.stem + ".log"),
        )
        blocked = (not chk["page_count"] or chk["missing_figures"] or chk["unresolved_placeholders"]
                   or chk["wrapped_structure_commands"] or chk["severe_overfull_hboxes"]
                   or chk["blank_pages"])
        chk["blocked"] = bool(blocked)
        _PC.write_check_report(chk, outdir)
        if chk["ok"]:
            print("  🔎 PDF 质检通过（%d 页，插图 %d 幅，无空白页/占位符/结构误包）"
                  % (chk["page_count"], chk["figure_count"]))
        else:
            print("  ⚠️ PDF 质检发现 %d 项提示（详见 %s）：" % (len(chk["warnings"]), outdir / "pdf_check.json"))
            for w in chk["warnings"]:
                print("     - %s" % w)
        if blocked:
            raise RuntimeError("存在严重排版问题或无法读取 PDF，详见 pdf_check.json")
        pdf.replace(outdir / pdf.name)
        (outdir / ".quality-failed").unlink(missing_ok=True)
    except Exception as exc:
        (outdir / ".quality-failed").write_text(str(exc), encoding="utf8")
        print("  PDF 质检未通过：%s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

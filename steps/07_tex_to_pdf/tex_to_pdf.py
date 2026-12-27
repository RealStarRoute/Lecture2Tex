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
    title, *labels = rows[0]
    n = len(labels)
    if (not 7 <= n <= 16 or sum(map(len,labels)) < 36
            or any(not re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9（）()、·—/ -]{1,26}",x)
                   for x in [title or " ", *labels])
            or any(len(row)!=n+1 or not row[0] or len(row[0])>60 for row in rows[1:])
            or any(not re.fullmatch(r"\\\((?:\\(?:checkmark|times|bigcirc|circ)|[+0-9-])\\\)|[+0-9-]",x)
                   for row in rows[1:] for x in row[1:])):
        return ""
    # A single minipage keeps the key and matrix together. Do not shrink the glyphs.
    result = [r"\begin{minipage}{\linewidth}\centering\setlength{\tabcolsep}{0pt}",
              r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}p{.36\linewidth}"+"c"*n+r"@{}}",
              lines[0], " & ".join([title,*map(str,range(1,n+1))])+r" \\", *lines[2:],
              r"\end{tabular*}\par\smallskip\raggedright\footnotesize"]
    for i, label in enumerate(labels, 1):
        item = r"\textbf{"+str(i)+r"}~"+label
        if len(label) <= 16:
            item = r"\mbox{"+item+"}"
        result.append(item + (r"\hspace{1em}\allowbreak{}%" if i < n else ""))
    return "\n".join(result+[r"\end{minipage}"])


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
        return (m["before"] + r"\leavevmode\begingroup" + compact + r"\setbox0=\hbox{" + m["table"] + r"}"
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
    src = _wrap_formula_lists(orig_src) if not in_place else orig_src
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
    fitted = _fit_centered_tables(src)
    if fitted != src:
        print("  🔧 按版心宽度调整居中表格，宽符号表保留列序并附列名索引")
        src = fitted

    typeset = _ctex_symbols(_fit_text_flows(src))
    if typeset != src:
        print("  🔧 适配文本流程图宽度与中文模板符号")
        src = typeset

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
        for _round in range(max_heal + 2):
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
                replacement = _preserve_line(lines[bad[0]-1])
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

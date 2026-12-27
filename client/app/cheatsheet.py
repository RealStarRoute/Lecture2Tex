# -*- coding: utf-8 -*-
"""一页 A4 考前速查卡（Cheat Sheet PDF）生成器。

从单讲或整门课的 notes.tex（及可选 content_review.json）抽取核心定义、定理、
公式与易错反例，生成紧凑双栏/三栏 A4 LaTeX 并调用 tectonic 编译出 PDF。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from contextvars import copy_context
from pathlib import Path
from typing import Any

from . import config as cfgmod
from . import pipeline, vault

CHEATSHEET_DIR = cfgmod.runtime_dir() / "outputs" / "cheatsheets"

# 识别核心数学/物理环境（排除 proof / example / figure 等占篇幅环境）
_CORE_ENV_RE = re.compile(
    r"\\begin\{(definition|theorem|proposition|lemma|corollary|remark|axiom|property|law)\}"
    r"(?:\[([^\]]*)\])?"
    r"(.*?)\\end\{\1\}",
    re.S,
)

_ENV_CN = {
    "definition": "定义",
    "theorem": "定理",
    "proposition": "命题",
    "lemma": "引理",
    "corollary": "推论",
    "remark": "注",
    "axiom": "公理",
    "property": "性质",
    "law": "定律",
}

_SECTION_RE = re.compile(r"\\(sub)?section\*?\{([^}]+)\}")
_DISPLAY_MATH_RE = re.compile(
    r"(\\\[.*?\\\]|\\begin\{(?:equation|align|gather)\*?\}.*?\\end\{(?:equation|align|gather)\*?\}|\$\$.*?\$\$)",
    re.S,
)
_BOLD_THEOREM_RE = re.compile(
    r"(?:\\textbf\{|\\paragraph\{)\s*((?:定理|定义|命题|引理|推论|性质|公式|判别法|法则)[^}]{0,40})\}([^\n]{10,420})"
)


def _strip_doc_body(tex: str) -> str:
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    body = m.group(1) if m else tex
    # 去掉目录、标题页和纯注释行
    body = re.sub(r"\\(maketitle|tableofcontents)\b", "", body)
    lines = [ln for ln in body.splitlines() if not ln.lstrip().startswith("%")]
    return "\n".join(lines)


def _clean_snippet(text: str, max_chars: int = 380) -> str:
    s = text.strip()
    # 去掉插图、大表格与 label/ref 噪音
    s = re.sub(r"\\begin\{(?:figure|table|tabular|tikzpicture)\*?\}.*?\\end\{(?:figure|table|tabular|tikzpicture)\*?\}", "", s, flags=re.S)
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\adjustbox\{[^}]*\}\{", "{", s)
    s = re.sub(r"\\vspace\*?\{[^}]*\}", "", s)
    s = re.sub(r"\\newpage|\\clearpage", "", s)
    # 压缩多余空行
    s = re.sub(r"\n{2,}", "\n", s).strip()
    if len(s) > max_chars:
        cut = s[:max_chars]
        # 避免截断在未闭合的 \begin{...} 环境内部（如 pmatrix / align / itemize）
        stack: list[tuple[str, int]] = []
        for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", cut):
            if m.group(1) == "begin":
                stack.append((m.group(2), m.start()))
            elif stack and stack[-1][0] == m.group(2):
                stack.pop()
        if stack:
            cut = cut[:stack[0][1]]
        # 避免截断在未闭合的 \[ ... \] 展示公式内部
        if cut.count(r"\[") > cut.count(r"\]"):
            pos = cut.rfind(r"\[")
            if pos >= 0:
                cut = cut[:pos]
        # 避免截断在未闭合的 $$...$$ 或 $...$ 内部
        if cut.count("$$") % 2 == 1:
            pos = cut.rfind("$$")
            if pos >= 0:
                cut = cut[:pos]
        if cut.count("$") % 2 == 1:
            pos = cut.rfind("$")
            if pos >= 0:
                cut = cut[:pos]
        # 避免未闭合花括号（可能存在多层嵌套，循环剥离）
        while cut.count("{") > cut.count("}"):
            pos = cut.rfind("{")
            if pos <= 0:
                cut = ""
                break
            cut = cut[:pos]
        # 避免截断在裸 \begin / \end / 残缺 LaTeX 命令或孤立反斜杠处（如 `\begin \ldots`）
        while True:
            trimmed = re.sub(r"(?:\\[a-zA-Z]+\*?|\\)\s*$", "", cut.rstrip())
            if trimmed == cut.rstrip():
                break
            cut = trimmed
        s = cut.rstrip() + (" \\ldots" if cut.strip() else "")
    return s


_ROMAN_ASCII = str.maketrans({
    "Ⅰ": "I", "Ⅱ": "II", "Ⅲ": "III", "Ⅳ": "IV", "Ⅴ": "V", "Ⅵ": "VI",
    "Ⅶ": "VII", "Ⅷ": "VIII", "Ⅸ": "IX", "Ⅹ": "X", "Ⅺ": "XI", "Ⅻ": "XII",
    "ⅰ": "i", "ⅱ": "ii", "ⅲ": "iii", "ⅳ": "iv", "ⅴ": "v", "ⅵ": "vi",
    "ⅶ": "vii", "ⅷ": "viii", "ⅸ": "ix", "ⅹ": "x", "ⅺ": "xi", "ⅻ": "xii",
})


def _tex_escape_plain(text: str) -> str:
    """对纯文本做安全 TeX 转义（保留已有的 $...$ 数学段，规范化全角罗马数字）。"""
    text = text.translate(_ROMAN_ASCII)
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            p = part.replace("\\", r"\textbackslash{}")
            for ch, rep in (
                ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
            ):
                p = p.replace(ch, rep)
            out.append(p)
    return "".join(out)


def extract_lecture_essentials(
    ldir: Path,
    lecture_title: str,
    *,
    include_formulas: bool = True,
    include_pitfalls: bool = True,
    max_items: int = 14,
) -> dict[str, Any]:
    """从单讲目录提取适合速查卡的核心条目、关键公式与 ⑥b 易错反例。"""
    tex_path = ldir / "notes.tex"
    items: list[dict[str, str]] = []
    formulas: list[str] = []
    pitfalls: list[dict[str, str]] = []

    if tex_path.is_file():
        body = _strip_doc_body(tex_path.read_text(encoding="utf-8", errors="replace"))
        # 1. 提取结构化数学环境（定理/定义/命题/引理/推论/性质）
        for m in _CORE_ENV_RE.finditer(body):
            env = m.group(1)
            opt = (m.group(2) or "").strip()
            content = _clean_snippet(m.group(3), max_chars=340)
            if len(content) < 8:
                continue
            label = _ENV_CN.get(env, env)
            title = f"{label}（{opt}）" if opt else label
            items.append({"kind": env, "title": title, "body": content})
            if len(items) >= max_items:
                break

        # 2. 若结构化环境较少，补充 \textbf{定理/定义...} 或按 \section 摘取核心段落
        if len(items) < 4:
            for m in _BOLD_THEOREM_RE.finditer(body):
                title = m.group(1).strip()
                content = _clean_snippet(m.group(2), max_chars=260)
                if len(content) >= 8:
                    items.append({"kind": "theorem", "title": title, "body": content})
                if len(items) >= max_items:
                    break

        if len(items) < 3:
            # 兜底：按 \section 切分，每节取首段核心内容
            sec_splits = list(_SECTION_RE.finditer(body))
            for idx, m in enumerate(sec_splits):
                if m.group(1):  # 优先一级 section
                    continue
                sec_title = m.group(2).strip()
                start = m.end()
                end = sec_splits[idx + 1].start() if idx + 1 < len(sec_splits) else len(body)
                chunk = body[start:end]
                # 去掉 proof 环境
                chunk = re.sub(r"\\begin\{proof\}.*?\\end\{proof\}", "", chunk, flags=re.S)
                snippet = _clean_snippet(chunk, max_chars=280)
                if len(snippet) >= 12:
                    items.append({"kind": "section", "title": sec_title, "body": snippet})
                if len(items) >= max_items:
                    break

        # 3. 提取独立展示公式（去重，过滤过长矩阵块）
        if include_formulas:
            seen_f: set[str] = set()
            for m in _DISPLAY_MATH_RE.finditer(body):
                raw = m.group(1).strip()
                if len(raw) < 12 or len(raw) > 260:
                    continue
                if any(tok in raw for tok in (r"\begin{tikzpicture}", r"\includegraphics", r"\begin{array}")):
                    continue
                norm = re.sub(r"\s+", "", raw)
                if norm in seen_f:
                    continue
                seen_f.add(norm)
                # 统一转为 \[ ... \]
                inner = raw
                if inner.startswith("$$") and inner.endswith("$$"):
                    inner = r"\[" + inner[2:-2].strip() + r"\]"
                elif inner.startswith(r"\begin{equation"):
                    inner = re.sub(r"^\\begin\{equation\*?\}", r"\\[", inner)
                    inner = re.sub(r"\\end\{equation\*?\}$", r"\\]", inner)
                    inner = re.sub(r"\\label\{[^}]*\}", "", inner)
                    inner = re.sub(r"\\tag\{[^}]*\}", "", inner)
                elif inner.startswith(r"\begin{align"):
                    inner = re.sub(r"\\label\{[^}]*\}", "", inner)
                    inner = re.sub(r"\\tag\{[^}]*\}", "", inner)
                    if not inner.startswith(r"\begin{align*}"):
                        inner = inner.replace(r"\begin{align}", r"\begin{align*}").replace(r"\end{align}", r"\end{align*}")
                formulas.append(inner)
                if len(formulas) >= 6:
                    break

    elif max_items > 0 and (pdf := vault._find_pdf(ldir)):
        import pymupdf
        excerpts = []
        with pymupdf.open(pdf) as doc:
            for page in doc:
                blocks = []
                for block in page.get_text("blocks"):
                    text = re.sub(r"\s+", " ", block[4]).strip()
                    text = re.sub(r"\[(?:\d+:){1,2}\d\d\]", "", text).strip()
                    if len(re.findall(r"[\u4e00-\u9fff]", text)) >= 10 and not re.search(r"[.·… ]{4,}", text):
                        blocks.append(text)
                if blocks:
                    best = max(blocks, key=lambda s: (bool(re.search("定理|定义|性质|结论|推论|公式|注意|称为", s)), min(len(s), 130)))
                    excerpts.append((page.number + 1, best))
        for i in range(min(max_items, len(excerpts))):
            page_no, text = excerpts[i * len(excerpts) // min(max_items, len(excerpts))]
            plain = text[:160].replace("$", "＄").replace("\\", "＼")
            items.append({"kind": "section", "title": f"第 {page_no} 页", "body": _tex_escape_plain(plain)})

    # 4. 提取 ⑥b 校验报告中的易错点 / 反例（高价值防坑提示）
    if include_pitfalls:
        rev_path = ldir / "content_review.json"
        if rev_path.is_file():
            try:
                rev = json.loads(rev_path.read_text(encoding="utf-8", errors="replace"))
                for issue in (rev.get("issues") or [])[:6]:
                    desc = str(issue.get("description") or issue.get("reason") or "").strip()
                    ce = str(issue.get("counterexample") or "").strip()
                    if not desc:
                        continue
                    pitfalls.append({
                        "title": str(issue.get("section") or issue.get("category") or "易错提示").strip(),
                        "desc": desc[:160],
                        "counterexample": ce[:160],
                    })
                    if len(pitfalls) >= 3:
                        break
            except Exception:
                pass

    return {
        "lecture": lecture_title,
        "items": items,
        "formulas": formulas,
        "pitfalls": pitfalls,
    }


def render_cheatsheet_tex(
    course_name: str,
    extracted: list[dict[str, Any]],
    *,
    columns: int = 3,
    landscape: bool = True,
    font_size: str = "scriptsize",
) -> str:
    """将提取结果渲染为紧凑 A4 多栏 LaTeX 源码。"""
    cols = 2 if columns == 2 else 3
    orient = "landscape," if landscape else ""
    fs = font_size if font_size in ("tiny", "scriptsize", "footnotesize", "small") else "scriptsize"

    header = rf"""\documentclass[9pt]{{article}}
\usepackage[{orient}a4paper,margin=0.75cm,bottom=1.0cm]{{geometry}}
\usepackage{{xeCJK}}
\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\usepackage{{multicol}}
\usepackage{{xcolor}}
\usepackage{{enumitem}}
\usepackage{{fancyhdr}}
\usepackage{{needspace}}

\definecolor{{accent}}{{HTML}}{{8C1D24}}
\definecolor{{softbg}}{{HTML}}{{F8F4F0}}
\definecolor{{warnbg}}{{HTML}}{{FFF7E6}}
\definecolor{{warnfg}}{{HTML}}{{8A5300}}

\setlength{{\columnsep}}{{0.45cm}}
\setlength{{\columnseprule}}{{0.4pt}}
\def\columnseprulecolor{{\color{{black!18}}}}
\setlength{{\parindent}}{{0pt}}
\setlength{{\parskip}}{{2.5pt}}
\setlength{{\abovedisplayskip}}{{3pt}}
\setlength{{\belowdisplayskip}}{{3pt}}
\setlist{{nosep,leftmargin=1.1em}}

\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\fancyfoot[L]{{\tiny\color{{black!55}} {_tex_escape_plain(course_name)} · 考前速查卡（Cheat Sheet）}}
\fancyfoot[R]{{\tiny\color{{black!55}} 由 记学 (Lecture2Tex) 自动整理 · 第 \thepage\ 页}}

\newcommand{{\cslec}}[1]{{%
  \needspace{{3\baselineskip}}%
  \vspace{{3pt}}%
  \noindent\colorbox{{accent}}{{\parbox{{\dimexpr\linewidth-2\fboxsep}}{{\bfseries\color{{white}} #1}}}}%
  \vspace{{2pt}}\par%
}}
\newcommand{{\csitem}}[2]{{%
  \noindent\textbf{{\color{{accent}}#1：}} #2\par\vspace{{1.5pt}}%
}}
\newcommand{{\cspitfall}}[2]{{%
  \noindent\colorbox{{warnbg}}{{\parbox{{\dimexpr\linewidth-2\fboxsep}}{{\color{{warnfg}}\textbf{{⚠ #1：}} #2}}}}\par\vspace{{1.5pt}}%
}}

\begin{{document}}
\{fs}
\begin{{center}}
  {{\large\bfseries\color{{accent}} {_tex_escape_plain(course_name)} \quad 考前速查卡}}
  \hfill {{\tiny 共涵盖 {len(extracted)} 讲 · 开卷/期末速览版}}
\end{{center}}
\vspace{{-6pt}}
\hrule height 0.8pt
\vspace{{4pt}}

\begin{{multicols*}}{{{cols}}}
"""

    body_parts: list[str] = []
    for lec in extracted:
        if not lec["items"] and not lec["formulas"] and not lec["pitfalls"]:
            continue
        body_parts.append(rf"\cslec{{{_tex_escape_plain(lec['lecture'])}}}")
        for it in lec["items"]:
            title = _tex_escape_plain(it["title"])
            # body 本身已是 LaTeX，保留公式与排版
            body_parts.append(rf"\csitem{{{title}}}{{{it['body']}}}")
        if lec["formulas"] and len(lec["items"]) < 5:
            body_parts.append(r"\textbf{\color{accent}核心公式：}")
            for f in lec["formulas"][:4]:
                body_parts.append(f)
        for p in lec["pitfalls"]:
            desc = _tex_escape_plain(p["desc"])
            if p.get("counterexample"):
                desc += r"；\textit{反例：}" + _tex_escape_plain(p["counterexample"])
            body_parts.append(rf"\cspitfall{{{_tex_escape_plain(p['title'])}}}{{{desc}}}")

    if not body_parts:
        body_parts.append(r"所选讲次暂无可抽取的 \texttt{notes.tex} 内容，请先生成讲义。")

    footer = "\n\\end{multicols*}\n\\end{document}\n"
    return header + "\n".join(body_parts) + footer


def _compile_tex_to_pdf(tex_path: Path) -> tuple[bool, str]:
    """调用 steps/07_tex_to_pdf/tex_to_pdf.py 编译速查卡 PDF（自动兼容 WSL/Linux）。"""
    repo_root = cfgmod.ROOT.parent
    script = repo_root / "steps" / "07_tex_to_pdf" / "tex_to_pdf.py"
    if not script.is_file():
        return False, "未找到 tex_to_pdf.py"

    out_dir = tex_path.parent
    cmd, env, err_msg = pipeline.build_tex_compile_cmd(script, tex_path, out_dir, repo_root)
    if cmd is None:
        return False, err_msg or "无法编译速查卡 PDF，已生成 .tex 源码"

    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8", errors="replace",
            env=env,
            timeout=90,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        pdf_path = out_dir / f"{tex_path.stem}.pdf"
        if r.returncode == 0 and pdf_path.is_file():
            return True, ""
        err = (r.stderr or r.stdout or "编译失败").strip()
        return False, err[-400:]
    except Exception as exc:
        return False, str(exc)


_SHEET_LOCK = threading.Lock()


def _smart_sheet(course_name, selected, columns, landscape, formulas, pitfalls, compile_pdf, pages, progress=None, color=None):
    from . import card_extract, cloud_sync
    import pymupdf
    from concurrent.futures import ThreadPoolExecutor, as_completed

    folders = [vault.resolve_lecture_dir(x["id"]) for x in selected]
    folders = [d for d in folders if d and ((d / "notes.tex").is_file() or vault._find_pdf(d))]
    if not folders:
        raise ValueError("没有可用讲义")
    inputs = []
    for folder in folders:
        source = folder / "notes.tex"
        if not source.is_file():
            source = vault._find_pdf(folder)
        review = folder / "content_review.json"
        inputs.append((folder.name, source.name, cloud_sync._sha256_file(source),
                       cloud_sync._sha256_file(review) if pitfalls and review.is_file() else ""))
    signature = json.dumps([("typography-1-" + color) if color else "layout-6", course_name, inputs, columns, landscape, formulas, pitfalls,
                            compile_pdf, pages, card_extract.PROMPT, card_extract.REVIEW,
                            cfgmod.llm_settings(cfgmod.load()).get("model")], ensure_ascii=False)
    digest = hashlib.sha256(signature.encode()).hexdigest()
    ident = "cs_" + digest[:10]
    dest = CHEATSHEET_DIR / ident
    manifest = dest / "result.json"
    with _SHEET_LOCK:
        saved = vault._load_json(manifest)
        if saved.get("digest") == digest and all(
            (dest / name).is_file() and cloud_sync._sha256_file(dest / name) == saved.get(name)
            for name in (["cheatsheet.tex", "cheatsheet.pdf"] if compile_pdf else ["cheatsheet.tex"])
        ):
            return dict(saved["result"], cached=True)
        skipped, failed = [], []
        by_folder = {}
        def report(stage, done, total):
            if progress:
                progress(stage, done, total)

        report("提炼与审校", 0, len(folders))
        with ThreadPoolExecutor(max_workers=3) as pool:
            # 每次提交单独复制上下文，让提炼与审校的用量归入发起导出的任务。
            tasks = {pool.submit(copy_context().run, card_extract.extract, d, 34, formulas, pitfalls): d
                     for d in folders}
            for done, future in enumerate(as_completed(tasks), 1):
                folder = tasks[future]
                try:
                    group = future.result()
                    if not group:
                        raise ValueError("缺少可提炼的正文")
                    by_folder[folder] = group
                except card_extract.NoLessonContent as exc:
                    skipped.append(f"{folder.name}（{exc}）")
                except Exception as exc:
                    reason = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                    failed.append(f"{folder.name}（{reason.removeprefix(folder.name + '：')}）")
                report("提炼与审校", done, len(folders))
        groups = [by_folder[d] for d in folders if d in by_folder]
        if not groups:
            raise ValueError("没有可排版的知识点：" + "、".join(failed + skipped))
        # 按优先级跨讲次去重，同一讲保留原文顺序，优先让每讲都有入选机会。
        seen = set()
        unique = [[] for _ in groups]
        ranked = sorted(((-card["priority"], idx, n, card)
                         for n, group in enumerate(groups) for idx, card in enumerate(group)),
                        key=lambda row: row[:3])
        for _, idx, n, card in ranked:
            key = re.sub(r"\s+", "", card["body"])
            if key not in seen:
                unique[n].append((idx, card))
                seen.add(key)
        groups = [[card for _, card in sorted(group)] for group in unique if group]
        # 讲次足够时一讲不跨页。单讲多页时按原文顺序分配知识点。
        if pages <= len(groups):
            batches = [groups[i*len(groups)//pages:(i+1)*len(groups)//pages] for i in range(pages)]
        else:
            batches = []
            remaining = min(pages, sum(map(len, groups)))
            for i, group in enumerate(groups):
                rest = groups[i+1:]
                n = max(1, remaining-sum(map(len, rest)),
                        min(len(group), remaining-len(rest),
                            round(remaining*len(group)/(len(group)+sum(map(len, rest))))))
                batches.extend([[group[j*len(group)//n:(j+1)*len(group)//n]] for j in range(n)])
                remaining -= n
        CHEATSHEET_DIR.mkdir(parents=True, exist_ok=True)
        sources, chosen = [], []
        with pymupdf.open() as merged:
            for i, batch in enumerate(batches, 1):
                report("排版与编译", i-1, len(batches))
                try:
                    src, pdf, items = _layout_page(course_name, batch, columns, landscape,
                                                   compile_pdf, i, len(batches), **({"color":color} if color else {}))
                except ValueError as exc:
                    raise ValueError(f"第 {i} 页：{exc}") from exc
                sources.append(src)
                chosen.extend(items)
                if pdf:
                    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
                        merged.insert_pdf(doc)
            if color == "yellow" and compile_pdf:
                from .editions import marker_strokes
                marker_strokes(merged)
            data = merged.tobytes(garbage=4, deflate=True) if compile_pdf else b""
        src = sources[0]
        if len(sources) > 1:
            parts = [x.split(r"\begin{document}",1)[1].split(r"\end{document}",1)[0] for x in sources]
            src = src.split(r"\begin{document}",1)[0] + r"\begin{document}" + r"\clearpage".join(parts) + r"\end{document}"
        coverage = sum(any(card is x for card in group for x in chosen) for group in groups)
        if failed:
            # 部分结果允许下载，但不能遮蔽下一次重试或覆盖完整成品。
            ident = "cs_" + hashlib.sha256((digest + src).encode()).hexdigest()[:10]
            dest = CHEATSHEET_DIR / ident
        dest.mkdir(parents=True, exist_ok=True)
        files = {"cheatsheet.tex": src.encode()}
        if data:
            files["cheatsheet.pdf"] = data
        hashes = {}
        for name, content in files.items():
            tmp = dest / (name + ".part")
            tmp.write_bytes(content)
            tmp.replace(dest / name)
            hashes[name] = hashlib.sha256(content).hexdigest()
        base = "/api/tools/cheatsheet/" + ident
        result = dict(id=ident, course=course_name, lectures=coverage, items=len(chosen),
                      skipped=sorted(skipped), failed=sorted(failed), processed=len(by_folder),
                      pages=len(batches), requested_pages=pages, cached=False,
                      formulas=sum(x["body"].count("$")//2 for x in chosen),
                      pitfalls=sum(bool(x.get("warning")) for x in chosen),
                      compiled=bool(data), compile_error="", tex_preview=src[:4000],
                      tex_url=base+"/cheatsheet.tex", pdf_url=base+"/cheatsheet.pdf" if data else "")
        if not failed:
            cloud_sync._atomic_write_json(manifest, dict(digest=digest, result=result, **hashes))
        return result


def _layout_page(course_name, groups, columns, landscape, compile_pdf, number, total, color=None):
    import pymupdf
    from tempfile import TemporaryDirectory
    # 每轮每讲取一个要点。优先级相同时优先可直接使用的关系式和适用条件，
    # 避免讲义开头的定义、同一主题下的连续例题占满整页。
    def relations(card):
        return {re.sub(r"\s+", "", part) for part in card["body"].split("$")[1::2]
                if re.search(r"=|\\(?:le|ge|iff)\b", part)}

    def usefulness(card):
        equations = relations(card)
        condition = bool(re.search("条件|适用|前提|注意", card["body"]))
        return (card["priority"], bool(equations), condition, not card.get("warning", False))

    ranked, seen_topics, seen_equations = [], set(), set()
    queues = [sorted(g, key=usefulness, reverse=True) for g in groups]
    while any(queues) and len(ranked) < 40:
        layer = []
        for lecture, queue in enumerate(queues):
            if not queue:
                continue
            # 公式相同、解释不同的条目降序候选，不丢弃唯一的适用条件。
            pos = min(range(len(queue)), key=lambda i: (
                -queue[i]["priority"], bool(relations(queue[i]) & seen_equations),
                queue[i]["topic"] in seen_topics))
            card = queue.pop(pos)
            seen_equations.update(relations(card))
            seen_topics.add(card["topic"])
            layer.append((lecture, card))
        ranked.extend(sorted(layer, key=lambda row: usefulness(row[1]), reverse=True))
    if not ranked:
        raise ValueError("讲义没有足够的可核实内容")
    cols = 2 if columns == 2 else 3
    course = _tex_escape_plain(course_name.replace("$", ""))
    best = None
    limit = min(len(ranked), 34 if len(groups) >= 20 else 40)
    questions = {}
    if color and columns == 1:
        from .editions import card_questions
        questions = card_questions([card for _, card in ranked[:limit]])
    font = 7.5 if len(groups) >= 20 else 9.0
    page_label = f" {number}/{total}" if total > 1 else ""
    tried = set()
    with TemporaryDirectory(dir=CHEATSHEET_DIR) as work:
        path = Path(work) / "cheatsheet.tex"
        for attempt in range(10):
            if (font, limit) in tried:
                break
            tried.add((font, limit))
            chosen = [x[-1] for x in ranked[:limit]]
            topics = {}
            for group in groups:
                for card in group:
                    if any(card is x for x in chosen):
                        topics.setdefault(card["topic"], []).append(card)
            rows = []
            for topic, cards in topics.items():
                if len(cards) == 1 and len(topics) > 1:
                    topic = cards[0]["title"]
                rows.append(r"\cslec{" + _tex_escape_plain(topic) + "}")
                for card in cards:
                    label = _tex_escape_plain(card["title"])
                    body = _tex_escape_plain(card["body"])
                    if color == "yellow" and (card.get("warning") or card["body"] in questions):
                        body = r"{\color{jxAnswer}" + body + "}"
                    text_color = "warnfg" if card.get("warning") else "accent"
                    prefix = rf"{{\bfseries\color{{{text_color}}}{label}：}}" if label != _tex_escape_plain(topic) else ""
                    if card.get("warning"):
                        prefix = r"{\bfseries\color{warnfg}易错提醒}\enspace " + prefix
                    question = questions.get(card["body"])
                    if question:
                        warning = r"{\bfseries\color{warnfg}易错提醒}\enspace " if card.get("warning") else ""
                        if color == "yellow":
                            rows.append(r"\noindent\jxMarker{" + question + r"}\enspace "
                                        + warning + body + r"\par")
                            continue
                        rows.append(r"\par\noindent\begingroup\setlength{\fboxsep}{4pt}"
                                    r"\colorbox{softbg}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{"
                                    r"{\bfseries\color{accent}" + question + r"}\quad "
                                    + warning + body + r"}}\endgroup\par")
                    else:
                        rows.append(rf"\noindent {prefix}{body}\par")
            src = render_cheatsheet_tex(course_name.replace("$", ""), [], columns=cols, landscape=landscape)
            src = src.split(r"\begin{document}")[0].replace("[9pt]", "[10pt]")
            src += rf"""\begin{{document}}
\pagestyle{{empty}}
\fontsize{{{font}}}{{{font*1.32:.1f}}}\selectfont
\setlength{{\parskip}}{{2pt}}
\setlength{{\multicolsep}}{{5pt}}
\setlength{{\emergencystretch}}{{2em}}
\raggedright
{{\large\bfseries\color{{accent}} {course}}}\hfill
{{\small 考前速查卡{page_label} \quad {len(topics)} 个主题 \quad {len(chosen)} 个要点}}
\par\hrule
\begin{{multicols}}{{{cols}}}
\raggedcolumns
\interlinepenalty=10000
""" + "\n".join(rows) + "\n\\end{multicols}\n\\end{document}\n"
            if columns == 1:
                src = src.replace(r"\begin{multicols}{3}", "").replace(r"\end{multicols}", "").replace(r"\raggedcolumns", "")
            if color:
                from .editions import PALETTES, FONT_TEX
                src = src.replace(r"\begin{document}", FONT_TEX[color] + r"\begin{document}")
                _, accent, _, tint = PALETTES[color]
                src = src.replace("8C1D24", accent).replace("F8F4F0", tint)
                if color == "yellow":
                    from .editions import MARKER_TEX, _FOCUS_COLORS
                    marker_heading = r"""
\renewcommand{\cslec}[1]{\needspace{3\baselineskip}\par\addvspace{5pt}%
  \noindent{\large\jxMarker{#1}}\par\nobreak}
"""
                    marker_heading += r"\definecolor{jxAnswer}{HTML}{" + _FOCUS_COLORS[color][0] + "}\n"
                    src = src.replace("8A5300", _FOCUS_COLORS[color][0]).replace("FFF7E6", "F6FFAC")
                    src = src.replace(r"\begin{document}", MARKER_TEX + marker_heading + r"\begin{document}")
            path.write_text(src, encoding="utf8")
            if not compile_pdf:
                best = (0, src, b"", chosen)
                break
            ok, err = _compile_tex_to_pdf(path)
            if not ok:
                if best:
                    break
                raise ValueError("速查卡排版失败：" + err[-220:])
            log = path.with_suffix(".log")
            report = log.read_text(encoding="utf8", errors="ignore") if log.exists() else ""
            if "Missing character:" in report:
                raise ValueError("速查卡存在缺字，请检查数学符号")
            overflow = any(float(v) > 2 for v in re.findall(r"Overfull \\hbox \(([0-9.]+)pt", report))
            pdf = path.with_suffix(".pdf").read_bytes()
            with pymupdf.open(stream=pdf, filetype="pdf") as doc:
                page = doc[-1]
                blocks = page.get_text("blocks")
                bottom = max((b[3] for b in blocks), default=0)
                overflow = overflow or any(b[2] > page.rect.width-15 for b in blocks)
                used = len(doc)-1 + bottom / (page.rect.height-28)
                fits = len(doc) == 1 and used <= 1.01 and not overflow
            if fits:
                if not best or used > best[0]:
                    best = (used, src, pdf, chosen)
                if used >= .91 or font >= 14:
                    break
                font = min(14, font + max(.25, round((.95-used)*font*2)/4))
            elif font > 7.5:
                if best:
                    smaller = [x for x, n in tried if n == limit and x < font]
                    font = round((font + max(smaller, default=7.5)) * 2) / 4
                else:
                    font = max(7.5, font - 1)
            else:
                limit = min(limit-1, int(limit * .92/max(1,used)))
                if limit <= 0:
                    break
    if not best:
        raise ValueError("无法在一页内安全排版，请减少讲次或改用双栏")
    return best[1:]


def generate_cheatsheet(
    course_id: str,
    lecture_ids: list[str] | None = None,
    *,
    columns: int = 3,
    landscape: bool = True,
    include_formulas: bool = True,
    include_pitfalls: bool = True,
    compile_pdf: bool = True,
    pages: int = 1,
    progress=None,
    color=None,
) -> dict[str, Any]:
    """为指定课程（或指定讲次列表）生成 A4 考前速查卡。"""
    all_lecs = vault.list_lectures()
    selected = [
        x for x in all_lecs
        if (x["course_id"] == course_id or x["course"] == course_id)
    ]
    if lecture_ids:
        want = set(lecture_ids)
        selected = [x for x in selected if x["id"] in want]
    if not selected:
        raise ValueError("未找到所选课程或讲次的本地讲义")

    course_name = selected[0]["course"]
    if type(pages) is not int or not 1 <= pages <= 12:
        raise ValueError("页数须为 1 到 12 的整数")
    if cfgmod.gateway_url() or compile_pdf or pages > 1:
        return _smart_sheet(course_name, selected, columns, landscape, include_formulas,
                            include_pitfalls, compile_pdf, pages, progress, color=color)
    # 多讲时每讲条目上限自动收紧，确保能压进 1–2 页 A4
    per_lec_max = 16 if len(selected) <= 2 else (8 if len(selected) <= 6 else 5)
    extracted = []
    for lec in selected:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        extracted.append(
            extract_lecture_essentials(
                ldir,
                lec["title"],
                include_formulas=include_formulas,
                include_pitfalls=include_pitfalls,
                max_items=per_lec_max,
            )
        )

    tex_src = render_cheatsheet_tex(
        course_name,
        extracted,
        columns=columns,
        landscape=landscape,
    )

    sig = hashlib.sha1(
        f"{course_name}|{[x['id'] for x in selected]}|{columns}|{landscape}|{include_formulas}|{include_pitfalls}".encode("utf-8")
    ).hexdigest()[:10]
    out_dir = CHEATSHEET_DIR / f"cs_{sig}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tex_path = out_dir / "cheatsheet.tex"
    tex_path.write_text(tex_src, encoding="utf-8")

    compiled = False
    compile_error = ""
    if compile_pdf:
        compiled, compile_error = _compile_tex_to_pdf(tex_path)

    total_items = sum(len(x["items"]) for x in extracted)
    total_formulas = sum(len(x["formulas"]) for x in extracted)
    total_pitfalls = sum(len(x["pitfalls"]) for x in extracted)

    return {
        "id": f"cs_{sig}",
        "course": course_name,
        "lectures": len(extracted),
        "items": total_items,
        "formulas": total_formulas,
        "pitfalls": total_pitfalls,
        "compiled": compiled,
        "compile_error": compile_error,
        "pdf_url": f"/api/tools/cheatsheet/cs_{sig}/cheatsheet.pdf" if compiled else "",
        "tex_url": f"/api/tools/cheatsheet/cs_{sig}/cheatsheet.tex",
        "tex_preview": tex_src[:4000],
    }


def resolve_cheatsheet_file(cs_id: str, filename: str) -> Path | None:
    if not re.fullmatch(r"cs_[0-9a-f]{10}", cs_id or ""):
        return None
    if filename not in ("cheatsheet.pdf", "cheatsheet.tex"):
        return None
    target = (CHEATSHEET_DIR / cs_id / filename).resolve()
    try:
        target.relative_to(CHEATSHEET_DIR.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None

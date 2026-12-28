# -*- coding: utf-8 -*-
"""实用 PDF 后置工具：
1. 整门课合订本 PDF（封面 + 可点击总目录 + 连续页码 + PDF 多级书签）
2. iPad 右侧留白批注版 PDF & 打印省纸紧凑版 PDF（复用 notes.tex 重排编译）
"""
from __future__ import annotations

import datetime
import hashlib
import tempfile
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from . import config as cfgmod
from . import pipeline, vault, editions

BOOKLET_DIR = cfgmod.runtime_dir() / "outputs" / "booklets"
STYLED_DIR = cfgmod.runtime_dir() / "outputs" / "styled"


def _safe_name(name: str) -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", name).strip(" .")
    return s or "course"


def _import_pymupdf():
    try:
        import pymupdf as fitz
        return fitz
    except ImportError:
        try:
            import fitz  # type: ignore
            return fitz
        except ImportError as exc:
            raise RuntimeError("当前环境未安装 PyMuPDF（pymupdf），无法合成 PDF") from exc


def _tex_escape_booklet(s: str) -> str:
    out = s.replace("\\", r"\textbackslash{}")
    for ch, rep in (
        ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
        ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
        ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
    ):
        out = out.replace(ch, rep)
    return out


def _render_cover_toc_tex(
    course_name: str,
    toc_entries: list[tuple[int, str, int]],  # (idx_1based, title, content_page_no)
    total_content_pages: int,
    today_str: str,
) -> str:
    """用 ctexart 生成出版级学术风合订本封面 + 带点线引导符的总目录。"""
    esc_course = _tex_escape_booklet(course_name)
    rows = []
    for idx, title, c_pno in toc_entries:
        esc_title = _tex_escape_booklet(title)
        rows.append(
            rf"\noindent\makebox[2.2em][l]{{\color{{accent}}\bfseries {idx:02d}}}"
            rf"{{\color{{ink}} {esc_title}}} "
            rf"{{\color{{muted}}\dotfill}}\ "
            rf"{{\color{{ink}}\bfseries {c_pno}}}\par\vspace{{6.5pt}}"
        )
    toc_body = "\n".join(rows)

    return rf"""\documentclass[11pt]{{ctexart}}
\usepackage[a4paper,left=2.6cm,right=2.4cm,top=2.4cm,bottom=2.4cm]{{geometry}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usepackage{{fancyhdr}}

\definecolor{{accent}}{{HTML}}{{8C1D24}}
\definecolor{{accentlight}}{{HTML}}{{F7F1EE}}
\definecolor{{ink}}{{HTML}}{{1F2329}}
\definecolor{{muted}}{{HTML}}{{6B7280}}
\definecolor{{rulegray}}{{HTML}}{{D6D2CC}}

\pagestyle{{empty}}
\setlength{{\parindent}}{{0pt}}

\begin{{document}}
% ==================== 学术风封面 ====================
\begin{{tikzpicture}}[remember picture, overlay]
  % 左侧深红书脊色带
  \fill[accent] (current page.north west) rectangle ([xshift=1.1cm]current page.south west);
  % 书脊内侧细金/灰装饰线
  \draw[rulegray, line width=0.6pt] ([xshift=1.35cm, yshift=-1.4cm]current page.north west) -- ([xshift=1.35cm, yshift=1.4cm]current page.south west);
  % 顶部极浅学术底纹带
  \fill[accentlight] ([xshift=1.1cm]current page.north west) rectangle ([yshift=-2.8cm]current page.north east);
  \draw[accent, line width=0.8pt] ([xshift=1.1cm, yshift=-2.8cm]current page.north west) -- ([yshift=-2.8cm]current page.north east);
\end{{tikzpicture}}

\vspace*{{-0.5cm}}
{{\small\color{{accent}}\textbf{{LECTURE2TEX \quad · \quad 记学讲义合订本}}}}
\hfill
{{\small\color{{muted}} {today_str}}}

\vspace{{4.6cm}}
\noindent\rule{{3.2cm}}{{2.2pt}}\par
\vspace{{0.8cm}}
{{\fontsize{{34}}{{44}}\selectfont\bfseries\color{{ink}} {esc_course}\par}}
\vspace{{0.55cm}}
{{\Large\color{{accent}} 课程讲义合订本\par}}
\vspace{{0.5cm}}
{{\normalsize\color{{muted}} 依据课堂板书、语音转写与学术校验整理汇编\par}}

\vfill

\noindent{{\color{{rulegray}}\rule{{\linewidth}}{{0.6pt}}}}\par
\vspace{{0.55cm}}
\begin{{tabular}}{{@{{}}p{{2.4cm}}l@{{}}}}
  {{\color{{muted}} 收录讲次}} & {{\color{{ink}}\bfseries 共 {len(toc_entries)} 讲}} \\[5pt]
  {{\color{{muted}} 正文页数}} & {{\color{{ink}}\bfseries 共 {total_content_pages} 页}} \\[5pt]
  {{\color{{muted}} 合订日期}} & {{\color{{ink}} {today_str}}} \\[5pt]
  {{\color{{muted}} 排版特性}} & {{\color{{ink}} 含侧边栏多级书签、可点击总目录与连续页码}} \\
\end{{tabular}}

\vspace{{1.2cm}}
{{\footnotesize\color{{muted}} 由 \textbf{{\color{{accent}}记学 (Lecture2Tex)}} 自动生成与合订}}

\newpage
% ==================== 出版级总目录 ====================
\pagestyle{{fancy}}
\fancyhf{{}}
\renewcommand{{\headrulewidth}}{{0pt}}
\fancyfoot[C]{{\footnotesize\color{{muted}} — \quad 目 录 \quad —}}

\vspace*{{-0.2cm}}
{{\LARGE\bfseries\color{{accent}} 目 \quad 录}}
\hfill
{{\small\color{{muted}} {esc_course} · 共 {len(toc_entries)} 讲}}
\par\vspace{{6pt}}
\noindent{{\color{{accent}}\rule{{\linewidth}}{{1.2pt}}}}\par
\vspace{{-9pt}}
\noindent{{\color{{rulegray}}\rule{{\linewidth}}{{0.4pt}}}}\par
\vspace{{16pt}}

{toc_body}

\end{{document}}
"""


def _build_cover_toc_pdf_tex(
    course_name: str,
    toc_entries: list[tuple[int, str, int]],
    total_content_pages: int,
    today_str: str,
    work_dir: Path,
) -> Path | None:
    """尝试用 Tectonic 编译出版级封面+目录 PDF；失败返回 None 自动回退。"""
    tex_src = _render_cover_toc_tex(course_name, toc_entries, total_content_pages, today_str)
    tex_path = work_dir / "_booklet_front.tex"
    tex_path.write_text(tex_src, encoding="utf-8")
    ok, _ = _compile_styled_tex(tex_path, work_dir)
    pdf_path = work_dir / "_booklet_front.pdf"
    if ok and pdf_path.is_file():
        return pdf_path
    return None


def build_course_booklet(
    course_id: str,
    lecture_ids: list[str] | None = None,
    *,
    use_tex_front: bool = True,
) -> dict[str, Any]:
    """将整门课（或选定讲次）的成稿 PDF 合并为带出版级封面、可点击目录、书签与连续页码的合订本。"""
    fitz = _import_pymupdf()

    all_lecs = vault.list_lectures()
    selected = [
        x for x in all_lecs
        if (x["course_id"] == course_id or x["course"] == course_id)
    ]
    if lecture_ids:
        want = set(lecture_ids)
        selected = [x for x in selected if x["id"] in want]

    entries: list[dict[str, Any]] = []
    for lec in selected:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        pdf = vault._find_pdf(ldir)
        if pdf is None or not pdf.is_file():
            continue
        entries.append({"lec": lec, "pdf": pdf})

    if not entries:
        raise ValueError("该课程下暂无已编译完成的 PDF 讲义，无法生成合订本")

    course_name = entries[0]["lec"]["course"]
    total_content_pages = 0
    lec_meta: list[dict[str, Any]] = []
    for item in entries:
        src = fitz.open(str(item["pdf"]))
        try:
            n_pages = len(src)
            src_toc = src.get_toc(simple=True) or []
        finally:
            src.close()
        if n_pages <= 0:
            continue
        lec_meta.append({
            "title": item["lec"]["title"],
            "no": item["lec"].get("no"),
            "pdf": item["pdf"],
            "pages": n_pages,
            "toc": src_toc,
        })
        total_content_pages += n_pages

    if not lec_meta:
        raise ValueError("所选讲次的 PDF 均为空文件")

    BOOKLET_DIR.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha1(
        f"{course_name}|{[m['title'] for m in lec_meta]}|{total_content_pages}|v2".encode("utf-8")
    ).hexdigest()[:8]
    work_dir = BOOKLET_DIR / f"bk_{sig}"
    work_dir.mkdir(parents=True, exist_ok=True)
    today_str = datetime.date.today().strftime("%Y-%m-%d")

    # 预先计算每讲的正文相对起始页码（1-based）
    rel_entries: list[tuple[int, str, int]] = []
    acc = 1
    for idx, meta in enumerate(lec_meta, 1):
        rel_entries.append((idx, meta["title"], acc))
        acc += meta["pages"]

    # 1. 优先用 XeLaTeX/Tectonic 生成出版级封面与目录
    front_pdf = (
        _build_cover_toc_pdf_tex(course_name, rel_entries, total_content_pages, today_str, work_dir)
        if use_tex_front else None
    )

    out_doc = fitz.open()
    muted = (0.45, 0.47, 0.52)

    if front_pdf is not None:
        with fitz.open(str(front_pdf)) as fdoc:
            front_pages_count = len(fdoc)
            out_doc.insert_pdf(fdoc)
        toc_pages_count = max(1, front_pages_count - 1)
    else:
        # 优雅兜底：无 Tectonic 环境（如 CI 单元测试）用 PyMuPDF 绘制精简封面与目录
        a4_w, a4_h = 595.28, 841.89
        accent = (0.55, 0.11, 0.14)
        dark = (0.14, 0.15, 0.18)
        soft_line = (0.85, 0.84, 0.82)
        per_toc_page = 26
        toc_pages_count = max(1, (len(lec_meta) + per_toc_page - 1) // per_toc_page)
        front_pages_count = 1 + toc_pages_count

        cover = out_doc.new_page(width=a4_w, height=a4_h)
        cover.draw_rect(fitz.Rect(0, 0, 28, a4_h), color=accent, fill=accent)
        cover.draw_rect(fitz.Rect(28, 0, a4_w, 72), color=(0.97, 0.95, 0.93), fill=(0.97, 0.95, 0.93))
        cover.insert_text((56, 44), "LECTURE2TEX · 记学讲义合订本", fontsize=10, fontname="china-ss", color=accent)
        cover.draw_rect(fitz.Rect(56, 215, 136, 218), color=accent, fill=accent)
        cover.insert_textbox(fitz.Rect(56, 232, a4_w - 56, 340), course_name, fontsize=30, fontname="china-ss", color=dark)
        cover.insert_text((56, 360), "课程讲义合订本", fontsize=15, fontname="china-ss", color=accent)
        cover.draw_line((56, 392), (a4_w - 56, 392), color=soft_line, width=0.8)
        cover.insert_textbox(
            fitz.Rect(56, 412, a4_w - 56, 510),
            f"收录讲次：共 {len(lec_meta)} 讲\n正文总页数：{total_content_pages} 页\n合订日期：{today_str}",
            fontsize=11.5, fontname="china-ss", color=muted, lineheight=1.6,
        )
        for _ in range(toc_pages_count):
            out_doc.new_page(width=a4_w, height=a4_h)

    content_start_1based = front_pages_count + 1
    merged_toc: list[list[Any]] = [[1, "目录", 2]]
    cur_page_1based = content_start_1based
    toc_targets: list[tuple[int, str, int, int]] = []  # (idx, title, abs_page_1based, content_page_no)
    content_page_counter = 0

    for idx, meta in enumerate(lec_meta, 1):
        start_abs = cur_page_1based
        start_content_no = content_page_counter + 1
        toc_targets.append((idx, meta["title"], start_abs, start_content_no))
        merged_toc.append([1, meta["title"], start_abs])

        src = fitz.open(str(meta["pdf"]))
        try:
            out_doc.insert_pdf(src)
        finally:
            src.close()

        for lvl, title, pno in meta["toc"]:
            if not title or pno < 1 or pno > meta["pages"]:
                continue
            merged_toc.append([min(lvl + 1, 3), str(title).strip(), start_abs + pno - 1])

        for offset in range(meta["pages"]):
            content_page_counter += 1
            page = out_doc[start_abs - 1 + offset]
            pw, ph = page.rect.width, page.rect.height
            page.insert_text(
                (pw - 62, ph - 22),
                f"{content_page_counter} / {total_content_pages}",
                fontsize=8.5,
                fontname="helv",
                color=muted,
            )
        cur_page_1based += meta["pages"]

    # 3. 为总目录页挂接精准可点击跳转链接
    if front_pdf is not None:
        for idx, title, abs_pno, _ in toc_targets:
            num_key = f"{idx:02d}"
            linked = False
            for tp_i in range(1, front_pages_count):
                tp = out_doc[tp_i]
                pw = tp.rect.width
                # 用标题前 12 字或序号定位目录行
                hits = tp.search_for(title[:12]) or tp.search_for(num_key)
                if hits:
                    r = hits[0]
                    tp.insert_link({
                        "kind": fitz.LINK_GOTO,
                        "from": fitz.Rect(56, r.y0 - 3, pw - 56, r.y1 + 4),
                        "page": abs_pno - 1,
                    })
                    linked = True
                    break
            if not linked:
                # 保底：忽略未定位到的条目，侧边栏书签仍完整可用
                pass
    else:
        a4_w = 595.28
        accent = (0.55, 0.11, 0.14)
        dark = (0.14, 0.15, 0.18)
        per_toc_page = 26
        for tp_idx in range(toc_pages_count):
            tp = out_doc[1 + tp_idx]
            tp.insert_text((56, 72), "目 录" + (f"（续 {tp_idx + 1}）" if tp_idx > 0 else ""), fontsize=18, fontname="china-ss", color=accent)
            tp.draw_line((56, 86), (a4_w - 56, 86), color=accent, width=1.0)
            chunk = toc_targets[tp_idx * per_toc_page : (tp_idx + 1) * per_toc_page]
            y = 116.0
            for idx, title, abs_pno, c_pno in chunk:
                label = f"{idx:02d}  " + (title if len(title) <= 36 else title[:35] + "…")
                tp.insert_text((60, y), label, fontsize=11, fontname="china-ss", color=dark)
                tp.insert_text((a4_w - 92, y), f"第 {c_pno} 页", fontsize=10.5, fontname="china-ss", color=muted)
                tp.draw_line((60, y + 6), (a4_w - 56, y + 6), color=(0.92, 0.91, 0.90), width=0.4)
                tp.insert_link({"kind": fitz.LINK_GOTO, "from": fitz.Rect(56, y - 13, a4_w - 56, y + 6), "page": abs_pno - 1})
                y += 25.0

    out_doc.set_toc(merged_toc)

    fname = f"{_safe_name(course_name)}_讲义合订本.pdf"
    out_path = work_dir / fname
    out_doc.save(str(out_path), garbage=3, deflate=True)
    total_pages = len(out_doc)
    out_doc.close()

    # 清理临时封面中间文件
    for tmp_name in ("_booklet_front.tex", "_booklet_front.pdf"):
        try:
            (work_dir / tmp_name).unlink(missing_ok=True)
        except OSError:
            pass

    return {
        "ok": True,
        "id": f"bk_{sig}",
        "course": course_name,
        "filename": fname,
        "lectures": len(lec_meta),
        "content_pages": total_content_pages,
        "total_pages": total_pages,
        "size_bytes": out_path.stat().st_size,
        "pdf_path": str(out_path),
        "pdf_url": f"/api/tools/booklet/bk_{sig}/{fname}",
        "tex_front": front_pdf is not None,
    }


def resolve_booklet_file(bk_id: str, filename: str) -> Path | None:
    if not re.fullmatch(r"bk_[0-9a-f]{8}", bk_id or ""):
        return None
    if not filename.endswith(".pdf") or "/" in filename or "\\" in filename or ".." in filename:
        return None
    target = (BOOKLET_DIR / bk_id / filename).resolve()
    try:
        target.relative_to(BOOKLET_DIR.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


# ------------------------------------------------------------------ iPad / Print 排版变体 ---
def _inject_style_tex(tex: str, style: str, ldir: Path) -> str:
    """在 notes.tex 导言区注入 iPad 右侧留白批注版 / 打印省纸紧凑版几何与行距覆写。"""
    # 让位于子目录的临时 .tex 也能正确解析 pictures/... 相对路径
    # 用正斜杠绝对路径确保 XeLaTeX/Tectonic 跨平台可读（在 WSL 下会在编译前用相对 ../ 回退）
    gpath = r"\graphicspath{{../}{./}}"

    if style in editions.EDITIONS:
        return editions.render(tex, style)
    if style == "ipad":
        inject_pre = (
            "\n% === Lecture2Tex iPad 留白批注版 ===\n"
            + gpath + "\n"
            + r"\geometry{a4paper,left=1.2cm,right=6.8cm,top=1.5cm,bottom=1.7cm}" + "\n"
            + r"\setlength{\parskip}{4pt}" + "\n"
        )
        inject_post = ""
    elif style == "print":
        inject_pre = (
            "\n% === Lecture2Tex 打印省纸紧凑版 ===\n"
            + gpath + "\n"
            + r"\geometry{a4paper,left=1.0cm,right=1.0cm,top=1.05cm,bottom=1.25cm}" + "\n"
            + r"\linespread{0.93}" + "\n"
            + r"\setlength{\parskip}{2pt}" + "\n"
        )
        inject_post = (
            "\n\\small\n"
            "\\setlength{\\abovedisplayskip}{4pt}\n"
            "\\setlength{\\belowdisplayskip}{4pt}\n"
        )
    else:
        raise ValueError(f"不支持的排版模式：{style}（仅支持 ipad / print）")

    m = re.search(r"\\begin\{document\}", tex)
    if not m:
        raise ValueError("notes.tex 缺少 \\begin{document}，无法重排")
    return tex[:m.start()] + inject_pre + tex[m.start():m.end()] + inject_post + tex[m.end():]


def _decorate_ipad_margin(pdf_path: Path) -> int:
    """在 iPad 批注版 PDF 每页右侧留白区绘制浅灰竖线与极简「批注区」标识。"""
    fitz = _import_pymupdf()
    doc = fitz.open(str(pdf_path))
    try:
        n_pages = len(doc)
        line_col = (0.86, 0.85, 0.83)
        dot_col = (0.90, 0.89, 0.87)
        lbl_col = (0.62, 0.63, 0.67)
        for page in doc:
            pw, ph = page.rect.width, page.rect.height
            # 正文右边界约 21cm - 6.8cm = 14.2cm ≈ 402pt；为标点悬挂留出间隙
            sep_x = pw * 0.705
            page.draw_line((sep_x, 34), (sep_x, ph - 34), color=line_col, width=0.7)
            page.insert_text(
                (sep_x + 12, 46),
                "批注区 / Notes",
                fontsize=8.5,
                fontname="china-ss",
                color=lbl_col,
            )
            # 极浅水平辅助线（间距 26pt），方便 GoodNotes 手写对齐
            y = 72.0
            while y < ph - 44:
                page.draw_line((sep_x + 10, y), (pw - 22, y), color=dot_col, width=0.35, dashes="[2 3] 0")
                y += 26.0
        tmp_path = pdf_path.with_suffix(".tmp.pdf")
        doc.save(str(tmp_path), garbage=3, deflate=True)
    finally:
        doc.close()
    tmp_path.replace(pdf_path)
    return n_pages


def _compile_styled_tex(tex_path: Path, out_dir: Path) -> tuple[bool, str]:
    repo_root = cfgmod.ROOT.parent
    script = repo_root / "steps" / "07_tex_to_pdf" / "tex_to_pdf.py"
    if not script.is_file():
        return False, "未找到 tex_to_pdf.py"

    cmd, env, err_msg = pipeline.build_tex_compile_cmd(script, tex_path, out_dir, repo_root)
    if cmd is None:
        return False, err_msg or "无法重排编译 PDF"

    # 个人副本与生成时使用同一保留原文的容错路径，不能用会注释掉正文的 --autoheal。
    env = dict(env, L2T_AUTO_PDF="1")
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True, encoding="utf8", errors="replace",
            env=env,
            timeout=120,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        pdf_path = out_dir / f"{tex_path.stem}.pdf"
        if r.returncode == 0 and pdf_path.is_file():
            return True, ""
        err = (r.stderr or r.stdout or "编译失败").strip()
        return False, err[-400:]
    except Exception as exc:
        return False, str(exc)


def build_styled_pdf(lecture_id: str, style: str, *, compile_pdf: bool = True, edition: str = "") -> dict[str, Any]:
    """导出单讲 PDF：标准阅读版（standard）、iPad 留白批注版（ipad）或打印省纸紧凑版（print）。"""
    style = editions.normalize_edition(style)
    edition = editions.normalize_edition(edition)
    if style not in ("standard", "ipad", "print", *editions.EDITIONS):
        raise ValueError("不支持的讲义版本或配色")

    if edition and (style not in ("ipad", "print") or edition not in editions.LECTURE_EDITIONS):
        raise ValueError("请选择讲义配色后再导出")
    all_lecs = vault.list_lectures()
    meta = next((x for x in all_lecs if x["id"] == lecture_id), None)
    ldir = vault.resolve_lecture_dir(lecture_id)
    if meta is None or ldir is None:
        raise ValueError("未找到指定讲次")

    orig_pdf = vault._find_pdf(ldir)
    if style.startswith("sheet-"):
        from . import cheatsheet
        result = cheatsheet.generate_cheatsheet(meta["course_id"], [lecture_id], columns=1,
                                                landscape=False, color=style.split("-")[1])
        src = cheatsheet.resolve_cheatsheet_file(result["id"], "cheatsheet.pdf")
        if not src:
            raise ValueError("速查卡编译失败")
        return dict(result, ok=True, style=style, pdf_path=str(src), size_bytes=src.stat().st_size,
                    pages_styled=result["pages"],
                    filename=f"{_safe_name(meta['title'])}_{editions.EDITIONS[style]}.pdf")
    if style == "standard":
        if orig_pdf is None or not orig_pdf.is_file():
            raise ValueError("该讲次尚未编译标准 PDF")
        pages_orig = 0
        try:
            fitz = _import_pymupdf()
            with fitz.open(str(orig_pdf)) as d:
                pages_orig = len(d)
        except Exception:
            pass
        fname = f"{_safe_name(meta['title'])}.pdf"
        return {
            "ok": True,
            "id": "standard",
            "style": "standard",
            "title": meta["title"],
            "filename": fname,
            "compiled": True,
            "pages_orig": pages_orig,
            "pages_styled": pages_orig,
            "size_bytes": orig_pdf.stat().st_size,
            "pdf_path": str(orig_pdf),
            "pdf_url": f"/api/vault/lectures/{lecture_id}/pdf",
        }

    tex_path = ldir / "notes.tex"
    if style in editions.EDITIONS and not tex_path.is_file():
        raise ValueError("这讲只有 PDF，需要本地完整的 notes.tex 才能换色或精简")
    if not tex_path.is_file() and orig_pdf and compile_pdf:
        fitz = _import_pymupdf()
        sig = hashlib.sha1(f"{lecture_id}|{style}|{orig_pdf.stat().st_mtime_ns}".encode()).hexdigest()[:10]
        out_dir = STYLED_DIR / f"st_{sig}"
        out_dir.mkdir(parents=True, exist_ok=True)
        suffix = "iPad批注版" if style == "ipad" else "打印省纸版"
        fname = f"{_safe_name(meta['title'])}_{suffix}.pdf"
        final = out_dir / fname
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            path = Path(tmp) / "styled.pdf"
            with fitz.open(orig_pdf) as src, fitz.open() as dst:
                for i, page in enumerate(src):
                    if style == "ipad":
                        dest = dst.new_page(width=page.rect.width / .68, height=page.rect.height)
                        box = page.rect
                    else:
                        if i % 2 == 0:
                            dest = dst.new_page(width=842, height=595)
                        x = 421 * (i % 2)
                        box = fitz.Rect(x + 6, 6, x + 415, 589)
                    if page.get_contents():
                        dest.show_pdf_page(box, src, i)
                n, count = len(src), len(dst)
                dst.save(path, garbage=3, deflate=True)
            if style == "ipad":
                _decorate_ipad_margin(path)
            path.replace(final)
        return dict(ok=True, id=f"st_{sig}", style=style, title=meta["title"], filename=fname,
                    fallback_note="仅有 PDF，保留现有内容与配色，只调整版式。" if edition else "",
                    compiled=True, pages_orig=n, pages_styled=count, size_bytes=final.stat().st_size,
                    pdf_path=str(final), pdf_url=f"/api/tools/styled/st_{sig}/{fname}")
    if not tex_path.is_file():
        raise ValueError("该讲次没有可重排的讲义")

    orig_tex = tex_path.read_text(encoding="utf-8", errors="replace")
    styled_tex = (editions.render(orig_tex, edition, layout=style) if edition
                  else _inject_style_tex(orig_tex, style, ldir))

    # 写到 <ldir>/build/_styled_<style>.tex，确保 ../pictures/... 相对路径零拷贝直接可用
    build_dir = ldir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=build_dir, prefix=f"_styled_{style}_", suffix=".tex", delete=False) as tmp:
        tmp_tex = Path(tmp.name)
    tmp_tex.write_text(styled_tex, encoding="utf-8")

    sig = hashlib.sha1(f"dense-v8|{lecture_id}|{style}|{edition}|{tex_path.stat().st_mtime_ns}".encode("utf-8")).hexdigest()[:10]
    out_dir = STYLED_DIR / f"st_{sig}"
    out_dir.mkdir(parents=True, exist_ok=True)

    suffix_cn = editions.EDITIONS.get(style, "iPad批注版" if style == "ipad" else "打印省纸版")
    if edition:
        suffix_cn = editions.LECTURE_EDITIONS[edition] + "_" + suffix_cn
    fname = f"{_safe_name(meta['title'])}_{suffix_cn}.pdf"
    final_pdf = out_dir / fname

    pages_orig = 0
    orig_pdf = vault._find_pdf(ldir)
    if orig_pdf and orig_pdf.is_file():
        try:
            fitz = _import_pymupdf()
            with fitz.open(str(orig_pdf)) as d:
                pages_orig = len(d)
        except Exception:
            pass

    if not compile_pdf:
        return {
            "ok": True,
            "id": f"st_{sig}",
            "style": style,
            "filename": fname,
            "compiled": False,
            "tex_path": str(tmp_tex),
        }

    ok, err = _compile_styled_tex(tmp_tex, out_dir)
    compiled_pdf = out_dir / f"{tmp_tex.stem}.pdf"
    # 清理临时 tex（保持 data/ 讲次目录整洁）
    try:
        tmp_tex.unlink(missing_ok=True)
    except OSError:
        pass

    if not ok or not compiled_pdf.is_file():
        raise RuntimeError(f"重排编译失败：{err}")

    if (edition or style).endswith("-yellow"):
        fitz = _import_pymupdf()
        with fitz.open(str(compiled_pdf)) as doc:
            editions.marker_strokes(doc)
            doc.saveIncr()
    pages_styled = _decorate_ipad_margin(compiled_pdf) if style == "ipad" else 0
    compiled_pdf.replace(final_pdf)
    editions.remember_edition(lecture_id, edition or style)
    if style != "ipad":
        try:
            fitz = _import_pymupdf()
            with fitz.open(str(final_pdf)) as d:
                pages_styled = len(d)
        except Exception:
            pass

    return {
        "ok": True,
        "id": f"st_{sig}",
        "style": style,
        "title": meta["title"],
        "filename": fname,
        "compiled": True,
        "pages_orig": pages_orig,
        "pages_styled": pages_styled,
        "size_bytes": final_pdf.stat().st_size,
        "pdf_path": str(final_pdf),
        "pdf_url": f"/api/tools/styled/st_{sig}/{fname}",
    }


def resolve_styled_file(st_id: str, filename: str) -> Path | None:
    if not re.fullmatch(r"st_[0-9a-f]{10}", st_id or ""):
        return None
    if not filename.endswith(".pdf") or "/" in filename or "\\" in filename or ".." in filename:
        return None
    target = (STYLED_DIR / st_id / filename).resolve()
    try:
        target.relative_to(STYLED_DIR.resolve())
    except ValueError:
        return None
    return target if target.is_file() else None


def _compile_notes_clean(notes_tex: Path, out_dir: Path) -> tuple[bool, str]:
    """用 steps/07_tex_to_pdf/tex_to_pdf.py 编译干净版 notes.tex 到 build/ 目录。"""
    repo_root = cfgmod.ROOT.parent
    script = repo_root / "steps" / "07_tex_to_pdf" / "tex_to_pdf.py"
    if not script.is_file():
        return False, "未找到 tex_to_pdf.py"

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd, env, err_msg = pipeline.build_tex_compile_cmd(script, notes_tex, out_dir, repo_root)
    if cmd is None:
        return False, err_msg or "无法重编干净版 PDF"

    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True, encoding="utf8", errors="replace",
            env=env,
            timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if r.returncode == 0:
            return True, ""
        err = (r.stderr or r.stdout or "编译失败").strip()
        return False, err[-400:]
    except Exception as exc:
        return False, str(exc)


def get_review_annotations(lecture_id: str) -> dict[str, Any]:
    """读取讲次的待确认疑点清单（.review_annotated.json）并附带 notes.tex 对应源码行上下文。"""
    import json as _json

    ldir = vault.resolve_lecture_dir(lecture_id)
    if ldir is None:
        raise ValueError("未找到指定讲次")
    content = vault.lecture_content_dir(ldir)
    ann_path = content / ".review_annotated.json"
    notes_path = content / "notes.tex"
    notes_lines = (
        notes_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if notes_path.is_file() else []
    )

    ann_doc: dict[str, Any] = {}
    if ann_path.is_file():
        try:
            loaded = _json.loads(ann_path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(loaded, dict):
                ann_doc = loaded
        except (OSError, ValueError):
            ann_doc = {}

    raw_items = ann_doc.get("items") if isinstance(ann_doc.get("items"), list) else []
    enriched: list[dict[str, Any]] = []
    n_lines = len(notes_lines)
    for pos, raw in enumerate(raw_items, start=1):
        if not isinstance(raw, dict):
            continue
        ln = int(raw.get("tex_line") or 0)
        src_line = notes_lines[ln - 1] if 1 <= ln <= n_lines else ""
        ctx_before = notes_lines[ln - 2] if 2 <= ln <= n_lines else ""
        ctx_after = notes_lines[ln] if 1 <= ln < n_lines else ""
        enriched.append({
            "index": int(raw.get("index") or pos),
            "tex_line": ln,
            "anchor_line": int(raw.get("anchor_line") or ln),
            "mode": str(raw.get("mode") or "block"),
            "section": str(raw.get("section") or ""),
            "category": str(raw.get("category") or ""),
            "category_label": str(raw.get("category_label") or raw.get("category") or "待确认疑点"),
            "quote": str(raw.get("quote") or ""),
            "reason": str(raw.get("reason") or ""),
            "check": str(raw.get("check") or ""),
            "source_line": src_line,
            "context_before": ctx_before,
            "context_after": ctx_after,
            "editable": 1 <= ln <= n_lines,
        })

    return {
        "ok": True,
        "lecture_id": lecture_id,
        "annotated": bool(ann_path.is_file() and enriched),
        "count": len(enriched),
        "state": str(ann_doc.get("state") or ""),
        "annotated_at": str(ann_doc.get("annotated_at") or ""),
        "has_notes_tex": notes_path.is_file(),
        "items": enriched,
    }


def recompile_clean_pdf(
    lecture_id: str,
    edits: list[dict[str, Any]] | None = None,
    *,
    compile_pdf: bool = True,
) -> dict[str, Any]:
    """可选地将用户对 notes.tex 的逐行修订写盘，再编译干净版 PDF 并移除红色标注产物。"""
    ldir = vault.resolve_lecture_dir(lecture_id)
    if ldir is None:
        raise ValueError("未找到指定讲次")
    content = vault.lecture_content_dir(ldir)
    notes_path = content / "notes.tex"
    if not notes_path.is_file():
        raise ValueError("该讲次缺少 notes.tex，无法重编干净版 PDF")

    orig_text = notes_path.read_text(encoding="utf-8", errors="replace")
    lines = orig_text.splitlines()
    applied = 0
    if edits:
        if not isinstance(edits, list):
            raise ValueError("edits 必须是列表")
        for item in edits:
            if not isinstance(item, dict):
                continue
            try:
                ln = int(item.get("line") or 0)
            except (TypeError, ValueError):
                raise ValueError("行号必须是正整数")
            if ln < 1 or ln > len(lines):
                raise ValueError(f"行号 {ln} 超出 notes.tex 范围（1–{len(lines)}）")
            new_text = str(item.get("text") if item.get("text") is not None else "")
            if "\n" in new_text or "\r" in new_text:
                raise ValueError(f"第 {ln} 行修订内容不支持换行符，请单行修改")
            if lines[ln - 1] != new_text:
                lines[ln - 1] = new_text
                applied += 1

    if applied > 0:
        updated_text = "\n".join(lines) + ("\n" if orig_text.endswith("\n") else "")
        if r"\begin{document}" not in updated_text or r"\end{document}" not in updated_text:
            raise ValueError("修订破坏了 document 环境结构，已拒绝保存")
        tmp_notes = content / "notes.tex.edit.tmp"
        tmp_notes.write_text(updated_text, encoding="utf-8")
        os.replace(tmp_notes, notes_path)

    build_dir = content / "build"
    if compile_pdf:
        ok, err = _compile_notes_clean(notes_path, build_dir)
        if not ok:
            raise RuntimeError(f"重编干净版 PDF 失败：{err}")

    # 编译成功后清除临时标红 TeX 与侧车元数据，角标随之消失
    for stale_name in ("notes.annotated.tex", ".review_annotated.json"):
        try:
            (content / stale_name).unlink(missing_ok=True)
        except OSError:
            pass

    pdf = vault.find_built_pdf(content)
    pdf_kb = round(pdf.stat().st_size / 1024, 1) if (pdf and pdf.is_file()) else 0.0
    return {
        "ok": True,
        "lecture_id": lecture_id,
        "edited_lines": applied,
        "compiled": compile_pdf,
        "pdf_kb": pdf_kb,
        "review_warnings": 0,
    }

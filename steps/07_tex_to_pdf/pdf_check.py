#!/usr/bin/env python3
"""pdf_check.py —— 编译后轻量确定性 PDF & TeX 质量检查（零模型调用）。

检查项：
1. 首页及中间异常空白页（识别仅含页码/页脚而无实质正文与图片的页面）；
2. 插图缺失、重复嵌入、图号乱序或紧邻引用不匹配；
3. 未解析占位符（%%FIGk%% / \\LectureFormula{...}）；
4. 时间戳（\\tsmarkcopy / \\tsmark）错误包裹文档结构命令（\\maketitle / \\tableofcontents / \\section 等）；
5. 意外生成的小结标题或段落；
6. 编译日志中的严重排版越界（Overfull \\hbox >= 30pt）。
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_S06_DIR = str(_ROOT / "steps/06_json_to_tex")
if _S06_DIR not in sys.path:
    sys.path.insert(0, _S06_DIR)

try:
    import figure_numbering as _FN
except Exception:  # pragma: no cover
    _FN = None

_INC_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")
_PLACEHOLDER_RE = re.compile(r"%%FIG\d+%%|\\LectureFormula\{[^}]*\}")
_TSMARK_STRUCT_RE = re.compile(
    r"\\tsmark(?:copy)?\{[^}]*\}(?:\{[^}]*\})?\{\s*(\\"
    r"(?:maketitle|tableofcontents|listoffigures|listoftables|part|chapter|"
    r"section|subsection|subsubsection|paragraph|subparagraph|begin|end|"
    r"includegraphics|newpage|clearpage|cleardoublepage)\b[^}]*)\}"
)
_SUMMARY_RE = re.compile(
    r"(?:\\(?:sub)*section\*?\{|\\paragraph\{|\*\*|【)?\s*"
    r"(?:本节小结|第.{1,4}节小结|全讲小结|本讲小结|课程总结|本节总结|章节总结|知识点汇总|核心结论回顾)"
)
_OVERFULL_RE = re.compile(r"Overfull \\hbox \((\d+(?:\.\d+)?)pt too wide\)(?:[^\n]*?\blines?\s+(\d+(?:--\d+)?))?")


def _layout_metrics(page):
    """从成品坐标核对图文关系。图外上下两点容差，页眉与页码不计入正文。"""
    try:
        height, width = float(page.rect.height), float(page.rect.width)
        words = [word for word in page.get_text("words")
                 if word[4].strip() and word[1] > 39 and word[3] < height - 16]
        images = [entry["bbox"] for entry in page.get_image_info()
                  if entry["bbox"][1] > 35 and entry["bbox"][2]-entry["bbox"][0] > 32
                  and entry["bbox"][3]-entry["bbox"][1] > 22]
        # 独立矢量 PDF 也能把版面填满。只纳入顶层对象，坐标由 PDF 转换成页面坐标。
        vectors = [tuple(rect * page.transformation_matrix)
                   for _, _, parent, rect in page.get_xobjects() if not parent]
    except (AttributeError, ValueError, RuntimeError, TypeError, NotImplementedError):
        return None
    hits, holes = [], []
    for x,y,r,b in images:
        if r-x >= .86 * width:
            continue
        # 只统计字框中心落入图片内部者，避免相切、图下基线及公式上标误报。
        n = sum(x+2 < (u+w)/2 < r-2 and y+2 < (v+z)/2 < b-2
                for u,v,w,z,*_ in words)
        if n:
            hits.append([round(y,1),round(b,1),n])
        if b-y < 76 or (x < .42*width and r > .58*width):
            continue
        # 并排图、独立居中图不要求邻接正文。仅报告确有多行正文又出现大块断层的环绕图。
        if any(min(b,q)-max(y,t) > 12 and (s >= r-2 or e <= x+2)
               for s,t,e,q in images+vectors):
            continue
        rows = [(v,z) for u,v,w,z,*_ in words if y < (v+z)/2 < b and (w < x or u > r)]
        if len({round(v/4) for v,z in rows}) >= 3:
            gap = _largest_gap(rows, y, b)
            if gap > max(50, (b-y)*.40):
                holes.append([round(y,1),round(b,1),round(gap,1)])
    gap = _largest_gap([(a[1],a[3]) for a in words+images+vectors], 45, height-32)
    return dict(overlap=hits, beside_image=holes, largest_gap_pt=round(gap,1))


def _largest_gap(intervals, start, end):
    biggest = 0
    for top, bottom in sorted(intervals):
        if bottom <= start or top >= end:
            continue
        biggest = max(biggest, top-start)
        start = max(start, bottom)
    return max(biggest,end-start)


def wrap_collision(pdf):
    """两字框中心落图内才自动撤销环绕。测不到坐标时沿用原有 TeX 日志检查。"""
    return any(hit[2] >= 2 for page in _extract_pdf_pages(pdf)
               for hit in page.get("layout", {}).get("overlap", []))


def _extract_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """提取 PDF 每页文本与图片计数（优先 fitz/pypdf，退回 pdftotext）。"""
    if not pdf_path.is_file():
        return []

    # 优先用客户端已携带的正式模块名，兼容旧版只有 fitz 的环境。
    try:
        try:
            import pymupdf as fitz  # noqa: PLC0415
        except ImportError:
            import fitz  # noqa: PLC0415
        pages: list[dict[str, Any]] = []
        with fitz.open(str(pdf_path)) as doc:
            for idx, page in enumerate(doc, 1):
                pages.append({
                    "page": idx,
                    "text": page.get_text("text") or "",
                    "images": len(page.get_images(full=False)),
                })
                metrics = _layout_metrics(page)
                if metrics is not None:
                    pages[-1]["layout"] = metrics
        return pages
    except Exception:
        pass

    # 2) pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(pdf_path))
            pages = []
            for idx, page in enumerate(reader.pages, 1):
                txt = page.extract_text() or ""
                try:
                    n_img = len(getattr(page, "images", []))
                except Exception:
                    n_img = 0
                pages.append({"page": idx, "text": txt, "images": n_img})
            return pages
        except Exception:
            continue

    # 3) pdftotext CLI 兜底（按换页符 \x0c 分页）
    if shutil.which("pdftotext"):
        try:
            raw = subprocess.check_output(
                ["pdftotext", str(pdf_path), "-"],
                text=True,
                errors="ignore",
                timeout=30,
            )
            chunks = raw.split("\x0c")
            if chunks and not chunks[-1].strip():
                chunks = chunks[:-1]
            return [{"page": idx, "text": ch, "images": 0} for idx, ch in enumerate(chunks, 1)]
        except Exception:
            pass

    return []


def _strip_header_footer_noise(page_text: str) -> str:
    """剔除纯页码与常见单行页脚（如 Lecture2Tex / 日期 / 页码），判断页面是否实质空白。"""
    kept: list[str] = []
    for ln in (page_text or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch(r"\d{1,4}", s):
            continue
        if re.fullmatch(r"(?:Lecture2Tex.*|第\s*\d+\s*页.*|\d{4}-\d{2}-\d{2})", s, re.I):
            continue
        kept.append(s)
    return "".join(kept)


def check_compiled_pdf(
    tex_path: Path,
    pdf_path: Path,
    *,
    log_path: Path | None = None,
    compiler_output: str = "",
    severe_overfull_pt: float = 30.0,
) -> dict[str, Any]:
    """执行编译后轻量确定性质量检查并返回结构化报告。"""
    tex_text = tex_path.read_text(encoding="utf-8", errors="ignore") if tex_path.is_file() else ""
    tex_dir = tex_path.parent

    # 1. 空白页检查
    pages = _extract_pdf_pages(pdf_path)
    blank_pages: list[int] = []
    for p in pages:
        cleaned = _strip_header_footer_noise(p["text"])
        if len(cleaned) < 15 and int(p.get("images", 0)) == 0:
            blank_pages.append(int(p["page"]))
    first_page_blank = 1 in blank_pages

    # 2. 插图缺失、重复、引用异常
    incs = [m.group(1).strip() for m in _INC_RE.finditer(tex_text)]
    missing_figures: list[str] = []
    seen_imgs: set[str] = set()
    duplicate_figures: list[str] = []
    # 个性化排版的临时文件位于 build，TeX 按 graphicspath 从讲次目录加载插图。
    styled = (tex_dir.name == "build" and tex_path.name.startswith("_styled_")
              and r"\graphicspath{{../}{./}}" in tex_text)
    for img in incs:
        if img in seen_imgs and img not in duplicate_figures:
            duplicate_figures.append(img)
        seen_imgs.add(img)
        if styled and (tex_dir.parent / img).is_file():
            continue
        cand = tex_dir / img
        if not cand.is_file() and not (tex_dir / "pictures" / img).is_file():
            missing_figures.append(img)
    numbering_audit = _FN.audit_figures(tex_text) if _FN else {"count": len(incs), "order_broken": False, "adjacent_mismatches": []}

    # 3. 未解析占位符
    unresolved_placeholders = _PLACEHOLDER_RE.findall(tex_text)
    # 只有源稿缺少目标标签且成品确实显示了问号，才按失效的交叉引用处理。
    if any("??" in p["text"] for p in pages):
        body = re.sub(r"(?m)(?<!\\)%.*$", "", tex_text)
        labels = set(re.findall(r"\\label\{([^{}]+)\}",body))
        refs = set(re.findall(r"\\(?:eqref|ref|pageref)\{((?:\d+:)?(?:fig|eq|tab):[\w.:-]+)\}",body))
        unresolved_placeholders.extend("未解析引用 " + name for name in sorted(refs-labels))

    # 4. 时间戳错误包裹结构命令
    wrapped_structure_commands = [m.group(1).strip()[:60] for m in _TSMARK_STRUCT_RE.finditer(tex_text)]

    # 5. 意外生成的小结
    unexpected_summaries = [m.group(0).strip() for m in _SUMMARY_RE.finditer(tex_text)]

    # 6. 严重排版越界（Overfull \hbox >= severe_overfull_pt）
    log_blob = compiler_output or ""
    if log_path and log_path.is_file():
        log_blob += "\n" + log_path.read_text(encoding="utf-8", errors="ignore")
    severe_overfulls: list[dict[str, Any]] = []
    seen_ov: set[tuple[str, str]] = set()
    for m in _OVERFULL_RE.finditer(log_blob):
        pt = float(m.group(1))
        if pt >= severe_overfull_pt:
            key = (m.group(1), m.group(2) or "")
            if key not in seen_ov:
                seen_ov.add(key)
                severe_overfulls.append({"pt": pt, "lines": m.group(2) or ""})

    layout = [dict(page=p["page"], **p["layout"]) for p in pages if "layout" in p]
    # 没有结构越界的空白只供核查，不应打断学生自动出稿。
    inspect_pages = [p["page"] for p in layout if p["overlap"] or p["beside_image"]
                     or (1 < p["page"] < len(pages) and p["largest_gap_pt"] >= 118)]
    warnings: list[str] = []
    if not pages:
        warnings.append("未能读取 PDF 页面，请检查 PDF 文件和本机 PDF 读取组件")
    if first_page_blank:
        warnings.append("首页异常空白（第 1 页无实质正文/图片）")
    if [p for p in blank_pages if p != 1]:
        warnings.append(f"中间存在异常空白页：{[p for p in blank_pages if p != 1]}")
    if missing_figures:
        warnings.append(f"缺失插图文件 {len(missing_figures)} 处：{missing_figures[:5]}")
    if duplicate_figures:
        warnings.append(f"重复嵌入插图 {len(duplicate_figures)} 处：{duplicate_figures[:5]}")
    if numbering_audit.get("order_broken") or numbering_audit.get("adjacent_mismatches"):
        warnings.append(f"插图编号或紧邻引用异常：{numbering_audit}")
    if unresolved_placeholders:
        warnings.append(f"存在未解析占位符：{unresolved_placeholders[:5]}")
    if wrapped_structure_commands:
        warnings.append(f"时间戳错误包裹文档结构命令：{wrapped_structure_commands[:5]}")
    if unexpected_summaries:
        warnings.append(f"检测到意外小结：{unexpected_summaries[:5]}")
    if severe_overfulls:
        lines = "、".join(item["lines"] for item in severe_overfulls[:5] if item["lines"])
        where = f"（TeX 行号 {lines}）" if lines else ""
        warnings.append(f"存在严重横向越界（>={severe_overfull_pt:.0f}pt）{len(severe_overfulls)} 处{where}")

    return {
        "ok": len(warnings) == 0,
        "page_count": len(pages),
        "first_page_blank": first_page_blank,
        "blank_pages": blank_pages,
        "layout": layout,
        "inspect_layout_pages": inspect_pages,
        "figure_count": len(incs),
        "missing_figures": missing_figures,
        "duplicate_figures": duplicate_figures,
        "numbering_audit": numbering_audit,
        "unresolved_placeholders": unresolved_placeholders,
        "wrapped_structure_commands": wrapped_structure_commands,
        "unexpected_summaries": unexpected_summaries,
        "severe_overfull_hboxes": severe_overfulls,
        "warnings": warnings,
    }


def write_check_report(report: dict[str, Any], outdir: Path) -> Path:
    p = outdir / "pdf_check.json"
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return p

r"""tikz_critic.py —— 方案二核心引擎：Critic 闭环板书手绘图 → 出版级 TikZ / SVG。

流程（五阶段闭环，支持消融模式对比）
====================================
1. **图形分流 + 语音辅助结构化中间表示（Diagram IR）**：
   结合白底纸面手绘图、原始板书裁片、板书 OCR 与该图对应时间段的 ASR 课堂讲解，
   判断图形类别（函数坐标图/数轴/几何图/流程图/物理示意图/韦恩图/不适合矢量化），
   并显式抽取坐标轴、图元拓扑、数学标签及应忽略的边缘噪声（黑板横梁、半行正文）。
2. **Best-of-K 多候选 TikZ 合成**：
   基于 Diagram IR 与视觉输入生成 K 份互补风格候选代码（纯内置 TikZ，保证离线
   `tectonic --only-cached` 可直接编译，且通过安全白名单校验）。
3. **确定性编译沙箱 + 多维量化测量**：
   调用本地 `tectonic` 编译并捕获精确报错；对编译成功的 PDF 用 PyMuPDF 渲染高清
   PNG、导出矢量 SVG，并计算 5 项确定性指标：编译状态、文本行两两重叠数、IR 标签
   召回率、去边框归一化 Chamfer+SSIM 视觉结构相似度、版面密度健康度。
4. **Render-and-Compare 多模态 Critic 审稿**：
   把原手绘图与 TikZ 渲染图并排送给 VLM Critic，结合 Diagram IR 与确定性检测事实，
   从「拓扑忠实度 / 标签准确度 / 排版美观度」三维度打分（0–5）并给出可执行修补指令。
5. **编译器 + Critic 双驱动迭代修补（1–2 轮）与优雅降级**：
   若编译失败则按精确编译器报错修补；若未达采纳门槛则按 Critic 缺陷清单与修补指令
   定向重写并复评；若所有轮次仍不达标，优雅回退原纸面图（零退化保证），并留存完整
   轨迹与被拒渲染供审计和消融分析。
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

TIKZ_PREAMBLE = (
    r"\documentclass[11pt]{ctexart}" "\n"
    r"\usepackage{amsmath,amssymb,tikz}" "\n"
    r"\pagestyle{empty}" "\n"
    r"\begin{document}" "\n"
)

VALID_DIAGRAM_TYPES = (
    "coordinate_plot",
    "number_line",
    "geometry",
    "flowchart_graph",
    "physics_schematic",
    "venn_set",
    "unsuitable",
)

_FORBIDDEN_CMD_RE = re.compile(
    r"\\(usetikzlibrary|input|include|write|immediate|openout|def|"
    r"newcommand|renewcommand|catcode|usepackage|pgfplotsset)\b"
)

# ─────────────────────────────────────────────── Prompts

IR_PROMPT = """你是一位精通理工科板书分析的视觉专家。
第一张图是白底黑线的黑板手绘图（已去背景），第二张图是黑板原色局部裁片（可辨认虚线与浅色粉笔）。

该板书周围 OCR 文字（可能有误）：
{ocr}

老师讲这幅图时的课堂语音转写（可用于辨认板书里潦草的符号与标注）：
{asr}

该图的简短说明：{caption}

请完成「图形分流 + 结构化中间表示（Diagram IR）」提取，只输出合法 JSON：
{{
  "diagram_type": "coordinate_plot | number_line | geometry | flowchart_graph | physics_schematic | venn_set | unsuitable",
  "suitable_for_tikz": true,
  "skip_reason": "若为 unsuitable（如实物照片、大面积遮挡看不清、纯文字段落、复杂手绘插画）说明原因，否则填空串",
  "aspect_ratio": 1.3,
  "axes": {{
    "present": true,
    "x_label": "$x$",
    "y_label": "$y$",
    "origin": "$0$",
    "x_ticks": ["0", "1"],
    "y_ticks": []
  }},
  "elements": [
    {{"kind": "curve|line|dashed_line|point_open|point_closed|arrow|brace|circle|box|shaded_region|angle",
      "style": "solid|dashed|dotted|thick",
      "desc": "精确描述位置、走向、凹凸性、端点开闭与相对连接关系"}}
  ],
  "labels": [
    {{"text": "原图真实标注的纯文本", "latex": "规范 LaTeX 如 $x_0$ 或 $(x_0-\\delta, x_0+\\delta)$", "pos": "相对位置如 原点左下方"}}
  ],
  "noise_to_ignore": ["裁框边缘残留的半个正文汉字、黑板上下金属框边等不要画进 TikZ 的噪声"]
}}

严格要求：
1. 只记录图中**真实存在**的元素和标注，绝不脑补原图没有画出的辅助线、虚线或公式；
2. 利用 OCR 和课堂语音把原图里潦草的数学符号写准确（例如把模糊手写辨认为 $(x_0-\\delta, x_0+\\delta)$）；
3. 凡位于坐标轴外侧边缘、显然属于旁边正文被裁断的中文残字（如「界」「有界」「例」「解」「证」）以及黑板上下金属框边，**一律归入 `noise_to_ignore`，绝对不要放入 `elements` 或 `labels`**。
只输出 JSON，不要解释。"""


CANDIDATE_PROMPT_FAITHFUL = """你是出版级 LaTeX TikZ 科研绘图专家。请严格依照下面的「结构化中间表示（Diagram IR）」并对照原手绘图，编写**高保真、可直接离线编译**的 TikZ 代码。

Diagram IR：
{ir_json}

硬性语法与版面规则（违反任何一条都将直接编译失败或被拒）：
1. 只输出完整的 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}` 代码块；
2. **只能使用基础 TikZ 内置命令**（`\\draw`、`\\fill`、`\\filldraw`、`\\node`、`\\path`、`\\clip`、`plot`、`plot[smooth] coordinates`、`circle`、`ellipse`、`rectangle`、`arc`、`controls`、`dashed`、`dotted`、`thick`、`semithick`、`thin`、`->`、`<->`、`|-`、`-|`、`gray!25`、`blue!70!black` 等）；
3. **严禁使用** `\\usetikzlibrary`、`pgfplots`、`axis` 环境、`Stealth`、`Latex`（箭头请直接用 `->` 或 `>=stealth`）、`\\newcommand`、`\\def`、`\\usepackage`；
4. 整体坐标系建议控制在 `x in [-0.5, 6.5]`、`y in [-0.5, 4.8]` 内（宽约 5~6.5cm），比例贴合原图 `aspect_ratio`；
5. **严禁绘制 `noise_to_ignore` 中的边缘正文碎片或黑板边框**；始终采用**白底黑线平面教材线框风格**（严禁画黑色背景填充矩形、3D 高光球体或大面积高饱和度色块）；
6. 所有 `labels` 中的标注都必须准确出现，用 `below`/`above`/`left`/`right`/`below right` 及 `font=\\small` 合理错开，**绝不允许标签互相重叠或压在线条上**；空心点用 `\\filldraw[fill=white, draw=black]`，实心点用 `\\fill`；
7. 中文标注直接写 UTF-8 中文（如 `\\node at (2,1) {{局部有界}};`），数学符号用 `$...$`。

请直接输出 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}`，不要任何额外说明。"""


CANDIDATE_PROMPT_PUBLICATION = """你是顶尖数学/物理教材的 TikZ 插图排版师。请参考下方 Diagram IR 与原始板书手绘图，重构一份**教材出版级、几何精准、线条优雅、标注清爽**的 TikZ 矢量代码。

Diagram IR：
{ir_json}

绘图策略与硬性约束：
1. 在完全忠实于 IR 中所有几何拓扑（曲线凹凸性、单调性、渐近趋势、尖点/极值个数、虚实线、空心/实心端点）与全部标注的前提下，将歪斜的粉笔草图规整为平滑、对称、比例协调的出版级图形；
2. 函数曲线优先用光滑解析表达式 `plot[domain=..., samples=80]` 或光滑样条 `plot[smooth] coordinates {{...}}` 绘制；仅对 IR 中明确列出的辅助线使用 `dashed, gray!70!black`，**严禁擅自添加 IR 中未列出的任何竖直/水平虚线或辅助参考线**；
3. **只允许使用基础 TikZ 内置命令**，禁止 `\\usetikzlibrary`、`pgfplots`、`Stealth`/`Latex` 箭头（请用 `->` 或 `>=stealth`）、`\\newcommand`、`\\usepackage`；
4. 合理留白与锚点偏移（`below=2pt`、`above right=1pt`、`inner sep=1.5pt`），保证所有标签与曲线/坐标轴**零重叠、零遮挡**；
5. 绝不绘制黑板边框或边缘无关正文碎片，绝不捏造 IR 之外的新标注，始终保持**白底黑线平面线框风格**（禁止黑色背景填充或 3D 立体渲染）。

只输出 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}`，不要任何额外文字。"""


SINGLE_SHOT_PROMPT = """你是 LaTeX TikZ 绘图专家。请将这张黑板手绘图直接重绘为可独立编译的 TikZ 代码。
要求：只用基础 TikZ 命令（禁用 `\\usetikzlibrary` 和 `pgfplots`，箭头用 `->`），宽约 5~6cm，忠实还原原图线条与标注，标签不重叠。
只输出 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}`，不要解释。"""


CRITIC_PROMPT = """你是严格的学术插图审稿专家（Render-and-Compare Critic）。
第一张图是「原始黑板手绘图（白底纸面版）」，第二张图是「根据它生成的 TikZ 矢量渲染图」。

预期结构（Diagram IR）：
{ir_json}

程序自动检测到的确定性事实（供参考）：
- 渲染文本行重叠数：{overlap_count}（>0 表示一定存在文字重叠！）
- IR 预期标签缺失列表：{missing_labels}
- 视觉结构相似度参考值：{visual_sim:.3f}

请逐项严格审阅并只输出合法 JSON：
{{
  "topology_score": 0,
  "label_score": 0,
  "layout_score": 0,
  "faithful": false,
  "issues": ["逐条列出具体缺陷，例如：曲线缺少第二个波谷；漏掉标签 1/3；标注压在横轴上"],
  "patch_instructions": "给出具体、可执行的 TikZ 坐标/样式/锚点修改方案（若已合格填空串）"
}}

评分标准（0–5 整数）：
- `topology_score`：曲线形状/凹凸性/波峰波谷个数、坐标轴方向、虚实线、空心/实心端点、连接拓扑是否一致（手绘歪斜与笔粗不算差异，边缘黑板框/残字噪声未画入是优点而非缺点）。
- `label_score`：所有真实标签是否齐全且数学记号正确；**多画了原图不存在的标签**或**漏掉关键刻度/符号**最高给 2 分。
- `layout_score`：文字之间、文字与线条之间是否零重叠，整体是否达到教材出版美观度（若重叠数 > 0，此项最高给 2 分）。
- `faithful`：仅当三项均达到 ≥4 分且无关键错漏/伪造元素时才为 `true`。
只输出 JSON，不要解释。"""


REPAIR_COMPILE_PROMPT = """你之前生成的 TikZ 代码在 `tectonic`（基础 TikZ，无外部库）中编译失败了。请修复所有语法错误，并保持对原图与 Diagram IR 的完全忠实。

Diagram IR：
{ir_json}

原 TikZ 代码：
```latex
{prev_code}
```

编译器报错信息：
{compile_error}

修复要求：
1. 彻底消除上述编译错误（常见原因：使用了未加载库里的 `Stealth`/`calc`/装饰器、数学表达式括号不匹配、坐标里未用 `{{...}}` 包裹含括号的运算、中文或特殊字符未转义）；
2. 仅使用基础内置 TikZ 命令（箭头请用 `->` 或 `>=stealth`），禁止 `\\usetikzlibrary`、`pgfplots`、`\\newcommand`；
3. 保留原图所有真实元素与标注。

只输出修复后的 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}`，不要解释。"""


REPAIR_VISUAL_PROMPT = """你是出版级 TikZ 精修专家。请对照第一张「原始黑板手绘图」和第二张「上一轮 TikZ 渲染图」，根据审稿 Critic 指出的具体缺陷，定向修改 TikZ 代码。

Diagram IR：
{ir_json}

上一轮 TikZ 代码：
```latex
{prev_code}
```

Critic 审稿缺陷清单：
{issues}

建议修补方案：
{patch_instructions}

程序确定性检测补充：
- 检测到文本行重叠数：{overlap_count}
- 缺失的 IR 标签：{missing_labels}

修改要求：
1. 逐条解决上述每一条缺陷，同时保留上一轮已经画对的部分，不要引入新错误；
2. 若有文字重叠或压线，明确调整对应 `\\node` 坐标或锚点方向（如改用 `below=3pt` / `above right` / 引出短指引线）；
3. 若多画了原图没有的元素，直接删除；若漏了刻度/虚线/波谷，精准补全；
4. 严禁使用 `\\usetikzlibrary`、`pgfplots`、`Stealth`/`Latex` 箭头（用 `->`）、`\\newcommand`。

只输出修改后的 `\\begin{{tikzpicture}}...\\end{{tikzpicture}}`，不要任何解释。"""


# ─────────────────────────────────────────────── 数据结构

@dataclass
class CandidateEval:
    round_idx: int
    cand_idx: int
    style: str
    tikz_code: str
    compile_ok: bool = False
    compile_error: str = ""
    render_bgr: np.ndarray | None = None
    svg_text: str | None = None
    visual_sim: float = 0.0
    chamfer_score: float = 0.0
    soft_ssim: float = 0.0
    ar_match: float = 0.0
    label_recall: float = 1.0
    missing_labels: list[str] = field(default_factory=list)
    label_overlap_count: int = 0
    ink_density_ok: bool = True
    det_score: float = 0.0
    topology_score: int = 0
    label_score: int = 0
    layout_score: int = 0
    faithful: bool = False
    issues: list[str] = field(default_factory=list)
    patch_instructions: str = ""
    total_score: float = 0.0
    accepted: bool = False

    def to_audit(self) -> dict[str, Any]:
        return {
            "round": self.round_idx,
            "candidate": self.cand_idx,
            "style": self.style,
            "compile_ok": self.compile_ok,
            "compile_error": self.compile_error[:240],
            "visual_sim": round(self.visual_sim, 4),
            "chamfer_score": round(self.chamfer_score, 4),
            "soft_ssim": round(self.soft_ssim, 4),
            "ar_match": round(self.ar_match, 4),
            "label_recall": round(self.label_recall, 4),
            "missing_labels": self.missing_labels,
            "label_overlap_count": self.label_overlap_count,
            "det_score": round(self.det_score, 4),
            "topology_score": self.topology_score,
            "label_score": self.label_score,
            "layout_score": self.layout_score,
            "faithful": self.faithful,
            "issues": self.issues,
            "total_score": round(self.total_score, 4),
            "accepted": self.accepted,
        }


@dataclass
class TikzSynthesisResult:
    accepted: bool = False
    skipped: bool = False
    skip_reason: str = ""
    diagram_type: str = "unknown"
    ir: dict[str, Any] = field(default_factory=dict)
    tikz_code: str | None = None
    render_bgr: np.ndarray | None = None
    svg_text: str | None = None
    best_candidate: CandidateEval | None = None
    compile_ok_first_try: bool = False
    compile_ok_final: bool = False
    rounds_used: int = 0
    api_calls: int = 0
    elapsed_s: float = 0.0
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    def to_audit(self) -> dict[str, Any]:
        best = self.best_candidate
        return {
            "accepted": self.accepted,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "diagram_type": self.diagram_type,
            "compile_ok_first_try": self.compile_ok_first_try,
            "compile_ok_final": self.compile_ok_final,
            "rounds_used": self.rounds_used,
            "api_calls": self.api_calls,
            "elapsed_s": round(self.elapsed_s, 2),
            "best": best.to_audit() if best else None,
            "trajectory": self.trajectory,
        }


# ─────────────────────────────────────────────── 上下文与解析工具

def parse_json_obj(text: str) -> dict[str, Any] | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S).strip()
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


def sanitize_tikz(raw: str) -> str | None:
    """提取并温和规范化 TikZ 代码，同时严格守住离线安全白名单。"""
    s = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S).strip()
    s = re.sub(r"^```(?:latex|tex|tikz)?\s*|\s*```$", "", s, flags=re.S).strip()
    m = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", s, re.S)
    if not m:
        return None
    code = m.group(0)
    # 常见外置 arrows.meta 箭头名自动降级到内置基本箭头，避免无谓编译失败
    code = re.sub(r"\bStealth(?:\[[^\]]*\])?", "stealth", code)
    code = re.sub(r"\bLatex(?:\[[^\]]*\])?", "latex", code)
    if _FORBIDDEN_CMD_RE.search(code):
        return None
    return code


def load_asr_context(
    workdir: Path,
    t_start: float | None,
    t_done: float | None,
    *,
    pad_s: float = 15.0,
    max_chars: int = 600,
) -> str:
    """从 <workdir>/asr.json 提取该图讲解时段附近的语音转写，用于辅助识别潦草图注。"""
    asr_path = workdir / "asr.json"
    if not asr_path.is_file():
        return ""
    try:
        doc = json.loads(asr_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    segs = doc.get("segments") if isinstance(doc, dict) else None
    if not isinstance(segs, list) or not segs:
        return ""
    if t_start is None and t_done is None:
        return ""
    lo = float(t_start if t_start is not None else t_done) - pad_s
    hi = float(t_done if t_done is not None else t_start) + pad_s
    if hi < lo:
        lo, hi = hi, lo
    # 若板持续时间极长（如几十分钟未擦），取起止两头各 60s 内的代表片段避免淹没关键信息
    long_span = (hi - lo) > 240.0
    lines: list[str] = []
    used = 0
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        s0 = seg.get("start")
        s1 = seg.get("end")
        txt = str(seg.get("text") or "").strip()
        if not txt or s0 is None:
            continue
        s0_f = float(s0)
        s1_f = float(s1) if s1 is not None else s0_f
        if s1_f < lo or s0_f > hi:
            continue
        if long_span and (lo + 90.0 < s0_f < hi - 90.0):
            continue
        mm, ss = divmod(max(0, int(s0_f)), 60)
        row = f"[{mm:02d}:{ss:02d}] {txt}"
        if used + len(row) > max_chars:
            if not lines:
                lines.append(row[:max_chars])
            break
        lines.append(row)
        used += len(row) + 1
    return "\n".join(lines)


def find_tectonic() -> str | None:
    repo_bin = Path(__file__).resolve().parents[2] / "tools" / "bin" / (
        "tectonic.exe" if os.name == "nt" else "tectonic"
    )
    for c in (
        os.environ.get("TECTONIC"),
        str(repo_bin),
        str(Path.home() / "bin" / "tectonic"),
        shutil.which("tectonic"),
    ):
        if c and Path(c).is_file():
            return c
    return None


# ─────────────────────────────────────────────── 编译沙箱与确定性测量

def _extract_compile_error(stdout: str, stderr: str) -> str:
    combined = (stderr or "") + "\n" + (stdout or "")
    lines = [ln.strip() for ln in combined.splitlines() if ln.strip()]
    picked: list[str] = []
    for i, ln in enumerate(lines):
        if ln.startswith(("!", "error:", "Error:")):
            picked.append(ln)
            if i + 1 < len(lines) and not lines[i + 1].startswith("==="):
                picked.append(lines[i + 1])
    if picked:
        return "\n".join(picked[:8])[:500]
    return "\n".join(lines[-6:])[:500]


def compile_tikz_sandbox(
    code: str,
    tectonic: str,
    workdir: Path,
    *,
    timeout_s: int = 60,
    only_cached: bool = True,
) -> tuple[Path | None, str]:
    """在隔离目录编译单页 TikZ PDF，返回 (pdf_path_or_None, error_msg)。"""
    tex = workdir / "fig.tex"
    tex.write_text(TIKZ_PREAMBLE + code + "\n\\end{document}\n", encoding="utf-8")
    cmd = [tectonic]
    if only_cached:
        cmd.append("--only-cached")
    cmd += ["-c", "minimal", tex.name]
    try:
        r = subprocess.run(
            cmd, cwd=workdir, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None, "tectonic 编译超时"
    except OSError as exc:
        return None, f"无法启动 tectonic: {exc}"
    pdf = workdir / "fig.pdf"
    if r.returncode == 0 and pdf.is_file():
        return pdf, ""
    return None, _extract_compile_error(r.stdout, r.stderr)


def render_pdf_artifacts(
    pdf: Path,
    *,
    dpi: int = 220,
) -> tuple[np.ndarray | None, str | None, list[tuple[str, tuple[float, float, float, float]]]]:
    """渲染 PDF 为紧裁 PNG，导出矢量 SVG，并抽取 PDF 行级文本包围盒。"""
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return None, None, []
    doc = fitz.open(str(pdf))
    try:
        page = doc[0]
        rect = None
        for b in page.get_drawings():
            r = b.get("rect")
            if r is not None:
                rect = r if rect is None else rect | r
        text_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
        tdict = page.get_text("dict")
        for blk in tdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                spans = [sp for sp in ln.get("spans", []) if str(sp.get("text") or "").strip()]
                if not spans:
                    continue
                line_txt = "".join(str(sp.get("text") or "") for sp in spans).strip()
                bb = ln.get("bbox")
                if line_txt and bb and len(bb) == 4:
                    r = fitz.Rect(bb)
                    rect = r if rect is None else rect | r
                    text_boxes.append((line_txt, (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))))
        if rect is None or rect.width < 2 or rect.height < 2:
            return None, None, text_boxes
        clip = rect + (-8, -8, 8, 8)
        pix = page.get_pixmap(dpi=dpi, clip=clip)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)

        # 生成裁切到内容区的轻量 SVG（设置 viewBox 为紧裁框）
        page.set_cropbox(clip)
        svg_text = page.get_svg_image(text_as_path=False)
        return bgr, svg_text, text_boxes
    finally:
        doc.close()


def count_text_overlaps(
    text_boxes: list[tuple[str, tuple[float, float, float, float]]],
    *,
    shrink_pt: float = 1.0,
    min_ratio: float = 0.15,
) -> tuple[int, list[tuple[str, str]]]:
    """确定性检测渲染文本行之间的两两重叠（忽略同一行内的上下标）。"""
    overlaps: list[tuple[str, str]] = []
    n = len(text_boxes)
    for i in range(n):
        t1, (x0, y0, x1, y1) = text_boxes[i]
        ax0, ay0, ax1, ay1 = x0 + shrink_pt, y0 + shrink_pt, x1 - shrink_pt, y1 - shrink_pt
        if ax1 <= ax0 or ay1 <= ay0:
            continue
        a1 = (ax1 - ax0) * (ay1 - ay0)
        for j in range(i + 1, n):
            t2, (u0, v0, u1, v1) = text_boxes[j]
            bx0, by0, bx1, by1 = u0 + shrink_pt, v0 + shrink_pt, u1 - shrink_pt, v1 - shrink_pt
            if bx1 <= bx0 or by1 <= by0:
                continue
            iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            ih = max(0.0, min(ay1, by1) - max(ay0, by0))
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            a2 = (bx1 - bx0) * (by1 - by0)
            if inter / max(min(a1, a2), 1e-6) >= min_ratio:
                overlaps.append((t1, t2))
    return len(overlaps), overlaps


def _norm_label_token(s: str) -> str:
    """将数学/中文标签归一化为易比对的紧凑签名（忽略 LaTeX 壳与空格）。"""
    t = str(s or "").strip()
    t = t.replace("$", "").replace("\\left", "").replace("\\right", "")
    t = re.sub(r"\\(?:text|mathrm|mathbf|mathit|displaystyle)\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", t)
    for cmd, sym in (
        (r"\delta", "δ"), (r"\varepsilon", "ε"), (r"\epsilon", "ε"),
        (r"\alpha", "α"), (r"\beta", "β"), (r"\gamma", "γ"),
        (r"\theta", "θ"), (r"\lambda", "λ"), (r"\pi", "π"),
        (r"\omega", "ω"), (r"\sigma", "σ"), (r"\infty", "∞"),
        (r"\leq", "≤"), (r"\geq", "≥"), (r"\neq", "≠"),
        (r"\times", "×"), (r"\cdot", "·"),
    ):
        t = t.replace(cmd, sym)
    t = re.sub(r"[\s{}()\[\],.;:'\"`\\_^]+", "", t).lower()
    return t


def _extract_node_texts(tikz_code: str) -> str:
    """只抽取 TikZ 中的 node 文本花括号内容，避免 (0,0)/(1,0) 等坐标数字造成标签召回假命中。"""
    chunks: list[str] = []
    # 匹配 \node ... {内容}; 或 node[...] {内容}
    for m in re.finditer(r"(?:\\node|\bnode)\b[^;{]*\{", tikz_code or ""):
        start = m.end()
        depth = 1
        i = start
        n = len(tikz_code)
        while i < n and depth > 0:
            ch = tikz_code[i]
            if ch == "{" and (i == 0 or tikz_code[i - 1] != "\\"):
                depth += 1
            elif ch == "}" and (i == 0 or tikz_code[i - 1] != "\\"):
                depth -= 1
            i += 1
        if depth == 0:
            chunks.append(tikz_code[start:i - 1])
    return " ".join(chunks)


def compute_label_recall(
    ir: dict[str, Any],
    tikz_code: str,
    text_boxes: list[tuple[str, tuple[float, float, float, float]]],
) -> tuple[float, list[str]]:
    """计算 IR 中预期标签在生成 TikZ 节点文本 / 渲染 PDF 文本中的召回率。"""
    expected = ir.get("labels") if isinstance(ir.get("labels"), list) else []
    if not expected:
        return 1.0, []
    node_txt = _extract_node_texts(tikz_code)
    pdf_txt = " ".join(t for t, _ in text_boxes)
    haystack = _norm_label_token(node_txt) + " " + _norm_label_token(pdf_txt)
    raw_nodes = (node_txt + " " + pdf_txt).replace(" ", "").lower()
    hit = 0
    missing: list[str] = []
    valid_n = 0
    for item in expected:
        if not isinstance(item, dict):
            continue
        raw_lbl = str(item.get("latex") or item.get("text") or "").strip()
        if not raw_lbl:
            continue
        sig = _norm_label_token(raw_lbl)
        if not sig:
            continue
        valid_n += 1
        alt_sig = _norm_label_token(str(item.get("text") or ""))
        if sig in haystack or (alt_sig and alt_sig in haystack) or raw_lbl.replace("$", "").replace(" ", "").lower() in raw_nodes:
            hit += 1
        else:
            missing.append(raw_lbl)
    if valid_n == 0:
        return 1.0, []
    return hit / valid_n, missing


def _ink_mask_trimmed(img: np.ndarray, *, strip_border_rails: bool = False) -> tuple[np.ndarray, float]:
    """白底黑图 → 裁剪到有效墨迹紧框的二值墨迹掩码与宽高比。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    mask = (gray < 210).astype(np.uint8)
    H, W = mask.shape[:2]
    if strip_border_rails and H > 20 and W > 20:
        # 去掉黑板上下/左右贯穿整幅的横梁实线（行/列墨迹占比 > 72% 且在边缘 12% 内）
        margin_y = max(3, int(H * 0.12))
        margin_x = max(3, int(W * 0.08))
        row_cov = mask.mean(axis=1)
        col_cov = mask.mean(axis=0)
        for y in list(range(margin_y)) + list(range(H - margin_y, H)):
            if row_cov[y] > 0.72:
                mask[y, :] = 0
        for x in list(range(margin_x)) + list(range(W - margin_x, W)):
            if col_cov[x] > 0.72:
                mask[:, x] = 0
    ys, xs = np.where(mask > 0)
    if xs.size < 8:
        return np.zeros((64, 64), dtype=np.uint8), 1.0
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ar = crop.shape[1] / max(float(crop.shape[0]), 1.0)
    return crop, ar


def _fit_canvas(mask: np.ndarray, size: int = 160) -> np.ndarray:
    """保持纵横比缩放并居中贴到 size×size 方形画布。"""
    h, w = mask.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((size, size), dtype=np.uint8)
    pad = 10
    inner = size - 2 * pad
    scale = inner / max(float(h), float(w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_AREA)
    bin_m = (resized > 0).astype(np.uint8)
    canvas = np.zeros((size, size), dtype=np.uint8)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = bin_m
    return canvas


def compute_visual_similarity(orig_paper: np.ndarray, rendered_bgr: np.ndarray) -> tuple[float, float, float, float, bool]:
    """计算原纸面手绘图与 TikZ 渲染图的确定性结构相似度。

    返回 (visual_sim, chamfer_score, soft_ssim, ar_match, ink_density_ok)。
    采用对称 Chamfer 距离 + 高斯柔化墨迹 SSIM + 宽高比一致性，对手绘歪斜与笔宽差异鲁棒。
    """
    m1, ar1 = _ink_mask_trimmed(orig_paper, strip_border_rails=True)
    m2, ar2 = _ink_mask_trimmed(rendered_bgr, strip_border_rails=False)
    ink_frac2 = float(m2.mean()) if m2.size else 0.0
    ink_ok = 0.002 <= ink_frac2 <= 0.65 and int(m2.sum()) >= 20
    if int(m1.sum()) < 8 or not ink_ok:
        return 0.0, 0.0, 0.0, 0.0, ink_ok

    c1 = _fit_canvas(m1, size=160)
    c2 = _fit_canvas(m2, size=160)

    # 1) 对称归一化 Chamfer 距离（宽容手绘抖动，但对缺线/缺曲线敏感）
    dt1 = cv2.distanceTransform((1 - c1).astype(np.uint8), cv2.DIST_L2, 5)
    dt2 = cv2.distanceTransform((1 - c2).astype(np.uint8), cv2.DIST_L2, 5)
    d_1to2 = float(dt2[c1 > 0].mean()) if np.any(c1 > 0) else 160.0
    d_2to1 = float(dt1[c2 > 0].mean()) if np.any(c2 > 0) else 160.0
    sym_dist = 0.5 * (d_1to2 + d_2to1)
    chamfer = float(math.exp(-sym_dist / 16.0))

    # 2) 柔化墨迹密度 SSIM（捕捉全局布局分布）
    b1 = cv2.GaussianBlur(c1.astype(np.float32), (0, 0), 3.5)
    b2 = cv2.GaussianBlur(c2.astype(np.float32), (0, 0), 3.5)
    b1 = b1 / max(float(b1.max()), 1e-6)
    b2 = b2 / max(float(b2.max()), 1e-6)
    try:
        from skimage.metrics import structural_similarity as _ssim
        s_val = float(_ssim(b1, b2, data_range=1.0))
    except Exception:
        # 无 skimage 时回退归一化皮尔逊相关
        num = float(np.sum((b1 - b1.mean()) * (b2 - b2.mean())))
        den = float(math.sqrt(np.sum((b1 - b1.mean()) ** 2) * np.sum((b2 - b2.mean()) ** 2)))
        s_val = num / max(den, 1e-6)
    soft_ssim = max(0.0, min(1.0, s_val))

    # 3) 宽高比一致性
    ar_match = min(ar1 / max(ar2, 1e-3), ar2 / max(ar1, 1e-3))
    ar_match = max(0.0, min(1.0, float(ar_match)))

    visual_sim = 0.50 * chamfer + 0.35 * soft_ssim + 0.15 * ar_match
    return visual_sim, chamfer, soft_ssim, ar_match, ink_ok


def compile_and_measure(
    code: str,
    orig_paper: np.ndarray,
    ir: dict[str, Any],
    tectonic: str,
    *,
    round_idx: int,
    cand_idx: int,
    style: str,
    only_cached: bool = True,
) -> CandidateEval:
    """编译一份 TikZ 候选并计算全部确定性质量指标。"""
    ev = CandidateEval(round_idx=round_idx, cand_idx=cand_idx, style=style, tikz_code=code)
    with tempfile.TemporaryDirectory() as td:
        pdf, err = compile_tikz_sandbox(code, tectonic, Path(td), only_cached=only_cached)
        if pdf is None:
            ev.compile_ok = False
            ev.compile_error = err
            return ev
        render_bgr, svg_text, text_boxes = render_pdf_artifacts(pdf)
        if render_bgr is None:
            ev.compile_ok = False
            ev.compile_error = "PDF 渲染为空白或不可读取"
            return ev
        ev.compile_ok = True
        ev.render_bgr = render_bgr
        ev.svg_text = svg_text

    ev.label_overlap_count, _ = count_text_overlaps(text_boxes)
    ev.label_recall, ev.missing_labels = compute_label_recall(ir, code, text_boxes)
    (
        ev.visual_sim,
        ev.chamfer_score,
        ev.soft_ssim,
        ev.ar_match,
        ev.ink_density_ok,
    ) = compute_visual_similarity(orig_paper, ev.render_bgr)

    layout_clean = max(0.0, 1.0 - 0.35 * ev.label_overlap_count) if ev.ink_density_ok else 0.0
    ev.det_score = 0.45 * ev.visual_sim + 0.35 * ev.label_recall + 0.20 * layout_clean
    return ev


# ─────────────────────────────────────────────── 模型交互辅助

def _data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _chat_vlm(
    client,
    prompt: str,
    images: list[np.ndarray],
    *,
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for im in images:
        content.append({"type": "image_url", "image_url": {"url": _data_url(im)}})
    kwargs: dict[str, Any] = {"max_tokens": max_tokens}
    if temperature > 0:
        kwargs["temperature"] = temperature
    try:
        text, _usage = client.chat([{"role": "user", "content": content}], **kwargs)
    except TypeError:
        # 兼容只接受 (messages, max_tokens=...) 的假测试客户端
        text, _usage = client.chat([{"role": "user", "content": content}], max_tokens=max_tokens)
    return text or ""


def score_and_judge(
    ev: CandidateEval,
    critic_json: dict[str, Any],
    *,
    min_dim_score: int = 4,
    min_total_score: float = 0.70,
) -> None:
    """将 VLM Critic 打分与确定性指标融合成统一评分并给出是否采纳判定。"""
    def _clamp5(v: Any) -> int:
        try:
            return max(0, min(5, int(round(float(v)))))
        except (TypeError, ValueError):
            return 0

    ev.topology_score = _clamp5(critic_json.get("topology_score"))
    ev.label_score = _clamp5(critic_json.get("label_score"))
    ev.layout_score = _clamp5(critic_json.get("layout_score"))
    if ev.label_overlap_count > 0:
        ev.layout_score = min(ev.layout_score, 2)
    raw_issues = critic_json.get("issues")
    if isinstance(raw_issues, list):
        ev.issues = [str(x).strip() for x in raw_issues if str(x).strip()]
    elif isinstance(raw_issues, str) and raw_issues.strip():
        ev.issues = [raw_issues.strip()]
    else:
        ev.issues = []
    ev.patch_instructions = str(critic_json.get("patch_instructions") or "").strip()

    vlm_norm = (0.45 * ev.topology_score + 0.35 * ev.label_score + 0.20 * ev.layout_score) / 5.0
    overlap_pen = 0.15 * min(ev.label_overlap_count, 3)
    ev.total_score = max(
        0.0,
        min(1.0, 0.60 * vlm_norm + 0.20 * ev.visual_sim + 0.20 * ev.label_recall - overlap_pen),
    )
    ev.faithful = bool(critic_json.get("faithful") is True)
    ev.accepted = (
        ev.compile_ok
        and ev.ink_density_ok
        and ev.faithful
        and ev.label_overlap_count == 0
        and ev.topology_score >= min_dim_score
        and ev.label_score >= min_dim_score
        and ev.layout_score >= min_dim_score
        and ev.total_score >= min_total_score
    )


def _critique_one(
    client,
    orig_paper_bgr: np.ndarray,
    ev: CandidateEval,
    ir: dict[str, Any],
    *,
    max_tokens: int,
) -> bool:
    """调用 Render-and-Compare Critic 审阅一个已编译候选；返回是否成功拿到有效评分。"""
    if not ev.compile_ok or ev.render_bgr is None:
        return False
    prompt = CRITIC_PROMPT.format(
        ir_json=json.dumps(ir, ensure_ascii=False, indent=2),
        overlap_count=ev.label_overlap_count,
        missing_labels=", ".join(ev.missing_labels) if ev.missing_labels else "无",
        visual_sim=ev.visual_sim,
    )
    try:
        raw = _chat_vlm(client, prompt, [orig_paper_bgr, ev.render_bgr], max_tokens=max_tokens, temperature=0.0)
        parsed = parse_json_obj(raw)
    except Exception as exc:  # noqa: BLE001
        ev.issues = [f"Critic 调用失败: {exc}"]
        return False
    if parsed is None:
        ev.issues = ["Critic 未返回合法 JSON"]
        return False
    score_and_judge(ev, parsed)
    return True


# ─────────────────────────────────────────────── 主入口：方案二闭环合成

def synthesize_tikz(
    client,
    paper_img: np.ndarray,
    raw_crop: np.ndarray,
    *,
    tectonic: str | None,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    k_candidates: int = 2,
    max_rounds: int = 2,
    mode: str = "critic",
    max_tokens: int = 4096,
    only_cached: bool = True,
) -> TikzSynthesisResult:
    """运行方案二闭环：板书手绘图 → 出版级 TikZ + SVG。

    mode:
      - ``"critic"``（默认完整方案二）：语音辅助 IR + Best-of-K + 编译沙箱 + Render-and-Compare Critic + 迭代修补
      - ``"ir_bestk"``（消融组 2）：语音辅助 IR + Best-of-K + 编译沙箱 + Critic 裁决（不做迭代修补）
      - ``"single"``（消融基线 1）：无 IR / 无语音 / K=1 单次直出 + 编译 + Critic 裁决
    """
    t0 = time.monotonic()
    res = TikzSynthesisResult()
    if not tectonic:
        res.skipped = True
        res.skip_reason = "找不到 tectonic 编译器"
        return res

    paper_bgr = cv2.cvtColor(paper_img, cv2.COLOR_GRAY2BGR) if paper_img.ndim == 2 else paper_img
    raw_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR) if raw_crop.ndim == 2 else raw_crop
    k = 1 if mode == "single" else max(1, min(int(k_candidates), 4))
    n_repair = 0 if mode in ("single", "ir_bestk") else max(0, min(int(max_rounds), 3))

    # ── 1) 图形分流 + 语音辅助 Diagram IR ─────────────────────────────────
    ir: dict[str, Any] = {}
    if mode != "single":
        ir_prompt = IR_PROMPT.format(
            ocr="\n".join((ocr_lines or [])[:45]) or "（无）",
            asr=asr_context.strip() or "（无对应时段语音）",
            caption=caption or "（无）",
        )
        try:
            raw_ir = _chat_vlm(client, ir_prompt, [paper_bgr, raw_bgr], max_tokens=max_tokens, temperature=0.0)
            res.api_calls += 1
            parsed_ir = parse_json_obj(raw_ir)
        except Exception as exc:  # noqa: BLE001
            parsed_ir = None
            res.skip_reason = f"IR 提取失败: {exc}"
        if isinstance(parsed_ir, dict):
            ir = parsed_ir
            dtype = str(ir.get("diagram_type") or "unknown").strip()
            res.diagram_type = dtype if dtype in VALID_DIAGRAM_TYPES else "unknown"
            res.ir = ir
            if ir.get("suitable_for_tikz") is False or res.diagram_type == "unsuitable":
                res.skipped = True
                res.skip_reason = str(ir.get("skip_reason") or "图形类型不适合 TikZ 重绘")[:160]
                res.elapsed_s = time.monotonic() - t0
                return res
    else:
        res.diagram_type = "single_baseline"
        ir = {"diagram_type": "unknown", "labels": [], "elements": []}
        res.ir = ir

    ir_json = json.dumps(ir, ensure_ascii=False, indent=2)

    # ── 2) Round 0：Best-of-K 多候选生成 + 编译沙箱 + 确定性初筛 ──────────
    specs: list[tuple[str, str, float]] = []
    if mode == "single":
        specs.append(("single", SINGLE_SHOT_PROMPT, 0.0))
    else:
        specs.append(("faithful", CANDIDATE_PROMPT_FAITHFUL.format(ir_json=ir_json), 0.0))
        if k >= 2:
            specs.append(("publication", CANDIDATE_PROMPT_PUBLICATION.format(ir_json=ir_json), 0.3))
        for extra_i in range(2, k):
            specs.append((f"diverse_{extra_i}", CANDIDATE_PROMPT_PUBLICATION.format(ir_json=ir_json), 0.45))

    round0_evals: list[CandidateEval] = []
    for ci, (style, prompt, temp) in enumerate(specs):
        try:
            raw_code = _chat_vlm(client, prompt, [paper_bgr, raw_bgr], max_tokens=max_tokens, temperature=temp)
            res.api_calls += 1
        except Exception as exc:  # noqa: BLE001
            ev = CandidateEval(round_idx=0, cand_idx=ci, style=style, tikz_code="",
                               compile_ok=False, compile_error=f"生成调用失败: {exc}")
            round0_evals.append(ev)
            continue
        code = sanitize_tikz(raw_code)
        if not code:
            ev = CandidateEval(round_idx=0, cand_idx=ci, style=style, tikz_code="",
                               compile_ok=False, compile_error="未输出合法 tikzpicture 或含禁用命令")
            round0_evals.append(ev)
            continue
        ev = compile_and_measure(
            code, paper_img, ir, tectonic,
            round_idx=0, cand_idx=ci, style=style, only_cached=only_cached,
        )
        round0_evals.append(ev)

    compiled_r0 = [e for e in round0_evals if e.compile_ok]
    res.compile_ok_first_try = bool(compiled_r0)

    # 对编译通过的候选按 det_score 从高到低送 Critic 审稿（达到采纳即早停，省 API）
    compiled_r0.sort(key=lambda e: e.det_score, reverse=True)
    best: CandidateEval | None = None
    for ev in compiled_r0:
        _critique_one(client, paper_bgr, ev, ir, max_tokens=max_tokens)
        res.api_calls += 1
        if best is None or (ev.accepted and not best.accepted) or (ev.accepted == best.accepted and ev.total_score > best.total_score):
            best = ev
        if ev.accepted:
            break

    # 记录 Round 0 全部轨迹
    for ev in round0_evals:
        res.trajectory.append(ev.to_audit())

    if best is None and round0_evals:
        # 全部未编译时挑有代码的一个用于编译器报错修补
        with_code = [e for e in round0_evals if e.tikz_code]
        best = with_code[0] if with_code else round0_evals[0]

    # ── 3) Round 1..N：编译器/Critic 驱动的定向修补闭环 ────────────────────
    rounds_used = 0
    for r_idx in range(1, n_repair + 1):
        if best is not None and best.accepted:
            break
        rounds_used = r_idx
        if best is None or not best.tikz_code:
            # 上一轮连合法代码都没吐出来：重新用 faithful prompt 生成一次
            rep_prompt = CANDIDATE_PROMPT_FAITHFUL.format(ir_json=ir_json)
            rep_imgs = [paper_bgr, raw_bgr]
            rep_style = f"regen_r{r_idx}"
        elif not best.compile_ok:
            rep_prompt = REPAIR_COMPILE_PROMPT.format(
                ir_json=ir_json,
                prev_code=best.tikz_code,
                compile_error=best.compile_error or "未知编译错误",
            )
            rep_imgs = [paper_bgr]
            rep_style = f"compile_fix_r{r_idx}"
        else:
            issues_txt = "\n".join(f"- {x}" for x in (best.issues or ["视觉或标签未达到出版级要求"]))
            rep_prompt = REPAIR_VISUAL_PROMPT.format(
                ir_json=ir_json,
                prev_code=best.tikz_code,
                issues=issues_txt,
                patch_instructions=best.patch_instructions or "请逐项核对原图与 IR，消除上述缺陷并确保标注零重叠。",
                overlap_count=best.label_overlap_count,
                missing_labels=", ".join(best.missing_labels) if best.missing_labels else "无",
            )
            rep_imgs = [paper_bgr, best.render_bgr] if best.render_bgr is not None else [paper_bgr]
            rep_style = f"critic_fix_r{r_idx}"

        try:
            raw_fix = _chat_vlm(client, rep_prompt, rep_imgs, max_tokens=max_tokens, temperature=0.1)
            res.api_calls += 1
        except Exception as exc:  # noqa: BLE001
            ev_fix = CandidateEval(round_idx=r_idx, cand_idx=0, style=rep_style, tikz_code="",
                                   compile_ok=False, compile_error=f"修补调用失败: {exc}")
            res.trajectory.append(ev_fix.to_audit())
            continue

        code_fix = sanitize_tikz(raw_fix)
        if not code_fix:
            ev_fix = CandidateEval(round_idx=r_idx, cand_idx=0, style=rep_style, tikz_code="",
                                   compile_ok=False, compile_error="修补输出非合法 tikzpicture 或含禁用命令")
            res.trajectory.append(ev_fix.to_audit())
            continue

        ev_fix = compile_and_measure(
            code_fix, paper_img, ir, tectonic,
            round_idx=r_idx, cand_idx=0, style=rep_style, only_cached=only_cached,
        )
        if ev_fix.compile_ok:
            _critique_one(client, paper_bgr, ev_fix, ir, max_tokens=max_tokens)
            res.api_calls += 1
        res.trajectory.append(ev_fix.to_audit())

        # 择优保留
        if best is None:
            best = ev_fix
        elif ev_fix.accepted and not best.accepted:
            best = ev_fix
        elif ev_fix.compile_ok and not best.compile_ok:
            best = ev_fix
        elif ev_fix.compile_ok == best.compile_ok and ev_fix.total_score >= best.total_score:
            best = ev_fix

    res.rounds_used = rounds_used
    res.best_candidate = best
    res.compile_ok_final = bool(best and best.compile_ok)
    if best and best.accepted and best.tikz_code:
        res.accepted = True
        res.tikz_code = best.tikz_code
        res.render_bgr = best.render_bgr
        res.svg_text = best.svg_text
    res.elapsed_s = time.monotonic() - t0
    return res

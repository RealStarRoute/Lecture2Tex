r"""build_tex_boards.py —— ⑦ 的确定性构建：fuse.json → 带可点击时间戳的 TeX。

2026-10-20 起，本文件是 ⑦ `json_to_tex.py` 的 `--no-llm` 路径与 API
失败时的兜底：不打模型，按节/块顺序原样排版，时间戳同样由宏注入。

2026-10-17 起，互证成品是**默认输入**：fuse.json 里已经有纠正后的文本、
代码装配的时间戳和分节，档1 再回读 boards.json / board_ocr / asr.json 只会
把 ⑤ 的修正丢掉。``--source upstream`` 保留旧板级路径，供没有跑 ⑤ 的历史数据。

═══════════════════════════════════════════════════════════════════════
为什么有这个文件
═══════════════════════════════════════════════════════════════════════
01 换代（整板捕获，`new/` 提升为正式实现）后，下游契约从「行表」换成
「板表」（见 steps/01_wholeboard_capture/README.md 的迁移清单）：

    旧（build_tex.py）                新（本文件）
    ─────────────────────────────    ─────────────────────────────────
    lines.json + lines/*.png 逐行图    boards.json + boards/*.png 整板图
    ocr.json 逐行文字                  board_ocr/<板名>.board_ocr.json
                                       （03_ocr 板级识别的区域 LaTeX）
    行 × 片段配对键 t_first             板 × 片段配对键 **t_done**（写完时刻）
    片段内按 (y1, x1) 几何排序          片段内**板按 t_done**、板内区域按 (y, x)
    04_pictures 从掩码抠手绘图          不再需要（整板图里本来就有图）

确定性构建的定位不变：**零 LLM 依赖**，每次跑结果完全一样；
验证「片段切分 + 板级配对 + 区域排序」这条骨架链路，顺便产出
`tier1.json` 供评测/对照。

混排转换（中文和 LaTeX 混在一条里 → TeX）复用 build_tex 的 `ocrmix_to_tex`，
硬切检测复用 `detect_cuts`，cuts.json 缓存约定也一致（有缓存就不重扫全片帧）。

用法：
    python steps/06_json_to_tex/build_tex_boards.py data/1 --video data/1/1.mp4
    python steps/06_json_to_tex/build_tex_boards.py data/1 --compile   # 出稿后调 tectonic
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from build_tex import (  # noqa: E402
    _esc_text, check_tex, detect_cuts, ocrmix_to_tex, provenance_line,
)


# ═══════════════════════════════════════════════════════════════════════════
# 输入装载：boards.json + board_ocr/*.board_ocr.json → 行表
# ═══════════════════════════════════════════════════════════════════════════

def _dedupe_tiles(regions: list[dict]) -> list[dict]:
    r"""混合模式的 tile 兜底去重：被 spotting 区域盖住 ≥85% 的 tile 丢掉。

    board_ocr 的 hybrid 模式产出两类区域（`source` 字段区分）：
    - ``spotting`` / ``spotting+split``：按语义分组的主结果（矩阵/方程组
      保持完整），**下游消费的主来源**；
    - ``tile``：整板 + 宽条的兜底框，防止 spotting 漏检或把边界上的大对象
      切开。实测 b.png：两个半板的 spotting 结果干净，整板 tile 却是
      776 字符的退化长文（README「超大区域识别退化」的形态）。

    不去重的话，同一内容会以两种质量进笔记两遍。规则：tile 被 spotting
    的**联合 bbox**盖住 ≥85% 就丢（用 1/8 尺度掩码算，避免矩形两两相加
    高估重叠）；spotted 一律保留。
    """
    spotted = [r for r in regions if "spotting" in str(r.get("source", ""))]
    tiles = [r for r in regions if "spotting" not in str(r.get("source", ""))]
    if not spotted or not tiles:
        return regions
    # 掩码尺度：够精确就行（面积比阈值 85%，8px 粒度误差 <2%）
    scale = 8
    xs = [c for r in regions for c in (r["bbox"][0], r["bbox"][2])]
    ys = [c for r in regions for c in (r["bbox"][1], r["bbox"][3])]
    W, H = max(xs) // scale + 1, max(ys) // scale + 1
    mask = bytearray(W * H)
    for s in spotted:
        x1, y1, x2, y2 = s["bbox"]
        for yy in range(y1 // scale, y2 // scale + 1):
            row = yy * W
            for xx in range(x1 // scale, x2 // scale + 1):
                mask[row + xx] = 1
    keep = list(spotted)
    for t in tiles:
        x1, y1, x2, y2 = t["bbox"]
        cells = [(xx, yy) for yy in range(y1 // scale, y2 // scale + 1)
                 for xx in range(x1 // scale, x2 // scale + 1)]
        if not cells:
            keep.append(t)
            continue
        cov = sum(mask[yy * W + xx] for xx, yy in cells) / len(cells)
        if cov < 0.85:
            keep.append(t)
    return keep


def load_board_rows(d: Path) -> tuple[list[dict], list[dict], list[str]]:
    """读板表和每块板的区域识别结果，返回 (rows, boards_meta, skipped)。

    rows：每区域一行，字段与旧档 1 的行契约对齐（id/text/t_first/bbox_native），
    `t_first` 装的是**板的 t_done**——按 01 README 迁移清单，板级配对键是它。
    板内区域按 bbox (y, x) 排（阅读顺序）；板之间按 t_done 排（写完先后）。
    """
    boards = json.loads((d / "boards.json").read_text(encoding="utf-8"))["boards"]
    rows: list[dict] = []
    meta: list[dict] = []
    skipped: list[str] = []
    rid = 0
    for b in sorted(boards, key=lambda b: (b.get("t_done") is None,
                                          b.get("t_done") or 0.0,
                                          b.get("t_start") or 0.0)):
        stem = Path(b["image"]).stem
        oc = d / "board_ocr" / f"{stem}.board_ocr.json"
        if not oc.exists():
            skipped.append(b["image"])
            continue
        regions = json.loads(oc.read_text(encoding="utf-8")).get("regions", [])
        regions = [r for r in regions if (r.get("latex") or r.get("text"))]
        regions = _dedupe_tiles(regions)
        # 板内阅读顺序：(y, x)。同 y 的横向排，跨 y 的纵向排。
        regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        t_done = b.get("t_done")
        for r in regions:
            rid += 1
            # 板级区域拿到的已经是**完整 LaTeX**（`\[...\]` / `$...$` 自带），
            # 不能再过 ocrmix_to_tex——那是行级时代的裸混排转换器，再包一层
            # `$…\[…\]…$` 会 Bad math environment delimiter（实测踩过）。
            # latex 字段 → is_latex=True 原样用；退化到 text 字段才走转换。
            raw_latex = r.get("latex")
            text = raw_latex if raw_latex else (r.get("text") or "")
            rows.append({
                "id": rid,
                "text": text,
                "is_latex": bool(raw_latex),
                "t_first": t_done,          # 板级配对键（见模块 docstring）
                "t_start": b.get("t_start"),
                "bbox_native": r["bbox"],
                "board": b["image"],        # 附加信息：来自哪块板
                "region": r.get("id"),
                "kind": r.get("kind"),
                "needs_review": bool(r.get("needs_review")),
            })
        meta.append({
            "image": b["image"], "stem": stem,
            "t_start": b.get("t_start"), "t_done": t_done,
            "state_id": b.get("state_id"),
            "n_regions": len(regions),
        })
    return rows, meta, skipped


# ═══════════════════════════════════════════════════════════════════════════
# 片段划分：板 × 屏幕片段（键 t_done）
# ═══════════════════════════════════════════════════════════════════════════

def assign_board_segments(meta: list[dict], cuts: list[float], duration: float,
                          segmentation: str = "auto") -> list[dict]:
    """把板按 t_done 分到片段里。

    为什么是 t_done 不是 t_start：板从动笔到写完可能跨十几分钟、横跨多个
    切点；老师**讲这块板**的完整讲解发生在它写完前后——01 README 迁移清单
    指定 t_done 为配对键。行级的 t_first 语义（「被看见」= 讲解马上跟上来）
    对整板不成立。

    分段有两种来源（``--segmentation`` 控制，默认 auto）：
    - ``cuts``：屏幕硬切（老语义，适合有镜头切换的录像）；
    - ``boards``：按板 t_done 网格分段（每段 = 一块/一簇板写完 → 下一簇写完）。
    auto = 先用 cuts，**退化检测**后必要时落回 boards。实测 data/1（固定机位
    数学课）逐帧差中位 0.09、p99 才 1.26、最大 3.58——分布连续、没有真硬切，
    σ=6 的默认阈值把 585 处手腕/光照噪声全当切点（平均 5s 一段，片段概念
    退化）。判据：切点中位段长 < 30s 就算退化。
    """
    bounds = [0.0] + list(cuts) + [duration]
    if segmentation == "auto":
        lens = sorted(b - a for a, b in zip(bounds, bounds[1:]))
        if len(bounds) > 2 and lens[len(lens) // 2] < 30.0:
            print(f"  ⚠️ {len(cuts)} 个切点中位段长 {lens[len(lens)//2]:.0f}s"
                  " < 30s —— 切点全是噪声（固定机位视频），改按板 t_done 分段")
            segmentation = "boards"
        else:
            segmentation = "cuts"
    if segmentation == "boards":
        tds = sorted({float(bm["t_done"]) for bm in meta
                      if bm["t_done"] is not None})
        # 段边界 = 各板 t_done；t_done 恰为边界 → 落在以它开头的那段
        # （该段 ASR = 写完这块板到写完下一块板之间 —— 讲解窗口）。
        bounds = [0.0] + tds + [max(duration, tds[-1] if tds else 0.0) + 1.0] \
            if tds else [0.0, max(duration, 1.0)]
        bounds = sorted(set(b for b in bounds if 0.0 <= b))
    segs: dict[int, list[dict]] = {}
    unknown: list[dict] = []
    for bm in sorted(meta, key=lambda m: (m["t_done"] is None,
                                          m["t_done"] or 0.0)):
        td = bm["t_done"]
        if td is None:
            unknown.append(bm)
            continue
        idx = len(bounds) - 2
        for i in range(len(bounds) - 1):
            if bounds[i] <= td < bounds[i + 1]:
                idx = i
                break
        segs.setdefault(idx, []).append(bm)
    ordered = []
    for i in sorted(segs):
        if not segs[i]:
            continue
        ordered.append({"index": i + 1, "t0": bounds[i], "t1": bounds[i + 1],
                        "boards": segs[i]})
    if unknown:
        ordered.append({"index": len(ordered) + 1, "t0": duration, "t1": duration,
                        "boards": unknown, "unknown": True})
        print("  ⚠️ %d 块板 t_done=None，单独归入「时刻未知」一节，不配讲解"
              % len(unknown))
    for k, seg in enumerate(ordered, 1):
        seg["label"] = k
    return ordered


# ═══════════════════════════════════════════════════════════════════════════
# TeX 组装
# ═══════════════════════════════════════════════════════════════════════════

# PaddleOCR-VL 偶发输出的 unicode 数学符（xelatex 数学模式下缺字形）→ TeX 命令
_UNICODE_MATH = {"∞": r"\infty ", "×": r"\times ", "≤": r"\leq ", "≥": r"\geq ",
                 "≠": r"\neq ", "∈": r"\in ", "→": r"\to ", "∑": r"\sum ",
                 "⇒": r"\Rightarrow ", "∀": r"\forall ", "∃": r"\exists ",
                 "ε": r"\varepsilon ", "δ": r"\delta ", "λ": r"\lambda "}

_UNICODE_MATH.update({
    "τ": r"\tau ", "σ": r"\sigma ", "Σ": r"\Sigma ",
    "↔": r"\leftrightarrow ", "⇔": r"\Leftrightarrow ",
})

_UNICODE_MATH.update({
    "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ",
    "θ": r"\theta ", "μ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ",
    "π": r"\pi ", "ρ": r"\rho ", "φ": r"\varphi ", "ψ": r"\psi ",
    "ω": r"\omega ", "Δ": r"\Delta ", "Γ": r"\Gamma ", "Π": r"\Pi ",
    "Φ": r"\Phi ", "Ψ": r"\Psi ", "Ω": r"\Omega ", "Λ": r"\Lambda ",
    "∮": r"\oint ", "∴": r"\therefore ", "⋯": r"\cdots ", "★": r"\bigstar ",
    "ℝ": r"\mathbb{R}", "ℂ": r"\mathbb{C}", "ℕ": r"\mathbb{N}",
    "ℚ": r"\mathbb{Q}", "ℤ": r"\mathbb{Z}",
})

_UNICODE_MATH["∬"] = r"\iint "

_UNICODE_MATH.update({
    "⇨": r"\Rightarrow ", "⊂": r"\subset ", "⊃": r"\supset ",
    "⊆": r"\subseteq ", "⊇": r"\supseteq ", "∉": r"\notin ",
    "∅": r"\varnothing ", "∩": r"\cap ", "∪": r"\cup ",
    "∏": r"\prod ", "⋮": r"\vdots ", "⋱": r"\ddots ",
    "⊕": r"\oplus ", "⊗": r"\otimes ", "⊥": r"\perp ",
    "∥": r"\parallel ", "≈": r"\approx ", "≡": r"\equiv ",
    "η": r"\eta ", "ζ": r"\zeta ", "κ": r"\kappa ",
    "χ": r"\chi ", "ι": r"\iota ", "υ": r"\upsilon ",
    "≦": r"\leqq ", "≧": r"\geqq ", "≅": r"\cong ", "≊": r"\approxeq ", "⊊": r"\subsetneq ",
    "∼": r"\sim ", "∘": r"\circ ", "∂": r"\partial ", "∇": r"\nabla ",
})

# ⚠️ 允许一层嵌套花括号：\text{证：设 \lim\limits_{n\to\infty}a_n} 这种
#    数学在文字里的段（`_{…}`）必须先能整个匹配到，才谈得上清洗。
_TEXT_SPAN = re.compile(r"\\text\{((?:[^{}]|\{[^{}]*\})*)\}")
# 「裸数学段」：以 \命令 开头，或带下标/上标的标识符；尾巴吃拉丁/数字/算符/
# 命令续写。CJK 和换行都会截断它。
_RUN_RE = re.compile(
    r"(?:\\[a-zA-Z]+\*?"
    r"|[A-Za-z][A-Za-z0-9]*(?:[_^][A-Za-z0-9]{1,3})+)"
    r"[A-Za-z0-9=,\s+\-\.\\_^\{\}\[\]]*")


def sanitize_region_latex(s: str) -> str:
    r"""清洗 VL 模型输出的区域 LaTeX —— 只修「必炸」的伪影，不碰内容。

    实测（data/1）四类伪影会让 xelatex 当场编译失败：
    ① ``$$…$$`` 出现在 array 单元格里（display 嵌 display）→ 双刀改单刀，
       单元格本来就是数学模式；
    ② ``\text{…}`` 里模型随手打的 ``$``（配对是乱的：奇数个、断错位置）
       → 全部去掉；顺带把「裸数学命令段」（`\lim…`、`\{a_n\}`）包回 ``$…$``；
    ③ U+FFFD 替换字符（模型输出端编码损伤）→ 删；
    ④ unicode 数学符（``+∞``）→ 数学模式缺字形 → 换成 TeX 命令。

    ⚠️ 清洗**不保证**能编译（模型伪影无穷无尽），row_tex 里还有编译验证兜底。
    """
    s = fix_glyphs(s)
    s = s.replace("\ufffd", "")
    while "$$" in s:
        s = s.replace("$$", "$", 1)

    def _fix_text(m: re.Match) -> str:
        inner = m.group(1).replace("$", "")
        # 裸数学命令段（\lim\limits_{…}、\{a_n\}、\mathbb{R} …）包回 $…$
        inner = _RUN_RE.sub(
            lambda mm: "$%s$" % mm.group(0).rstrip(), inner)
        return r"\text{%s}" % inner

    s = _TEXT_SPAN.sub(_fix_text, s)
    for k, v in _UNICODE_MATH.items():
        s = s.replace(k, v)
    # ⑤ 的 OCR 文本里 \left/\right 经常跨 `\\` 断开（data/test1 实测：
    # `\left|a_n - a_{n-1} \\ \right|`），TeX 报 "Missing \right. inserted"。
    # 确定性路径不追求自动定界符大小，直接去掉两个命令、保留括号/竖线本身。
    # OCR 还会把 \\frac{C} 和分母 {p_1} 拆到 array 的两行（中间夹 `\\`）。
    s = re.sub(r"(\\[dt]?frac\{[^{}]*\})\s*\\\\\s*(?=\{)", r"\1", s)
    s = re.sub(r"\\(?:left|right)\s*\.", "", s)
    s = re.sub(r"\\(?:left|right)(?=[\s\\{}|()\[\].]|$)", "", s)
    # Chinese outside an existing text span needs a text font in math mode.
    def wrap_cjk(chunk: str) -> str:
        return re.sub(r"[\u4e00-\u9fff]+",
                      lambda match: r"\text{" + match.group(0) + "}", chunk)

    parts = []
    start = 0
    for match in _TEXT_SPAN.finditer(s):
        parts.append(wrap_cjk(s[start:match.start()]))
        parts.append(match.group(0))
        start = match.end()
    parts.append(wrap_cjk(s[start:]))
    return "".join(parts)


_MIN_DOC = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,mathdots,adjustbox}
\begin{document}
%s
\end{document}
"""


def _compile_ok(tectonic: str, text: str) -> bool:
    """单条区域用 tectonic 试编译（临时目录，~1.5s/条）。编译不了的宁可降级。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        tex = Path(td) / "r.tex"
        out = Path(td) / "out"
        out.mkdir()
        tex.write_text(_MIN_DOC % text, encoding="utf-8")
        try:
            p = subprocess.run([tectonic, "-X", "compile", str(tex),
                                "--outdir", str(out)],
                               capture_output=True, timeout=60)
        except Exception:
            return False
        output = (p.stdout or b"") + (p.stderr or b"")
        missing_glyph = b"Missing character" in output or b"could not represent character" in output
        return p.returncode == 0 and (out / "r.pdf").exists() and not missing_glyph


_TECTONIC: str | None = None


def _find_tectonic_cached() -> str | None:
    global _TECTONIC
    if _TECTONIC is None:
        for c in (os.environ.get("TECTONIC"),
                  str(Path.home() / "bin/tectonic"), "/tmp/tectonic",
                  shutil.which("tectonic") or ""):
            if c and Path(c).is_file() and os.access(c, os.X_OK):
                _TECTONIC = c
                break
    return _TECTONIC


def _esc_flat(text: str) -> str:
    r"""转义成正文文本，并把**空行压平**。

    ⚠️ 实测 2026-10-18：API 出来的区域文本带换行，降级成
    ``\begin{quote}\texttt{…}\end{quote}`` 后空行把 ``\texttt`` 的
    参数截断，TeX 报 "Paragraph ended before \text@command was complete"，
    整篇编译失败。TeX 里单个换行等于空格，所以把连续空行压成空格即可。
    """
    flat = re.sub(r"[ \t]*\n[ \t]*(?:\n[ \t]*)*", " ", text or "")
    return _esc_text(flat)


def row_tex(r: dict, verify: bool = False) -> str:
    """一行的 TeX 呈现。默认只清洗；逐条试编译很慢，整篇最后统一编译即可。

    为什么必须逐条编译验证而不是信清洗：模型伪影无穷无尽（$ 配对是乱的、
    \text{} 里混裸数学、unicode 符号……），修不胜修。验证过不了就降级成
    转义原码框——tier-1 是素材稿，**编译通过 + 内容不丢**比排版漂亮重要；
    tier-2 的 LLM 拿到的是 prompt 文本（原始 latex），不受降级影响。
    """
    if not r.get("is_latex"):
        return ocrmix_to_tex(r["text"])
    raw = r["text"]
    if not verify:
        return sanitize_region_latex(raw)
    tex = _find_tectonic_cached()
    if tex is None:                      # 没有编译器可验证，只能信清洗
        return sanitize_region_latex(raw)
    for cand in (raw, sanitize_region_latex(raw)):
        if _compile_ok(tex, cand):
            return cand
    # ⚠️ 不能用 \fbox{\texttt{…}}：转义后的原码是一个**不可断行**的整体，
    # 超长区域（实测 776 字符）直接把盒子宽度算爆（Dimension too large）。
    # quote 里当普通段落折行（\texttt 在空格处可断）。
    # ⚠️ 转义后的 latex 源码是一长串没有空格的 \textbackslash{}…，TeX 断不开，
    #    会溢出页面；套 adjustbox 整体缩到版心内（内容照旧完整保留）。
    # ⚠️ 不能用 adjustbox 环境包 quote：TeX 在竖排模式下会报
    #    "Something's wrong--perhaps a missing \item"。改用内联式
    #    \adjustbox{max width=\linewidth}{...} 包一段 \ttfamily 文本。
    return ("\n\\begin{center}\n"
            "\\adjustbox{max width=\\linewidth}{\\footnotesize\\ttfamily %s}\n"
            "\\end{center}\n" % _esc_flat(raw)
            + "\n% ⚠️ 该区域原码编译不过，已转义展示（tier-2 拿到的仍是原始 latex）")


# 板书里的结构前缀 → LaTeX 环境。素材稿先按它分好骨架，档2 再往里写内容。
_ENV_PATTERNS = (
    ("definition", ("定义", "Definition", "Def")),
    ("theorem", ("定理", "Theorem", "Thm")),
    ("lemma", ("引理", "Lemma", "Lem")),
    ("corollary", ("推论", "Corollary", "Cor")),
    ("proposition", ("命题", "性质", "Proposition", "Prop")),
    ("example", ("例题", "例", "Example", "eg", "e.g", "Ex")),
    ("remark", ("注记", "Remark", "注")),
)

# 抽取记号时忽略的结构性命令（它们说明排版，不说明数学对象）
_NOTATION_SKIP = frozenset("""
text textbf textit textrm mathbb mathbf mathrm mathsf mathit textstyle displaystyle
begin end left right big Big bigg Bigg quad qquad hspace vspace limits nolimits
frac dfrac tfrac cfrac sqrt array l c r hline cline label ref eqref item tag
""".split())


def _plain_text(block: dict) -> str:
    raw = str(block.get("text") or "")
    plain = re.sub(r"\\text\{([^{}]*)\}", r"\1", raw)
    plain = re.sub(r"\\[A-Za-z]+\*?", " ", plain)
    plain = re.sub(r"[{}\[\]$\\]", " ", plain)
    plain = re.sub(r"\s+", " ", plain).strip()
    # 板书常用「Lecture 8 / 第 8 讲 / ①②」打头，去掉再判结构
    plain = re.sub(r"^(?:Lecture|Lec|Lesson|第)\s*\d+\s*[讲章]?\s*", "", plain, flags=re.I)
    plain = re.sub(r"^[①②③④⑤⑥⑦⑧⑨⑩．.、\s]+", "", plain)
    return plain


def _detect_env(block: dict) -> tuple[str, str]:
    """从块文本开头认出「定义/定理/例…」以及括号里的名字。

    实测板书格式（data/1 的 20 个区域）：
        「Lecture 8 Prop Cauchy 列必为有界数列 证：…」→ proposition
        「Thm (Cauchy 准则) 数列…」                → theorem
        「eg ⑤ 设 a_n 为数列…」                    → example
        「对于级数…定义部分和 S_n…」                → 不是结构（"定义"是动词）
    所以只看**开头**（去掉 Lecture/编号之后），不做全文搜索——全文搜会把
    「定义部分和」这种动词用法误判成定义环境。
    """
    plain = _plain_text(block)
    for env, keys in _ENV_PATTERNS:
        for k in keys:
            m = re.match(r"^\s*" + re.escape(k) + r"\s*[（(：:]?\s*([^）)：:，,。.]{0,24})",
                         plain)
            if not m:
                continue
            name = m.group(1).strip(" （）()：:，,。.")
            name = re.sub(r"^[①②③④⑤⑥⑦⑧⑨⑩．.、\s]+", "", name)
            name = re.split(r"证[：:\s]|证明", name)[0].strip(" （）()：:，,。.")
            if re.fullmatch(r"[0-9.\s]*", name or ""):
                name = ""
            if k == "注" and name and name[0] not in "（(：: ":
                continue                      # 「注意」不是注记
            return env, name
    return "", ""


def collect_notation(sections: list[dict], top: int = 40) -> list[dict]:
    r"""从公式块里抽记号（``\lim``/``\sum``/``\varlimsup``…）并计数。

    给档2 当「全文记号一致」的参考，也给素材稿出一页记号表——
    实测同一份笔记里 ``\lim`` 和 ``\limsup`` 混用、``Cauchy`` 忽大忽小，
    根因是每节独立生成、模型看不到全局用过的记号。
    """
    seen: dict[str, dict] = {}
    for sec in sections:
        for b in sec.get("blocks") or []:
            if str(b.get("kind")) != "formula":
                continue
            for cmd in re.findall(r"\\([A-Za-z]{2,})", str(b.get("text") or "")):
                if cmd in _NOTATION_SKIP:
                    continue
                rec = seen.setdefault(cmd, {"cmd": cmd, "count": 0,
                                            "first_t": b.get("t"),
                                            "section": sec.get("id")})
                rec["count"] += 1
                if rec["first_t"] is None and b.get("t") is not None:
                    rec["first_t"] = b.get("t")
    out = sorted(seen.values(), key=lambda r: (-r["count"], r["cmd"]))
    return out[:top]


# ⚠️ 用 ASCII 括号：全角括号（U+FF08/FF09）在数学/等宽字体里也没有字形。
_CIRCLED = str.maketrans({c: "(%d)" % i
                          for i, c in enumerate("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳", 1)})

# ASR/OCR 偶尔混进韩文、日文假名等——这套字体渲染不了，PDF 里是空白方块。
_UNSUPPORTED = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f"
                          r"\u3040-\u30ff\u0400-\u04ff\uff08\uff09]")


def fix_glyphs(tex: str) -> str:
    """把字体里没有字形的圈号换成 ``（1）`` 这类可显示写法。

    实测：``lmroman10`` 不含 U+2460（①②③…），PDF 里会渲染成方框（用户截图里
    的 ``￿``）——板书 OCR 极常用圈号编号，不换就是一片方框。
    """
    # JSON strings can decode TeX \\beta and \\frac as control escapes.
    t = (tex or "").replace(chr(8), r"\b").replace(chr(12), r"\f")
    t = t.replace(chr(11), r"\v").translate(_CIRCLED)
    for start, alphabet in ((0x24B6, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                            (0x24D0, "abcdefghijklmnopqrstuvwxyz")):
        for offset, letter in enumerate(alphabet):
            t = t.replace(chr(start + offset), "(" + letter + ")")
    t = t.translate(str.maketrans({
        "⎛": "(", "⎜": "|", "⎝": "(", "⎞": ")",
        "⎟": "|", "⎠": ")", "⎡": "[", "⎢": "|",
        "⎣": "[", "⎤": "]", "⎥": "|", "⎦": "]",
    }))
    t = t.translate(str.maketrans({"（": "(", "）": ")", "；": ";", "採": "采", "☆": r"\ensuremath{\star}", "ℓ": r"\ensuremath{\ell}", "Ṽ": r"\ensuremath{\tilde{V}}", "𝕂": r"\ensuremath{\mathbb{K}}", "↦": r"\ensuremath{\mapsto}", "⊙": r"\ensuremath{\odot}", "∠": r"\ensuremath{\angle}", "⊖": r"\ensuremath{\ominus}", "⇐": r"\ensuremath{\Leftarrow}", "⇑": r"\ensuremath{\Uparrow}", "嘅": "[U+5605]", "㑇": "[U+3447]"}))
    for glyph, value in zip("ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ",
                            ("I", "II", "III", "IV", "V", "VI",
                             "VII", "VIII", "IX", "X", "XI", "XII")):
        t = t.replace(glyph, value)
    for glyph, command in _UNICODE_MATH.items():
        t = t.replace(glyph, r"\ensuremath{" + command.strip() + "}")
    for glyph, value in zip("₀₁₂₃₄₅₆₇₈₉ₙₖᵢₘ₊₋ₐₑₕⱼₗₒₚᵣₛₜᵤᵥₓ₌₍₎", "0123456789nkim+-aehjloprstuvx=()"):
        t = t.replace(glyph, r"\ensuremath{{}_{" + value + "}}")
    for glyph, value in zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺⁼ⁿⁱᵀˢᵐ", "0123456789-+=niTsm"):
        t = t.replace(glyph, r"\ensuremath{{}^{" + value + "}}")
    return _UNSUPPORTED.sub("", t)


_LATEX_HINT = re.compile(r"\\(text|begin|frac|dfrac|sum|prod|int|lim|infty|"
                         r"varepsilon|mathbb|left|right|le|ge|to|cdot|quad)\b|\\[\[\]]")


def looks_like_latex(text: str) -> bool:
    """混排块里其实是一整段 LaTeX（互证有时把公式行判成 text）。

    实测（data/1 的 B001L001）：块被标成 text，但内容全是
    ``\\text{…}``/``$…$``。走 text 分支会被当普通文本转义，既超宽又难看；
    认出来就按公式处理（走 row_tex + 收宽 + 结构环境）。
    """
    return len(_LATEX_HINT.findall(str(text or ""))) >= 2


def is_inline_mixed(text: str) -> bool:
    r"""03 board 任务的行：中文正文 + 行内 ``$…$``（2026-10-28 起的默认格式）。

    它也会被 :func:`looks_like_latex` 认成「整段 LaTeX」（``$`` 多于 2 个），
    但走公式分支会**剥掉全部 $ 再整行塞进行间数学**——数学模式里的汉字直接
    排不出来（实测「定义（Cauchy列）对于数列 $\{a_n\}$，若 …」只剩
    「Cauchy {a_n} ∀ε…」）。判据：``$`` 成对、不含旧格式的 ``\text{`` /
    行间定界符，且**数学之外**还有汉字。
    """
    t = str(text or "")
    if "\\text{" in t or "$$" in t or "\\[" in t or t.count("$") % 2 or "$" not in t:
        return False
    outside = re.sub(r"\$[^$]*\$", "", t)
    return bool(re.search(r"[\u4e00-\u9fff]", outside))


_PUNCT = "，。；：、！？,;:!?）)】」"

# 一条 \text{…} 里塞多少字就该折行（中文 40 字 ≈ 版心半行）
TEXT_RUN_LIMIT = 40


def _split_at_punct(body: str, limit: int = TEXT_RUN_LIMIT) -> list[str]:
    """按标点把一段中文切成若干块，每块尽量 ≤ limit 字（标点留在块尾）。"""
    chunks: list[str] = []
    cur = ""
    for ch in body:
        cur += ch
        if len(cur) >= limit and ch in _PUNCT:
            chunks.append(cur)
            cur = ""
    if cur.strip():
        chunks.append(cur)
    return chunks or [body]


_TEXT_RUN_RE = re.compile(r"\\text\{([^{}]*)\}")


# 单行超过这么多「可见字符」就断。11pt ctexart + 2.5cm 边距 ≈ 40 个汉字一行，
# 取 38 留点余量：断了之后基本就是正常字号，不必再靠 adjustbox 缩。
ROW_LIMIT = 38


def split_long_rows(tex: str, limit: int = ROW_LIMIT) -> str:
    r"""把超长的**整行**在安全边界断开（插入 ``\\``）。

    为什么不能只拆 ``\text{长段}``：实测 ``eg ⑤ 设{a_n}为数列，若∃C>0…``
    这一行是由**几十个短组**拼起来的（``\text{…}`` 夹 ``$…$``），每个组都
    很短、凑一起才超宽。安全边界 = 花括号深度 0、不在行内数学里、且刚闭合
    一个组/遇到空白或标点——在这些位置断行不会切坏任何命令或数学式。
    """
    out: list[str] = []
    depth = 0
    in_math = False
    left_depth = 0          # \left...\right 之间不能断，否则 TeX 报 Missing \right
    row_len = 0
    i, n = 0, len(tex or "")
    while i < n:
        ch = tex[i]
        if ch == "\\":
            m = re.match(r"\\[A-Za-z]+\*?|\\.", tex[i:])
            tok = m.group(0) if m else ch
            out.append(tok)
            if tok == "\\\\":
                row_len = 0
            elif tok.startswith("\\left"):
                left_depth += 1
            elif tok.startswith("\\right"):
                left_depth = max(0, left_depth - 1)
            i += len(tok)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "$" and depth == 0:
            # ⚠️ 只在花括号外层数 $：`\text{…$…}` 里的 $ 是文本，算进去会让
            #    in_math 错位，把断行插进行内公式（实测出现过 |a_m \ - a|）。
            in_math = not in_math
        out.append(ch)
        i += 1
        if not ch.isspace():
            row_len += 1
        # 只在**安全断点**断：刚闭合一个 \text{} 组，或标点处。
        # 单纯的空格也会切进数学式（实测把 |a_m - a_{m-1}| 拆成两行），所以不算；
        # 另外断点后面不能紧跟运算符/右括号。
        if depth == 0 and not in_math and left_depth == 0 and (ch == "}" or ch in _PUNCT):
            _nxt = tex[i:].lstrip()[:1]
            # 后面紧跟组/可选项时不要断：`\frac{C}{p_1}` 的 `}` 与 `{` 之间
            # 插 `\\` 会把命令和它的第二个参数拆到两行（data/test1 实测）。
            if _nxt and _nxt in "+-=<>|)}[{":
                continue
            # 环境结尾（\end{array} 等）后不能断：后面紧跟 \\ 会报 "There's no line here to end"
            if row_len >= limit and not re.search(
                    r"\\end\{[A-Za-z*]+\}\s*$", "".join(out)):
                out.append(" \\\\\n")
                row_len = 0
    return "".join(out)


def split_long_text_runs(tex: str, limit: int = TEXT_RUN_LIMIT) -> str:
    r"""把 ``\text{很长一段}`` 拆成多个 ``\text{…}`` 并用 ``\\`` 断行。

    为什么要在**源码层**拆，而不是靠 adjustbox 缩：缩只能把整块等比缩小，
    实测 ``eg ⑤ 设{a_n}为数列，若∃C>0…`` 那条要缩到 ~60% 才进版心，字小得
    看不清。按标点断成几行后，每行都接近正常字号，只有实在断不开的
    （数学符号串、转义源码）才交给 adjustbox 兜底。
    """
    def _fix(m: re.Match) -> str:
        body = m.group(1)
        if len(body) <= limit:
            return m.group(0)
        chunks = _split_at_punct(body, limit)
        if len(chunks) <= 1:
            return m.group(0)
        return "\\\\".join("\\text{%s}" % c for c in chunks)

    return _TEXT_RUN_RE.sub(_fix, tex or "")


def fit_width(tex: str) -> str:
    r"""把过宽的行间公式收进版心。

    实测（data/1）：板书的 ``array`` 常有**一整行几百字符**的排法，TeX 无处
    断行 → 直接溢出右侧页面（用户报了两处：``eg ⑤ 设{a_n}为数列…`` 与
    ``实数系的完备性刻画：①上确界原理…``）。

    做法：把每个行间公式（``\[...\]`` / ``$$...$$``）换成
    ``\adjustbox{max width=\linewidth}`` 包起来——**只缩不放**，窄公式完全
    不动，宽公式等比缩到版心。带编号的 ``equation``/``align`` 环境不动
    （编号与盒子会打架）；``align*`` 先转 ``aligned`` 再进盒子。
    """
    def _box(body: str) -> str:
        body = body.strip()
        body = re.sub(r"(?:\\\\\s*)+$", "", body)
        # ⚠️ 裸 `\\`（换行）在 $...$ 顶层会报 "There's no line here to end"，
        #    必须待在 array/matrix 之类的环境里。OCR 有些区域的多行体在清洗时
        #    丢了 array 外壳，这里补一层。
        if "\\\\" in body and not body.lstrip().startswith("\\begin{"):
            body = "\\begin{array}{l}\n%s\n\\end{array}" % body
        return ("\n\\begin{center}\n\\adjustbox{max width=\\linewidth}"
                "{$\\displaystyle\n%s\n$}\n\\end{center}\n" % body)

    def _bracket(m):
        body = m.group(1)
        if "$$" in body or "\\[" in body or "$" in body or r"\tag" in body:
            # 嵌套定界符、或体内本来就有行内数学（散文夹公式）——再包一层
            # $\displaystyle…$ 会变成嵌套 $，实测报 "Missing $ inserted"。
            return m.group(0)
        return _box(body)

    def _dollar(m):
        body = m.group(1)
        if "\\[" in body or "$$" in body or "$" in body or r"\tag" in body:
            return m.group(0)
        return _box(body)

    out = re.sub(r"(?<!\\)\\\[(.*?)\\\]", _bracket, tex, flags=re.S)
    out = re.sub(r"\$\$(.*?)\$\$", _dollar, out, flags=re.S)
    return out


def _verified_ocrmix(text: str, verify: bool) -> str:
    rendered = fix_glyphs(ocrmix_to_tex(text))
    engine = _find_tectonic_cached() if verify else None
    if engine and "\\" in text and not _compile_ok(engine, rendered):
        return (r"\begin{quote}\small\ttfamily "
                + fix_glyphs(_esc_flat(text)) + r"\end{quote}")
    return rendered


def _fuse_block_tex(b: dict, asr_mode: str = "quote",
                    verify_formulas: bool = False) -> str:
    """Render one block from ⑤'s ``fuse.json``.

    ``fuse.json`` already contains corrected text and code-assembled timestamps;
    档1 must not go back to boards.json / board_ocr / asr.json for the same
    content.  Formulas stay raw LaTeX; speech is escaped prose.
    """
    if b.get("reference_only"):
        return ""
    hints = list((b.get("teaching") or {}).values())
    if hints and b.get("kind") not in ("speech", "figure"):
        labels = {"emphasis_candidate": "板书与口头强调（待核）",
                  "supplement": "补充板书", "spelling": "术语写法",
                  "question": "课堂提问", "derivation": "补充推导"}
        roles = {h.get("role") for h in hints}
        label = labels.get(next(iter(roles))) if len(roles) == 1 else None
        if all(h.get("writing") == "present_at_start" and
               h.get("role") == "unverified" for h in hints):
            label = "画面起始已有，归属待核"
        if label:
            plain = dict(b)
            plain.pop("teaching")
            body = _fuse_block_tex(plain, asr_mode, verify_formulas)
            return (r"\par\noindent\textbf{" + label + r"}\par " + body) if body else ""
    kind = str(b.get("kind") or "text")
    text = str(b.get("text") or "").strip()
    if not text:
        return ""
    if verify_formulas and re.search(r"\\(?:begin|end)\{", text) and check_tex(text):
        return (r"\begin{quote}\small\ttfamily "
                + fix_glyphs(_esc_flat(text)) + r"\end{quote}")
    if kind == "text" and is_inline_mixed(text):
        rendered = _verified_ocrmix(text, verify_formulas)
        env, name = _detect_env(b)
        if env:
            head = "\\begin{%s}" % env + ("[%s]" % _esc_text(name) if name else "")
            return "%s\n%s\n\\end{%s}" % (head, rendered, env)
        return rendered
    # 互证偶尔把整段 LaTeX 判成 text —— 按内容纠正，否则会走转义分支又超宽
    if kind == "text" and looks_like_latex(text):
        kind = "formula"
    if kind == "title":
        return r"\subsection*{%s}" % ocrmix_to_tex(text)
    if kind == "formula":
        # fuse.json 的 formula 是 OCR 的裸 LaTeX（通常没有 $…$ / \[…\]）。
        # row_tex 把它当完整片段；裸公式进正文会触发裸 _ / ^，所以这里补数学定界符。
        # ⚠️ 只有**行内** `$…$` 不算「完整」：那种块原样输出后既不是行间公式
        #    （进不了 fit_width 的收宽），又会因为一整行太长溢出页面
        #    （实测 data/1 的 B001L001：内容全是 `$\lim…$` + `\text{…}`）。
        complete = any(x in text for x in (r"\[", "$$")) or bool(re.search(
            r"\\begin\{(equation|align|gather|multline|displaymath)\*?\}", text))
        if complete:
            body = text
        else:
            # 裸公式里可能已经带行内定界符：OCR 常见 `\(...\)`，旧档1 也见过
            # `$...$`。它们嵌进 `\[...\]` 后会触发 “Bad math environment
            # delimiter”（data/test1 实测 24 个公式块里 14 个带 `\(`）。
            # 既然外层已经是行间数学，内层定界符只留内容、不保留符号。
            inner = text.replace(r"\(", "").replace(r"\)", "")
            inner = re.sub(r"(?<!\\)\$", "", inner)
            body = "\\[\n%s\n\\]" % inner
        rendered = row_tex({"text": body, "is_latex": True,
                            "id": b.get("src") or "fuse"},
                           verify=verify_formulas)
        # 素材稿先摆好骨架：板书自己写了「定义/定理/例…」的，用对应环境包起来，
        # 档2 一眼能看出这块是什么，不必靠它从公式里猜。
        env, name = _detect_env(b)
        rendered = fit_width(
            split_long_rows(split_long_text_runs(fix_glyphs(rendered))))
        engine = _find_tectonic_cached() if verify_formulas else None
        if engine and not _compile_ok(engine, rendered):
            return (r"\begin{quote}\small\ttfamily "
                    + fix_glyphs(_esc_flat(text)) + r"\end{quote}")
        if env and rendered and "\\begin{quote}" not in rendered:
            # ⚠️ 环境名进的是【正文】的可选参数，`a_n` 这种下划线会触发
            #    "Missing $ inserted"（实测 notes.tex:250）。必须转义。
            head = "\\begin{%s}" % env + ("[%s]" % _esc_text(name) if name else "")
            return "%s\n%s\n\\end{%s}" % (head, rendered, env)
        return rendered
    if kind == "speech":
        if asr_mode == "comment":
            return "\n".join("% " + line for line in text.splitlines())
        inner = fix_glyphs(_esc_flat(text))
        _st = b.get("t")
        if isinstance(_st, (int, float)):
            inner = r"\tsmarkcopy{%s}{%s}" % (fmt_clock(_st), inner)
        return r"\begin{quote}\small %s\end{quote}" % inner
    if kind == "example":
        return r"\paragraph{例}\quad %s" % ocrmix_to_tex(text)
    if kind == "figure":
        # ⑥ assemble 把 04 的裁片按时间戳插进 fuse.json，块上带 image（相对
        # 工作目录）。档1 只负责排版：居中 + 限宽高 + 图注；路径相对 .tex，
        # tectonic 在**工作目录**里编译，所以 pictures/xxx.png 能直接找到。
        img = str(b.get("image") or "").strip()
        if not img:
            return r"\textit{[图] %s}" % ocrmix_to_tex(text)
        cap = ocrmix_to_tex(text) if text else ""
        _ft = b.get("t")
        if isinstance(_ft, (int, float)):
            cap = r"\tsmarkcopy{%s}{%s}" % (fmt_clock(_ft), cap or "图")
        out = [r"\begin{center}",
               r"\includegraphics[width=.78\linewidth,height=.42\textheight,"
               r"keepaspectratio]{%s}" % img]
        if cap:
            out += [r"\\[2pt]{\small %s}" % cap]
        out.append(r"\end{center}")
        return "\n".join(out)
    return _verified_ocrmix(text, verify_formulas)


# ═══════════════════════════════════════════════════════════════════════════
# 可点击的时间戳（07 JSON→TeX 的「用户友好」部分）
# ═══════════════════════════════════════════════════════════════════════════
# 点击水印不是超链接跳页，而是展开一个隐藏层（OCG）。ocgx2 在 XeTeX/tectonic
# 下可用（实测 2026-10-20），Acrobat / PDF-XChange / 多数浏览器 PDF 阅读器
# 都支持 SetOCGState；不支持时仍能看见蓝色时间标签，只是点不开。
TS_MACROS = r"""\usepackage{hyperref}
\usepackage{ocgx2}
\usepackage{zref-savepos}
\usepackage{eso-pic}
\hypersetup{hidelinks}
\newcounter{tsstamp}
\makeatletter
% 时间标签：行内只排一个小色块；点开后的说明框在 shipout 时画到**页面最上层**
% （eso-pic 前景层，位置由 zref-savepos 记下，需两遍编译，tectonic 自动重跑）。
% 旧写法把 .78\linewidth 的 parbox 直接排在行内：OCG 只管显隐、不管排版，
% 隐藏时也照占位置 —— 每个标签独占一行，「时间锚点」竖排出半页空白
% （data/1 旧稿 8 页里 3 页是这个）；排在行内的浮层又会被后文压住。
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
"""


def fmt_clock(seconds: float | int | None) -> str:
    """秒 → 人看的时钟串。>=1h 用 h:mm:ss，否则 mm:ss。"""
    if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
        return "?"
    total = int(round(float(seconds)))
    h, rem = divmod(max(0, total), 3600)
    m, sec = divmod(rem, 60)
    return "%d:%02d:%02d" % (h, m, sec) if h else "%02d:%02d" % (m, sec)


def fmt_span(t0: float | int | None, t1: float | int | None) -> str:
    a = fmt_clock(t0)
    b = fmt_clock(t1)
    return a if a == b or b == "?" else "%s--%s" % (a, b)


def tstamp(label: str, detail: str) -> str:
    r"""一个可点击的时间标签；点开后展开 detail（已转义）。

    ⚠️ 结尾补 ``\allowbreak``：一长串时间标签连着排时 TeX 找不到断点，
    会整行溢出（实测 data/1 的 20 处 Overfull 全出在「时间锚点：」这一行）。
    detail 里可能带板书原文（①②③），必须先过 fix_glyphs 换掉缺字形。
    """
    return r"\tstamp{%s}{%s}\allowbreak" % (label, fix_glyphs(_esc_text(detail)))


def section_time_line(sec: dict) -> str:
    """节标题下的时间条：点一下展开本节时间轴与统计。"""
    t0, t1 = sec.get("t_start"), sec.get("t_end")
    if not isinstance(t0, (int, float)):
        return ""
    blocks = [b for b in (sec.get("blocks") or []) if isinstance(b, dict)]
    n_fig = sum(1 for b in blocks if str(b.get("kind")) == "figure")
    detail = ("本节 %s · %d 个互证块 · %d 张图 · 时间来自 ASR/板级证据"
              % (fmt_span(t0, t1), len(blocks), n_fig))
    # hypertarget：句级时间戳（\tsmark）跳到这一行，任何阅读器都支持
    # 外面套一层组：\small 不能漏到后面的正文里
    return (r"\hypertarget{tsline-%s}{}{\noindent\small\color{gray}时间 %s\par}"
            % (sec.get("id"), tstamp(fmt_span(t0, t1), detail)))


def block_anchor_line(sec: dict, limit: int = 24) -> str:
    """节末的「时间锚点」：每条证据一个点击标签，展开精确秒数+来源+质量。"""
    items: list[tuple[float, str]] = []
    seen: set[str] = set()
    for b in (sec.get("blocks") or []):
        if not isinstance(b, dict):
            continue
        t = b.get("t")
        if not isinstance(t, (int, float)):
            continue
        # 同一秒的证据（板书行与它配上的讲话）只出一个标签，不然一排重复的 10:38
        if fmt_clock(t) in seen:
            continue
        seen.add(fmt_clock(t))
        span = b.get("t_span") or [t, t]
        src = str(b.get("src") or ",".join(b.get("sources") or []) or "?")
        kind = str(b.get("kind") or "?")
        quality = str(b.get("time_quality") or "unknown")
        snippet = _plain_text(b)[:16]
        detail = "%s · %s · %s · %s" % (fmt_span(span[0], span[1]),
                                        kind, quality, src)
        if snippet:
            detail += " · " + snippet
        items.append((float(t), tstamp(fmt_clock(t), detail)))
        if len(items) >= limit:
            break
    if not items:
        return ""
    # 按时间排：块序是「板书行在前、讲话在后」，原样排出来是 07:04 09:05 05:07…
    return (r"\par\smallskip\noindent{\footnotesize\color{gray}时间锚点：}"
            + "".join(x for _, x in sorted(items, key=lambda p: p[0])))

def build_document_fuse(fuse: dict, title: str, asr_mode: str = "quote",
                        provenance: str | None = None,
                        verify_formulas: bool = False) -> str:
    """档1 的互证成品版：只吃 ``fuse.json``，按节/块顺序出素材稿。"""
    meta = fuse.get("meta") or {}
    sections = fuse.get("sections") or []
    L: list[str] = []
    L.append(r"\documentclass[11pt]{ctexart}")
    L.append(r"\usepackage{amsmath,amssymb,amsthm}")
    L.append(r"\setcounter{MaxMatrixCols}{32}")
    L.append(r"\usepackage{graphicx}")
    L.append(r"\usepackage{adjustbox}")
    L.append(r"\setlength{\emergencystretch}{3em}")
    L.append(r"\sloppy")
    L.append(r"\usepackage{geometry}")
    L.append(r"\geometry{margin=2.5cm}")
    L.append(r"\usepackage{xcolor}")
    L.append(TS_MACROS)
    L.append(r"\usepackage{fancyhdr}")
    L.append(r"\pagestyle{fancy}")
    L.append(r"\fancyhf{}")
    L.append(r"\renewcommand{\headrulewidth}{0pt}")
    prov = provenance or provenance_line()
    L.append(r"\fancyfoot[C]{\tiny\color{gray} %s | source=fuse.json}"
             % _esc_text(prov))
    L.append(r"\newtheorem{definition}{定义}[section]")
    L.append(r"\newtheorem{theorem}{定理}[section]")
    L.append(r"\newtheorem{lemma}{引理}[section]")
    L.append(r"\newtheorem{corollary}{推论}[section]")
    L.append(r"\newtheorem{proposition}{命题}[section]")
    L.append(r"\newtheorem{example}{例}[section]")
    L.append(r"\newtheorem{remark}{注}[section]")
    L.append(r"\title{%s}" % _esc_text(title))
    L.append(r"\author{档 1 素材稿（来自互证成品）}")
    L.append(r"\date{}")
    L.append(r"\begin{document}")
    L.append(r"\maketitle")
    L.append(r"\noindent\colorbox{yellow!25}{\parbox{\dimexpr\linewidth-2\fboxsep}{")
    L.append(r"\small\textbf{这是档 1 素材稿，输入是互证的 \texttt{fuse.json}。} "
             r"不再读 \texttt{boards.json} / \texttt{board\_ocr/} / \texttt{asr.json}；"
             r"每节按互证时间轴排列，讲解已过词库，公式保持 OCR 原文。}}")
    L.append("")
    L.append(r"\noindent\small 视频：%s\quad 时长：%.0fs\quad 节数：%d"
             % (_esc_text(str(meta.get("video") or "?")),
                float(meta.get("duration") or 0.0), len(sections)))
    L.append("")
    for sec in sections:
        sid = sec.get("id", "?")
        st = sec.get("t_start")
        en = sec.get("t_end")
        t0 = float(st) if isinstance(st, (int, float)) else 0.0
        t1 = float(en) if isinstance(en, (int, float)) else t0
        L.append(r"\section*{%s.\quad %s\quad\small\normalfont t=%.0f--%.0fs}"
                 % (_esc_text(str(sid)), ocrmix_to_tex(fix_glyphs(str(sec.get("title") or ""))),
                    t0, t1))
        L.append(r"\hypertarget{tsline-%s}{}" % sid)
        blocks = sec.get("blocks") or []
        if not blocks:
            L.append(r"\textit{\small\color{gray}（本节无互证块）}")
            L.append("")
            continue
        for b in blocks:
            if not isinstance(b, dict):
                continue
            body = _fuse_block_tex(b, asr_mode=asr_mode,
                                   verify_formulas=verify_formulas)
            if not body:
                continue
            src = b.get("src") or ",".join(b.get("sources") or [])
            q = b.get("time_quality") or "unknown"
            bt = b.get("t")
            stamp = "?" if bt is None else "%.1f" % float(bt)
            L.append("%% src=%s t=%s quality=%s" % (src, stamp, q))
            if (isinstance(bt, (int, float))
                    and str(b.get("kind") or "") in ("text", "speech")
                    and not body.lstrip().startswith(("\\", "%"))):
                body = r"\tsmarkcopy{%s}{%s}" % (fmt_clock(bt), body)
            L.append(body)
            L.append("")
    # 记号速查：同一份笔记里记号混用（lim / limsup、Cauchy 大小写）是
    # 「每节独立生成、看不到全局」造成的，素材稿先把它列出来供核对。
    _notation = collect_notation(sections)
    if _notation:
        L.append(r"\section*{记号速查（自动统计）}")
        L.append(r"\begin{quote}\small 本讲板书里出现过的 LaTeX 记号及次数，用于核对全文是否一致。\end{quote}")
        L.append(r"\begin{center}\small\begin{tabular}{llr}")
        for _r in _notation:
            # ⚠️ 不能写 \texttt{\infty}：反斜杠会在正文里执行命令，
            #    XeTeX 报 "Missing $ inserted"。转义成字面量。
            L.append(r"\texttt{\textbackslash{}%s} & 第 %s 节首次出现 & %d \\"
                     % (_r["cmd"], _r.get("section"), _r["count"]))
        L.append(r"\end{tabular}\end{center}")
        L.append("")
    L.append(r"\end{document}")
    return "\n".join(L) + "\n"


def _tier1_block_from_row(r: dict) -> dict:
    return {
        "kind": "formula" if r.get("is_latex") else "text",
        "text": r.get("text", ""),
        "src": "ocr:%s:%s" % (r.get("board", ""), r.get("region") or r.get("id", "")),
        "t": r.get("t_first"),
        "time_quality": "board_level",
    }


def tier1_from_segments(segments: list[dict], by_board: dict[str, list[dict]],
                        asr_segments: list[dict], meta: dict) -> dict:
    """旧板级路径也产同一份 tier1.json，保证档2 永远只接档1。"""
    sections: list[dict] = []
    for seg in segments:
        blocks: list[dict] = []
        for bm in seg["boards"]:
            for r in by_board.get(bm["image"], []):
                blocks.append(_tier1_block_from_row(r))
        for i, s in enumerate(asr_segments):
            if seg["t0"] <= s["start"] < seg["t1"]:
                blocks.append({
                    "kind": "speech", "text": s.get("text", ""),
                    "src": "asr:%d" % i, "t": s.get("start"),
                    "t_span": [s.get("start"), s.get("end")],
                    "time_quality": "unit",
                })
        blocks.sort(key=lambda b: (b.get("t") is None, b.get("t") or 0.0))
        sections.append({
            "id": seg["label"], "title": "片段 %d" % seg["label"],
            "t_start": seg["t0"], "t_end": seg["t1"],
            "boards": [bm["image"] for bm in seg["boards"]],
            "blocks": blocks,
        })
    return enrich_tier1(sections, meta)


_TITLE_OK = re.compile(r"[\w\u4e00-\u9fff\s（）()、，,．.：:·\-—!？?！]")


_TITLE_BAD = re.compile(r"[#!><=|^~\\\[\]{}]")


def _fallback_title(sec: dict, idx: int) -> str:
    """标题不可信时，退化成该节第一条板书/讲稿的前 18 字。"""
    for b in sec.get("blocks") or []:
        if str(b.get("kind")) not in ("formula", "text"):
            continue
        plain = _plain_text(b)
        plain = "".join(ch for ch in plain if _TITLE_OK.match(ch)).strip()
        plain = re.sub(r"\s+", " ", plain)
        if len(plain) >= 4:
            return plain[:18]
    return "第 %s 节" % idx


def clean_title(raw: str, idx: int, sec: dict | None = None) -> str:
    """清洗节标题——OCR 出来的标题常混进乱码（实测 ``Cauchy准则21,#3B2!>E#<D``）。"""
    s = str(raw or "")
    # 带 LaTeX 特殊符号（#!><=|^~{}）或乱码过重的标题直接判不可信：
    # 实测「Cauchy准则21,#3B2!>E#<D(2.5?<+下极限)」清洗后仍是垃圾。
    if _TITLE_BAD.search(s):
        return _fallback_title(sec or {}, idx)
    s = "".join(ch for ch in s if _TITLE_OK.match(ch))
    s = re.sub(r"\s+", " ", s).strip(" ,，.。:：·-—")
    if len(s) < 3:
        return _fallback_title(sec or {}, idx)
    return s


def enrich_tier1(sections: list[dict], meta: dict) -> dict:
    """给 tier1.json 补上「全局视野」——档2 每节独立生成，最缺的就是这个。

    补四样：
    - 每节的 ``prev_title`` / ``next_title`` / ``gap_before``（相邻节与时间缝）
    - 公式块的 ``env`` / ``env_name``（定义/定理/例…，从板书前缀认出）
    - ``meta.outline``：全课节表（档2 写每节时注入 prompt）
    - ``meta.notation``：全文记号表（防 ``lim``/``limsup`` 混用）
    """
    out: list[dict] = []
    for i, sec in enumerate(sections):
        sec = dict(sec)
        sec["title"] = clean_title(sec.get("title"), sec.get("id") or i + 1, sec)
        prev_s = sections[i - 1] if i > 0 else None
        next_s = sections[i + 1] if i + 1 < len(sections) else None
        sec["prev_title"] = (prev_s or {}).get("title")
        sec["next_title"] = (next_s or {}).get("title")
        gap = None
        if prev_s and isinstance(sec.get("t_start"), (int, float)) \
                and isinstance(prev_s.get("t_end"), (int, float)):
            gap = round(float(sec["t_start"]) - float(prev_s["t_end"]), 1)
        sec["gap_before"] = gap
        blocks = []
        for b in sec.get("blocks") or []:
            if not isinstance(b, dict):
                continue
            b = dict(b)
            if str(b.get("kind")) == "formula":
                env, name = _detect_env(b)
                if env:
                    b["env"] = env
                    b["env_name"] = name
            blocks.append(b)
        sec["blocks"] = blocks
        out.append(sec)

    outline = [{"id": s.get("id"), "title": s.get("title"),
                "t_start": s.get("t_start"), "t_end": s.get("t_end"),
                "n_formula": sum(1 for b in s.get("blocks") or []
                                 if str(b.get("kind")) in ("formula", "example")),
                "n_speech": sum(1 for b in s.get("blocks") or []
                                if str(b.get("kind")) == "speech")} for s in out]
    meta = dict(meta)
    meta["outline"] = outline
    meta["notation"] = collect_notation(out)
    return {"schema_version": 2, "meta": meta, "sections": out}


def write_tier1(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def build_document_boards(segments: list[dict], asr: list[dict], meta: dict,
                          asr_mode: str = "quote",
                          provenance: str | None = None,
                          by_board: dict | None = None,
                          verify_formulas: bool = False) -> str:
    by_board = by_board or {}
    L: list[str] = []
    L.append(r"\documentclass[11pt]{ctexart}")
    L.append(r"\usepackage{amsmath,amssymb,amsthm}")
    L.append(r"\setcounter{MaxMatrixCols}{32}")
    L.append(r"\usepackage{graphicx}")
    L.append(r"\usepackage{adjustbox}")
    L.append(r"\setlength{\emergencystretch}{3em}")
    L.append(r"\sloppy")
    L.append(r"\usepackage{graphicx}")
    L.append(r"\usepackage{adjustbox}")
    L.append(r"\setlength{\emergencystretch}{3em}")
    L.append(r"\sloppy")
    L.append(r"\usepackage{geometry}")
    L.append(r"\geometry{margin=2.5cm}")
    L.append(r"\usepackage{xcolor}")
    L.append(TS_MACROS)
    L.append(r"\usepackage{fancyhdr}")
    L.append(r"\pagestyle{fancy}")
    L.append(r"\fancyhf{}")
    L.append(r"\renewcommand{\headrulewidth}{0pt}")
    L.append(r"\fancyfoot[C]{\tiny\color{gray} %s}"
             % _esc_text(provenance or provenance_line()))
    L.append(r"\newtheorem{definition}{定义}[section]")
    L.append(r"\newtheorem{theorem}{定理}[section]")
    L.append(r"\newtheorem{lemma}{引理}[section]")
    L.append(r"\newtheorem{corollary}{推论}[section]")
    L.append(r"\newtheorem{proposition}{命题}[section]")
    L.append(r"\newtheorem{example}{例}[section]")
    L.append(r"\newtheorem{remark}{注}[section]")
    L.append(r"\title{%s}" % _esc_text(meta["title"]))
    L.append(r"\author{档 1 素材稿（板级，未整理）}")
    L.append(r"\date{}")
    L.append(r"\begin{document}")
    L.append(r"\maketitle")
    L.append(r"\noindent\colorbox{yellow!25}{\parbox{\dimexpr\linewidth-2\fboxsep}{")
    L.append(r"\small\textbf{这是档 1 素材稿，不是能通读的笔记。} 每块板按"
             r"「屏幕片段 $\to$ 板（t\_done）$\to$ 区域 (y,x)」排序，讲解是该"
             r"时段 ASR 原文。层级判断、公式整理、口语删减需要档 2 或人工。}}")
    L.append("")
    for seg in segments:
        t0, t1 = seg["t0"], seg["t1"]
        L.append(r"\section*{片段 %d\quad\small\normalfont t=%.0f--%.0fs}"
                 % (seg["label"], t0, t1))
        for bm in seg["boards"]:
            rows = by_board.get(bm["image"], [])
            dur = ((bm["t_done"] or 0) - (bm["t_start"] or 0))
            L.append(r"\subsection*{%s\quad\small\normalfont 写完于 %.0fs\ "
                     r"（历时 %.0fs，%d 个区域）}"
                     % (_esc_text(bm["image"]), bm["t_done"] or 0, dur,
                        bm.get("n_regions", len(rows))))
            if not rows:
                L.append(r"\textit{\small\color{gray}（本板无识别区域）}")
                L.append("")
                continue
            L.append(r"\begin{itemize}")
            for r in rows:
                mark = (r"\,\textcolor{orange}{\scriptsize$\triangleleft$}"
                        if r.get("needs_review") else "")
                L.append(r"  \item \texttt{\scriptsize %s}\quad %s%s"
                         % (r.get("region") or r["id"],
                            row_tex(r, verify=verify_formulas), mark))
            L.append(r"\end{itemize}")
        segs_asr = [s for s in asr if t0 <= s["start"] < t1]
        txt = "".join(s["text"] for s in segs_asr)
        if asr_mode == "quote" and txt:
            L.append(r"\begin{quote}\small")
            for k, sg in enumerate(segs_asr):
                head = r"\textbf{【讲解】}" if k == 0 else r"\hspace*{1.2em}"
                L.append(r"%s\textcolor{gray}{\scriptsize %.0f--%.0fs}\quad %s"
                         % (head, sg["start"], sg["end"], _esc_text(sg["text"])))
                L.append("")
            L.append(r"\end{quote}")
        elif asr_mode == "comment" and txt:
            for k in range(0, len(txt), 60):
                L.append("% " + txt[k:k + 60])
        L.append("")
    L.append(r"\end{document}")
    return "\n".join(L) + "\n"


# ═══════════════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════════════

def find_tectonic() -> str:
    """定位 tectonic：显式 $TECTONIC → ~/bin → /tmp → PATH（与 polish_tex 一致）。"""
    for c in (os.environ.get("TECTONIC"), str(Path.home() / "bin/tectonic"),
              "/tmp/tectonic"):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return shutil.which("tectonic") or "/tmp/tectonic"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="⑦ 确定性构建：优先读 ⑤ 的 fuse.json；没有时才回退板级上游")
    ap.add_argument("data_dir", help="含 fuse.json（或 boards.json / board_ocr/ / asr.json）的目录")
    ap.add_argument("--fuse", default=None,
                    help="⑤ 的 fuse.json 路径（默认 <data_dir>/fuse.json）")
    ap.add_argument("--tier1", default=None,
                    help="结构化素材稿输出（默认 <data_dir>/tier1.json）")
    ap.add_argument("--source", choices=("auto", "fuse", "upstream"), default="auto",
                    help="auto=有 fuse.json 就用，否则回退上游；fuse=强制只用互证成品；"
                         "upstream=强制旧板级路径")
    ap.add_argument("--out", default=None, help="输出 .tex（默认 <data_dir>/notes.tex）")
    ap.add_argument("--video", default=None,
                    help="视频路径（cuts.json 缺失时扫硬切用；默认取目录里第一个 *.mp4）")
    ap.add_argument("--title", default=None)
    ap.add_argument("--asr-mode", choices=("quote", "comment"), default="quote")
    ap.add_argument("--segmentation", choices=("auto", "cuts", "boards"),
                    default="auto",
                    help="分段来源：cuts=屏幕硬切（有镜头切换的录像）；"
                         "boards=按板 t_done 网格；auto=先 cuts，退化（中位段长<30s，"
                         "固定机位视频的噪声切点）则落回 boards")
    ap.add_argument("--compile", action="store_true", help="出稿后调 tectonic 编译 PDF")
    ap.add_argument("--verify-formulas", action="store_true",
                    help="逐条公式试编译（很慢；默认只在最后整篇编译）")
    args = ap.parse_args(argv)

    d = Path(args.data_dir)
    out = Path(args.out) if args.out else d / "notes.tex"
    tier1_path = Path(args.tier1) if args.tier1 else d / "tier1.json"

    # ── 互证成品优先：档1 不再重复读原始 boards/board_ocr/asr ───────────
    # 这是 2026-10-17 的接线：只要 fuse.json 存在，纠正后的文本、时间戳和
    # 分节都已经在里边；再回读上游会把 ⑤ 的修正全部丢掉。
    fuse_path = Path(args.fuse) if args.fuse else (d / "fuse.json")
    use_fuse = args.source == "fuse" or (args.source == "auto" and fuse_path.exists())
    if use_fuse:
        if not fuse_path.exists():
            print("  ❌ 找不到互证成品：%s" % fuse_path)
            return 2
        try:
            fuse = json.loads(fuse_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print("  ❌ 读不了 fuse.json：%s" % exc)
            return 2
        sections = fuse.get("sections") or []
        if not sections:
            print("  ❌ fuse.json 里没有 sections")
            return 2
        title = args.title or "板书素材稿（档 1·互证）"
        src = build_document_fuse(fuse, title, asr_mode=args.asr_mode,
                                  verify_formulas=args.verify_formulas)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(src, encoding="utf-8")
        tier1 = enrich_tier1(
            sections, {**(fuse.get("meta") or {}), "source": "fuse.json"})
        write_tier1(tier1_path, tier1)
        print("输入   : %s（互证成品；不再读 boards.json / board_ocr/ / asr.json）"
              % fuse_path)
        print("输出   : %d 节  →  %s" % (len(sections), tier1_path))
        for sec in sections:
            print("    节%-3s  t=%5.0f--%5.0fs  %d 块"
                  % (sec.get("id", "?"), float(sec.get("t_start") or 0),
                     float(sec.get("t_end") or 0), len(sec.get("blocks") or [])))
        print()
        probs = check_tex(src)
        if probs:
            print("  ⚠️ 结构校验发现问题：")
            for p in probs:
                print("     - %s" % p)
        else:
            print("  ✅ 结构校验通过（$ 成对 / {} 配平 / 环境配对）")
        print(f"\n  -> {out.resolve()}  ({len(src.splitlines())} 行)")
        if args.compile:
            tex = find_tectonic()
            print("\n  编译：tectonic %s" % out.name)
            try:
                r = subprocess.run([tex, str(out)], capture_output=True, text=True,
                                   timeout=300)
            except subprocess.TimeoutExpired:
                print("  ⚠️ 编译超时（tectonic 首次拉取宏包可能很慢）；"
                      "notes.tex 已生成，可稍后手动重跑 compile")
                return 0
            except OSError as exc:
                print("  ⚠️ tectonic 启动失败：%s；notes.tex 已生成" % exc)
                return 0
            if r.returncode != 0:
                print("  ❌ 编译失败：")
                print(r.stdout[-1500:] or r.stderr[-1500:])
                return 1
            print("  ✅ %s" % (out.with_suffix(".pdf")))
        return 0

    try:
        asr = json.loads((d / "asr.json").read_text(encoding="utf-8"))
    except OSError as exc:
        print("  ❌ 没有 fuse.json，且读不到上游 asr.json：%s" % exc)
        return 2
    duration = float(asr.get("duration") or 0.0)

    # cuts 缓存约定与旧档 1 相同：有 cuts.json 就不重扫全片帧。
    cuts_file = d / "cuts.json"
    if cuts_file.exists():
        cuts = json.loads(cuts_file.read_text(encoding="utf-8"))
        print("  已有切点缓存 cuts.json（%d 个），跳过全片扫描" % len(cuts))
    else:
        vid = Path(args.video) if args.video else next(d.glob("*.mp4"), None)
        if vid is None:
            print("  ⚠️ 没找到视频，无法检测硬切点；用整片一个片段")
            cuts = []
        else:
            t0 = time.time()
            cuts = detect_cuts(vid)
            print("  硬切检测：%d 个切点（%.0fs）" % (len(cuts), time.time() - t0))
            cuts_file.write_text(json.dumps(cuts), encoding="utf-8")
    cuts = sorted(c for c in cuts if 1.0 < c < duration - 1.0)

    try:
        rows, meta, skipped = load_board_rows(d)
    except OSError as exc:
        print("  ❌ 没有 fuse.json，且读不到上游板级产物：%s" % exc)
        return 2
    if skipped:
        print("  ⚠️ %d 块板没有 board_ocr 结果（先跑 03 步）：%s"
              % (len(skipped), "、".join(skipped)))
    print("板书   : %d 块板 / %d 个区域   ASR: %d 段 / %.0fs"
          % (len(meta), len(rows), len(asr["segments"]), duration))

    segments = assign_board_segments(meta, cuts, duration,
                                     segmentation=args.segmentation)
    by_board: dict[str, list[dict]] = {}
    for r in rows:
        by_board.setdefault(r["board"], []).append(r)

    title = args.title or "板书素材稿（档 1·板级）"
    src = build_document_boards(segments, asr["segments"], {"title": title},
                                asr_mode=args.asr_mode, by_board=by_board,
                                verify_formulas=args.verify_formulas)

    out.write_text(src, encoding="utf-8")
    tier1 = tier1_from_segments(
        segments, by_board, asr["segments"],
        {"video": str(Path(args.video) if args.video else (next(d.glob("*.mp4"), "") or "")),
         "duration": duration, "source": "upstream", "title": title})
    write_tier1(tier1_path, tier1)
    print()
    for seg in segments:
        print("    片段%d  t=%5.0f--%5.0fs  %d 块板"
              % (seg["label"], seg["t0"], seg["t1"], len(seg["boards"])))
        for bm in seg["boards"]:
            print("        %-16s 写完于 %6.0fs  %d 区域"
                  % (bm["image"], bm["t_done"] or -1,
                     bm.get("n_regions", len(by_board.get(bm["image"], [])))))
    print()
    probs = check_tex(src)
    if probs:
        print("  ⚠️ 结构校验发现问题：")
        for p in probs:
            print("     - %s" % p)
    else:
        print("  ✅ 结构校验通过（$ 成对 / {} 配平 / 环境配对）")
    print(f"\n  -> {out.resolve()}  ({len(src.splitlines())} 行)")

    if args.compile:
        tex = find_tectonic()
        print("\n  编译：tectonic %s" % out.name)
        try:
            r = subprocess.run([tex, str(out)], capture_output=True, text=True,
                               timeout=300)
        except subprocess.TimeoutExpired:
            print("  ⚠️ 编译超时（tectonic 首次拉取宏包可能很慢）；"
                  "notes.tex 已生成，可稍后手动重跑 compile")
            return 0
        except OSError as exc:
            print("  ⚠️ tectonic 启动失败：%s；notes.tex 已生成" % exc)
            return 0
        if r.returncode != 0:
            print("  ❌ 编译失败：")
            print(r.stdout[-1500:] or r.stderr[-1500:])
            return 1
        print("  ✅ %s" % (out.with_suffix(".pdf")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

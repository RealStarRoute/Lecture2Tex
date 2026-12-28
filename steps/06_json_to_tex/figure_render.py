"""⑥ JSON→TeX 插图排版与占位替换（支持 TikZ、出版级重绘自动分级与原图回退）。"""
from __future__ import annotations

import os
import re
from pathlib import Path

from build_tex import ocrmix_to_tex
from build_tex_boards import _fuse_block_tex, fmt_clock, fmt_span, tstamp

# ═══════════════════════════════════════════════════════════════════════════
# 插图：模型在正文里留 %%FIGk%% 占位，代码换成图（没留的补在本节小结之前）
# ═══════════════════════════════════════════════════════════════════════════
FIG_MARK = re.compile(r"%%FIG(\d+)%%")


def _pick_existing_image(g: dict, base: Path) -> str:
    """按原有优先级 image_vec > image_clean > image 选择第一个物理存在的图片文件；
    若均不存在（如纯离线单测夹具），保留原有回退顺序。"""
    for key in ("image_vec", "image_clean", "image"):
        val = str(g.get(key) or "").strip()
        if val and (base / val).is_file():
            return val
    return str(g.get("image_vec") or g.get("image_clean") or g.get("image") or "")


def figure_tex(g: dict, base: Path) -> str:
    """一幅板书手绘图 → TeX。优先用 ④c 的矢量重描图（剔掉了正文、统一笔宽），
    其次 ④b 的白底纸面图，最后原裁片；有过了复核的 TikZ 重绘时与原图并排
    （重绘只作参考，永远不替代原图）。"""
    img = _pick_existing_image(g, base)
    tikz = ""
    if g.get("tikz"):
        p = base / str(g["tikz"])
        if p.is_file():
            # 空行在 \resizebox 参数里会变成 \par 报错
            tikz = "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines()
                             if ln.strip())
    redraw_img = ""
    if not tikz and g.get("image_redraw"):
        rp = base / str(g["image_redraw"])
        if rp.is_file():
            redraw_img = str(g["image_redraw"])
    cap = ocrmix_to_tex(g.get("text") or "")
    cap = re.sub(r"(?:^|(?<=\s))\$PPT\$(?=[：:\s]|$)", "PPT", cap)
    t = g.get("t")
    if isinstance(t, (int, float)):
        cap = (cap + " " + tstamp(fmt_clock(t), "图 · %s · %s"
                                  % (fmt_span(t, t), g.get("src") or "figure"))).strip()
    head = "图 %s" % g["_n"] if g.get("_n") else "图"
    out = [""]
    # 公式由确定性排版恢复，不能让写作模型重写符号。
    for block in g.get("verified_blocks", []):
        if block.get("kind") == "formula":
            out.append(_fuse_block_tex(block, verify_formulas=True))
    out.append("\\begin{center}")
    if tikz:
        if os.environ.get("TIKZ_DISPLAY", "side_by_side").strip().lower() == "replace":
            out += ["\\resizebox{.62\\linewidth}{!}{%s}" % tikz]
        else:
            out += ["\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]{\\footnotesize\\color{gray}板书原图}" % img,
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\resizebox{\\linewidth}{!}{%s}\\\\[1pt]"
                    "{\\footnotesize\\color{gray}按原图重绘，仅供参考}" % tikz,
                    "\\end{minipage}"]
    elif redraw_img:
        raw_disp = os.environ.get("REDRAW_DISPLAY", "").strip().lower()
        if not raw_disp:
            raw_disp = os.environ.get("TIKZ_DISPLAY", "auto").strip().lower()
        use_replace = (raw_disp == "replace")
        if raw_disp == "auto":
            sc = g.get("image_redraw_score")
            try:
                use_replace = (sc is not None and float(sc) >= 0.90)
            except (TypeError, ValueError):
                use_replace = False
        if use_replace:
            out.append("\\includegraphics[width=.58\\linewidth,height=.26\\textheight,"
                       "keepaspectratio]{%s}" % redraw_img)
        else:
            out += ["\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]{\\footnotesize\\color{gray}板书原图}" % img,
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]"
                    "{\\footnotesize\\color{gray}按原图出版级重绘，仅供参考}" % redraw_img,
                    "\\end{minipage}"]
    else:
        # 纸面图放大过 4 倍，宽给到 .6 行宽就够清楚；矮胖的数轴图按高度不会撑满页面
        width = ".34" if g.get("number_line") else ".55"
        out.append("\\includegraphics[width=" + width + "\\linewidth,height=.22\\textheight,"
                   "keepaspectratio]{%s}" % img)
    out.append("\\\\[2pt]{\\small\\textbf{%s}\\quad %s}" % (head, cap))
    out.append("\\end{center}")
    out.append("")
    return "\n".join(out)


def insert_figures(
    txt: str,
    figs: list[dict],
    base: Path,
    *,
    append_unused: bool = True,
    report: dict | None = None,
) -> tuple[str, int]:
    """把正文里的 %%FIGk%% 换成图；返回 (正文, 按占位放进去的图数)。

    - append_unused=True（原流程默认）：没留占位的图补在「本节小结」之前；
    - append_unused=False（DSH 流程）：绝不自动补图，只渲染正文明确放置的合法占位符；
    - 同一编号写了两次只认第一次；未知/越界占位符写入 report['unknown_placeholders']。
    """
    unknown: list[int] = []
    duplicates: list[int] = []
    used: set[int] = set()

    if not figs:
        for m in FIG_MARK.finditer(txt):
            unknown.append(int(m.group(1)))
        if report is not None:
            report.update({
                "rendered_indices": [],
                "unused_indices": [],
                "unknown_placeholders": unknown,
                "duplicate_placeholders": duplicates,
            })
        return FIG_MARK.sub("", txt), 0

    def _sub(m):
        k = int(m.group(1))
        if 1 <= k <= len(figs):
            if k in used:
                duplicates.append(k)
                return ""
            used.add(k)
            return figure_tex(figs[k - 1], base)
        unknown.append(k)
        return ""

    txt = FIG_MARK.sub(_sub, txt)
    unused = [k for k in range(1, len(figs) + 1) if k not in used]
    if append_unused and unused:
        rest = [figure_tex(figs[k - 1], base) for k in unused]
        tail = ""
        m = re.search(r"\n?\\paragraph\{本节小结\}", txt)
        if m:
            txt, tail = txt[:m.start()], txt[m.start():]
        txt = txt.rstrip() + "\n" + "\n".join(rest) + ("\n" + tail.lstrip("\n") if tail else "")

    if report is not None:
        report.update({
            "rendered_indices": sorted(used),
            "unused_indices": unused,
            "unknown_placeholders": unknown,
            "duplicate_placeholders": duplicates,
        })
    return txt, len(used)



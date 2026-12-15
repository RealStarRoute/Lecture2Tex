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


def figure_tex(g: dict, base: Path) -> str:
    """一幅板书手绘图 → TeX。优先用 ④c 的矢量重描图（剔掉了正文、统一笔宽），
    其次 ④b 的白底纸面图，最后原裁片；有过了复核的 TikZ 重绘时与原图并排
    （重绘只作参考，永远不替代原图）。"""
    img = g.get("image_vec") or g.get("image_clean") or g["image"]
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
        out.append("\\includegraphics[width=.55\\linewidth,height=.22\\textheight,"
                   "keepaspectratio]{%s}" % img)
    out.append("\\\\[2pt]{\\small\\textbf{%s}\\quad %s}" % (head, cap))
    out.append("\\end{center}")
    out.append("")
    return "\n".join(out)


def insert_figures(txt: str, figs: list[dict], base: Path) -> tuple[str, int]:
    """把正文里的 %%FIGk%% 换成图；返回 (正文, 按占位放进去的图数)。

    没留占位（或编号写错）的图补在「本节小结」之前；同一编号写了两次只认第一次。
    """
    if not figs:
        return FIG_MARK.sub("", txt), 0
    used: set[int] = set()

    def _sub(m):
        k = int(m.group(1))
        if 1 <= k <= len(figs) and k not in used:
            used.add(k)
            return figure_tex(figs[k - 1], base)
        return ""

    txt = FIG_MARK.sub(_sub, txt)
    rest = [figure_tex(g, base) for k, g in enumerate(figs, 1) if k not in used]
    if rest:
        tail = ""
        m = re.search(r"\n?\\paragraph\{本节小结\}", txt)
        if m:
            txt, tail = txt[:m.start()], txt[m.start():]
        txt = txt.rstrip() + "\n" + "\n".join(rest) + ("\n" + tail.lstrip("\n") if tail else "")
    return txt, len(used)



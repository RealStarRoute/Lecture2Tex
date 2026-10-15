#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
emit_figures.py —— 把筛过的手绘图插进 notes.tex（路线图第 2 项的最后一公里）。

为什么必须有这一步
------------------
`extract_pictures.py`（切图）+ `filter_pictures.py`（筛文字）之后，
图只停在 `pictures_filtered.json` 里——全仓库此前**没有任何代码**会输出
`\includegraphics`，下游（build_tex/polish_tex）也不引用 pictures 的产物，
所以图从来没进过笔记。本脚本补上这一步：

    pictures_filtered.json（figure=true）→ 复制到 figs/ → 插进 notes.tex 对应片段

对齐链（降级设计，如实写清）
--------------------
1. **t_picked 有值** → 解析 notes.tex 里 `\section*{片段 N ... t=A--Bs}` 的
   时间窗（直接解析 tex 本身，不重建 cuts.json—— cuts 是 32 个裸边界，
   tex 里的 17 个片段才是权威分组），插到包含它的片段**末尾**。
2. **t_picked=None 但 board_states.json 存在**（未来的提取器改进）→
   state → t 窗 → 同上。
3. **都对不上**（现状：codex 的提取器 t_picked 硬编码 None，data/test 22 张全是）→
   附在文末「板书图（未定位到片段）」一节，并打印哪些没定位。
   ⚠️ 换言之：**提取器不填 t_picked，图就只能附在文末**——内联插入要等
   提取器把时间填上（需要 board_state→时间的映射，第 1 步的产物现在没保存）。

幂等
----
每块用 `% >>> FIG <id>` / `% <<< FIG <id>` 包住；重跑替换同 id 的块，
不会重复插入。notes.tex 被 build_tex 重建后图会丢，重跑本脚本即恢复
（流水线里的顺序：build_tex → emit → tectonic）。

用法
----
    python emit_figures.py <工作目录>                 # 改写 <dir>/notes.tex（幂等）
    python emit_figures.py <工作目录> --dry-run       # 只打印插入计划，不写文件

输出
----
    <dir>/figs/fig_XXXX.png          复制的图片
    <dir>/notes.tex                  就地插入（带标记，可重跑）
"""
from __future__ import annotations
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

SEC_RE = re.compile(
    r"\\section\*\{片段\s*(\d+)\\quad[^}]*?t=([\d.]+)--([\d.]+)s")
MARK_L = "% >>> FIG {}（emit_figures.py 自动插入，重跑会替换本块）"
MARK_R = "% <<< FIG {}"
UNLOC_TITLE = "板书图（未定位到片段）"


def fig_block(fid: str, ar: float, seg: int | None, t: float | None) -> str:
    """单图 LaTeX 块。宽度按宽高比给（板面裁片多为横向）。"""
    w = 0.68 if ar >= 1.6 else (0.5 if ar >= 1.0 else 0.4)
    where = (f"片段 {seg}" if seg is not None else "未定位") + \
            (f"，t$\\approx${t:.0f}s" if t is not None else "")
    return (MARK_L.format(fid) + "\n"
            "\\begin{figure}[htbp]\n"
            "  \\centering\n"
            f"  \\includegraphics[width={w}\\textwidth]{{figs/{fid}.png}}\n"
            f"  \\\\[2pt] {{\\footnotesize 板书图 {fid.replace('_', '\\_')}"
            f"\\quad {where}}}\n"
            "\\end{figure}\n" + MARK_R.format(fid) + "\n")


def section_spans(tex: str) -> list[tuple[int, int, int, float, float]]:
    """[(片段起始偏移, 片段结束偏移(下一节前), 片段号, t_a, t_b), ...]"""
    ms = list(SEC_RE.finditer(tex))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else tex.find("\\end{document}")
        if end < 0:
            end = len(tex)
        out.append((m.start(), end, int(m.group(1)),
                    float(m.group(2)), float(m.group(3))))
    return out


def locate(spans, t: float | None) -> int | None:
    """t 所在片段号；t 超出所有范围 → 最后一个片段；None → None。"""
    if t is None or not spans:
        return None
    for _s, _e, n, a, b in spans:
        if a <= t <= b:
            return n
    return spans[-1][2]          # t 在末段之后 → 附到最后一个片段


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="把筛过的手绘图插进 notes.tex")
    ap.add_argument("workdir")
    ap.add_argument("--manifest", default="pictures_filtered.json")
    ap.add_argument("--notes", default="notes.tex")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    d = Path(a.workdir)
    mf, nt = d / a.manifest, d / a.notes
    if not mf.exists() and a.manifest == "pictures_filtered.json" \
            and (d / "pictures.json").exists():
        # filter --prune 模式：筛选结果并回 pictures.json，中间 manifest 已删
        mf = d / "pictures.json"
    if not mf.exists():
        print(f"✗ 找不到 {mf}（先跑 extract_pictures.py + filter_pictures.py）",
              file=sys.stderr)
        return 1
    if not nt.exists():
        print(f"✗ 找不到 {nt}（先跑 build_tex.py）", file=sys.stderr)
        return 1
    tbl = json.loads(mf.read_text(encoding="utf-8"))
    items = [r for r in (tbl["pictures"] if isinstance(tbl, dict)
                         else tbl) if r.get("figure")]
    tex = nt.read_text(encoding="utf-8")
    spans = section_spans(tex)

    # 板面状态 → 时间窗（未来提取器填 t_picked 后走这条路）
    state_t: dict[int, tuple[float, float]] = {}
    bs = d / "board_states.json"
    if bs.exists():
        try:
            for r in json.loads(bs.read_text(encoding="utf-8")):
                if isinstance(r, dict) and r.get("t_first") is not None:
                    state_t[int(r["state"])] = (r["t_first"],
                                                r.get("t_last") or r["t_first"])
        except Exception:
            pass

    # ① 幂等：先删掉旧块（重跑 = 替换）
    for fid in [str(r.get("id")) for r in items]:
        L, R = MARK_L.format(fid), MARK_R.format(fid)
        if L in tex:
            i, j = tex.find(L), tex.find(R)
            if j > 0:
                tex = tex[:i] + tex[j + len(R) + 1:]

    figs = d / "figs"
    located, unlocated, blocks_by_seg = 0, [], {}
    print(f"{'id':>10} {'t_picked':>9} {'片段':>4}  动作")
    for r in items:
        # 文件名保留源命名（fig_0005.png），方便回溯 pictures/ 里的原件
        try:
            fid = f"fig_{int(r.get('id')):04d}"
        except (TypeError, ValueError):
            fid = str(r.get("id"))
        src = d / (r.get("image") or f"pictures/{fid}.png")
        if not src.exists():
            print(f"{fid:>10} {'-':>9} {'-':>4}  ✗ 图片读不到，跳过")
            continue
        t = r.get("t_picked")
        if t is None and r.get("board_state") is not None \
                and int(r["board_state"]) in state_t:
            t = state_t[int(r["board_state"])][0]
        seg = locate(spans, float(t) if t is not None else None)
        ar = r.get("ar") or 1.5
        blk = fig_block(fid, float(ar), seg, float(t) if t is not None else None)
        if seg is None:
            unlocated.append(blk)
            print(f"{fid:>10} {str(t):>9} {'-':>4}  附文末（未定位）")
        else:
            blocks_by_seg.setdefault(seg, []).append(blk)
            located += 1
            print(f"{fid:>10} {str(t):>9} {seg:>4}  插进片段 {seg}")
        if not a.dry_run:
            figs.mkdir(exist_ok=True)
            shutil.copy2(src, figs / f"{fid}.png")

    if a.dry_run:
        print(f"\n  （dry-run，未写文件）将插入 {located + len(unlocated)} 张")
        return 0

    # ② 插进对应片段末尾（下一节之前）
    for seg in sorted(blocks_by_seg, reverse=True):
        s, e, _n, _a, _b = next(x for x in spans if x[2] == seg)
        tex = tex[:e] + "\n" + "\n".join(blocks_by_seg[seg]) + tex[e:]

    # ③ 未定位的 → 文末专节
    if unlocated:
        tail = f"\\section*{{{UNLOC_TITLE}}}\n" + "\n".join(unlocated)
        i = tex.find("\\end{document}")
        tex = tex[:i] + tail + "\n" + tex[i:]

    # ④ 导言区补 graphicx（没有它 \includegraphics 直接失败）
    if "\\usepackage{graphicx}" not in tex:
        pk = [m.start() for m in re.finditer(r"\\usepackage\{[^}]*\}", tex)]
        i = tex.find("\n", pk[-1]) if pk else 0
        tex = tex[:i] + "\n\\usepackage{graphicx}" + tex[i:]

    nt.write_text(tex, encoding="utf-8")
    print(f"\n  ✅ {nt.name}: 定位 {located}/{len(items)}，"
          f"未定位 {len(unlocated)}（{UNLOC_TITLE}），图片 → figs/")
    if unlocated:
        print("  ⚠️ 提取器没填 t_picked（codex 的 extract_pictures.py 硬编码 "
              "None），图只能附文末。内联插入需要 board_state→时间的映射。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

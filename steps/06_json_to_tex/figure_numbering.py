# -*- coding: utf-8 -*-
"""插图全局顺序重编号与紧邻引用同步（无损确定性后处理）。

解决两个真实问题（data/3/10 实测）：
1. ⑥ 写稿时 LLM 重排占位符顺序，导致成稿出现「图 6 → 图 9 → 图 7 → 图 8」的编号乱序；
2. ⑥ 逐节写稿时 LLM 只看到节内编号，在紧邻图 11 前写下「如图 5 所示」。

规则（宁可保守，绝不误改）：
- 按插图在全文中实际出现的先后顺序，严格重编 `{\\small\\textbf{图 N}\\quad ...}` 为 1..M；
- 仅对紧邻插图块前方 ≤3 行非空正文（未跨节/未跨另一张图）内的「如图 X」「见图 X」
  （X 为阿拉伯数字且 X != K），同步修正为该插图重编后的实际编号 K。
"""
from __future__ import annotations

import re

_FIG_CAP_RE = re.compile(r"(\{\\small\\textbf\{图\s*)(\d+)(\}\\quad)")
_ADJ_REF_RE = re.compile(r"(如图|见图|由图|从图|在图|结合图|参考图|对照图)(\s*)(\d+)")
_POST_REF_RE = re.compile(r"(由图|从图|在图|结合图|对照图)(\s*)(\d+)")
_STOP_UP_RE = re.compile(
    r"^\s*(?:\\(?:sub)*section\b|\\end\{center\}|\\end\{document\}|\\begin\{document\})"
)
_STOP_DOWN_RE = re.compile(
    r"^\s*(?:\\(?:sub)*section\b|\\begin\{center\}|\\end\{document\}|\\paragraph\{本节小结\})"
)


def _find_figure_blocks(lines: list[str]) -> list[tuple[int, int, int, int]]:
    """返回 [(block_start_idx, cap_line_idx, block_end_idx, current_num), ...]。"""
    blocks: list[tuple[int, int, int, int]] = []
    in_center = -1
    has_img = False
    cap_hit: tuple[int, int] | None = None
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s == r"\begin{center}":
            in_center = idx
            has_img = False
            cap_hit = None
        elif in_center >= 0:
            if r"\includegraphics" in ln or r"\resizebox" in ln:
                has_img = True
            m = _FIG_CAP_RE.search(ln)
            if has_img and m:
                cap_hit = (idx, int(m.group(2)))
            if s == r"\end{center}":
                if cap_hit is not None:
                    blocks.append((in_center, cap_hit[0], idx, cap_hit[1]))
                in_center = -1
                has_img = False
                cap_hit = None
    return blocks


# Some legacy writers surrounded the renderer (which supplies its own
# number, caption and anchor) with a second floating figure and caption.
_WRAPPED = re.compile(
    r"(?m)^\\begin\{figure\}(?:\[[htbpH!]+\])?\s*(?:\\centering\s*)?"
    r"(?P<block>\\begin\{center\}\s*\\includegraphics[^\n]*\n"
    r"[^\n]*?\\textbf\{图 \d+\}\\quad (?P<caption>[^\n]*?)\s*"
    r"(?:\\tstamp\{[^\n]+)?\}(?:\\label\{fig:\d+\})?\s*\\end\{center\})"
    r"\s*(?:\\caption\{(?P<outer>[^{}\n]+)\}\s*)?\\end\{figure\}[ \t]*$")


def _unfloat_duplicate(m):
    def key(caption):
        return re.sub(r"^(?:\$?PPT\$?|板书)[：:]\s*", "", caption).rstrip("。 图")
    if m["outer"] and key(m["outer"]) != key(m["caption"]):
        return m[0]
    return ("\n" * (m[0][:m.start("block")-m.start()].count("\n"))
            + m["block"] + "\n" * m[0][m.end("block")-m.start():].count("\n"))


def _link_exercise(lines, start, caption, number):
    """Only resolve a single matching plot immediately following its problem."""
    end = start - 1
    while end >= 0 and not lines[end].strip():
        end -= 1
    if end < 0 or lines[end].strip() != r"\end{problem}":
        return
    pattern = re.compile(r"(分布曲线|受力图|相图|电路图|函数图像)如(习题\s*\d+[-–]\d+)\s*图所示")
    refs = []
    for i in range(end-1,max(-1,end-40),-1):
        row = lines[i]
        if row.strip() == r"\begin{problem}":
            if len(refs) == 1:
                j, m = refs[0]
                if m[1] in caption:
                    lines[j] = lines[j][:m.start()] + f"{m[1]}如本讲图 {number} 所示（{m[2]}）" + lines[j][m.end():]
            break
        if "%" in row or re.search(r"\\(?:includegraphics|(?:sub)*section|end\{problem\}|begin\{center\})",row):
            return
        refs.extend((i,m) for m in pattern.finditer(row))


def renumber_and_sync_figures(src: str) -> str:
    """按文档出现顺序重编图号、注入 ``\\label{fig:K}`` 锚点，并同步紧邻前/后文中的「如图/见图/由图 X」。"""
    src = _WRAPPED.sub(_unfloat_duplicate, src)
    lines = src.split("\n")
    blocks = _find_figure_blocks(lines)
    if not blocks:
        return src

    for new_num, (start_idx, cap_idx, end_idx, _old_num) in enumerate(blocks, 1):
        cap_ln = _FIG_CAP_RE.sub(
            lambda m, k=new_num: f"{m.group(1)}{k}{m.group(3)}",
            lines[cap_idx],
            count=1,
        )
        # 注入稳定的 \label{fig:K} 锚点（避免重复注入）
        cap_ln = re.sub(r"\\label\{fig:\d+\}", "", cap_ln)
        if r"\label{fig:" not in cap_ln:
            cap_ln = cap_ln.rstrip() + f"\\label{{fig:{new_num}}}"
        lines[cap_idx] = cap_ln
        _link_exercise(lines, start_idx, cap_ln, new_num)

        # 向上回溯最多 3 行非空正文，同步紧邻的「如图/见图/由图 M」
        seen_nonempty = 0
        for j in range(start_idx - 1, -1, -1):
            ln = lines[j]
            if _STOP_UP_RE.match(ln):
                break
            if not ln.strip():
                continue
            seen_nonempty += 1
            if _ADJ_REF_RE.search(ln):
                lines[j] = _ADJ_REF_RE.sub(
                    lambda m, k=new_num: f"{m.group(1)}{m.group(2)}{k}",
                    ln,
                )
            if seen_nonempty >= 3:
                break

        # 向下扫描最多 2 行非空正文（图后紧跟的「由图/从图/在图 M 可见」），不跨节/不抢占下一张图的前导句
        seen_down = 0
        for j in range(end_idx + 1, len(lines)):
            ln = lines[j]
            if _STOP_DOWN_RE.match(ln):
                break
            if not ln.strip():
                continue
            seen_down += 1
            if _POST_REF_RE.search(ln):
                lines[j] = _POST_REF_RE.sub(
                    lambda m, k=new_num: f"{m.group(1)}{m.group(2)}{k}",
                    ln,
                )
            if seen_down >= 2:
                break

    return "\n".join(lines)


def audit_figures(src: str) -> dict:
    """检查文档中插图编号是否严格 1..N 递增，以及紧邻前/后文引用是否与图号一致。"""
    lines = src.split("\n")
    blocks = _find_figure_blocks(lines)
    nums = [n for _, _, _, n in blocks]
    order_broken = nums != list(range(1, len(nums) + 1))

    mismatches: list[dict] = []
    for start_idx, cap_idx, end_idx, fig_num in blocks:
        seen_nonempty = 0
        for j in range(start_idx - 1, -1, -1):
            ln = lines[j]
            if _STOP_UP_RE.match(ln):
                break
            if not ln.strip():
                continue
            seen_nonempty += 1
            for m in _ADJ_REF_RE.finditer(ln):
                ref_num = int(m.group(3))
                if ref_num != fig_num:
                    mismatches.append({
                        "line": j + 1,
                        "ref": m.group(0),
                        "expected_fig": fig_num,
                        "cap_line": cap_idx + 1,
                    })
            if seen_nonempty >= 3:
                break
        seen_down = 0
        for j in range(end_idx + 1, len(lines)):
            ln = lines[j]
            if _STOP_DOWN_RE.match(ln):
                break
            if not ln.strip():
                continue
            seen_down += 1
            for m in _POST_REF_RE.finditer(ln):
                ref_num = int(m.group(3))
                if ref_num != fig_num:
                    mismatches.append({
                        "line": j + 1,
                        "ref": m.group(0),
                        "expected_fig": fig_num,
                        "cap_line": cap_idx + 1,
                    })
            if seen_down >= 2:
                break

    return {
        "count": len(blocks),
        "order_broken": order_broken,
        "adjacent_mismatches": mismatches,
    }

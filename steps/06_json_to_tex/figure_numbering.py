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
_ADJ_REF_RE = re.compile(r"(如图|见图)(\s*)(\d+)")
_STOP_RE = re.compile(
    r"^\s*(?:\\(?:sub)*section\b|\\end\{center\}|\\end\{document\}|\\begin\{document\})"
)


def _find_figure_blocks(lines: list[str]) -> list[tuple[int, int, int]]:
    """返回 [(block_start_idx, cap_line_idx, current_num), ...]。"""
    blocks: list[tuple[int, int, int]] = []
    in_center = -1
    has_img = False
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s == r"\begin{center}":
            in_center = idx
            has_img = False
        elif in_center >= 0:
            if r"\includegraphics" in ln:
                has_img = True
            m = _FIG_CAP_RE.search(ln)
            if has_img and m:
                blocks.append((in_center, idx, int(m.group(2))))
            if s == r"\end{center}":
                in_center = -1
                has_img = False
    return blocks


def renumber_and_sync_figures(src: str) -> str:
    """按文档出现顺序重编图号，并同步修正紧邻前文中的「如图 X / 见图 X」。"""
    lines = src.split("\n")
    blocks = _find_figure_blocks(lines)
    if not blocks:
        return src

    for new_num, (start_idx, cap_idx, _old_num) in enumerate(blocks, 1):
        lines[cap_idx] = _FIG_CAP_RE.sub(
            lambda m, k=new_num: f"{m.group(1)}{k}{m.group(3)}",
            lines[cap_idx],
            count=1,
        )
        # 向上回溯最多 3 行非空正文，同步紧邻的「如图 M / 见图 M」
        seen_nonempty = 0
        for j in range(start_idx - 1, -1, -1):
            ln = lines[j]
            if _STOP_RE.match(ln):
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

    return "\n".join(lines)


def audit_figures(src: str) -> dict:
    """检查文档中插图编号是否严格 1..N 递增，以及紧邻前文引用是否与图号一致。"""
    lines = src.split("\n")
    blocks = _find_figure_blocks(lines)
    nums = [n for _, _, n in blocks]
    order_broken = nums != list(range(1, len(nums) + 1))

    mismatches: list[dict] = []
    for start_idx, cap_idx, fig_num in blocks:
        seen_nonempty = 0
        for j in range(start_idx - 1, -1, -1):
            ln = lines[j]
            if _STOP_RE.match(ln):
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

    return {
        "count": len(blocks),
        "order_broken": order_broken,
        "adjacent_mismatches": mismatches,
    }

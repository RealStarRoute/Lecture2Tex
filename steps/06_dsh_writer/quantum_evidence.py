"""Short checks for the writer, selected from this chapter's source material."""
from __future__ import annotations

import re


_BE = re.compile(r"玻色|玻[－–-]?爱分布|Bose[ -]?Einstein|(?<![A-Za-z])B[ -]?E(?![A-Za-z])")
_FD = re.compile(r"费米|费[－–-]?狄分布|Fermi[ -]?Dirac|(?<![A-Za-z])F[ -]?D(?![A-Za-z])")
_MB = re.compile(r"玻尔[兹滋]曼|Maxwell[ -]?Boltzmann|(?<![A-Za-z])M[ -]?B(?![A-Za-z])")


def guidance(text: str) -> str:
    """Return verification aids, never a replacement for the lecturer's examples.

    Accept a raw packet or a complete writer evidence file. The latter may also
    quote previous/next chapters, which must not trigger new subject matter.
    """
    if not text:
        return ""
    body = re.split(r"(?m)^本章完整证据[（(][^\n]*\n", text, maxsplit=1)[-1]
    be, fd, mb = (bool(pattern.search(body)) for pattern in (_BE, _FD, _MB))
    quantum = (be or fd) and bool(re.search(
        r"占[据有](?:数|率|概率)|化学势|平均粒子数|量子分布|费米能级|玻色分布|费米分布|狄拉克分布|爱因斯坦分布"
        r"|(?<![A-Za-z])(?:BE|FD)\s*分布|occupation|(?:Fermi[ -]?Dirac|Bose[ -]?Einstein) distribution",
        body))
    levels = (fd or "泡利" in body or "Pauli" in body) and bool(
        re.search(r"泡利|自旋|简并|不相容|量子态|Pauli|spin", body))
    counting = bool(re.search(r"可分辨|全同粒子|微观态数|微观状态数", body)
                    and re.search(r"能级|总能量|粒子分配", body))
    peak = bool(re.search(r"最概然分布|最可几分布", body)
                and re.search(r"峰|曲线|宽度|忽略|集中", body))
    checks = []
    if quantum:
        species = [symbol for match, symbol in ((fd, "FD:+1"), (mb, "MB:0"), (be, "BE:−1")) if match]
        checks.append("单态平均占据数 f=1/(exp(x)+η)，x=(E−μ)/(k_BT)，η 按"
                      + "、".join(species) + "代入。能级总数另计简并度。")
        if be:
            checks.append("BE 可大于1，勿称概率。正温 x→0⁺ 时分母趋零。先核实各曲线的 μ，"
                          "粒子数可自由变化且无其他约束才用 μ=0。")
        if be and fd:
            checks.append("区别 E=0 与 E=μ。逐线算 x=0 的值或极限，"
                          "仅同 x>0 时可直接按分母比较。经典极限忽略的是相对 exp(x) 很小的 η，保留前因子。")
    if levels:
        checks.append("泡利限制每个完整单粒子态至多一个相同费米子。写能级上限须说明轨道简并和自旋假设。")
    if counting:
        checks.append("分配例题保留粒子数、总能量、能级间距、可分辨性及各情形原计数。"
                      "用 Σnᵢ=N、Σnᵢεᵢ=E 复核，区分占据方案和微观态。")
    if peak:
        checks.append("宏观量集中不等于相邻分布概率可忽略。区分横轴绝对量和比例，不能从相对宽度推断峰高。")
    if not checks:
        return ""
    if re.search(r"曲线|图中|图示|横轴|纵轴|图例|刻度", body):
        checks.append("先对图例、轴名、单位和参数，沿标注追到对应曲线，再读截距及极限。示意图无刻度勿估值。")
    return "仅核对本章已有内容，沿用原题符号和教师推理，不补猜值。\n" + "\n".join(checks)

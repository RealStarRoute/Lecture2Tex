#!/usr/bin/env python3
"""section_complexity.py —— 四维度确定性章节复杂度打分与动态推理路由（Stage 2，0 LLM 调用）。

四个维度：
1. compute_complexity（计算复杂度）：矩阵/行列式/积分/求和/多项式连续计算链；
2. logic_complexity（逻辑复杂度）：定理/证明/反例/量词/充要条件/代数结构推广；
3. dependency_complexity（上下文依赖复杂度）：前置数学约定数量、跨节引用与符号密度；
4. evidence_uncertainty（原始证据不确定性）：OCR-ASR 冲突信号、`mixed_delta`、`unverified`。
"""
from __future__ import annotations

import re
from typing import Any

_COMPUTE_RE = re.compile(
    r"\\(?:frac|dfrac|sum|prod|int|iint|begin\{(?:pmatrix|bmatrix|vmatrix|matrix|aligned|cases)\})"
    r"|\b\d+x\^\d|\^\{?\d+\}?"
)
_LOGIC_RE = re.compile(
    r"\\(?:forall|exists|iff|implies|Rightarrow|Leftarrow|neq|mid|nmid)\b"
    r"|定理|引理|命题|推论|证明|反例|充要|当且仅当|充分|必要|归纳|唯一性|存在性|除环|特征|不可约|正定|负定|惯性"
)
_UNCERTAIN_RE = re.compile(r"\[\?\]|待核对|模糊|不清楚")


def score_section_complexity(seg: dict, *, n_conventions: int = 0) -> dict[str, Any]:
    """返回四维得分、推荐推理档位（low/default/high）与输出预算（防止思考挤占正文）。"""
    lines = seg.get("lines") or []
    speech = seg.get("speech") or []
    board_txt = "\n".join(str(r.get("text") or "") for r in lines)
    speech_txt = "\n".join(str(s.get("text") or "") for s in speech)
    full_txt = board_txt + "\n" + speech_txt

    # 1. 计算复杂度
    compute_hits = len(_COMPUTE_RE.findall(board_txt))
    eq_lines = sum(1 for r in lines if "=" in str(r.get("text") or ""))
    compute_score = min(10, compute_hits // 3 + eq_lines // 4)

    # 2. 逻辑复杂度（即使公式少、只有几行抽象代数证明/反例/量词，也能给高分）
    env_logic = sum(
        2 for r in lines
        if str(r.get("env") or "") in ("theorem", "lemma", "proposition", "corollary", "definition")
    )
    logic_hits = len(_LOGIC_RE.findall(full_txt))
    logic_score = min(10, env_logic + logic_hits // 3)

    # 3. 上下文依赖复杂度
    dep_score = min(10, n_conventions // 3 + (2 if seg.get("prev_title") else 0))

    # 4. 原始证据不确定性
    conflict_hints = 0
    for r in lines:
        for h in (r.get("teaching") or {}).values():
            if isinstance(h, dict) and (h.get("evidence") == "mixed_delta" or h.get("role") in ("unverified", "question")):
                conflict_hints += 1
    uncert_score = min(10, conflict_hints + len(_UNCERTAIN_RE.findall(board_txt)) * 2)

    total = compute_score + logic_score + dep_score + uncert_score

    # 路由规则：高复杂度升 high，中等给 default，背景/纯概念给 low；
    # default 与 high 均给足 32768 预算防止思考耗尽正文
    if logic_score >= 6 or compute_score >= 7 or uncert_score >= 4 or total >= 16:
        mode, budget = "high", 32768
    elif logic_score >= 2 or compute_score >= 2 or total >= 6:
        mode, budget = "default", 32768
    else:
        mode, budget = "low", 16384

    return {
        "compute_complexity": compute_score,
        "logic_complexity": logic_score,
        "dependency_complexity": dep_score,
        "evidence_uncertainty": uncert_score,
        "total_score": total,
        "recommended_mode": mode,
        "recommended_budget": budget,
    }

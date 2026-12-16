#!/usr/bin/env python3
"""stage_guard.py —— 第⑥步逐阶段后处理无损保护与差异审计账本（Stage 1）。

职责：
1. 对比每次后处理前后的文本变化，区分：
   - 良性变化：空格/换行/排版、等价数学环境转换、中文口头禅删除；
   - 高风险告警：公式系数/数字、正负号、上下标或定理条件/量词发生变化；
   - 严重拦截：完整公式/数学段落被删或图片引用丢失 → 尝试回滚保留原文，
     绝不静默丢弃实质数学内容。
2. 汇总输出 `llm_raw/stages/stage_diff_report.json`，所有改动可追溯。
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

_MATH_SIG_TOKEN_RE = re.compile(
    r"(?:\\(?:forall|exists|nexists|neq|ne|leq|le|geq|ge|implies|iff|Rightarrow|Leftarrow|"
    r"subset|subseteq|supset|supseteq|in|notin|pm|mp|mid|nmid)\b"
    r"|[+\-=<>]|_\{[^}]*\}|_[A-Za-z0-9]|\^\{[^}]*\}|\^[A-Za-z0-9]|\b\d+(?:\.\d+)?\b)"
)
_QUANTIFIER_COND_RE = re.compile(
    r"(?:\\(?:forall|exists|nexists|neq|ne|leq|le|geq|ge|iff|Rightarrow|Leftarrow)\b"
    r"|非零|不等于零|不全为零|特征|可逆|首一|当且仅当|充分必要|必要条件|充分条件)"
)
_FIG_REF_RE = re.compile(r"%%FIG\d+%%|\\includegraphics(?:\[[^\]]*\])?\{[^}]+\}")
_MATH_CONTENT_LINE_RE = re.compile(r"(?:\$|\\\(|\\\[|\\begin\{(?:equation|align|gather|cases|pmatrix|bmatrix|vmatrix|matrix))")


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _extract_math_tokens(s: str) -> Counter:
    # 剥离注释行后再抽取，避免把 `% [已省略...]` 当成正文
    body = "\n".join(ln for ln in (s or "").splitlines() if not ln.lstrip().startswith("%"))
    return Counter(_MATH_SIG_TOKEN_RE.findall(body))


def _extract_conditions(s: str) -> Counter:
    body = "\n".join(ln for ln in (s or "").splitlines() if not ln.lstrip().startswith("%"))
    return Counter(_QUANTIFIER_COND_RE.findall(body))


def _deleted_math_lines(before: str, after: str) -> list[str]:
    """找出在 before 中存在（非注释且含数学内容）、但在 after 中被整行删掉或注释掉的行。"""
    b_math = [
        ln.strip() for ln in (before or "").splitlines()
        if ln.strip() and not ln.lstrip().startswith("%")
        and ln.strip() not in (r"\[", r"\]", "$$", "```", "```latex")
        and _MATH_CONTENT_LINE_RE.search(ln)
    ]
    a_math = [
        ln.strip() for ln in (after or "").splitlines()
        if ln.strip() and not ln.lstrip().startswith("%")
        and ln.strip() not in (r"\[", r"\]", "$$", "```", "```latex")
        and _MATH_CONTENT_LINE_RE.search(ln)
    ]
    # 仅当活跃数学行总数减少，或新增了 `% [已省略` 注释替换时，才判定为整行删除
    omitted_added = (after or "").count("% [已省略") > (before or "").count("% [已省略")
    if len(a_math) >= len(b_math) and not omitted_added:
        return []
    after_active = "\n".join(
        ln for ln in (after or "").splitlines() if not ln.lstrip().startswith("%")
    )
    after_flat_eq = _norm_ws(after_active).replace(r"\[", "$$").replace(r"\]", "$$")
    deleted: list[str] = []
    for st in b_math:
        probe = _norm_ws(st).replace(r"\[", "$$").replace(r"\]", "$$")
        probe_core = re.sub(r"\\(?:displaystyle|textstyle|quad|qquad|,|;|!)", "", probe)
        # 去掉定界符再查主体是否仍在活跃正文中（避免 $$x=1$$ -> \[\nx=1\n\] 误报）
        inner = probe_core.strip("$")
        if len(inner) >= 6 and inner[:24] not in after_flat_eq:
            deleted.append(st[:120])
    return deleted


def diff_stage(before: str, after: str, *, stage: str, rule: str = "") -> dict[str, Any]:
    """分析单次后处理步骤的内容变化并分级。"""
    if before == after:
        return {
            "stage": stage,
            "rule": rule or stage,
            "changed": False,
            "severity": "ok",
            "alerts": [],
            "dropped_math_lines": [],
            "fig_refs_before": len(_FIG_REF_RE.findall(before or "")),
            "fig_refs_after": len(_FIG_REF_RE.findall(after or "")),
        }

    alerts: list[str] = []
    severity = "ok"

    # 1. 检查图片引用丢失
    figs_b = len(_FIG_REF_RE.findall(before or ""))
    figs_a = len(_FIG_REF_RE.findall(after or ""))
    if figs_a < figs_b:
        alerts.append(f"figure_ref_lost: {figs_b} -> {figs_a}")
        severity = "critical"

    # 2. 检查完整数学行被删/被注释
    dropped_math = _deleted_math_lines(before, after)
    if dropped_math:
        alerts.append(f"math_line_deleted: {len(dropped_math)} 行")
        severity = "critical"

    # 3. 检查定理条件/量词减少
    cond_b = _extract_conditions(before)
    cond_a = _extract_conditions(after)
    lost_conds = {k: cond_b[k] - cond_a[k] for k in cond_b if cond_b[k] > cond_a[k]}
    if lost_conds:
        alerts.append(f"condition_or_quantifier_lost: {lost_conds}")
        if severity != "critical":
            severity = "high_risk"

    # 4. 检查公式系数/符号/上下标减少（忽略纯 $$->\[ 等价替换）
    tok_b = _extract_math_tokens(before)
    tok_a = _extract_math_tokens(after)
    lost_toks = {k: tok_b[k] - tok_a[k] for k in tok_b if tok_b[k] > tok_a[k]}
    if lost_toks:
        alerts.append(f"math_token_mutated_or_lost: {dict(list(lost_toks.items())[:8])}")
        if severity != "critical":
            severity = "high_risk"

    # 5. 若无任何数学/图片异常，归类为良性排版或口头禅清理
    if not alerts:
        if stage == "strip_fillers":
            alerts.append("filler_removed")
        else:
            alerts.append("benign_formatting_or_env")

    return {
        "stage": stage,
        "rule": rule or stage,
        "changed": True,
        "severity": severity,
        "alerts": alerts,
        "dropped_math_lines": dropped_math[:6],
        "fig_refs_before": figs_b,
        "fig_refs_after": figs_a,
        "chars_delta": len(after or "") - len(before or ""),
    }


def guard_step(
    before: str,
    after: str,
    *,
    stage: str,
    ledger: list[dict[str, Any]],
    rollback_on_critical: bool = True,
) -> tuple[str, dict[str, Any]]:
    """执行保护性差异检查：发现 critical 级数学行删除或图片丢失时尝试回滚保留原文。"""
    rec = diff_stage(before, after, stage=stage)
    if rec["severity"] == "critical" and rollback_on_critical:
        rec["rolled_back"] = True
        rec["alerts"].append("rolled_back_to_preserve_math_or_figure")
        ledger.append(rec)
        return before, rec
    rec["rolled_back"] = False
    if rec["changed"]:
        ledger.append(rec)
    return after, rec

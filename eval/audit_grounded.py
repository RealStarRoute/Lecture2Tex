#!/usr/bin/env python3
"""audit_grounded.py —— 严格、有依据的离线数学审计模块（不调用 06b）。

核心修复：
1. 严格区分审计状态（audit_status）：ok / truncated / invalid_json / empty_response /
   invalid_schema / api_error，绝不把解析失败或截断当成 0 错误！
2. 审计时同时传入：原始板书 OCR + 对应 ASR + source_ids + 本节生效数学约定 + 生成 TeX，
   确保 `模型误改正确板书` 必须给出原始公式与生成公式逐条对照；
3. 错误来源严格归为 9 类：
   原始板书错误 / OCR识别错误 / ASR转写错误 / 模型误改正确板书 / 模型凭空生成错误 /
   模型遗漏重要内容 / 后处理引入错误 / 审计误报 / 证据不足。
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

VALID_CATEGORIES = frozenset({"formula_error", "missing_condition", "proof_gap"})
VALID_SEVERITIES = frozenset({"severe", "minor"})
VALID_SOURCES = frozenset({
    "原始板书错误",
    "OCR识别错误",
    "ASR转写错误",
    "模型误改正确板书",
    "模型凭空生成错误",
    "模型遗漏重要内容",
    "后处理引入错误",
    "审计误报",
    "证据不足",
})

GROUNDED_AUDIT_SYSTEM = (
    "你是严格且客观的大学数学审稿专家。请对照【原始板书 OCR】【对应课堂 ASR】【本节生效数学约定】"
    "审查【生成后的 LaTeX 讲义】中的真实数学错误，严格输出合法 JSON（LaTeX 反斜杠双写为 \\\\），"
    "不要 markdown 代码围栏或额外解释。"
)

GROUNDED_AUDIT_USER = """\
请对照原始课堂证据，严格核查下面这节生成讲义中的**真实数学错误**：

评判纪律：
1. 只报告真实成立的数学错误，不要把排版/风格偏好当错误；若底域为数域默认特征为 0，勿误报正特征反例。
2. 若教师在 ASR/板书中明确本节只证明单向（如“先证必要性，充分性留作下节”），讲义如实标注教学范围属于正常课堂边界，不算 proof_gap。
3. 严禁在未对照下方【原始板书】的情况下臆断「模型误改正确板书」；凡标为 `模型误改正确板书`，必须同时填写 `original_formula`（原板书逐字）与 `generated_formula`（生成稿逐字）。
4. 每条错误的 `error_source` 必须从以下 9 项之一精确选择：
   `原始板书错误` | `OCR识别错误` | `ASR转写错误` | `模型误改正确板书` | `模型凭空生成错误` | `模型遗漏重要内容` | `后处理引入错误` | `审计误报` | `证据不足`

输出严格 JSON：
{{
  "errors": [
    {{
      "tex_line": 123,
      "category": "formula_error|missing_condition|proof_gap",
      "severity": "severe|minor",
      "error_source": "上述9类之一",
      "original_formula": "若涉及板书对照请填原板书公式，否则空串",
      "generated_formula": "生成稿对应公式，否则空串",
      "quote": "生成稿逐字片段（≤80字）",
      "reason": "简明数学理由与证据对照（≤140字）"
    }}
  ]
}}
若确认无真实数学错误，输出 `{{"errors": []}}`。

【本节生效数学约定】
{conventions}

【原始板书 OCR（含 source_id）】
{board}

【对应课堂 ASR（节选）】
{asr}

【生成后的 LaTeX 讲义（含行号）】
{tex}
"""


def parse_grounded_audit(raw_text: str, finish_reason: str | None = None) -> dict[str, Any]:
    """严格解析审计响应，绝不在解析失败/截断/空响应时静默返回 ok + []。"""
    s = (raw_text or "").strip()
    if not s:
        status = "truncated" if finish_reason == "length" else "empty_response"
        return {
            "audit_status": status,
            "parse_success": False,
            "finish_reason": finish_reason,
            "errors": [],
        }

    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    cands = [cleaned]
    m = re.search(r"\{.*\}", cleaned, re.S)
    if m and m.group(0) != cleaned:
        cands.append(m.group(0))

    obj = None
    for c in cands:
        for txt in (c, re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", c)):
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    obj = parsed
                    break
            except json.JSONDecodeError:
                continue
        if obj is not None:
            break

    if obj is None:
        status = "truncated" if finish_reason == "length" else "invalid_json"
        return {
            "audit_status": status,
            "parse_success": False,
            "finish_reason": finish_reason,
            "errors": [],
        }

    raw_errs = obj.get("errors")
    if not isinstance(raw_errs, list):
        return {
            "audit_status": "invalid_schema",
            "parse_success": False,
            "finish_reason": finish_reason,
            "errors": [],
        }

    validated: list[dict[str, Any]] = []
    for e in raw_errs:
        if not isinstance(e, dict):
            continue
        cat = str(e.get("category") or "").strip()
        if cat not in VALID_CATEGORIES:
            continue
        sev = str(e.get("severity") or "minor").strip().lower()
        if sev not in VALID_SEVERITIES:
            sev = "minor"
        src = str(e.get("error_source") or "证据不足").strip()
        if src not in VALID_SOURCES:
            src = "证据不足"
        validated.append({
            "tex_line": int(e.get("tex_line") or 0),
            "category": cat,
            "severity": sev,
            "error_source": src,
            "corrupted_correct_board": src == "模型误改正确板书",
            "original_formula": str(e.get("original_formula") or "")[:160],
            "generated_formula": str(e.get("generated_formula") or "")[:160],
            "quote": str(e.get("quote") or "")[:120],
            "reason": str(e.get("reason") or "")[:240],
        })

    if finish_reason == "length":
        return {
            "audit_status": "truncated",
            "parse_success": False,
            "finish_reason": finish_reason,
            "errors": validated,
        }

    return {
        "audit_status": "ok",
        "parse_success": True,
        "finish_reason": finish_reason,
        "errors": validated,
    }


def run_grounded_audit(
    *,
    tex: str,
    board: str,
    asr: str,
    conventions: str,
    chat_fn: Callable[[str, str], tuple[str, dict]],
    fallback_chat_fn: Callable[[str, str], tuple[str, dict]] | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """执行带原始证据对照的离线审计，解析失败或截断时自动重试（可选 fallback_chat_fn 防思考截断）。"""
    usr = (
        GROUNDED_AUDIT_USER
        .replace("{conventions}", (conventions or "无")[:2500])
        .replace("{board}", (board or "（无板书）")[:4500])
        .replace("{asr}", (asr or "（无语音）")[:4500])
        .replace("{tex}", tex)
    )
    total_cost = 0.0
    last_res: dict[str, Any] = {
        "audit_status": "api_error",
        "parse_success": False,
        "finish_reason": None,
        "errors": [],
        "audit_attempts": 0,
        "audit_cost": 0.0,
    }
    for attempt in range(1, max_attempts + 1):
        try:
            fn = fallback_chat_fn if (attempt >= 2 and fallback_chat_fn is not None) else chat_fn
            raw_txt, u = fn(GROUNDED_AUDIT_SYSTEM, usr)
            meta = (u or {}).get("_meta") or {}
            in_t = int(meta.get("prompt_tokens") or (u or {}).get("prompt_tokens") or 0)
            out_t = int(meta.get("completion_tokens") or (u or {}).get("completion_tokens") or 0)
            total_cost += (in_t * 1.0 + out_t * 4.0) / 1e6
            res = parse_grounded_audit(raw_txt, finish_reason=meta.get("finish_reason"))
            res["audit_attempts"] = attempt
            res["audit_cost"] = round(total_cost, 5)
            last_res = res
            if res["audit_status"] == "ok":
                return res
        except Exception as exc:
            last_res = {
                "audit_status": "api_error",
                "parse_success": False,
                "finish_reason": None,
                "errors": [],
                "audit_attempts": attempt,
                "audit_cost": round(total_cost, 5),
                "error_detail": str(exc)[:160],
            }
    return last_res

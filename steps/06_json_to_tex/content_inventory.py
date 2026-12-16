#!/usr/bin/env python3
"""content_inventory.py —— 确定性原始数学内容清单与三级公式保护（Stage 2，0 LLM 调用）。

职责：
1. 从分节后的 fuse/seg 确定性抽取紧凑内容索引（避免把完整板书重复塞进 Prompt 膨胀 Token）：
   M01 [定义] B005L002
   M02 [定理] B005L008–B005L015
2. 对板书公式按三级保护分类（strong / normal / unlocked），支持实验性
   `\\LectureFormula{M001}` 占位符解析与 6 项组装校验；
3. 输出 7 维覆盖线索（定义、定理前提、例题题干、例题答案、证明步骤、教师强调、插图）。
"""
from __future__ import annotations

import re
from typing import Any

_ENV_MAP = {
    "definition": ("定义", "required"),
    "theorem": ("定理", "required"),
    "lemma": ("引理", "required"),
    "proposition": ("命题", "required"),
    "corollary": ("推论", "required"),
    "example": ("例题", "required"),
    "remark": ("注记", "recommended"),
}
_PROOF_HINT_RE = re.compile(r"^(?:证|证明|Proof)[:：.\s]|\\begin\{proof\}")
_COUNTEREX_RE = re.compile(r"反例|不成立|未必|不能推广")
_ANSWER_RE = re.compile(r"答[:：]|答案|所以|因此|综上|得\s*\$")
_GARBAGE_FORMULA_RE = re.compile(r"(?:\[\?\]|\?\?\?|\\underline\{\s*\\hspace)")
_TEXT_ENV_PATTERNS: list[tuple[re.Pattern, str, str, str]] = [
    (re.compile(r"^(?:定义|Def(?:inition)?)\s*[\d一二三四五六七八九十.]*[:：.\s]?", re.I), "definition", "定义", "required"),
    (re.compile(r"^(?:定理|Thm|Theorem)\s*[\d一二三四五六七八九十.]*[:：.\s]?", re.I), "theorem", "定理", "required"),
    (re.compile(r"^(?:引理|Lemma)\s*[\d一二三四五六七八九十.]*[:：.\s]?", re.I), "lemma", "引理", "required"),
    (re.compile(r"^(?:命题|Prop(?:osition)?)\s*[\d一二三四五六七八九十.]*[:：.\s]?", re.I), "proposition", "命题", "required"),
    (re.compile(r"^(?:推论|Cor(?:ollary)?)\s*[\d一二三四五六七八九十.]*[:：.\s]?", re.I), "corollary", "推论", "required"),
    (re.compile(r"^(?:例\s*[\d一二三四五六七八九十]+|例题|Example\s*\d*)[:：.\s]?", re.I), "example", "例题", "required"),
]
_MATH_STRUCT_RE = re.compile(
    r"(?:=|\\neq|\\leq|\\geq|\\implies|\\iff|\\xrightarrow|\\sum|\\int|\\prod|\\lim|\\begin\{[pbvBV]?matrix\}|\\frac|\\sqrt)"
)


def _is_formula_row(row: dict) -> bool:
    """兼容 fuse.blocks（kind=='formula'）与 tier1/load_segments_tier1（is_latex==True）。"""
    if row.get("kind") == "formula":
        return True
    txt = str(row.get("text") or "").strip()
    if row.get("is_latex") and len(txt) >= 8 and _MATH_STRUCT_RE.search(txt):
        return True
    return False


def _infer_env_from_text(txt: str) -> tuple[str, str, str] | None:
    s = re.sub(r"^[①②③④⑤⑥⑦⑧⑨⑩\s]+", "", txt.strip())
    for pat, env_key, label, imp in _TEXT_ENV_PATTERNS:
        if pat.search(s):
            return env_key, label, imp
    return None


def _src_id(raw: Any) -> str:
    s = str(raw or "").strip()
    return s.split(":", 1)[1] if ":" in s else s


def classify_formula_protection(row: dict) -> str:
    """三级公式保护：strong / normal / unlocked。"""
    txt = str(row.get("text") or "").strip()
    if not txt or _GARBAGE_FORMULA_RE.search(txt):
        return "unlocked"
    if txt.count("{") != txt.count("}") or txt.count("$") % 2 == 1:
        return "unlocked"
    teaching = row.get("teaching") or {}
    has_conflict = any(
        isinstance(h, dict) and (h.get("evidence") == "mixed_delta" or h.get("role") == "unverified")
        for h in teaching.values()
    )
    if has_conflict:
        return "unlocked"
    is_ppt_or_verified = (
        str(row.get("src") or "").startswith("math:")
        or any(isinstance(h, dict) and h.get("mode") == "ppt" for h in teaching.values())
    )
    if is_ppt_or_verified and len(txt) >= 8:
        return "strong"
    return "normal"


def build_section_inventory(seg: dict, start_idx: int = 1) -> tuple[list[dict[str, Any]], int]:
    """为单节构建确定性紧凑数学内容清单，返回 (items, next_idx)。"""
    items: list[dict[str, Any]] = []
    idx = start_idx
    lines = seg.get("lines") or []

    for r in lines:
        txt = str(r.get("text") or "").strip()
        if not txt:
            continue
        sid = _src_id(r.get("src"))
        env = str(r.get("env") or "").strip().lower()
        t_val = r.get("t")
        teaching = r.get("teaching") or {}
        is_emph = any(isinstance(h, dict) and h.get("role") == "emphasis_candidate" for h in teaching.values())

        is_formula = _is_formula_row(r)
        text_env = _infer_env_from_text(txt) if env not in _ENV_MAP else None

        if env in _ENV_MAP:
            label, imp = _ENV_MAP[env]
            items.append({
                "id": f"M{idx:02d}",
                "type": env,
                "label": label,
                "source_ids": [sid] if sid else [],
                "timestamp": t_val,
                "preview": txt[:60],
                "importance": imp,
                "protection": classify_formula_protection(r),
                "raw_formula": txt if is_formula else "",
            })
            idx += 1
        elif text_env is not None:
            t_env, label, imp = text_env
            items.append({
                "id": f"M{idx:02d}",
                "type": t_env,
                "label": label,
                "source_ids": [sid] if sid else [],
                "timestamp": t_val,
                "preview": txt[:60],
                "importance": imp,
                "protection": classify_formula_protection(r),
                "raw_formula": txt if is_formula else "",
            })
            idx += 1
        elif _PROOF_HINT_RE.search(txt):
            items.append({
                "id": f"M{idx:02d}",
                "type": "proof_step",
                "label": "证明",
                "source_ids": [sid] if sid else [],
                "timestamp": t_val,
                "preview": txt[:60],
                "importance": "required",
                "protection": "normal",
                "raw_formula": "",
            })
            idx += 1
        elif _COUNTEREX_RE.search(txt):
            items.append({
                "id": f"M{idx:02d}",
                "type": "counterexample",
                "label": "反例/注意",
                "source_ids": [sid] if sid else [],
                "timestamp": t_val,
                "preview": txt[:60],
                "importance": "required",
                "protection": "normal",
                "raw_formula": "",
            })
            idx += 1
        elif is_formula and len(txt) >= 12:
            prot = classify_formula_protection(r)
            if prot == "strong" or is_emph or _MATH_STRUCT_RE.search(txt):
                items.append({
                    "id": f"M{idx:02d}",
                    "type": "formula",
                    "label": "重点公式" if (prot == "strong" or is_emph) else "关键公式",
                    "source_ids": [sid] if sid else [],
                    "timestamp": t_val,
                    "preview": txt[:60],
                    "importance": "required" if (prot == "strong" or is_emph) else "recommended",
                    "protection": prot,
                    "raw_formula": txt,
                })
                idx += 1
        elif is_emph:
            items.append({
                "id": f"M{idx:02d}",
                "type": "emphasis",
                "label": "教师强调",
                "source_ids": [sid] if sid else [],
                "timestamp": t_val,
                "preview": txt[:60],
                "importance": "required",
                "protection": "normal",
                "raw_formula": "",
            })
            idx += 1

    for k, fig in enumerate(seg.get("figures") or [], 1):
        items.append({
            "id": f"M{idx:02d}",
            "type": "figure",
            "label": "插图",
            "source_ids": [f"FIG{k}"],
            "fig_index": k,
            "fig_path": str(fig.get("path") or fig.get("file") or ""),
            "timestamp": fig.get("t"),
            "preview": str(fig.get("text") or "板书插图")[:40],
            "importance": "required",
            "protection": "strong",
            "raw_formula": "",
        })
        idx += 1

    return items, idx


def format_compact_inventory(items: list[dict[str, Any]], *, enable_formula_macro: bool = False) -> str:
    """生成极紧凑的必留内容索引（不重复粘贴完整板书，控制输入 Token 增量）。"""
    req = [it for it in items if it.get("importance") == "required"]
    if not req:
        # 若该节全是普通黑板公式（recommended），取前 10 条关键公式作为索引，避免静默返回空串
        req = [it for it in items if it.get("type") == "formula"][:10]
    if not req:
        return ""
    rows: list[str] = ["【本节必须覆盖的原始数学内容索引（原文见上方板书，不得无故省略）】"]
    for it in req[:20]:
        sids = ",".join(it.get("source_ids") or []) or "-"
        prot_tag = ""
        if it.get("type") == "formula":
            if it.get("protection") == "strong":
                prot_tag = " [强保护：默认保留原系数/符号/上下标]"
            elif it.get("protection") == "unlocked":
                prot_tag = " [无锁定：结合上下文核正]"
        if enable_formula_macro and it.get("type") == "formula" and it.get("protection") == "strong" and it.get("raw_formula"):
            rows.append(f"- {it['id']} [{it['label']}] {sids}{prot_tag}（可独立成行用 \\LectureFormula{{{it['id']}}} 引用）")
        else:
            rows.append(f"- {it['id']} [{it['label']}] {sids}{prot_tag}")
    return "\n".join(rows)


_FORMULA_MACRO_RE = re.compile(r"\\LectureFormula\{(M\d+)\}")


def resolve_formula_macros(tex: str, items: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    """实验性 M 组：在组装前解析 `\\LectureFormula{M01}` 并执行 6 项完整性检查。"""
    by_id = {it["id"]: it for it in items if it.get("raw_formula")}
    seen: list[str] = []
    unknown: list[str] = []
    duplicates: list[str] = []

    def _sub(m: re.Match) -> str:
        fid = m.group(1)
        if fid not in by_id:
            unknown.append(fid)
            return m.group(0)
        if fid in seen:
            duplicates.append(fid)
        seen.append(fid)
        raw = by_id[fid]["raw_formula"].strip()
        if raw.startswith(("$$", r"\[", r"\begin{")):
            return raw
        if raw.startswith("$") and raw.endswith("$") and raw.count("$") == 2:
            return f"\\[\n{raw[1:-1].strip()}\n\\]"
        return f"\\[\n{raw}\n\\]"

    resolved = _FORMULA_MACRO_RE.sub(_sub, tex)
    unresolved = _FORMULA_MACRO_RE.findall(resolved)
    strong_ids = [it["id"] for it in items if it.get("type") == "formula" and it.get("protection") == "strong" and it.get("raw_formula")]
    omitted_strong = [fid for fid in strong_ids if fid not in seen]
    report = {
        "resolved_count": len(seen),
        "unknown_ids": unknown,
        "duplicate_ids": duplicates,
        "unresolved_macros": unresolved,
        "omitted_strong_ids": omitted_strong,
    }
    return resolved, report


def _norm_math_expr(s: str) -> str:
    """规范化 LaTeX 公式以便识别等价排版（去空格、\\underline、\\left/\\right、外层 $）。"""
    x = (s or "").strip().strip("$")
    x = re.sub(r"\\(?:left|right|displaystyle|textstyle|mathrm|mathbf|operatorname)\b", "", x)
    x = re.sub(r"\\underline\{([^{}]+)\}", r"\1", x)
    x = x.replace(r"\Rightarrow", r"\implies").replace(r"\Leftrightarrow", r"\iff")
    x = re.sub(r"\s+", "", x)
    return x


def _classify_item_coverage(it: dict[str, Any], tex: str, tex_flat: str, tex_norm: str, fig_paths_in_tex: set[str]) -> str:
    """六级细粒度覆盖判定：exact_match / equivalent_match / partial_match / possible_corruption / missing / unknown。"""
    itype = it.get("type")
    if itype == "figure":
        k = it.get("fig_index")
        fp = str(it.get("fig_path") or "").strip()
        fname = fp.rsplit("/", 1)[-1] if fp else ""
        # 逐图精确匹配：占位符 %%FIGk%% 或该图文件名（不再用任意 \includegraphics 让所有图片全中）
        if k and f"%%FIG{k}%%" in tex:
            return "exact_match"
        if fname and any(fname in p for p in fig_paths_in_tex):
            return "exact_match"
        prev = str(it.get("preview") or "")
        zh_toks = re.findall(r"[\u4e00-\u9fff]{2,}", prev)
        if zh_toks and sum(1 for tok in zh_toks[:4] if tok in tex_flat) >= max(1, len(zh_toks[:4]) // 2):
            return "equivalent_match"
        return "missing"

    raw = str(it.get("raw_formula") or it.get("preview") or "").strip()
    if not raw:
        return "unknown"

    raw_flat = re.sub(r"\s+", "", raw.strip("$"))
    if len(raw_flat) >= 6 and raw_flat in tex_flat:
        return "exact_match"

    raw_norm = _norm_math_expr(raw)
    if len(raw_norm) >= 6 and raw_norm in tex_norm:
        return "equivalent_match"

    tokens = re.findall(r"\\[A-Za-z]+|[A-Za-z]_[A-Za-z0-9\{\}]+|[A-Za-z]\^[A-Za-z0-9\{\}]+|[\u4e00-\u9fff]{2,}", raw)
    if not tokens:
        # 缺乏可核验特征时标记为 unknown，绝不直接判命中
        return "unknown"

    sample_toks = tokens[:8]
    hit_cnt = sum(1 for tok in sample_toks if tok in tex_flat)
    ratio = hit_cnt / len(sample_toks)

    # 公式类专项：若变量/命令基本命中但数字/系数/指数明显不符，标为 possible_corruption
    if itype == "formula" and ratio >= 0.5:
        nums = set(re.findall(r"(?<![A-Za-z_])\d+", raw))
        if nums and not any(n in tex_flat for n in nums):
            return "possible_corruption"
        return "partial_match"
    if ratio >= 0.5:
        return "partial_match"
    if hit_cnt > 0:
        return "possible_corruption" if itype == "formula" else "partial_match"
    return "missing"


_COV_STATUSES = (
    "exact_match",
    "equivalent_match",
    "partial_match",
    "possible_corruption",
    "missing",
    "unknown",
)


def score_inventory_coverage(tex: str, items: list[dict[str, Any]]) -> dict[str, Any]:
    """输出 7 类 × 6 级细粒度覆盖统计（exact/equivalent/partial/possible_corruption/missing/unknown）。"""
    t = tex or ""
    t_flat = re.sub(r"\s+", "", t)
    t_norm = _norm_math_expr(t)
    fig_paths_in_tex = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", t))

    buckets = {
        "definition": [it for it in items if it["type"] == "definition"],
        "theorem_like": [it for it in items if it["type"] in ("theorem", "lemma", "proposition", "corollary")],
        "condition": [it for it in items if it["type"] in ("emphasis", "counterexample")],
        "formula": [it for it in items if it["type"] == "formula"],
        "example": [it for it in items if it["type"] == "example"],
        "proof_step": [it for it in items if it["type"] == "proof_step"],
        "figure": [it for it in items if it["type"] == "figure"],
    }
    out: dict[str, Any] = {}
    for k, arr in buckets.items():
        counts = {st: 0 for st in _COV_STATUSES}
        miss_arr: list[dict[str, Any]] = []
        corrupt_arr: list[dict[str, Any]] = []
        for it in arr:
            st = _classify_item_coverage(it, t, t_flat, t_norm, fig_paths_in_tex)
            counts[st] += 1
            if st == "missing":
                miss_arr.append(it)
            elif st == "possible_corruption":
                corrupt_arr.append(it)
        known_total = len(arr) - counts["unknown"]
        verified_hit = counts["exact_match"] + counts["equivalent_match"] + counts["partial_match"]
        out[k] = {
            "hit": verified_hit,
            "total": len(arr),
            "known_total": known_total,
            "rate": round(verified_hit / known_total, 3) if known_total else None,
            "status_counts": counts,
            "missed_samples": [
                {"id": m.get("id"), "source_ids": m.get("source_ids"), "preview": m.get("preview")}
                for m in miss_arr[:5]
            ],
            "corruption_samples": [
                {"id": c.get("id"), "source_ids": c.get("source_ids"), "preview": c.get("preview")}
                for c in corrupt_arr[:5]
            ],
        }
    return out

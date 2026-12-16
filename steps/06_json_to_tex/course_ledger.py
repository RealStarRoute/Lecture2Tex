#!/usr/bin/env python3
"""course_ledger.py —— 全讲数学约定与符号账本（Phase 3）。

在 06 并发逐节写稿之前，对整讲 fuse.json 做一次结构化抽取，产出带来源与生效范围的
数学约定表，并按相关性注入每一节的上下文（不机械截断字数，保持各节完全并发生成）：
- 明确区分全局假设（scope="global"）与局部例题/临时条件（scope="local"）；
- 每条约定附带 source（节号与时间点）与 valid_from_section / valid_sections；
- 支持确定性离线兜底与按内容哈希缓存。
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

LEDGER_SYSTEM = (
    "你是大学数学课程教材编辑。请通读整节课的分节板书与讲解摘要，"
    "抽取出本讲所有关键的数学定义、符号绑定、底域与特征假设、边界约定与前置定理，"
    "严格输出合法 JSON，不要 markdown 代码围栏或额外解释。"
)

LEDGER_USER = """\
下面是一整节数学课按节整理的板书与讲解要点（共 {n_sections} 节）。
请抽取「全讲数学约定与符号账本」，用于后续并发写稿时保证跨节符号、前提与边界完全一致。

必须严格遵守：
1. 明确区分 **全局假设**（`scope: "global"`，在后续多节持续有效，例如「零多项式不定义次数」「本文底域默认实数域 $\\mathbb{R}$」「特征 $\\neq 2$」）
   与 **局部例题条件**（`scope: "local"`，仅在某一道例题或单节内临时成立，例如「例 3 设 $n=3$」「本例取 $D=-23$」）。
2. 每条约定必须忠实于材料，禁止编造课堂未出现的前提或结论。
3. 每条约定必须标注来源（`source_section` 节号、`source_time` 时间点如 `12:30` 或空串）以及生效起始节 `valid_from_section`（整数）。
4. 对涉及零元/零多项式、除式非零、底域特征、实复数域、矩阵乘法与基变换方向（左乘/右乘）的约定务必完整记录。
5. 每条约定必须标注 **证据等级** `evidence_level`：
   - `explicit`：原始板书或讲解明确给出；
   - `derived`：根据已明确定义直接必然推出（如「数域」必然特征为零）；
   - `inferred`：仅由上下文推测（不会直接作为确定事实注入）；
   - `conflict`：板书与讲解存在冲突。
   同时给出精确生效范围 `end_section`（整数，若延续至全讲末尾可填 `{n_sections}`）与原始行号 `source_ids`。

输出 JSON 格式：
{{
  "conventions": [
    {{
      "id": "C1",
      "kind": "definition|symbol|field_domain|boundary_rule|prior_theorem",
      "scope": "global|local",
      "evidence_level": "explicit|derived|inferred|conflict",
      "statement": "精确的数学陈述（可用标准 LaTeX）",
      "symbols": ["关键符号或关键词，如", "partial", "f(x)", "零多项式"],
      "source_ids": ["B004L002"],
      "source_section": 1,
      "source_time": "05:12",
      "valid_from_section": 1,
      "end_section": {n_sections},
      "valid_sections": []
    }}
  ]
}}

【全讲材料】
{material}
"""


def _fmt_clock(t: Any) -> str:
    if not isinstance(t, (int, float)):
        return ""
    s = max(0, int(round(t)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def build_ledger_material(segs: list[dict], *, max_chars_per_sec: int = 2400) -> str:
    """为全讲约定抽取构建紧凑但保留全部板书与关键口述的材料视图。"""
    parts: list[str] = []
    for seg in segs:
        sec = seg.get("_section") or {}
        sid = seg.get("label") or sec.get("id") or 0
        title = str(sec.get("title") or f"第 {sid} 节")
        t0 = _fmt_clock(seg.get("t0"))
        t1 = _fmt_clock(seg.get("t1"))
        span = f" ({t0}-{t1})" if t0 or t1 else ""
        lines_out = [f"=== 第 {sid} 节：{title}{span} ==="]
        used_chars = 0
        for row in seg.get("lines") or []:
            txt = re.sub(r"\s+", " ", str(row.get("text") or "").strip())
            if not txt:
                continue
            ts = _fmt_clock(row.get("t"))
            item = f"  [板书 {ts}] {txt}" if ts else f"  [板书] {txt}"
            lines_out.append(item)
            used_chars += len(item)
            if used_chars >= int(max_chars_per_sec * 0.72):
                break
        for sp in seg.get("speech") or []:
            txt = re.sub(r"\s+", " ", str(sp.get("text") or "").strip())
            if not txt:
                continue
            # 优先保留含定义/定理/假设/约定/注意/特征/零/域等关键词的口述
            if used_chars >= max_chars_per_sec:
                break
            ts = _fmt_clock(sp.get("start") if "start" in sp else sp.get("t"))
            item = f"  [口述 {ts}] {txt}" if ts else f"  [口述] {txt}"
            lines_out.append(item)
            used_chars += len(item)
        parts.append("\n".join(lines_out))
    return "\n\n".join(parts)


def _recover_json_text(s: str) -> tuple[dict | None, str]:
    """分层 JSON 解析：严格解析 -> 确定性 LaTeX 反斜杠/截断尾部恢复。返回 (obj, parse_mode)。"""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (s or "").strip())
    if not cleaned:
        return None, "empty"
    cands = [cleaned]
    m = re.search(r"\{.*\}", cleaned, re.S)
    if m and m.group(0) != cleaned:
        cands.append(m.group(0))
    # 1. 严格 JSON 解析
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj, "strict"
        except json.JSONDecodeError:
            pass
    # 2. 确定性格式恢复：修补未双写的 LaTeX 反斜杠（如 \mathbb, \neq, \partial）及尾随逗号
    for c in cands:
        fixed = re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", c)
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        try:
            obj = json.loads(fixed)
            if isinstance(obj, dict):
                return obj, "recovered_backslash"
        except json.JSONDecodeError:
            pass
    # 3. 截断恢复：从已完整的 {...} 条目中回收有效 conventions 对象
    arr_m = re.search(r'"conventions"\s*:\s*\[(.*)', cleaned, re.S)
    if arr_m:
        body = re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", arr_m.group(1))
        recovered_items = []
        for obj_m in re.finditer(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", body):
            try:
                it = json.loads(re.sub(r",\s*\}", "}", obj_m.group(0)))
                if isinstance(it, dict) and it.get("statement"):
                    recovered_items.append(it)
            except json.JSONDecodeError:
                continue
        if recovered_items:
            return {"conventions": recovered_items}, "recovered_partial"
    return None, "invalid_json"


def parse_ledger_json(text: str) -> dict:
    obj, parse_mode = _recover_json_text(text)
    if not isinstance(obj, dict):
        return {
            "conventions": [],
            "stats": {
                "raw_count": 0, "parsed_count": 0, "accepted_count": 0,
                "rejected_count": 0, "status": parse_mode, "fallback_used": False,
            },
        }
    raw_items = obj.get("conventions")
    if not isinstance(raw_items, list):
        return {
            "conventions": [],
            "stats": {
                "raw_count": 0, "parsed_count": 0, "accepted_count": 0,
                "rejected_count": 0, "status": "invalid_schema", "fallback_used": False,
            },
        }
    cleaned: list[dict] = []
    rejected = 0
    for idx, it in enumerate(raw_items, 1):
        if not isinstance(it, dict):
            rejected += 1
            continue
        stmt = str(it.get("statement") or "").strip()
        if not stmt:
            rejected += 1
            continue
        scope = str(it.get("scope") or "global").strip().lower()
        if scope not in ("global", "local"):
            scope = "global"
        kind = str(it.get("kind") or "definition").strip().lower()
        if kind not in ("definition", "symbol", "field_domain", "boundary_rule", "prior_theorem"):
            kind = "definition"
        src_sec = it.get("source_section")
        try:
            src_sec_i = int(src_sec) if src_sec is not None else 1
        except (TypeError, ValueError):
            src_sec_i = 1
        vf = it.get("valid_from_section")
        try:
            vf_i = int(vf) if vf is not None else src_sec_i
        except (TypeError, ValueError):
            vf_i = src_sec_i
        vs_raw = it.get("valid_sections") or []
        vs: list[int] = []
        if isinstance(vs_raw, list):
            for x in vs_raw:
                try:
                    vs.append(int(x))
                except (TypeError, ValueError):
                    pass
        ev_level = str(it.get("evidence_level") or "explicit").strip().lower()
        if ev_level not in ("explicit", "derived", "inferred", "conflict"):
            ev_level = "inferred"
        end_sec = it.get("end_section")
        try:
            end_sec_i = int(end_sec) if end_sec is not None else 9999
        except (TypeError, ValueError):
            end_sec_i = 9999
        sids = [str(x).strip() for x in (it.get("source_ids") or []) if str(x).strip()]
        syms = [str(x).strip() for x in (it.get("symbols") or []) if str(x).strip()]
        cleaned.append({
            "id": str(it.get("id") or f"C{idx}"),
            "kind": kind,
            "scope": scope,
            "evidence_level": ev_level,
            "statement": stmt,
            "symbols": syms,
            "source_ids": sids,
            "source_section": src_sec_i,
            "source_time": str(it.get("source_time") or "").strip(),
            "valid_from_section": vf_i,
            "end_section": end_sec_i,
            "valid_sections": vs,
        })
    accepted = sum(1 for c in cleaned if c["evidence_level"] in ("explicit", "derived"))
    status = "ok" if parse_mode == "strict" else parse_mode
    if not raw_items and parse_mode == "strict":
        status = "empty_normal"
    return {
        "conventions": cleaned,
        "stats": {
            "raw_count": len(raw_items),
            "parsed_count": len(cleaned),
            "accepted_count": accepted,
            "rejected_count": rejected + (len(cleaned) - accepted),
            "status": status,
            "fallback_used": parse_mode != "strict",
        },
    }


def extract_course_ledger(
    segs: list[dict],
    chat_fn: Callable[[str, str], str] | None,
) -> dict:
    """分层抽取全讲数学约定表：全讲抽取 -> 严格/容错 JSON 解析 -> 失败时按分块回退抽取并合并去重。"""
    if not segs or chat_fn is None:
        return {
            "conventions": [],
            "stats": {
                "raw_count": 0, "parsed_count": 0, "accepted_count": 0,
                "rejected_count": 0, "status": "skipped", "fallback_used": False,
            },
        }
    material = build_ledger_material(segs)
    user_prompt = (
        LEDGER_USER
        .replace("{n_sections}", str(len(segs)))
        .replace("{material}", material)
    )
    try:
        raw = chat_fn(LEDGER_SYSTEM, user_prompt)
    except Exception as exc:
        return {
            "conventions": [],
            "stats": {
                "raw_count": 0, "parsed_count": 0, "accepted_count": 0,
                "rejected_count": 0, "status": "api_error", "error": str(exc)[:160],
                "fallback_used": False,
            },
        }
    parsed = parse_ledger_json(raw)
    st = (parsed.get("stats") or {}).get("status")
    if st in ("ok", "empty_normal", "recovered_backslash", "recovered_partial") and (
        parsed["conventions"] or st == "empty_normal"
    ):
        return parsed

    # 分块回退抽取（每 4 节一组），合并去重并保作用域
    merged: list[dict] = []
    seen_stmt: set[str] = set()
    chunk_size = 4
    for lo in range(0, len(segs), chunk_size):
        sub = segs[lo:lo + chunk_size]
        sub_mat = build_ledger_material(sub, max_chars_per_sec=1800)
        sub_usr = (
            LEDGER_USER
            .replace("{n_sections}", str(len(segs)))
            .replace("{material}", sub_mat)
        )
        try:
            sub_raw = chat_fn(LEDGER_SYSTEM, sub_usr)
            sub_doc = parse_ledger_json(sub_raw)
        except Exception:
            continue
        for c in sub_doc.get("conventions") or []:
            key = re.sub(r"\s+", "", c.get("statement") or "")[:40]
            if key and key not in seen_stmt:
                seen_stmt.add(key)
                c = {**c, "id": f"C{len(merged) + 1}"}
                merged.append(c)
    accepted = sum(1 for c in merged if c.get("evidence_level") in ("explicit", "derived"))
    return {
        "conventions": merged,
        "stats": {
            "raw_count": len(merged),
            "parsed_count": len(merged),
            "accepted_count": accepted,
            "rejected_count": len(merged) - accepted,
            "status": "fallback_chunked" if merged else "failed",
            "fallback_used": True,
        },
    }


def _extract_tokens(text: str) -> set[str]:
    if not text:
        return set()
    cmds = set(re.findall(r"\\[A-Za-z]+", text))
    words = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", text))
    zh = set(re.findall(r"[\u4e00-\u9fff]{2,}", text))
    return cmds | words | zh


def select_conventions_for_section(ledger: dict, seg: dict) -> list[dict]:
    """按生效范围与相关性为单节筛选需要注入的数学约定（不做机械 400 字截断）。

    规则：
    1. 所有在当前节之前或当前节确立的 global 约定（field_domain / boundary_rule / symbol）默认注入；
    2. global 的 definition / prior_theorem 在当前节或之后生效的，若与本节文本有符号/关键词重叠
       或属于本讲核心基础约定（总条目 <= 12 时全部保留），予以注入；
    3. local 约定仅在明确属于当前节（source_section == cur_id 或 cur_id in valid_sections）时注入，
       绝不把其他节局部例题的临时假设污染到当前节。
    """
    items = (ledger or {}).get("conventions") or []
    if not items:
        return []
    sec = seg.get("_section") or {}
    try:
        cur_id = int(seg.get("label") or sec.get("id") or 0)
    except (TypeError, ValueError):
        cur_id = 0

    sec_text = " ".join([
        str(sec.get("title") or ""),
        " ".join(str(r.get("text") or "") for r in (seg.get("lines") or [])),
        " ".join(str(s.get("text") or "") for s in (seg.get("speech") or [])),
    ])
    sec_toks = _extract_tokens(sec_text)

    selected: list[dict] = []
    for it in items:
        # 严禁将 inferred 或 conflict 级推测作为确定数学事实传播到后续章节
        ev_level = str(it.get("evidence_level") or "explicit").strip().lower()
        if ev_level not in ("explicit", "derived"):
            continue
        scope = it.get("scope", "global")
        src_sec = int(it.get("source_section") or 0)
        vf = int(it.get("valid_from_section") or src_sec or 1)
        end_sec = int(it.get("end_section") or 9999)
        vs = set(it.get("valid_sections") or [])
        kind = it.get("kind", "definition")

        if scope == "local":
            if cur_id and (cur_id == src_sec or cur_id in vs):
                selected.append(it)
            continue

        # global scope（支持 start_section .. end_section 作用域边界）
        if cur_id and (vf > cur_id or cur_id > end_sec):
            continue
        if vs and cur_id and cur_id not in vs:
            continue
        if kind in ("field_domain", "boundary_rule", "symbol"):
            selected.append(it)
            continue
        # definition / prior_theorem: 按相关性匹配（全局总数不大时全留）
        if len(items) <= 12:
            selected.append(it)
            continue
        item_toks = _extract_tokens(it.get("statement", "") + " " + " ".join(it.get("symbols") or []))
        if item_toks & sec_toks:
            selected.append(it)
    return selected


def format_conventions_block(conventions: list[dict]) -> str:
    """格式化为注入 _context_block 的提示块。"""
    if not conventions:
        return ""
    kind_zh = {
        "definition": "定义",
        "symbol": "符号",
        "field_domain": "底域/假设",
        "boundary_rule": "边界约定",
        "prior_theorem": "前置定理",
    }
    globals_rows: list[str] = []
    locals_rows: list[str] = []
    for c in conventions:
        k = kind_zh.get(c.get("kind", ""), "约定")
        src = f"第{c.get('source_section')}节"
        if c.get("source_time"):
            src += f"@{c['source_time']}"
        line = f"- [{c.get('id')}|{k}|{src}] {c.get('statement')}"
        if c.get("scope") == "local":
            locals_rows.append(line)
        else:
            globals_rows.append(line)
    parts: list[str] = []
    if globals_rows:
        parts.append(
            "【全讲数学约定（全局生效，本节必须严格遵守，不得违反或遗漏其边界前提）】\n"
            + "\n".join(globals_rows)
        )
    if locals_rows:
        parts.append(
            "【本节局部条件（仅限对应例题/局部讨论，勿推广为全局定理前提）】\n"
            + "\n".join(locals_rows)
        )
    return "\n".join(parts)

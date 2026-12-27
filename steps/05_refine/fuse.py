r"""fuse.py — L4: assemble sections, repair text, and write fuse.json / audit.

Design rules from ``ASR与OCR互证方案.md``:

* inputs are evidence; they are never overwritten by default;
* the model may choose ids and rewrite text, but not write timestamps;
* every changed item is in ``fuse.audit.json``;
* if the model is absent or returns garbage, fall back to deterministic blocks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import guard as guard_mod
from align import AlignedLine, align_all, llm_workers
from ingest import InputBundle, InputError, Section, inspect, load_inputs
from llm import make_client

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ALLOWED_KINDS = {"title", "text", "formula", "example", "figure", "speech"}
MAX_EVIDENCE_TOKENS = 2200


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _token_estimate(text: str) -> int:
    cjk = sum(1 for ch in text if "\u3400" <= ch <= "\u9fff")
    words = len(text.split())
    return max(1, int(cjk * 1.05 + words * 1.3))


def _quality_rank(q: str) -> int:
    return {"phrase": 0, "unit": 1, "interpolated": 2, "board_only": 3,
            "unknown": 4}.get(q, 4)


def _worst_quality(qs: list[str]) -> str:
    return max(qs, key=_quality_rank) if qs else "unknown"


def _correct(text: str, source: str, terms: list[dict],
             corrections: list[dict], where: str) -> str:
    new, subs = guard_mod.apply_terms_to_text(text, source, terms)
    for s in subs:
        corrections.append({"where": where, "source": source, **s})
    return new


def _guard_report(bundle: InputBundle, lexicon_dir: Path,
                  hotwords_path: str | None = None) -> tuple[dict, dict, list[dict]]:
    lex = guard_mod.load_lexicon(lexicon_dir)
    hw_path = guard_mod.find_hotwords(hotwords_path)
    hotwords = guard_mod.load_hotwords(hw_path)
    report = guard_mod.analyze(
        bundle.raw_asr, bundle.raw_ocr, lex, hotwords,
        {"asr": bundle.source_paths.get("asr", ""),
         "ocr": bundle.source_paths.get("ocr", bundle.source_paths.get("boards", "")),
         "hotwords": str(hw_path) if hw_path else ""},
        hotwords_found=hw_path is not None)
    return lex, report, list(report.get("findings", []))


def _evidence(section: Any, rows: list[AlignedLine], unit_map: dict[str, Any],
              terms: list[dict], corrections: list[dict],
              section_units: list[Any] | None = None) -> list[dict]:
    """Build the evidence pool as a union, not an intersection.

    OCR lines are always included.  ASR units are always included when the
    caller passes section_units (the units assigned to this section);
    matched records whether a unit was linked to a board line, but unmatched
    speech is not discarded.  OCR lines without an ASR match stay in the pool.
    """
    out: list[dict] = []
    matched_asr: dict[str, list[str]] = {}
    for row in rows:
        for uid in row.unit_ids:
            matched_asr.setdefault(uid, []).append(row.line.key)

    for row in rows:
        src = f"ocr:{row.line.key}"
        # Formulas stay byte-for-byte; only prose is passed through the lexicon.
        text = (row.line.text if row.line.is_formula else
                _correct(row.line.text, "ocr", terms, corrections, src))
        out.append({
            "id": src, "kind": "formula" if row.line.is_formula else "text",
            "text": text, "t": row.t, "t_span": row.t_span,
            "time_quality": row.time_quality, "src": src,
            # 定位信息（板 + 板内 bbox）：档2 批注、⑥ 嵌图、人工核对都要用
            "board": row.line.board, "bbox": row.line.bbox,
            "matched": bool(row.unit_ids), "matched_units": list(row.unit_ids),
        })

    if section_units is None:
        chosen = [unit_map[u] for u in sorted(matched_asr) if u in unit_map]
    else:
        chosen = list(section_units)
    for u in chosen:
        src = f"asr:{u.id}"
        linked = matched_asr.get(u.id, [])
        text = _correct(u.text, "asr", terms, corrections, src)
        out.append({
            "id": src, "kind": "speech", "text": text, "t": u.start,
            "t_span": [u.start, u.end], "time_quality": "unit", "src": src,
            "matched": bool(linked), "matched_lines": linked,
            "role": "corroborated" if linked else "speech_only",
        })
    out.sort(key=lambda x: (x["t"] is None, x["t"] or 0.0,
                            0 if x["kind"] != "speech" else 1))
    return out


def _fallback_blocks(section: Any, evidence: list[dict]) -> list[dict]:
    blocks: list[dict] = []
    for e in evidence:
        blocks.append({
            "kind": e["kind"], "text": e["text"],
            "src": e["src"], "sources": [e["src"]],
            "t": e["t"], "t_span": e["t_span"],
            "time_quality": e["time_quality"],
            **({"board": e["board"], "bbox": e["bbox"]}
               if e.get("board") or e.get("bbox") else {}),
        })
    return blocks


def _chunk_evidence(evidence: list[dict],
                    limit: int = MAX_EVIDENCE_TOKENS) -> list[list[dict]]:
    """按粗略 token 预算切 evidence；8192 上下文下给 prompt 留足余量。"""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    used = 0
    for e in evidence:
        n = _token_estimate(e.get("text", ""))
        if cur and used + n > limit:
            chunks.append(cur)
            cur, used = [], 0
        cur.append(e)
        used += n
    if cur:
        chunks.append(cur)
    return chunks or [[]]


def _validate_blocks(raw: Any, evidence: list[dict],
                     warnings: list[dict],
                     corrections: list[dict] | None = None) -> tuple[str | None, list[dict]]:
    if not isinstance(raw, dict):
        return None, []
    title = raw.get("title") if isinstance(raw.get("title"), str) else None
    blocks_raw = raw.get("blocks")
    if not isinstance(blocks_raw, list):
        return title, []
    by_src = {e["src"]: e for e in evidence}
    out: list[dict] = []
    for i, b in enumerate(blocks_raw):
        if not isinstance(b, dict):
            continue
        kind = str(b.get("kind") or "text")
        if kind not in ALLOWED_KINDS:
            warnings.append({"level": "warn", "code": "llm_bad_kind",
                             "detail": f"block {i}: unknown kind {kind!r}"})
            kind = "text"
        srcs = b.get("src") or b.get("sources") or b.get("line_ids") or b.get("unit_ids") or []
        if isinstance(srcs, str):
            srcs = [srcs]
        if not isinstance(srcs, list):
            srcs = []
        srcs = [str(x) for x in srcs]
        valid = list(dict.fromkeys(x for x in srcs if x in by_src))
        invalid = [x for x in srcs if x not in by_src]
        if not valid or invalid:
            warnings.append({"level": "warn", "code": "llm_bad_src",
                             "detail": f"block {i}: invalid or missing sources in {srcs}"})
            continue
        text = b.get("text")
        if not isinstance(text, str) or not text.strip():
            text = "\n".join(by_src[x]["text"] for x in valid)
        formula_sources = [x for x in valid if by_src[x]["kind"] == "formula"]
        if formula_sources or kind == "formula":
            # A source id alone does not prove that its formula survived.
            # Reject altered/relabelled/merged formulas; the union guard will
            # restore each original source with its own time and coordinates.
            exact = (kind == "formula" and len(valid) == 1
                     and formula_sources == valid
                     and text.strip() == by_src[valid[0]]["text"].strip())
            if not exact:
                warnings.append({
                    "level": "warn", "code": "llm_formula_rejected",
                    "detail": f"block {i}: formula changed, merged, relabelled "
                              f"or unsupported; restoring evidence {valid}"})
                if corrections is not None:
                    corrections.append({
                        "where": "llm:" + valid[0], "action": "rejected",
                        "reason": "formula_integrity", "sources": valid,
                        "before": [{"src": x, "text": by_src[x]["text"]} for x in valid],
                        "after": text, "kind": kind})
                continue
            text = by_src[valid[0]]["text"]
        else:
            text = text.strip()
            before = "\n".join(by_src[x]["text"] for x in valid)
            if corrections is not None and text != before:
                corrections.append({
                    "where": "llm:" + valid[0], "action": "rewritten",
                    "sources": valid,
                    "before": [{"src": x, "text": by_src[x]["text"]} for x in valid],
                    "after": text, "kind": kind})
        ts = [by_src[x]["t"] for x in valid if by_src[x]["t"] is not None]
        spans = [by_src[x]["t_span"] for x in valid if by_src[x]["t_span"]]
        out.append({
            "kind": kind, "text": text, "src": valid[0],
            "sources": valid, "t": min(ts) if ts else None,
            "t_span": [min(s[0] for s in spans), max(s[1] for s in spans)] if spans else None,
            "time_quality": _worst_quality([by_src[x]["time_quality"] for x in valid]),
        })
    return title, out


def _assemble_section(section: Any, rows: list[AlignedLine], unit_map: dict[str, Any],
                      terms: list[dict], corrections: list[dict], llm: Any | None,
                      warnings: list[dict],
                      section_units: list[Any] | None = None) -> dict:
    evidence = _evidence(section, rows, unit_map, terms, corrections, section_units)
    title = _correct(section.title, "ocr", terms, corrections,
                     f"section:{section.id}:title")
    blocks: list[dict] = []
    title_from_llm = False
    if llm is not None and evidence and hasattr(llm, "integrate_section"):
        chunks = _chunk_evidence(evidence)
        if len(chunks) > 1:
            warnings.append({
                "level": "warn", "code": "evidence_chunked",
                "detail": f"section {section.id}: evidence split into "
                          f"{len(chunks)} chunks"})
        for ci, chunk in enumerate(chunks, 1):
            raw = llm.integrate_section({
                "section": section.to_dict(), "evidence": chunk,
                "chunk": {"index": ci, "total": len(chunks)},
            })
            title2, part = _validate_blocks(raw, chunk, warnings, corrections)
            if title2 and not title_from_llm:
                title = _correct(title2, "ocr", terms, corrections,
                                 f"section:{section.id}:title")
                title_from_llm = True
            blocks.extend(part)
        # 跨 chunk 去重（同一来源被模型重复输出时只保留一次）
        seen: set[tuple] = set()
        deduped: list[dict] = []
        for b in blocks:
            key = (b.get("kind"), b.get("text"), tuple(b.get("sources") or []))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(b)
        blocks = deduped
    if not blocks:
        blocks = _fallback_blocks(section, evidence)
    else:
        # LLM 可能把证据里的错形原样抄回来；公式保持原样，其余块再过一遍词库。
        for b in blocks:
            if b.get("kind") == "formula":
                continue
            src_kind = "asr" if b.get("kind") == "speech" else "ocr"
            b["text"] = _correct(b.get("text", ""), src_kind, terms, corrections,
                                 "llm:" + b.get("src", ""))
        # LLM 块只带 sources id；把 OCR 来源的板/bbox 回填，保证定位信息不断链
        line_meta = {f"ocr:{r.line.key}": {"board": r.line.board, "bbox": r.line.bbox}
                     for r in rows}
        for b in blocks:
            if b.get("board") or b.get("bbox") or b.get("kind") == "speech":
                continue
            for s in [b.get("src")] + list(b.get("sources") or []):
                meta = line_meta.get(str(s))
                if meta:
                    if meta.get("board"):
                        b["board"] = meta["board"]
                    if meta.get("bbox"):
                        b["bbox"] = meta["bbox"]
                    break
    # Union guard: the model may merge/rewrite evidence, but it may not make
    # the union smaller by silently dropping a source.  Anything it left out
    # is appended deterministically.  This is what turns intersection-only
    # behaviour into a real union without trusting the LLM.
    used_sources = {x for b in blocks for x in (b.get("sources") or [b.get("src")]) if x}
    missing = [e for e in evidence if e["src"] not in used_sources]
    for block in _fallback_blocks(section, missing):
        block["added_by"] = "union_guard"
        blocks.append(block)
    if missing:
        warnings.append({
            "level": "info", "code": "union_guard_added",
            "detail": f"section {section.id}: kept {len(missing)} evidence item(s) "
                      f"the model omitted"})
        blocks.sort(key=lambda b: (b.get("t") is None, b.get("t") or 0.0,
                                   0 if b.get("kind") != "speech" else 1))

    # Preserve per-source evidence even for merged blocks and union-guard repairs.
    hints = {"ocr:" + r.line.key: r.line.teaching for r in rows if r.line.teaching}
    for block in blocks:
        refs = block.get("sources") or [block.get("src")]
        evidence_by_line = {key: hints[key] for key in refs if key in hints}
        if evidence_by_line:
            block["teaching"] = evidence_by_line

    ts = [b["t"] for b in blocks if b.get("t") is not None]
    # 节跨度取**节窗口**（板级回溯窗口 / 相邻节边界），不是块的 min/max：
    # 块少时 min/max 会把跨度塌成一个点（实测 4/10 节 t_start==t_end），
    # 档1 的 t=a--as 标题因此误导。窗口未知时才退回块范围。
    if section.unknown_time or section.t_end is None:
        t_start = min(ts) if ts else section.t_start
        t_end = max(ts) if ts else section.t_end
    else:
        t_start, t_end = float(section.t_start), float(section.t_end)
        if t_end <= t_start and ts:              # 窗口退化时用块范围兜底
            t_start, t_end = min(ts), max(ts)
    for b in blocks:
        b["token_estimate"] = _token_estimate(b.get("text", ""))
    used = sorted({x for b in blocks for x in b.get("sources", [])})
    title_src = blocks[0].get("sources", [])[:2] if blocks else []
    title_t = blocks[0].get("t") if blocks else None
    return {
        "id": section.id, "title": title,
        "title_evidence": {"sources": title_src or used[:2],
                           "t": title_t if title_t is not None else t_start},
        "t_start": round(float(t_start), 3),
        "t_end": round(float(max(t_start, t_end)), 3),
        "boards": section.boards,
        "token_estimate": sum(b["token_estimate"] for b in blocks),
        "blocks": blocks,
        "unknown_time": section.unknown_time,
        # 覆盖统计：本节单元数 / 已进 blocks 的单元数——下游能看见缺没缺，
        # 而不是静默丢内容（旧的「取交集」正是这样丢掉大量讲稿的）
        "coverage": {
            "window_units": len(section_units or []),
            "matched_units": len({u for r in rows for u in r.unit_ids}),
            "block_units": len({s for b in blocks for s in (b.get("sources") or [])
                                if str(s).startswith("asr:")}),
        },
    }


def _make_speech_section(sid: int, units: list[Any]) -> Section:
    return Section(
        id=sid, title="讲解（无板书）",
        t_start=round(float(units[0].start), 3),
        t_end=round(float(units[-1].end), 3),
        lines=[], boards=[], unknown_time=False, backtrack=0.0,
    )


def _assign_section_units(sections: list[Any], units: list[Any],
                          duration: float,
                          orphans: bool = True,
                          linked: dict[int, set[str]] | None = None
                          ) -> tuple[dict[int, list[Any]], list[Section]]:
    # Assign every ASR unit to at most one section.  Units outside every
    # board window become speech-only sections instead of being dropped.
    mapping: dict[int, list[Any]] = {sec.id: [] for sec in sections}
    used: set[str] = set()
    # Overlapping panels mean a unit can fall in several windows.  A unit that
    # is already linked to board rows in a section is evidence for that section
    # and must stay there even when another window happens to overlap more:
    # otherwise the section keeps its lines but loses the speech that proves
    # them (window_units=0 with matched_units>0).  Within each class, the
    # largest temporal overlap wins.
    link_map = linked or {}
    candidates: list[tuple[int, float, float, int, float, Any]] = []
    for sec in sections:
        if sec.unknown_time:
            continue
        lo, hi = sec.t_start - sec.backtrack, sec.t_end + 2.0
        wanted = link_map.get(sec.id, set())
        for u in units:
            overlap = min(hi, u.end) - max(lo, u.start)
            if overlap > 0:
                rank = 0 if u.id in wanted else 1
                candidates.append((rank, -overlap, sec.t_start, sec.id,
                                   u.start, u))
    candidates.sort(key=lambda x: x[:5])
    for _, _, _, sid, _, u in candidates:
        if u.id in used:
            continue
        mapping[sid].append(u)
        used.add(u.id)
    for vals in mapping.values():
        vals.sort(key=lambda u: (u.start, u.end, u.id))
    # With --limit-sections the untouched sections are intentionally out of
    # scope; do not turn their speech into one giant "no board" section.
    orphans = (sorted((u for u in units if u.id not in used),
                      key=lambda u: (u.start, u.end, u.id)) if orphans else [])
    extra: list[Section] = []
    group: list[Any] = []
    for u in orphans:
        if group and u.start - group[-1].end > 60.0:
            sec = _make_speech_section(len(sections) + len(extra) + 1, group)
            extra.append(sec)
            mapping[sec.id] = group
            group = []
        group.append(u)
    if group:
        sec = _make_speech_section(len(sections) + len(extra) + 1, group)
        extra.append(sec)
        mapping[sec.id] = group
    return mapping, extra


def run(workdir: str | Path, video: str | None = None,
        asr_path: str | None = None, ocr_path: str | None = None,
        board_ocr_dir: str | None = None, lines_path: str | None = None,
        profile: str = "stub", base_url: str | None = None, model: str | None = None,
        api_key: str | None = None, timeout: float | None = None,
        max_tokens: int | None = None, enable_thinking: bool | None = None,
        lexicon_dir: str | None = None, hotwords: str | None = None,
        outdir: str | None = None, apply: bool = False,
        stop_after: str = "fuse", limit_sections: int = 0,
        min_score: float = 0.30, quiet: bool = False,
        pictures: str | None = None, no_figures: bool = False,
        audio_only: bool = False) -> dict:
    bundle = load_inputs(workdir, asr_path, ocr_path, board_ocr_dir, lines_path,
                         allow_audio_only=audio_only)
    lex_dir = Path(lexicon_dir) if lexicon_dir else HERE / "lexicon"
    lex, g_report, g_findings = _guard_report(bundle, lex_dir, hotwords)
    warnings = list(bundle.warnings)
    # detail 带上命中处：原来只有一句通用理由，日志里同一句话刷 8 遍，看不出是哪个词
    warnings.extend({"level": f.get("severity", "low"), "code": f.get("code", ""),
                     "detail": ("%s → %s ｜ %s" % (f.get("snippet", ""), f.get("suggestion", ""),
                                                  f.get("reason", ""))
                                if f.get("snippet") else f.get("reason", "")),
                     "source": f.get("source", "")}
                    for f in g_findings if f.get("severity") in ("high", "medium"))
    # 匹配视图：把词库纠正结果写进 match_text（只影响对齐，不改产物文本）。
    # 「Couchy / 客系列 → Cauchy」这类纠错必须在**匹配之前**生效，否则真实课
    # 上技术词全部对不上，行只能停在 board_only。
    _scratch: list[dict] = []
    for ln in bundle.lines:
        corrected = _correct(ln.text, "ocr", lex["terms"], _scratch, f"match:{ln.key}")
        if corrected and corrected != ln.text:
            ln.match_text = corrected
    for item in bundle.asr_items:
        corrected = _correct(item.text, "asr", lex["terms"], _scratch,
                             f"match:a{item.idx:05d}")
        if corrected and corrected != item.text:
            item.match_text = corrected
    for u in bundle.asr_units:
        corrected = _correct(u.text, "asr", lex["terms"], _scratch, f"match:{u.id}")
        if corrected and corrected != u.text:
            u.match_text = corrected
    if stop_after in ("io", "ingest"):
        return {"stage": "io", "inspect": inspect(bundle)}

    llm = make_client(profile, base_url, model, api_key, timeout, max_tokens,
                      enable_thinking)
    if profile == "local" and llm is not None and hasattr(llm, "health") and not llm.health():
        warnings.append({"level": "warn", "code": "llm_unreachable",
                         "detail": "local llama-server health check failed; "
                                   "falling back to deterministic alignment"})
        llm = None
    chosen_sections = bundle.sections[:limit_sections] if limit_sections > 0 else bundle.sections
    # 节窗口外沿补齐：首块板之前的开场讲解、末块板之后的收尾都不属于任何
    # 节窗（板级窗口从首板 t_start 起、到末板 t_done+lookahead 止），不补的
    # 话这些讲稿仍然进不了产物（2026-10-18 实测补并集后仍有 27% 丢在这里）。
    if chosen_sections and bundle.asr_units:
        _us = [u for u in bundle.asr_units if u.start is not None]
        if _us:
            chosen_sections[0].t_start = min(chosen_sections[0].t_start, _us[0].start)
            chosen_sections[-1].t_end = max(chosen_sections[-1].t_end, _us[-1].end)
        for _i in range(1, len(chosen_sections)):   # 相邻节若有缝，归后一节
            chosen_sections[_i].t_start = min(chosen_sections[_i].t_start,
                                              chosen_sections[_i - 1].t_end)
    aligned, a_warnings = align_all(bundle, llm, min_score, chosen_sections)
    warnings.extend(a_warnings)

    linked = {s.id: {uid for r in rows for uid in r.unit_ids}
              for s, rows in aligned}
    section_units, extra_sections = _assign_section_units(
        [s for s, _ in aligned], bundle.asr_units, bundle.duration,
        orphans=(limit_sections <= 0), linked=linked)
    if extra_sections:
        warnings.append({
            "level": "info", "code": "speech_only_sections",
            "detail": f"{len(extra_sections)} section(s) contain speech outside "
                      f"board time windows"})
        aligned = aligned + [(s, []) for s in extra_sections]
    # Speech-only sections are created last but belong in the timeline;
    # downstream (tier1/tier2) consumes sections in file order.
    aligned.sort(key=lambda x: (x[0].t_start, x[0].t_end, x[0].id))
    if stop_after == "align":
        return {"stage": "align", "sections": [
            {"section": s.to_dict(), "lines": [r.to_dict() for r in rows]}
            for s, rows in aligned]}

    unit_map = {u.id: u for u in bundle.asr_units}
    corrections: list[dict] = []
    llm_usage = getattr(llm, "usage", {}) if llm is not None else {}
    # 每节各用一份 corrections/warnings，再按节序合并：并发时审计顺序也不变
    def _one(item):
        sec, rows = item
        c: list[dict] = []
        w: list[dict] = []
        out = _assemble_section(sec, rows, unit_map, lex["terms"], c, llm, w,
                                section_units.get(sec.id, []))
        return out, c, w

    if llm is not None and getattr(llm, "name", "") == "llm" and len(aligned) > 1:
        with ThreadPoolExecutor(max_workers=llm_workers()) as pool:
            results = list(pool.map(_one, aligned))
    else:
        results = [_one(item) for item in aligned]
    sections = []
    for out, c, w in results:
        sections.append(out)
        corrections.extend(c)
        warnings.extend(w)
    # Reading order is fixed; renumber the emitted ids/titles together so that
    # downstream fragment labels do not jump (2, 1, 3...).
    for idx, sec_out in enumerate(sections, 1):
        sec_out["id"] = idx
        if re.fullmatch(r"第\d+节", sec_out["title"]):
            sec_out["title"] = f"第{idx}节"

    # ⑤ 的第三路输入：按 ASR 证据把 04 的图并进节（时间以 ASR 为主）。
    fig_stats: dict = {"figures": 0, "placed": 0, "appendix": 0,
                       "skipped_no_image": 0, "pictures": None}
    if no_figures:
        fig_stats["disabled"] = True
    else:
        pic_path = Path(pictures) if pictures else bundle.workdir / "pictures.json"
        fig_stats["pictures"] = str(pic_path)
        if pic_path.is_file():
            try:
                from figures import attach_figures as _attach_figures
            except ImportError:                     # 以包方式导入时
                from .figures import attach_figures as _attach_figures
            fig_stats.update(_attach_figures(sections, bundle, pic_path, warnings))
        else:
            fig_stats["present"] = False
        from teaching import attach_reference_crops
        extra = attach_reference_crops(sections, bundle)
        fig_stats["reference_crops"] = extra
        fig_stats["figures"] += extra
        fig_stats["placed"] += extra
    from math_review import review
    teaching_timeline = []
    math_stats, math_events = review(sections, bundle, directory=board_ocr_dir,
                                     timeline_out=teaching_timeline, allow_figures=not no_figures)
    if math_stats.get("added_crops"):
        for key in ("reference_crops", "figures", "placed"):
            fig_stats[key] += math_stats["added_crops"]
    quality = {k: 0 for k in ("phrase", "unit", "interpolated", "board_only", "unknown")}
    for _, rows in aligned:
        for r in rows:
            quality[r.time_quality] = quality.get(r.time_quality, 0) + 1
    counts = {"boards": len(bundle.boards), "lines": len(bundle.lines),
              "sections": len(sections)}

    assigned_ids = {u.id for vals in section_units.values() for u in vals}
    matched_ids = {uid for _, rows in aligned for r in rows for uid in r.unit_ids
                   if uid in assigned_ids}
    ocr_total = sum(len(rows) for _, rows in aligned)
    ocr_matched = sum(1 for _, rows in aligned for r in rows if r.unit_ids)
    asr_total = len(assigned_ids)
    asr_matched = len(matched_ids)
    union_total = ocr_total + asr_total
    used_src = {x for sec in sections for b in sec["blocks"]
                for x in (b.get("sources") or [b.get("src")]) if x}
    retained_ocr = sum(1 for x in used_src if x.startswith("ocr:"))
    retained_asr = sum(1 for x in used_src if x.startswith("asr:"))
    alignment_metrics = {
        "ocr_lines": ocr_total,
        "ocr_matched": ocr_matched,
        "ocr_only": ocr_total - ocr_matched,
        "asr_units": asr_total,
        "asr_matched": asr_matched,
        "asr_only": asr_total - asr_matched,
        "union_items": union_total,
        "matched_items": ocr_matched + asr_matched,
        "ocr_line_match_rate": round(ocr_matched / ocr_total, 4) if ocr_total else 0.0,
        "asr_unit_match_rate": round(asr_matched / asr_total, 4) if asr_total else 0.0,
        "union_match_rate": (round((ocr_matched + asr_matched) / union_total, 4)
                             if union_total else 0.0),
        "corroborated_pairs": sum(len(r.unit_ids) for _, rows in aligned for r in rows),
        "retained_ocr": retained_ocr,
        "retained_asr": retained_asr,
        "retained_union_rate": (round((retained_ocr + retained_asr) / union_total, 4)
                                if union_total else 0.0),
        "speech_only_sections": len(extra_sections),
    }
    meta = {
        "video": video or bundle.workdir.name,
        "duration": round(bundle.duration, 3),
        "source": bundle.source_paths,
        "asr_style": {"granularity": bundle.asr_granularity,
                      "n_items": len(bundle.asr_items),
                      "n_units": len(bundle.asr_units)},
        "model": {"profile": profile,
                  "name": getattr(getattr(llm, "config", None), "model", profile),
                  "temperature": 0.0, "prompt": "v1"},
        "llm_usage": llm_usage,
        "llm_calls": sum(1 for c in getattr(llm, "calls", []) if not c.get("skipped"))
        if llm is not None else 0,
        "counts": counts,
        "alignment": alignment_metrics,
        "quality": {**quality, "time_conflicts":
                    sum(1 for w in warnings
                        if str(w.get("code", "")).startswith("line_time_conflict")),
                    "llm_repairs": sum(
                        1 for c in corrections
                        if str(c.get("where", "")).startswith("llm:")
                        and c.get("action") != "rejected"),
                    "llm_rewrites": sum(c.get("action") == "rewritten" for c in corrections),
                    "llm_rejected": sum(c.get("action") == "rejected" for c in corrections),
                    "lexicon_corrections": sum("action" not in c for c in corrections)},
        "formula_format": "latex",
        "figures": fig_stats,
        "math_review": math_stats,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    fuse = {"meta": meta, "sections": sections, "warnings": warnings}
    schema_errors = validate_fuse(fuse)
    meta["schema_ok"] = not schema_errors
    for e in schema_errors:
        warnings.append({"level": "high", "code": "schema_error", "detail": e})
    audit = {
        "meta": meta,
        "inputs": bundle.source_paths,
        "math_events": math_events,
        "teaching_timeline": teaching_timeline,
        "asr": {"items": [x.to_dict() for x in bundle.asr_items],
                "units": [x.to_dict() for x in bundle.asr_units]},
        "ocr": {"boards": [x.to_dict() for x in bundle.boards],
                "lines": [x.to_dict() for x in bundle.lines]},
        "alignment": [{"section": s.to_dict(),
                       "lines": [r.to_dict() for r in rows]}
                      for s, rows in aligned],
        "corrections": corrections,
        "guard": {"summary": g_report.get("summary", {}),
                  "findings": g_findings},
        "llm_calls": getattr(llm, "calls", []),
        "warnings": warnings,
    }
    out = Path(outdir) if outdir else bundle.workdir
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "fuse.json", fuse)
    _write_json(out / "fuse.audit.json", audit)
    tune = {"counts": counts, "alignment": alignment_metrics,
            "quality": meta["quality"],
            "warnings": len(warnings), "corrections": len(corrections),
            "llm_usage": llm_usage, "llm_calls": meta["llm_calls"],
            "outputs": ["fuse.json", "fuse.audit.json"]}
    _write_json(out / "tune.json", tune)
    report = _text_report(fuse, tune, warnings)
    (out / "tune_report.txt").write_text(report, encoding="utf-8")
    (out / "refine_report.txt").write_text(report, encoding="utf-8")
    if apply:
        derived: dict[str, str] = {}
        for name, obj in (("asr", bundle.raw_asr), ("ocr", bundle.raw_ocr)):
            if obj in (None, {}):
                continue
            new_obj = guard_mod.apply_terms(obj, name, lex["terms"], [])
            p = out / f"{name}.guard.json"
            _write_json(p, new_obj)
            derived[name] = str(p)
        # 板级输入的可用形态：逐块写回 board_ocr_guard/，下游可直接替换
        # board_ocr/ 里的同名文件；合并的 ocr.guard.json 只作调试。
        raw = bundle.raw_ocr if isinstance(bundle.raw_ocr, dict) else {}
        boards = raw.get("boards") or []
        docs = raw.get("board_ocr") or []
        if boards and docs:
            guard_dir = out / "board_ocr_guard"
            guard_dir.mkdir(parents=True, exist_ok=True)
            for bi, (b, doc) in enumerate(zip(boards, docs), 1):
                if doc is None:
                    continue
                image = str(b.get("image") or b.get("file") or b.get("name") or f"board_{bi}.png")
                new_doc = guard_mod.apply_terms(doc, "ocr", lex["terms"], [])
                p = guard_dir / (Path(image.replace("\\", "/")).stem + ".board_ocr.json")
                _write_json(p, new_doc)
            derived["board_ocr"] = str(guard_dir)
        tune["derived"] = derived
        _write_json(out / "tune.json", tune)
    if not quiet:
        print(report)
        print(f"\n输出：{out / 'fuse.json'}")
        print(f"审计：{out / 'fuse.audit.json'}")
    return fuse


def _text_report(fuse: dict, tune: dict, warnings: list[dict]) -> str:
    m = fuse["meta"]
    q = m["quality"]
    a = m.get("alignment") or {k: 0 for k in (
        "ocr_lines", "ocr_matched", "ocr_only", "asr_units", "asr_matched",
        "asr_only", "union_items", "matched_items", "ocr_line_match_rate",
        "asr_unit_match_rate", "union_match_rate", "retained_ocr",
        "retained_asr", "retained_union_rate")}
    lines = [
        "=" * 68,
        f"ASR × OCR 互证    {m['generated_at']}",
        "=" * 68,
        f"视频      {m['video']}    时长 {m['duration']:.0f}s",
        f"输入      " + "  ".join(f"{k}={v}" for k, v in m["source"].items()),
        f"板 / 行   {m['counts']['boards']} 块 / {m['counts']['lines']} 行",
        f"ASR       {m['asr_style']['n_items']} 条 → {m['asr_style']['n_units']} 个证据单元"
        f"（{m['asr_style']['granularity']}）",
        f"输出      {m['counts']['sections']} 节",
        "",
        "互证覆盖（并集口径）",
        f"  板书行      {a['ocr_lines']:4d}  有 ASR 证据 {a['ocr_matched']:4d}"
        f"  = {a['ocr_line_match_rate']:.1%}  仅板书 {a['ocr_only']:4d}",
        f"  ASR 单元    {a['asr_units']:4d}  被板书引用 {a['asr_matched']:4d}"
        f"  = {a['asr_unit_match_rate']:.1%}  仅语音 {a['asr_only']:4d}",
        f"  并集        {a['union_items']:4d}  双边命中 {a['matched_items']:4d}"
        f"  = {a['union_match_rate']:.1%}",
        f"  成品保留    OCR {a['retained_ocr']}/{a['ocr_lines']}  "
        f"ASR {a['retained_asr']}/{a['asr_units']}  "
        f"并集 {a['retained_union_rate']:.1%}",
        "",
        "时间对齐质量",

        f"  phrase       {q.get('phrase', 0):4d}",
        f"  unit         {q.get('unit', 0):4d}",
        f"  interpolated {q.get('interpolated', 0):4d}",
        f"  board_only   {q.get('board_only', 0):4d}",
        f"  unknown      {q.get('unknown', 0):4d}",
        f"  时间冲突     {q.get('time_conflicts', 0):4d}",
        "",
        f"词库纠错  {q['lexicon_corrections']} 处   告警 {tune['warnings']} 条",
        f"LLM 改写  {q.get('llm_rewrites', 0)} 处   拦截公式改写 {q.get('llm_rejected', 0)} 处",
        f"LLM        {tune['llm_calls']} 次，prompt {tune['llm_usage'].get('prompt_tokens', 0)} tok，"
        f"completion {tune['llm_usage'].get('completion_tokens', 0)} tok",
    ]
    if warnings:
        lines.append("")
        lines.append("主要警告")
        for w in warnings[:12]:
            lines.append(f"  [{w.get('level', 'warn')}] {w.get('code', '')}: {w.get('detail', '')}")
        if len(warnings) > 12:
            lines.append(f"  … 另有 {len(warnings) - 12} 条，见 fuse.audit.json")
    return "\n".join(lines) + "\n"


def validate_fuse(doc: dict) -> list[str]:
    """Cheap structural check used before writing; no third-party schema dep."""
    errors: list[str] = []
    if not isinstance(doc.get("meta"), dict):
        errors.append("meta is not an object")
    secs = doc.get("sections")
    if not isinstance(secs, list):
        return errors + ["sections is not a list"]
    for si, sec in enumerate(secs):
        if not isinstance(sec, dict):
            errors.append(f"sections[{si}] is not an object")
            continue
        for k in ("id", "title", "t_start", "t_end", "blocks"):
            if k not in sec:
                errors.append(f"sections[{si}] missing {k}")
        blocks = sec.get("blocks")
        if not isinstance(blocks, list):
            errors.append(f"sections[{si}].blocks is not a list")
            continue
        for bi, b in enumerate(blocks):
            if not isinstance(b, dict):
                errors.append(f"sections[{si}].blocks[{bi}] is not an object")
                continue
            if b.get("kind") not in ALLOWED_KINDS:
                errors.append(f"sections[{si}].blocks[{bi}] bad kind {b.get('kind')!r}")
            if not isinstance(b.get("text"), str):
                errors.append(f"sections[{si}].blocks[{bi}] text is not a string")
            if not isinstance(b.get("src"), str):
                errors.append(f"sections[{si}].blocks[{bi}] src is not a string")
            if b.get("t") is not None and not isinstance(b.get("t"), (int, float)):
                errors.append(f"sections[{si}].blocks[{bi}] t is not numeric/null")
    return errors


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="ASR × OCR 互证：对齐时间戳、纠错、整合为 fuse.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python steps/05_refine/tune_ocr_asr.py data/1 --profile stub\n"
            "  python steps/05_refine/tune_ocr_asr.py data/1 --profile local\n"
            "  python steps/05_refine/tune_ocr_asr.py data/1 --no-llm --stop-after align\n"
        ))
    ap.add_argument("workdir", nargs="?")
    ap.add_argument("--video", default=None)
    ap.add_argument("--asr", default=None)
    ap.add_argument("--ocr", default=None)
    ap.add_argument("--board-ocr-dir", default=None)
    ap.add_argument("--lines", default=None)
    ap.add_argument("--profile", default="stub", help="stub / local / api / none")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--timeout", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--lexicon-dir", default=None)
    ap.add_argument("--hotwords", default=None)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--apply", action="store_true",
                    help="另写 asr.guard.json / ocr.guard.json / "
                         "board_ocr_guard/（原文件仍不改）")
    ap.add_argument("--stop-after", choices=["io", "align", "fuse"], default="fuse")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑到对齐并把结果打印出来（等价于 --stop-after align）")
    ap.add_argument("--limit-sections", type=int, default=0)
    ap.add_argument("--min-score", type=float, default=0.30)
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--check-lexicon", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--pictures", default=None,
                    help="04 的 pictures.json（默认 <workdir>/pictures.json）")
    ap.add_argument("--audio-only", action="store_true",
                    help="无板书（口授课/考试课）：跳过 OCR 输入，按纯语音切节出讲义")
    ap.add_argument("--no-figures", action="store_true",                    help="不把图片并进 fuse.json（纯文字链路）")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.check_lexicon:
            lex_dir = Path(args.lexicon_dir) if args.lexicon_dir else HERE / "lexicon"
            lex = guard_mod.load_lexicon(lex_dir)
            hw = guard_mod.load_hotwords(guard_mod.find_hotwords(args.hotwords))
            problems, warns = guard_mod.check_lexicon(lex, hw)
            for w in warns:
                print("⚠️ ", w)
            for p in problems:
                print("❌ ", p)
            print("✅ 无冲突" if not problems else f"❌ {len(problems)} 个冲突")
            return 1 if problems else 0
        if not args.workdir:
            print("❌ 需要 <workdir>（--check-lexicon 除外）", file=sys.stderr)
            return 2
        if args.inspect:
            b = load_inputs(args.workdir, args.asr, args.ocr, args.board_ocr_dir, args.lines)
            print(json.dumps(inspect(b), ensure_ascii=False, indent=2))
            return 0
        profile = "none" if args.no_llm else args.profile
        if args.dry_run:
            args.stop_after = "align"
        result = run(args.workdir, args.video, args.asr, args.ocr, args.board_ocr_dir,
                     args.lines, profile, args.base_url, args.model, args.api_key,
                     args.timeout, args.max_tokens, args.enable_thinking or None,
                     args.lexicon_dir, args.hotwords, args.outdir, args.apply,
                     args.stop_after, args.limit_sections, args.min_score, args.quiet,
                     pictures=args.pictures, no_figures=args.no_figures,
                     audio_only=args.audio_only)
        if args.stop_after != "fuse" and not args.quiet:
            print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except InputError as exc:
        print(f"❌ {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

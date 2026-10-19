#!/usr/bin/env python3
"""Measure OCR x ASR coverage under a union (not intersection) definition.

Primary source: ``fuse.json`` -> ``meta.alignment``, which is computed by the
same section/unit assignment that produced the notes.  Only runs that predate
that field are re-derived from ``fuse.audit.json``.

Usage:
    python eval/refine_coverage.py data/test1
    python eval/refine_coverage.py data/test1 --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _note_stats(fuse: dict) -> tuple[set[str], dict[str, int], int]:
    srcs: set[str] = set()
    kinds: dict[str, int] = {}
    guard = 0
    for sec in fuse.get("sections") or []:
        for b in sec.get("blocks") or []:
            srcs.update(x for x in (b.get("sources") or [b.get("src")]) if x)
            k = b.get("kind") or "?"
            kinds[k] = kinds.get(k, 0) + 1
            if b.get("added_by") == "union_guard":
                guard += 1
    return srcs, kinds, guard


def _time_quality(audit: dict) -> dict[str, int]:
    q: dict[str, int] = {}
    for row in audit.get("alignment") or []:
        for ln in row.get("lines") or []:
            k = ln.get("time_quality") or "unknown"
            q[k] = q.get(k, 0) + 1
    return q


def _from_audit(audit: dict) -> dict:
    """Legacy fallback: re-derive the windows from the audit."""
    units = (audit.get("asr") or {}).get("units") or []
    sections = audit.get("alignment") or []
    used: set[str] = set()
    window_units: dict[int, list[dict]] = {}
    for row in sections:
        sec = row.get("section") or {}
        sid = sec.get("id")
        if sec.get("unknown_time"):
            window_units[sid] = []
            continue
        lo = float(sec.get("t_start", 0.0)) - float(sec.get("backtrack", 2.0))
        hi = float(sec.get("t_end", 0.0)) + 2.0
        picked = [u for u in units if u["id"] not in used
                  and float(u["end"]) >= lo and float(u["start"]) <= hi]
        picked.sort(key=lambda u: (u["start"], u["end"], u["id"]))
        window_units[sid] = picked
        used.update(u["id"] for u in picked)

    ocr_total = ocr_matched = 0
    matched_ids: set[str] = set()
    for row in sections:
        sid = (row.get("section") or {}).get("id")
        lines = row.get("lines") or []
        ocr_total += len(lines)
        for ln in lines:
            uids = ln.get("unit_ids") or []
            if uids:
                ocr_matched += 1
            matched_ids.update(uids)
    asr_total = sum(len(v) for v in window_units.values())
    matched_ids &= {u["id"] for v in window_units.values() for u in v}
    asr_matched = len(matched_ids)
    union = ocr_total + asr_total
    return {
        "ocr_lines": ocr_total, "ocr_matched": ocr_matched,
        "ocr_only": ocr_total - ocr_matched,
        "ocr_line_match_rate": ocr_matched / ocr_total if ocr_total else 0.0,
        "asr_units": asr_total, "asr_matched": asr_matched,
        "asr_only": asr_total - asr_matched,
        "asr_unit_match_rate": asr_matched / asr_total if asr_total else 0.0,
        "union_items": union, "matched_items": ocr_matched + asr_matched,
        "union_match_rate": (ocr_matched + asr_matched) / union if union else 0.0,
        "corroborated_pairs": ocr_matched,
        "retained_ocr": 0, "retained_asr": 0, "retained_union_rate": 0.0,
        "speech_only_sections": 0,
    }


def measure(workdir: Path) -> dict:
    audit_path = workdir / "fuse.audit.json"
    if not audit_path.exists():
        raise SystemExit(f"missing {audit_path}")
    audit = _load(audit_path)
    fuse_path = workdir / "fuse.json"
    fuse = _load(fuse_path) if fuse_path.exists() else None

    source = "audit"
    base: dict = {}
    if fuse and isinstance((fuse.get("meta") or {}).get("alignment"), dict):
        base = dict(fuse["meta"]["alignment"])
        source = "fuse.meta.alignment"
    else:
        base = _from_audit(audit)

    srcs, kinds, guard = _note_stats(fuse) if fuse else (set(), {}, 0)
    retained_ocr = sum(1 for x in srcs if str(x).startswith("ocr:"))
    retained_asr = sum(1 for x in srcs if str(x).startswith("asr:"))
    union_total = int(base.get("union_items") or 0)
    if union_total:
        base["retained_union_rate"] = (retained_ocr + retained_asr) / union_total
    base.update({
        "workdir": str(workdir),
        "metric_source": source,
        "retained_ocr": retained_ocr,
        "retained_asr": retained_asr,
        "union_guard_blocks": guard,
        "block_kinds": kinds,
        "time_quality": _time_quality(audit),
        "speech_only_sections": base.get("speech_only_sections", 0),
    })
    return base


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    m = measure(Path(args.workdir))
    if args.json:
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return 0
    print(f"workdir: {m['workdir']}   (metric: {m['metric_source']})")
    print(f"板书行   {m['ocr_lines']:5d}  有ASR证据 {m['ocr_matched']:5d}  "
          f"= {m['ocr_line_match_rate']:6.1%}   仅板书 {m['ocr_only']:5d}")
    print(f"ASR单元  {m['asr_units']:5d}  被板书引用 {m['asr_matched']:5d}  "
          f"= {m['asr_unit_match_rate']:6.1%}   仅语音 {m['asr_only']:5d}")
    print(f"并集     {m['union_items']:5d}  双边命中 {m['matched_items']:5d}  "
          f"= {m['union_match_rate']:6.1%}")
    print(f"证据对   {m.get('corroborated_pairs', 0):5d}  "
          f"(一行可引用多个 ASR 单元)")
    print(f"成品保留 OCR {m['retained_ocr']}/{m['ocr_lines']}  "
          f"ASR {m['retained_asr']}/{m['asr_units']}  "
          f"并集 {m['retained_union_rate']:.1%}  (union_guard 追加 {m['union_guard_blocks']})")
    print(f"媒体块   {m['block_kinds']}")
    print(f"时间质量 {m['time_quality']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
#!/usr/bin/env python3
r"""互证对齐评测：把 fuse.audit.json 与 gold.json 对齐，报命中率/时间质量。

用法：
    python steps/05_refine/tune_ocr_asr.py data/math_cases_1018 --no-llm
    python eval/fuse_eval.py data/math_cases_1018
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workdir")
    ap.add_argument("--gold", default=None)
    ap.add_argument("--audit", default=None)
    args = ap.parse_args(argv)
    d = Path(args.workdir)
    gold_path = Path(args.gold) if args.gold else d / "gold.json"
    audit_path = Path(args.audit) if args.audit else d / "fuse.audit.json"
    gold = json.loads(gold_path.read_text(encoding="utf-8"))["items"]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    rows = {}
    for sec in audit.get("alignment", []):
        for r in sec.get("lines", []):
            rows[r["line"]["key"]] = r

    n = hit = quality_ok = formula_ok = 0
    misses = []
    for g in gold:
        n += 1
        r = rows.get(g["line"])
        if r is None:
            misses.append((g["case"], "missing line"))
            continue
        t = r.get("t")
        span = r.get("raw_t_span") or r.get("t_span") or []
        lo, hi = g["t"]
        t_ok = t is not None and (lo - 1.0 <= t <= hi + 1.0)
        span_ok = len(span) >= 2 and span[0] <= hi + 1.0 and span[-1] >= lo - 1.0
        if t_ok or span_ok:
            hit += 1
        else:
            misses.append((g["case"], f"t={t} span={span} gold={g['t']}"))
        if r.get("time_quality") not in ("board_only", "unknown"):
            quality_ok += 1
        if g.get("kind") == "formula" and r["line"].get("text") == g["text"]:
            formula_ok += 1
    print(f"对齐命中 {hit}/{n} = {hit / n:.1%}")
    print(f"非 board_only/unknown {quality_ok}/{n} = {quality_ok / n:.1%}")
    n_formula = sum(1 for g in gold if g.get("kind") == "formula")
    print(f"公式保真 {formula_ok}/{n_formula} = "
          f"{(formula_ok / n_formula if n_formula else 1.0):.1%}")
    if misses:
        print("未命中：")
        for case, why in misses:
            print(f"  - {case}: {why}")
    return 0 if hit == n and formula_ok == n_formula else 1


if __name__ == "__main__":
    raise SystemExit(main())

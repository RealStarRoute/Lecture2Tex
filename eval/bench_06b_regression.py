#!/usr/bin/env python3
"""一键跨学科回归评测基准（06 排版卫生审计 + 06b 校验与局部纠错实测）。

用法：
    # 零 API 成本确定性卫生审计（下划线、图号一致、公式补录碎片、符号账本）
    python eval/bench_06b_regression.py --dry-audit

    # 在独立临时目录跑真实 API 06b 校验 + --patch 回归（绝不修改 data/）
    python eval/bench_06b_regression.py --out /tmp/l2t_bench --cases 数学分析/4 高等代数/1 信物/14
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
sys.path.insert(0, str(ROOT / "steps" / "06b_content_review"))

import content_review as CR      # noqa: E402
import figure_numbering as FN    # noqa: E402

DEFAULT_CASES = [
    "数学分析/3",
    "数学分析/4",
    "高等代数/1",
    "高等代数/3",
    "高等数学/1",
    "信物/1",
    "信物/2",
    "信物/14",
]


def run_dry_audit(cases: list[str]) -> list[dict]:
    rows: list[dict] = []
    for rel in cases:
        tex_path = ROOT / "data" / rel / "notes.tex"
        if not tex_path.is_file():
            continue
        txt = tex_path.read_text(encoding="utf-8", errors="ignore")
        scan = CR.scan_notes(tex_path)
        blocks = CR.build_blocks(scan)
        underlines = sum(len(CR._find_unnecessary_underlines(b)) for b in blocks)
        fig = FN.audit_figures(txt)
        ledger_len = len(CR.build_symbol_ledger(scan, scan["n_lines"]).splitlines())
        rows.append({
            "lecture": rel,
            "lines": scan["n_lines"],
            "blocks": len(blocks),
            "underlines": underlines,
            "figures": fig["count"],
            "fig_order_broken": fig["order_broken"],
            "fig_mismatches": len(fig["adjacent_mismatches"]),
            "ledger_entries": ledger_len,
        })
    return rows


def run_live_benchmark(cases: list[str], out_dir: Path) -> list[dict]:
    cr_script = ROOT / "steps" / "06b_content_review" / "content_review.py"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for rel in cases:
        src = ROOT / "data" / rel
        if not (src / "notes.tex").is_file():
            continue
        tag = rel.replace("/", "_")
        wd = out_dir / tag
        if wd.exists():
            shutil.rmtree(wd)
        wd.mkdir(parents=True)
        shutil.copy2(src / "notes.tex", wd / "notes.tex")
        if (src / "fuse.json").is_file():
            shutil.copy2(src / "fuse.json", wd / "fuse.json")

        t0 = time.monotonic()
        r1 = subprocess.run([sys.executable, str(cr_script), str(wd)], capture_output=True, text=True)
        dt1 = round(time.monotonic() - t0, 1)
        rep1 = json.loads((wd / "content_review.json").read_text(encoding="utf-8"))
        cov = rep1.get("coverage") or {}
        blks = cov.get("blocks") or {}
        errs = rep1.get("confirmed_errors") or []
        rec = {
            "lecture": rel, "review_s": dt1, "review_rc": r1.returncode,
            "review_status": (cov.get("review") or {}).get("status"),
            "blocks": f"{blks.get('reviewed')}/{blks.get('total')}",
            "confirmed": len(errs), "pending": len(rep1.get("pending") or []),
            "committed": False, "patch_s": 0.0,
        }
        if errs and rec["review_status"] == "ok":
            t1 = time.monotonic()
            r2 = subprocess.run([sys.executable, str(cr_script), str(wd), "--patch"],
                                capture_output=True, text=True)
            rec["patch_s"] = round(time.monotonic() - t1, 1)
            rep2 = json.loads((wd / "content_review.json").read_text(encoding="utf-8"))
            p = rep2.get("patch") or {}
            rec.update({
                "patch_rc": r2.returncode,
                "applied": f"{len(p.get('applied') or [])}/{p.get('candidates')}",
                "committed": bool(p.get("committed")),
                "partial_commit": bool(p.get("partial_commit")),
                "repair_round": bool(p.get("repair_round")),
            })
        rows.append(rec)
    (out_dir / "benchmark_summary.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 跨学科回归评测工具")
    ap.add_argument("--dry-audit", action="store_true", help="零 API 成本确定性卫生审计")
    ap.add_argument("--cases", nargs="*", default=DEFAULT_CASES, help="讲次相对路径列表")
    ap.add_argument("--out", type=Path, default=None, help="实测输出目录（默认临时目录）")
    args = ap.parse_args(argv)

    if args.dry_audit:
        rows = run_dry_audit(args.cases)
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0

    out_dir = args.out or Path(tempfile.mkdtemp(prefix="l2t_bench_"))
    rows = run_live_benchmark(args.cases, out_dir)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"\nSaved summary to {out_dir / 'benchmark_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

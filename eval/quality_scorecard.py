#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端讲义质量评分卡（Quality Scorecard）。

扫描单个或多个讲次目录，汇总采集、OCR、互证对齐、图文入稿、TeX 编译 5 维健康指标，
输出结构化 JSON（默认写 `<workdir>/quality_report.json`）与终端摘要，并标注告警项。

用法：
    python eval/quality_scorecard.py data/3/10                # 评估单讲并写 quality_report.json
    python eval/quality_scorecard.py data/3/* --no-write      # 批量大盘巡检（不写文件）
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "client"))
from app.lecture_pdf import find_notes_pdf


def _audit_figures(tex_text: str) -> dict[str, Any]:
    helper = Path(__file__).resolve().parents[1] / "steps" / "06_json_to_tex" / "figure_numbering.py"
    if not helper.is_file() or not tex_text:
        return {"count": 0, "order_broken": False, "adjacent_mismatches": []}
    spec = importlib.util.spec_from_file_location("_figure_numbering", helper)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.audit_figures(tex_text)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def evaluate_lecture(workdir: Path) -> dict[str, Any]:
    boards_doc = _load_json(workdir / "boards.json")
    boards = boards_doc.get("boards") or []
    ppt_n = sum(1 for b in boards if b.get("mode") == "ppt")
    cls_n = sum(1 for b in boards if b.get("mode") == "classroom")
    multi_span_n = sum(1 for b in boards if len(b.get("time_spans") or []) > 1)

    ocr_doc = _load_json(workdir / "ocr.json")
    ocr_boards = ocr_doc.get("boards") or ocr_doc.get("lines") or []
    placeholder_n = 0
    for item in ocr_boards:
        txt = str(item.get("text") or "").strip()
        if txt in ("[?]", "[？]"):
            placeholder_n += 1

    pics_doc = _load_json(workdir / "pictures.json")
    pics = pics_doc.get("pictures") or pics_doc.get("figures") or []
    pics_kept = sum(1 for p in pics if p.get("figure", True))

    fuse_doc = _load_json(workdir / "fuse.json")
    fuse_secs = fuse_doc.get("sections") or []
    fuse_meta = fuse_doc.get("meta") or {}

    tex_path = workdir / "notes.tex"
    tex_text = tex_path.read_text(encoding="utf-8", errors="ignore") if tex_path.is_file() else ""
    autoheal_n = len(re.findall(r"%\s*\[autoheal\]", tex_text))
    placed_figs = len(re.findall(r"\\includegraphics", tex_text))
    fig_audit = _audit_figures(tex_text)
    display_tag_bugs = len(re.findall(r"^\$\$.*\\tag\{", tex_text, re.M))
    undef_cmds = len(re.findall(r"\\text(?:celsius|degree|mu)(?![A-Za-z])", tex_text))

    pdf_path = find_notes_pdf(workdir)
    pdf_exists = pdf_path is not None
    pdf_kb = round(pdf_path.stat().st_size / 1024, 1) if pdf_exists else 0.0

    alerts: list[str] = []
    fallback = re.findall(r"^% L2T_SECTION_FALLBACK (\d+)", tex_text, re.M)
    if fallback:
        alerts.append("section_fallback=" + ",".join(fallback))
    if re.search(r"^(?:黑板下方水印[：:]|(?:\\#){3}\s*[左右]栏\s*$)", tex_text, re.M):
        alerts.append("raw_ocr_artifacts")
    if autoheal_n > 0:
        alerts.append(f"autoheal_comments={autoheal_n}")
    if placeholder_n > 0:
        alerts.append(f"ocr_placeholders={placeholder_n}")
    if display_tag_bugs > 0:
        alerts.append(f"display_tag_bugs={display_tag_bugs}")
    if undef_cmds > 0:
        alerts.append(f"undef_text_cmds={undef_cmds}")
    if not pdf_exists:
        alerts.append("pdf_missing")
    if fig_audit["order_broken"]:
        alerts.append("fig_order_broken")
    if fig_audit["adjacent_mismatches"]:
        alerts.append(f"fig_ref_mismatch={len(fig_audit['adjacent_mismatches'])}")

    return {
        "workdir": str(workdir),
        "boards": {
            "total": len(boards),
            "ppt": ppt_n,
            "classroom": cls_n,
            "multi_time_span": multi_span_n,
        },
        "ocr": {
            "entries": len(ocr_boards),
            "placeholders": placeholder_n,
        },
        "pictures": {
            "candidates": len(pics),
            "kept_figures": pics_kept,
            "placed_in_tex": placed_figs,
        },
        "fuse": {
            "sections": len(fuse_secs),
            "audio_only": bool(fuse_meta.get("audio_only")),
        },
        "tex_pdf": {
            "tex_kb": round(len(tex_text.encode("utf-8")) / 1024, 1) if tex_text else 0.0,
            "autoheal": autoheal_n,
            "fig_order_broken": fig_audit["order_broken"],
            "fig_ref_mismatches": len(fig_audit["adjacent_mismatches"]),
            "undef_cmds": undef_cmds,
            "pdf_exists": pdf_exists,
            "pdf_kb": pdf_kb,
        },
        "alerts": alerts,
        "healthy": len(alerts) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成讲义流水线端到端质量评分卡")
    ap.add_argument("dirs", nargs="+", help="一个或多个讲次工作目录")
    ap.add_argument("--no-write", action="store_true", help="只打印汇总，不写 quality_report.json")
    ap.add_argument("--out", type=Path, default=None, help="单讲时指定输出路径")
    args = ap.parse_args(argv)

    reports = []
    for raw in args.dirs:
        p = Path(raw)
        if not p.is_dir():
            continue
        rep = evaluate_lecture(p)
        reports.append(rep)
        if not args.no_write:
            out_path = args.out if (args.out and len(args.dirs) == 1) else (p / "quality_report.json")
            out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'lecture':<12} {'boards':>6} {'pics':>5} {'placed':>6} {'heal':>4} {'pdf_kb':>7}  status")
    for r in reports:
        name = Path(r["workdir"]).name
        b = r["boards"]["total"]
        pk = r["pictures"]["kept_figures"]
        pl = r["pictures"]["placed_in_tex"]
        ah = r["tex_pdf"]["autoheal"]
        pkb = r["tex_pdf"]["pdf_kb"]
        st = "OK" if r["healthy"] else "WARN: " + ", ".join(r["alerts"])
        print(f"{name:<12} {b:>6} {pk:>5} {pl:>6} {ah:>4} {pkb:>7.1f}  {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

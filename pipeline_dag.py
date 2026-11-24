#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2Tex Python DAG 编排器与结构化事件流。

将原本隐含在 550+ 行 run.sh 中的阶段拓扑、跳过规则（SKIP 1–8）、两轮 OCR、
0 板降级（audio-only）显式建模为有向无环图（DAG），并输出严格单调递进的
JSONL 结构化事件流，供 CLI 与 WebUI Worker 共同消费。

用法：
    python pipeline_dag.py data/3/1 3.mp4 --dry-run
    python pipeline_dag.py data/3/1 3.mp4 --two-pass --skip 1,2 --dry-run
    python pipeline_dag.py data/3/1 3.mp4 --execute --events-file /tmp/events.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent


@dataclass(frozen=True)
class StageSpec:
    id: str
    label: str
    skip_code: int | None
    deps: tuple[str, ...]
    weight: float
    resource: str  # "gpu" | "api" | "cpu"
    artifacts: tuple[str, ...] = ()


ALL_STAGES: tuple[StageSpec, ...] = (
    StageSpec("capture", "整板采集", 1, (), 0.25, "gpu", ("boards.json",)),
    StageSpec("screen_filter", "幕布假板过滤", 1, ("capture",), 0.03, "cpu", ("boards.json",)),
    StageSpec("ocr_pass1", "板级 OCR · 首轮", 3, ("screen_filter",), 0.08, "api", ("ocr.pass1.json",)),
    StageSpec("asr", "ASR 转写", 2, ("ocr_pass1",), 0.16, "gpu", ("asr.json",)),
    StageSpec("ocr_final", "板级 OCR · 终稿", 3, ("asr", "screen_filter"), 0.12, "api", ("ocr.json",)),
    StageSpec("arbitrate", "OCR 视觉仲裁", 3, ("ocr_final",), 0.03, "api", ("ocr.json",)),
    StageSpec("figures", "手绘图提取与精修", 4, ("ocr_final",), 0.08, "gpu", ("pictures.json",)),
    StageSpec("refine", "OCR × ASR 互证 + 嵌图", 5, ("asr", "ocr_final", "figures"), 0.08, "api", ("fuse.json",)),
    StageSpec("tex", "JSON to TeX", 7, ("refine",), 0.13, "api", ("notes.tex",)),
    StageSpec("pdf", "TeX to PDF", 8, ("tex",), 0.03, "cpu", ("build/notes.pdf",)),
    StageSpec("scorecard", "端到端质量评分卡", None, ("pdf",), 0.01, "cpu", ("quality_report.json",)),
)


def parse_skip(raw: str | None) -> set[int]:
    out: set[int] = set()
    for tok in (raw or "").split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.add(int(tok))
    return out


def build_plan(
    *,
    two_pass: bool = True,
    no_board: bool = False,
    filter_screen: bool = True,
    arbitrate: bool = True,
    skip: set[int] | None = None,
) -> list[dict[str, Any]]:
    """根据运行模式与 SKIP 集合构建拓扑有序、进度严格单调的执行计划。"""
    skip = skip or set()
    active: list[StageSpec] = []
    for st in ALL_STAGES:
        if st.skip_code is not None and st.skip_code in skip:
            continue
        if st.id == "screen_filter" and not filter_screen:
            continue
        if st.id == "ocr_pass1" and (not two_pass or no_board or (2 in skip)):
            continue
        if st.id == "arbitrate" and (not two_pass or no_board or not arbitrate or (2 in skip)):
            continue
        if no_board and st.id in ("ocr_pass1", "ocr_final", "arbitrate", "figures"):
            continue
        active.append(st)

    # 非两轮模式（如 whisper 或跳过首轮）下，ASR 不依赖 ocr_pass1，放在 capture 之后、ocr_final 之前
    if not two_pass:
        order_ids = [
            "capture", "screen_filter", "asr", "ocr_final",
            "figures", "refine", "tex", "pdf", "scorecard",
        ]
        by_id = {s.id: s for s in active}
        active = [by_id[i] for i in order_ids if i in by_id]

    total_w = sum(s.weight for s in active) or 1.0
    acc = 0.0
    plan: list[dict[str, Any]] = []
    for idx, st in enumerate(active, 1):
        start_p = round(acc / total_w, 4)
        acc += st.weight
        end_p = round(min(1.0, acc / total_w), 4)
        plan.append({
            "index": idx,
            "id": st.id,
            "label": st.label,
            "resource": st.resource,
            "skip_code": st.skip_code,
            "progress_start": start_p,
            "progress_end": end_p,
            "artifacts": list(st.artifacts),
        })
    return plan


def emit_event(events_file: Path | None, event: dict[str, Any]) -> None:
    if events_file is None:
        return
    events_file.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(event)
    rec.setdefault("ts", round(time.time(), 3))
    with events_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex Python DAG 编排器")
    ap.add_argument("workdir", help="工作目录")
    ap.add_argument("video", help="视频文件名")
    ap.add_argument("--ocr-backend", choices=("api", "local"), default="api")
    ap.add_argument("--tex-backend", choices=("api", "local"), default="api")
    ap.add_argument("--asr-backend", choices=("qwen", "whisper"), default="qwen")
    ap.add_argument("--skip", default=os.environ.get("SKIP", ""), help="逗号分隔跳步 1-8")
    ap.add_argument("--no-board", action="store_true", help="强制按 0 板纯音频模式规划")
    ap.add_argument("--dry-run", action="store_true", help="仅打印 DAG 执行计划 JSON")
    ap.add_argument("--events-file", type=Path, default=None, help="结构化 JSONL 事件输出路径")
    args = ap.parse_args(argv)

    skip = parse_skip(args.skip)
    two_pass = (args.ocr_backend == "api" and args.asr_backend == "qwen" and 2 not in skip)
    plan = build_plan(
        two_pass=two_pass,
        no_board=args.no_board,
        filter_screen=os.environ.get("FILTER_SCREEN_BOARDS", "1") == "1",
        arbitrate=os.environ.get("ARBITRATE", "1") == "1",
        skip=skip,
    )

    if args.dry_run:
        print(json.dumps({
            "workdir": args.workdir,
            "video": args.video,
            "two_pass": two_pass,
            "no_board": args.no_board,
            "stages": plan,
        }, ensure_ascii=False, indent=2))
        return 0

    emit_event(args.events_file, {"event": "pipeline_start", "stages": [s["id"] for s in plan]})
    env = dict(os.environ)
    env["ASR_BACKEND"] = args.asr_backend
    if args.skip:
        env["SKIP"] = args.skip
    if args.events_file:
        env["PIPELINE_EVENTS_FILE"] = str(args.events_file.resolve())
    cmd = [
        "bash", str(REPO / "run.sh"), args.workdir, args.video,
        f"--OCR{args.ocr_backend}", f"--TEX{args.tex_backend}",
    ]
    rc = subprocess.call(cmd, cwd=str(REPO), env=env)
    emit_event(args.events_file, {"event": "pipeline_end", "rc": rc})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

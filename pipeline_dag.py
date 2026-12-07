#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2Tex Python DAG 编排器与结构化事件流。

将原本隐含在 run.sh 中的阶段拓扑、跳过规则（SKIP 1–9，其中 6 保留、9=⑥b 内容校验）、
两轮 OCR、阶段并行（PARALLEL_PIPELINE=1）、0 板/纯音频降级（audio-only）显式建模为
有向无环图（DAG），并输出严格单调递进的 JSONL 结构化事件流，供 CLI 与 WebUI Worker 共同消费。

用法：
    python pipeline_dag.py data/信物/1 1.mp4 --dry-run
    python pipeline_dag.py data/信物/1 1.mp4 --skip 1,2,9 --dry-run
    python pipeline_dag.py data/信物/1 1.mp4 --audio-only --dry-run
    python pipeline_dag.py data/信物/1 1.mp4 --events-file /tmp/events.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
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
    StageSpec("capture", "整板采集", 1, (), 0.24, "gpu", ("boards.json",)),
    StageSpec("screen_filter", "幕布假板过滤", 1, ("capture",), 0.03, "cpu", ("boards.json",)),
    StageSpec("ocr_pass1", "板级 OCR · 首轮", 3, ("screen_filter",), 0.08, "api", ("ocr.pass1.json",)),
    StageSpec("asr", "ASR 转写", 2, ("ocr_pass1",), 0.16, "gpu", ("asr.json",)),
    StageSpec("ocr_final", "板级 OCR · 终稿", 3, ("asr", "screen_filter"), 0.11, "api", ("ocr.json",)),
    StageSpec("arbitrate", "OCR 视觉仲裁", 3, ("ocr_final",), 0.03, "api", ("ocr.json",)),
    StageSpec("figures", "手绘图提取与精修", 4, ("screen_filter",), 0.08, "gpu", ("pictures.json",)),
    StageSpec("refine", "OCR × ASR 互证 + 嵌图", 5, ("asr", "ocr_final", "figures"), 0.08, "api", ("fuse.json",)),
    StageSpec("tex", "JSON to TeX", 7, ("refine",), 0.11, "api", ("notes.tex",)),
    StageSpec("content_review", "内容校验与局部纠错", 9, ("tex",), 0.04, "api", ("content_review.json",)),
    StageSpec("pdf", "TeX to PDF", 8, ("tex", "content_review"), 0.03, "cpu", ("build/notes.pdf",)),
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
    audio_only: bool = False,
    filter_screen: bool = True,
    arbitrate: bool = True,
    content_review: bool = True,
    parallel: bool = True,
    ocr_backend: str = "api",
    skip: set[int] | None = None,
) -> list[dict[str, Any]]:
    """根据运行模式与 SKIP 集合构建拓扑有序、进度严格单调的执行计划。"""
    skip = skip or set()
    effective_no_board = no_board or audio_only
    effective_two_pass = (
        two_pass
        and ocr_backend == "api"
        and not effective_no_board
        and (2 not in skip)
        and (3 not in skip)
    )

    active: list[StageSpec] = []
    for st in ALL_STAGES:
        if st.skip_code is not None and st.skip_code in skip:
            continue
        if audio_only and st.id in ("capture", "screen_filter"):
            continue
        if st.id == "screen_filter" and not filter_screen:
            continue
        if st.id == "ocr_pass1" and not effective_two_pass:
            continue
        if st.id == "arbitrate" and (not effective_two_pass or not arbitrate):
            continue
        if effective_no_board and st.id in ("ocr_pass1", "ocr_final", "arbitrate", "figures"):
            continue
        if st.id == "content_review" and not content_review:
            continue
        active.append(st)

    # 非两轮模式下，ASR 不依赖 ocr_pass1，放在 capture/screen_filter 之后、ocr_final 之前
    if not effective_two_pass:
        order_ids = [
            "capture", "screen_filter", "asr", "ocr_final",
            "figures", "refine", "tex", "content_review", "pdf", "scorecard",
        ]
        by_id = {s.id: s for s in active}
        active = [by_id[i] for i in order_ids if i in by_id]

    active_ids = {s.id for s in active}
    parallel_groups: dict[str, str] = {}
    if parallel:
        # 对应 run.sh PARALLEL_PIPELINE=1：① 整板采集 ‖ ② ASR（非 API OCR 或跳过 ③ 时）
        if (
            not audio_only
            and "capture" in active_ids
            and "asr" in active_ids
            and (ocr_backend != "api" or (3 in skip))
        ):
            parallel_groups["capture"] = "capture_asr"
            parallel_groups["asr"] = "capture_asr"
        # 对应 run.sh PARALLEL_PIPELINE=1：③ 板级 OCR ‖ ④ 手绘图提取（API OCR 且未跳过 ④）
        if ocr_backend == "api" and "ocr_final" in active_ids and "figures" in active_ids:
            parallel_groups["ocr_final"] = "ocr_figures"
            parallel_groups["figures"] = "ocr_figures"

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
            "deps": [d for d in st.deps if d in active_ids],
            "parallel_group": parallel_groups.get(st.id),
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
    ap.add_argument("--asr-backend", choices=("qwen",), default="qwen")
    ap.add_argument("--skip", default=os.environ.get("SKIP", ""), help="逗号分隔跳步 1-9（6 保留，9=⑥b 内容校验）")
    ap.add_argument("--no-board", action="store_true", help="按 0 板采集后降级为纯音频模式规划")
    ap.add_argument("--audio-only", action="store_true", help="跳过采集与板书阶段，直接走纯音频讲义（对应 run.sh --audio-only）")
    ap.add_argument("--no-parallel", action="store_true", help="关闭阶段并行（对应 PARALLEL_PIPELINE=0）")
    ap.add_argument("--dry-run", action="store_true", help="仅打印 DAG 执行计划 JSON")
    ap.add_argument("--events-file", type=Path, default=None, help="结构化 JSONL 事件输出路径")
    args = ap.parse_args(argv)

    skip = parse_skip(args.skip)
    parallel = (not args.no_parallel) and (os.environ.get("PARALLEL_PIPELINE", "1") == "1")
    two_pass = (
        args.ocr_backend == "api"
        and args.asr_backend == "qwen"
        and not (args.no_board or args.audio_only)
        and (2 not in skip)
        and (3 not in skip)
    )
    plan = build_plan(
        two_pass=two_pass,
        no_board=args.no_board,
        audio_only=args.audio_only,
        filter_screen=os.environ.get("FILTER_SCREEN_BOARDS", "1") == "1",
        arbitrate=os.environ.get("ARBITRATE", "1") == "1",
        content_review=(9 not in skip),
        parallel=parallel,
        ocr_backend=args.ocr_backend,
        skip=skip,
    )

    if args.dry_run:
        print(json.dumps({
            "workdir": args.workdir,
            "video": args.video,
            "two_pass": two_pass,
            "no_board": args.no_board,
            "audio_only": args.audio_only,
            "parallel": parallel,
            "stages": plan,
        }, ensure_ascii=False, indent=2))
        return 0

    emit_event(args.events_file, {"event": "pipeline_start", "stages": [s["id"] for s in plan]})
    env = dict(os.environ)
    env["PARALLEL_PIPELINE"] = "1" if parallel else "0"
    if args.skip:
        env["SKIP"] = args.skip
    if args.events_file:
        env["PIPELINE_EVENTS_FILE"] = str(args.events_file.resolve())
    cmd = [
        "bash", str(REPO / "run.sh"), args.workdir, args.video,
        f"--OCR{args.ocr_backend}", f"--TEX{args.tex_backend}",
    ]
    if args.audio_only:
        cmd.append("--audio-only")
    rc = subprocess.call(cmd, cwd=str(REPO), env=env)
    emit_event(args.events_file, {"event": "pipeline_end", "rc": rc})
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""prepare_workspace.py —— 为 DSH 原生 Agent 讲义生成实验构造隔离工作目录（零 API 调用）。"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import stat
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
sys.path.insert(0, str(ROOT / "steps/06_dsh_writer"))
import figure_selection as FS  # noqa: E402
from build_tex import _esc_text  # noqa: E402
from tex_preamble import render_preamble  # noqa: E402

C_GROUP_TASK = (
    "请阅读当前工作目录中的完整课堂材料，自主规划并生成一份高质量大学课程 LaTeX 讲义。"
    "保留教师的原始教学逻辑、公式、例题、证明；使用 read_image 查看 workspace/candidate_figures.json 中的候选图片"
    "并写入 workspace/selected_figures.json，正文中仅用 %%FIGk%% 占位符插入选中图片（严禁手写 \\includegraphics/\\begin{figure}）。"
    "严禁生成任何分节小结、全讲小结、知识点汇总或重复性概括段落。"
    "遇到识别错误或数学冲突时，主动查阅相关材料并进行必要计算。最终生成完整的 output/notes.tex 并及时结束，"
    "严禁反复调用 pdftotext/pdfinfo 逐页检查版面或为普通 Overfull/Underfull 警告反复改稿。"
)

D_GROUP_TASK = (
    "请遵循当前目录中的 AGENTS.md 指令，阅读 source/ 中的完整课堂材料，"
    "专注于数学内容生成、证据查阅、插图判断和 TeX 写作，在 workspace/ 中维护大纲、数学约定与分节进度，保留必要的数学推理与 Python/SymPy 验算。"
    "必须用 read_image 查看 workspace/candidate_figures.json（候选 >= 5 张时先看 workspace/thumbnails/ 缩略图集），"
    "将全部候选图去向写入 workspace/selected_figures.json，正文中仅用 %%FIGk%% 占位符插入选中图片（严禁手写 \\includegraphics/\\begin{figure}/\\begin{minipage}）；"
    "严禁生成任何分节小结、全讲小结、知识点汇总或重复性概括段落。"
    "组装完整的 output/notes.tex 并确认完整后及时结束，严禁反复调用 pdftotext/pdfinfo 逐页检查版面或为普通 Overfull/Underfull 警告反复改稿。"
)


def _set_readonly_tree(path: pathlib.Path) -> None:
    for root, dirs, files in os.walk(path):
        for f in files:
            fp = pathlib.Path(root) / f
            try:
                fp.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            except OSError:
                pass


def prepare(lecture_dir: pathlib.Path, work_dir: pathlib.Path, group: str = "D") -> pathlib.Path:
    if not (lecture_dir / "fuse.json").is_file():
        raise FileNotFoundError(f"Missing fuse.json in {lecture_dir}")

    if work_dir.exists():
        # 先恢复只读权限以便安全重建实验目录（绝不碰正式 data/）
        for root, _, files in os.walk(work_dir):
            for f in files:
                try:
                    (pathlib.Path(root) / f).chmod(0o644)
                except OSError:
                    pass
        shutil.rmtree(work_dir)

    src_out = work_dir / "source"
    tpl_out = work_dir / "template"
    ws_out = work_dir / "workspace"
    out_dir = work_dir / "output"
    for d in (src_out, tpl_out, ws_out / "sections", out_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 复制只读课堂材料（仅复制存在的文件/目录）
    for name in ("fuse.json", "asr.json", "ocr.json", "boards.json", "pictures.json"):
        p = lecture_dir / name
        if p.is_file():
            shutil.copy2(p, src_out / name)
    for dname in ("pictures", "boards", "board_ocr"):
        dp = lecture_dir / dname
        if dp.is_dir():
            shutil.copytree(dp, src_out / dname)
    _set_readonly_tree(src_out)

    # 写入排版模板（复用生产 tex_preamble.render_preamble）
    preamble = render_preamble(
        title=_esc_text(lecture_dir.name),
        author="",
        provenance="Lecture2Tex DSH Experiment",
        ts_macros="",
        extra_lines=(r"\graphicspath{{../source/pictures/}{../source/}}",),
    )
    (tpl_out / "preamble.tex").write_text(preamble, encoding="utf-8")
    (tpl_out / "example.tex").write_text(
        preamble
        + "\n\\section{示例节标题}\n\\begin{theorem}[示例定理]\n设 $f$ 在 $[a,b]$ 上连续。\n\\end{theorem}\n"
        + "\\begin{proof}\n此处填写完整证明。\n\\end{proof}\n\\end{document}\n",
        encoding="utf-8",
    )

    # D/E/F 组注入讲义专用 AGENTS.md；C 组保持原生无专用指令
    if group.upper() in ("D", "E", "F"):
        shutil.copy2(pathlib.Path(__file__).resolve().parent / "AGENTS.md", work_dir / "AGENTS.md")

    # 同步生成候选插图清单、缩略图集与辅助板书清单
    candidates, ref_crops = FS.collect_candidate_figures(lecture_dir)
    thumb_sheets = FS.build_thumbnail_sheets(candidates, lecture_dir, ws_out / "thumbnails")
    (ws_out / "candidate_figures.json").write_text(
        json.dumps(
            {
                "total": len(candidates),
                "thumbnail_sheets": [f"workspace/thumbnails/{s}" for s in thumb_sheets],
                "figures": candidates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (ws_out / "reference_crops.json").write_text(
        json.dumps({"total": len(ref_crops), "crops": ref_crops}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return work_dir


def main() -> int:
    ap = argparse.ArgumentParser(description="构造 DSH 原生 Agent 讲义生成隔离工作目录")
    ap.add_argument(
        "--lecture",
        default=str(ROOT / "data/数学分析（I）-王振富/2026-12-09"),
        help="原始讲次目录（只读复制）",
    )
    ap.add_argument(
        "--workdir",
        default=str(ROOT / "data/test/dsh_writer_shufen_1209_D"),
        help="隔离实验输出目录",
    )
    ap.add_argument("--group", choices=("C", "D", "E", "F"), default="D")
    args = ap.parse_args()
    wd = prepare(pathlib.Path(args.lecture), pathlib.Path(args.workdir), group=args.group)
    print(f"Prepared isolated workspace: {wd} (group={args.group})")
    for sub in ("AGENTS.md", "source", "template", "workspace", "output"):
        p = wd / sub
        print(f"  - {sub:10s}: {'EXISTS' if p.exists() else 'OMITTED'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

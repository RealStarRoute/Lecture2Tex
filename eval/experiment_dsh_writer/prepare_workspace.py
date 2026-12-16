#!/usr/bin/env python3
"""prepare_workspace.py —— 为 DSH 原生 Agent 讲义生成实验构造隔离工作目录（零 API 调用）。"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import stat
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
from tex_preamble import render_preamble  # noqa: E402

C_GROUP_TASK = (
    "请阅读当前工作目录中的完整课堂材料，自主规划并生成一份高质量大学课程 LaTeX 讲义。"
    "保留教师的原始教学逻辑、公式、例题、证明及插图。遇到识别错误或数学冲突时，"
    "主动查阅相关材料并进行必要计算。你可以自行使用工作目录中的文件管理进度。"
    "最终生成完整的 output/notes.tex，并确保能够编译为 PDF。"
)

D_GROUP_TASK = (
    "请遵循当前目录中的 AGENTS.md 指令，阅读 source/ 中的完整课堂材料，"
    "在 workspace/ 中维护大纲、数学约定与分节进度，必要时使用 Python/SymPy 验算关键公式，"
    "最终组装完整的 output/notes.tex 并使用本地 tectonic 编译验证 PDF 生成成功。"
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
        title=lecture_dir.name,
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

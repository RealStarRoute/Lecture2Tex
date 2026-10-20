#!/usr/bin/env python3
r"""⑧ Text to PDF —— 只做本地编译：.tex 进，.pdf 出，内容与格式零改动。

这一步**不调 API、不重写、不修复**。07 交出来的 notes.tex 是什么，PDF 里就是
什么；这里只负责找一个本地 TeX 引擎（默认 tectonic）把它编译出来。

为什么单独成一步
================
- 编译是唯一需要 TeX 发行版/引擎的环节，和「生成内容」分开后，07 可以在没有
  TeX 的机器上跑、08 可以在不联网的机器上跑；
- 也让「排版出问题」与「内容被模型改坏」两件事可以分开定位。

用法：
    python steps/08_text_to_pdf/text_to_pdf.py data/1              # 编译 data/1/notes.tex
    python steps/08_text_to_pdf/text_to_pdf.py data/1/notes.tex    # 指定文件
    python steps/08_text_to_pdf/text_to_pdf.py data/1 --outdir data/1/build

退出码：0=成功；1=编译失败；2=输入/引擎问题。
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def find_tectonic(explicit: str | None = None) -> str | None:
    """显式 $TECTONIC → ~/bin/tectonic → /tmp/tectonic → PATH。"""
    for c in (explicit or os.environ.get("TECTONIC"),
              str(Path.home() / "bin/tectonic"), "/tmp/tectonic"):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return shutil.which("tectonic")


def pick_tex(target: Path) -> Path:
    """接受 .tex 文件或工作目录；目录默认 notes.tex。"""
    if target.is_file():
        return target
    if target.is_dir():
        p = target / "notes.tex"
        if p.is_file():
            return p
        cands = sorted(target.glob("*.tex"))
        if len(cands) == 1:
            return cands[0]
        raise SystemExit("❌ %s 里没有 notes.tex（找到 %d 个 .tex，请显式指定）"
                         % (target, len(cands)))
    raise SystemExit("❌ 找不到 %s" % target)


def _errors_from_log(log: Path, limit: int = 10) -> list[str]:
    if not log.is_file():
        return []
    bad = []
    for line in log.read_text(errors="ignore").splitlines():
        if re.match(r"^!", line):
            bad.append(line)
    return bad[:limit]


def compile_tex(tex: Path, outdir: Path, engine: str | None = None,
                keep_logs: bool = True, timeout: int = 600) -> tuple[int, Path | None, str]:
    """编译一个 .tex；返回 (退出码, pdf 路径, 引擎路径/错误说明)。"""
    exe = find_tectonic(engine)
    if not exe:
        return 2, None, ("找不到 tectonic：设 $TECTONIC，或放到 ~/bin/tectonic，"
                         "或 apt/官方安装后加入 PATH")
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [exe, "-X", "compile", str(tex), "--outdir", str(outdir)]
    if keep_logs:
        cmd.append("--keep-logs")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 1, None, "编译超时（%ss）" % timeout
    except OSError as exc:
        return 2, None, "启动失败：%s" % exc
    pdf = outdir / (tex.stem + ".pdf")
    if r.returncode != 0 or not pdf.is_file():
        tail = (r.stdout or r.stderr or "").strip().splitlines()[-8:]
        return (r.returncode or 1), None, "\n".join(tail)
    return 0, pdf, exe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="⑧ Text to PDF：本地编译，不改内容")
    ap.add_argument("target", help="notes.tex 或它所在的工作目录")
    ap.add_argument("--outdir", default=None,
                    help="PDF 输出目录（默认 <tex 所在目录>/build）")
    ap.add_argument("--engine", default=None, help="tectonic 可执行文件路径")
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--no-logs", action="store_true", help="不保留 .log")
    args = ap.parse_args(argv)

    tex = pick_tex(Path(args.target))
    outdir = Path(args.outdir) if args.outdir else (tex.parent / "build")
    print("⑧ Text to PDF")
    print("  输入：%s" % tex)
    print("  输出：%s" % outdir)
    rc, pdf, info = compile_tex(tex, outdir, args.engine,
                                keep_logs=not args.no_logs,
                                timeout=args.timeout)
    if rc != 0:
        print("  ❌ 编译失败（退出码 %d）" % rc, file=sys.stderr)
        if info:
            print(info, file=sys.stderr)
        log = outdir / (tex.stem + ".log")
        for line in _errors_from_log(log):
            print("    " + line, file=sys.stderr)
        return 1 if rc != 2 else 2
    print("  引擎：%s" % info)
    print("  ✅ %s (%.1f KB)" % (pdf, pdf.stat().st_size / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

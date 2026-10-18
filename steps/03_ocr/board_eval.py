"""评测整板 OCR 的识别质量：把每条 LaTeX 编译渲染成图，与原 crop 并排对照。

用法::

    ~/venvs/scinote/bin/python steps/03_ocr/board_eval.py \
        data/test/big_math_object/run_v1 --review-dir run_v1_review

输入是 board_ocr.py 的输出目录（含 *.board_ocr.json 与 <stem>.crops/）。
产出：
  * review/<stem>_rXXX.png —— 左：手写 crop，右：tectonic 排版结果；
  * review/summary.md —— 每区域一行：kind/平衡/截断/编译/对照图；
  * 控制台汇总（分子/分母形式）。

只做评测，不改识别结果。tectonic 编译失败不算崩溃，记为 compile=False。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

_DEFAULT_TECTONIC = str(Path.home() / "bin" / "tectonic")
TECTONIC = os.environ.get("TECTONIC") or shutil.which("tectonic") or _DEFAULT_TECTONIC

_DOC = r"""\documentclass[11pt]{article}
\usepackage{amsmath,amssymb}
\usepackage[a4paper,margin=6mm]{geometry}
\pagestyle{empty}
\begin{document}
\Large
%s
\end{document}
"""


def _text_to_doc(text: str) -> str:
    value = (text or "").strip()
    if not value:
        raise ValueError("empty text")
    # 已经是 display math 就直接放；否则包一层
    if not value.startswith(("\\[", "$$", "\\begin")):
        value = "\\[" + value + "\\]"
    return _DOC % value


def compile_render(text: str, png: Path, *, tectonic: str = TECTONIC) -> tuple[bool, str]:
    """编译成 PDF 再渲染 PNG，返回 (成功, 说明)。"""

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        tex = tdp / "r.tex"
        try:
            tex.write_text(_text_to_doc(text), encoding="utf-8")
        except ValueError as exc:
            return False, str(exc)
        out = tdp / "out"
        out.mkdir()
        try:
            proc = subprocess.run(
                [tectonic, "-X", "compile", str(tex), "--outdir", str(out)],
                capture_output=True,
                text=True,
                timeout=120,
            )
        except FileNotFoundError:
            return False, f"tectonic executable not found: {tectonic}"
        except subprocess.TimeoutExpired:
            return False, "tectonic timed out after 120s"
        pdf = out / "r.pdf"
        if proc.returncode != 0 or not pdf.exists():
            return False, (proc.stderr or proc.stdout or "")[-400:].replace("\n", " ")
        try:
            import pymupdf  # noqa: F401
        except ImportError:
            return False, "PyMuPDF is required to render tectonic output"

        doc = pymupdf.open(pdf)
        page = doc[0]
        pix = page.get_pixmap(dpi=200)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
        else:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        doc.close()
        cv2.imwrite(str(png), arr)
        return True, f"{pix.width}x{pix.height}"


def _load_mat(path: Path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(path)
    return g


def side_by_side(crop_path: Path, render_path: Path, out_path: Path) -> bool:
    """左 crop 右排版，同高拼接，中间留 8px 分隔。"""

    try:
        a = _load_mat(crop_path)
        b = _load_mat(render_path)
    except FileNotFoundError:
        return False
    h = min(a.shape[0], b.shape[0])
    a = cv2.resize(a, (max(1, int(a.shape[1] * h / a.shape[0])), h),
                   interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (max(1, int(b.shape[1] * h / b.shape[0])), h),
                   interpolation=cv2.INTER_AREA)
    sep = np.full((h, 8), 128, np.uint8)
    cv2.imwrite(str(out_path), np.hstack([a, sep, b]))
    return True


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="board_ocr 识别质量评测（编译 + 对照图）")
    ap.add_argument("outdir", help="board_ocr.py 的输出目录")
    ap.add_argument("--review-dir", default=None, help="对照图输出目录，默认 <outdir>/../<name>_review")
    ap.add_argument(
        "--tectonic",
        default=TECTONIC,
        help="tectonic executable (or set TECTONIC); defaults to PATH or ~/bin/tectonic",
    )
    a = ap.parse_args(argv)

    src = Path(a.outdir)
    if not src.is_dir():
        print(f"[error] board_ocr output directory not found: {src}", file=sys.stderr)
        return 2
    tectonic = shutil.which(a.tectonic) or a.tectonic
    if not tectonic or not Path(tectonic).exists():
        print(
            "[error] tectonic executable not found. Install tectonic or pass "
            "--tectonic <path> (the TECTONIC environment variable is also supported).",
            file=sys.stderr,
        )
        return 2
    review = Path(a.review_dir) if a.review_dir else src.parent / (src.name + "_review")
    review.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    n_ok = n_bal = n_full = 0
    n_total = 0
    for jpath in sorted(src.glob("*.board_ocr.json")):
        stem = jpath.name[: -len(".board_ocr.json")]
        data = json.loads(jpath.read_text(encoding="utf-8"))
        for r in data.get("regions", []):
            if not r.get("task"):
                continue  # detect-only 条目
            n_total += 1
            text = (r.get("text") or "").strip()
            diag = r.get("diagnostics", {})
            balanced = bool(diag.get("balanced"))
            truncated = bool(diag.get("truncated"))
            rid = r.get("id", "?")
            render = review / f"{stem}_{rid}_render.png"
            ok, note = (
                (False, "empty text")
                if not text
                else compile_render(text, render, tectonic=tectonic)
            )
            crop = src / f"{stem}.crops" / f"{rid}.png"
            pair = review / f"{stem}_{rid}_pair.png"
            if ok and crop.exists():
                side_by_side(crop, render, pair)
            rows.append({
                "stem": stem, "id": rid, "kind": r.get("kind"),
                "balanced": balanced, "truncated": truncated,
                "compile": ok, "note": note, "pair": pair.name if pair.exists() else "",
                "len": len(text),
            })
            n_ok += ok
            n_bal += balanced
            n_full += (not truncated)
            print(f"  {stem} {rid}: kind={r.get('kind')} bal={balanced} "
                  f"trunc={truncated} compile={'✅' if ok else '❌'}"
                  + ("" if ok else f"  [{note[-120:]}]"))

    md = ["# board_ocr 识别质量对照", "",
          f"- 区域总数：{n_total}",
          f"- 括号平衡：{n_bal}/{n_total}",
          f"- 未截断：{n_full}/{n_total}",
          f"- tectonic 编译通过：{n_ok}/{n_total}", "",
          "| 图 | 区域 | kind | 平衡 | 截断 | 编译 | 文本长 | 对照图 |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['stem']} | {r['id']} | {r['kind']} | {'✓' if r['balanced'] else '✗'} "
                  f"| {'✗' if r['truncated'] else '✓'} | {'✓' if r['compile'] else '✗'} "
                  f"| {r['len']} | {r['pair']} |")
    (review / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n对照图与 summary.md -> {review}")
    print(f"编译通过 {n_ok}/{n_total}，平衡 {n_bal}/{n_total}，完整 {n_full}/{n_total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

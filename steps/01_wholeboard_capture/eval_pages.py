#!/usr/bin/env python
"""整板出图评测：参考板面有没有都被交付、交付了多少张。

参考集 = 人工挑出的「每块不同板面最全的一张」（data/2 见 data/2_states/gt/，15 张）。
一张参考图算「被覆盖」= 它的字都在某张交付图里（page_dedup.contained，丢格 ≤ --slack；
两张图裁框不同，比去重的 6% 放宽一点）。

    python eval_pages.py --ref data/2_states/gt --pages data/2_states/ev4/states.json
    python eval_pages.py --ref data/2_states/gt --pages data/2_cap9/boards.json

--pages 可给 states.json（image_clean）、pages.json（image_clean）或 capture 的 boards.json（image）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from page_dedup import contained  # noqa: E402


def delivered(path: Path) -> list[Path]:
    d = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    out = []
    boards = d.get("boards")
    rows = (sum(boards.values(), []) if isinstance(boards, dict) else boards) or []
    for r in rows:
        rel = r.get("image_clean") or r.get("image")
        if rel and (base / rel).exists():
            out.append(base / rel)
    return out


def _blank_border(img, frac: float):
    """参考图四周 frac 宽的一圈抹成板面色（中位色）：板框线、横梁、话筒根不算板书。"""
    if frac <= 0:
        return img
    h, w = img.shape[:2]
    by, bx = int(round(h * frac)), int(round(w * frac / 4))
    out = img.copy()
    fill = np.median(img[by:h - by, bx:w - bx].reshape(-1, 3), axis=0).astype(img.dtype)
    out[:by], out[h - by:], out[:, :bx], out[:, w - bx:] = fill, fill, fill, fill
    return out


def evaluate(ref_dir: Path, pages: list[Path], slack: float, border: float = 0.0) -> dict:
    imgs = {p: cv2.imread(str(p)) for p in pages}
    rows = []
    for ref in sorted(ref_dir.glob("*.png")):
        r = _blank_border(cv2.imread(str(ref)), border)
        best = (1.0, None)
        for p, im in imgs.items():
            if im is None:
                continue
            if im.shape[:2] != r.shape[:2]:
                im = cv2.resize(im, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_AREA)
            lost, _ = contained(r, im)
            if lost < best[0]:
                best = (lost, p)
        rows.append({"ref": ref.name, "lost": round(best[0], 3),
                     "by": best[1].name if best[1] else None, "covered": best[0] <= slack})
    return {"pages": len(pages), "covered": sum(r["covered"] for r in rows),
            "refs": len(rows), "detail": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--pages", type=Path, required=True, nargs="+")
    ap.add_argument("--slack", type=float, default=0.15)
    ap.add_argument("--ignore-border", type=float, default=0.0,
                    help="忽略参考图四周这么宽（占高度比例；左右取其 1/4）的一圈：板框线/横梁不算板书。"
                         "不同方法裁框不同，边框线会被算成「丢字」")
    a = ap.parse_args()
    for path in a.pages:
        r = evaluate(a.ref, delivered(path), a.slack, a.ignore_border)
        print(f"{path}: 覆盖 {r['covered']}/{r['refs']}，交付 {r['pages']} 张")
        for x in r["detail"]:
            if not x["covered"]:
                print(f"   漏 {x['ref']}（最接近 {x['by']}，丢格 {x['lost']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

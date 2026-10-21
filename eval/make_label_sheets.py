r"""给手绘图标注做「编号格子图」——你只用在图上读出格子号，不用拖框。

为什么这样标注
==============
板页很宽（984×221 那种），直接拖框在终端里没法做；而「哪个格子里有图」这种回答
既精确又不用工具。实测用 6×4 网格让人读格子，比让他报坐标省事得多，而且格子
换回像素是确定的（格子并集 + 小外扩）。

流程
----
1. 生成标注图（每张图叠 6×4 红网格 + 格子号 A1..F4）：

       python eval/make_label_sheets.py data/2/boards data/test/picture --outdir labels/sheets

2. 生成空标签模板，把「板名 = 格子号」填进去（可多个格子，逗号分隔）：

       # labels/labels.json
       {
         "data/2/boards/b01e00_s00.png": {"cells": ["F2", "F3", "F4"]},
         "data/2/boards/b00e01_s03.png": {"cells": ["E1", "F1"]},
         "data/2/boards/b00e00_s01.png": {"cells": ["D1", "E1"]}
       }

   没有图的板写 ``{"cells": []}`` —— 这些「负样本」和正样本同样重要，别只标有图的。

3. 交给 ``eval/train_diagram_detector.py`` 转成 YOLO 数据集并训练。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COLS, ROWS = 6, 4
LABELS = "ABCDEF"


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def grid_image(src: Path, dst: Path, scale: float = 1.0) -> tuple[int, int]:
    im = Image.open(src).convert("RGB")
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    w, h = im.size
    draw = ImageDraw.Draw(im)
    font = _font(max(14, min(34, int(h / 7))))
    for c in range(COLS + 1):
        x = int(w * c / COLS)
        draw.line([(x, 0), (x, h)], fill=(255, 40, 40), width=2)
    for r in range(ROWS + 1):
        y = int(h * r / ROWS)
        draw.line([(0, y), (w, y)], fill=(255, 40, 40), width=2)
    for r in range(ROWS):
        for c in range(COLS):
            tag = "%s%d" % (LABELS[c], r + 1)
            x, y = int(w * c / COLS) + 5, int(h * r / ROWS) + 4
            tw = draw.textlength(tag, font=font)
            draw.rectangle([x - 3, y - 2, x + tw + 3, y + font.size + 4], fill=(255, 255, 255))
            draw.text((x, y), tag, fill=(200, 0, 0), font=font)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst)
    return w, h


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="生成 6x4 编号网格标注图 + 标签模板")
    ap.add_argument("sources", nargs="+",
                    help="目录或图片（目录取其下 *.png）")
    ap.add_argument("--outdir", default="labels/sheets", type=Path)
    ap.add_argument("--scale", type=float, default=1.0, help="放大倍数（小图建议 2）")
    ap.add_argument("--skip-derived", action="store_true", default=True,
                    help="跳过 *_src/_ocr/_revealed/_ink 派生图（默认开）")
    args = ap.parse_args(argv)

    images: list[Path] = []
    for s in args.sources:
        p = Path(s)
        if p.is_dir():
            images.extend(sorted(p.glob("*.png")))
        elif p.is_file():
            images.append(p)
    kept = []
    for p in images:
        stem = p.stem
        if args.skip_derived and stem.endswith(("_src", "_ocr", "_revealed", "_ink")):
            continue
        kept.append(p)

    template: dict[str, dict] = {}
    for src in kept:
        rel = str(src)
        dst = args.outdir / (src.parent.name + "_" + src.stem + ".png")
        w, h = grid_image(src, dst, args.scale)
        template[rel] = {"cells": [], "_size": [w, h]}
        print(f"  {rel} → {dst}  ({w}x{h})")
    tpl = args.outdir / "labels_template.json"
    tpl.write_text(json.dumps(template, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  共 {len(kept)} 张；标签模板 → {tpl}")
    print("  填法：{\"cells\": [\"F2\",\"F3\"]}；没有图的板写 {\"cells\": []}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

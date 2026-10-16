"""核对 spotting/分组框对墨迹的覆盖：有墨无框 = 潜在漏检。

用法::

    ~/venvs/scinote/bin/python steps/03_ocr/board_coverage.py \
        data/test/big_math_object data/test/big_math_object/run_v1

输入：板面图目录 + board_ocr 输出目录。对每张图：
  1. 暗板局部对比度提墨迹（大核背景估计 + 阈值 + 去小块噪声）；
  2. 把识别出的区域框涂到画布上（膨胀 12px 容忍边距）；
  3. 剩余墨迹做连通域，报告 ≥500px 且边长 ≥25px 的漏检块（排除边框噪声）。

只报数不改文件。横向条纹（宽高比 >30）大概率是板沿/渐晕噪声，标记为 edge。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def ink_mask(g: np.ndarray) -> np.ndarray:
    """暗板亮粉笔：局部背景估计 + 正差阈值。"""

    bg = cv2.blur(g.astype(np.float32), (151, 151))
    ink = ((g.astype(np.float32) - bg) > 25).astype(np.uint8) * 255
    # 去孤立噪点（2×2 开）
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="spotting 覆盖核对（有墨无框）")
    ap.add_argument("images", help="板面图目录")
    ap.add_argument("outdir", help="board_ocr.py 输出目录")
    a = ap.parse_args(argv)

    img_dir, out_dir = Path(a.images), Path(a.outdir)
    total_miss = total_boards = 0
    for jpath in sorted(out_dir.glob("*.board_ocr.json")):
        stem = jpath.name[: -len(".board_ocr.json")]
        src = next((img_dir / f"{stem}{e}" for e in IMAGE_EXTS
                    if (img_dir / f"{stem}{e}").exists()), None)
        if src is None:
            print(f"  {stem}: 找不到源图，跳过")
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        boxes = [r["bbox"] for r in data.get("regions", []) if len(r.get("bbox", [])) == 4]
        g = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        ink = ink_mask(g)
        canvas = np.zeros((h, w), np.uint8)
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(canvas, (x1 - 12, y1 - 12), (x2 + 12, y2 + 12), 255, -1)
        leftover = cv2.bitwise_and(ink, cv2.bitwise_not(canvas))
        n, lab, st, _ = cv2.connectedComponentsWithStats(leftover)
        misses = []
        for i in range(1, n):
            x, y, bw, bh, area = st[i]
            if area < 500 or bw < 25 or bh < 12:
                continue
            edge = bw / max(1, bh) > 30 or x < 4 or y < 4 or x + bw > w - 4
            misses.append((x, y, bw, bh, area, edge))
        misses.sort(key=lambda m: -m[4])
        total_boards += 1
        real = [m for m in misses if not m[5]]
        total_miss += len(real)
        print(f"  {stem}: 框 {len(boxes)} 个，未覆盖墨块 {len(real)} 个"
              + (f"（另有边缘噪声 {len(misses) - len(real)}）" if len(real) != len(misses) else ""))
        for x, y, bw, bh, area, _ in real[:6]:
            print(f"      x[{x},{x+bw}] y[{y},{y+bh}] {bw}×{bh} area={area}")
    print(f"\n合计：{total_boards} 张板，未覆盖墨块 {total_miss} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

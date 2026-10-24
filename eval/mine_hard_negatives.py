#!/usr/bin/env python3
r"""挖困难负样本：把检测器在「无图板页」上的误报裁出来，当作训练用负样本。

为什么需要
==========
板页上的花括号、大字母、箭头、表格线很容易被误判成"手绘图"。这类区域只占板面几个百分点，
但模型没见过它们被标为"负"，就会反复误报。把误报裁出来单独喂给训练器，比单纯多标板页
更划算（实测每 39 块板才 25 个候选、人工 1 分钟能过完）。

用法
----
    python eval/mine_hard_negatives.py --models runs/diagram/v4/weights/best.pt \
        --boards data/1/boards data/2/boards data/7/boards \
        --out labels/hard_neg --conf 0.10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def iou(a, b) -> float:
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    if xb <= xa or yb <= ya:
        return 0.0
    inter = (xb - xa) * (yb - ya)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="挖困难负样本（误报裁片）")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--boards", nargs="+", required=True, help="板页目录（含 *_src 等派生图）")
    ap.add_argument("--out", type=Path, default=Path("labels/hard_neg"))
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--labels", type=Path, default=Path("labels/labels.json"),
                    help="真值标注；用于排除真阳性")
    ap.add_argument("--pad", type=float, default=0.35, help="裁片外扩比例（保留上下文）")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    truth = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels.is_file() else {}
    images: list[Path] = []
    for d in args.boards:
        images += [p for p in sorted(Path(d).glob("*.png"))
                   if not p.stem.endswith(("_src", "_ocr", "_revealed", "_ink"))]
    models = [YOLO(m) for m in args.models]
    args.out.mkdir(parents=True, exist_ok=True)

    n_crop = 0
    manifest = []
    for img_path in images:
        rel = img_path.as_posix()
        gt = [[float(v) for v in b] for b in (truth.get(rel, {}).get("boxes") or [])]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        for m in models:
            r = m.predict(img, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
            if r.boxes is None:
                continue
            for box, score in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                nb = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
                if max((iou(nb, g) for g in gt), default=0) >= 0.3:
                    continue                      # 真阳性，不是负样本
                x1, y1, x2, y2 = box
                bw, bh = x2 - x1, y2 - y1
                px1 = int(max(0, x1 - bw * args.pad)); py1 = int(max(0, y1 - bh * args.pad))
                px2 = int(min(w, x2 + bw * args.pad)); py2 = int(min(h, y2 + bh * args.pad))
                if px2 - px1 < 16 or py2 - py1 < 16:
                    continue
                crop = img[py1:py2, px1:px2]
                name = f"hn_{img_path.parent.parent.name}_{img_path.stem}_{n_crop:04d}.png"
                cv2.imwrite(str(args.out / name), crop)
                manifest.append({"file": name, "source": rel,
                                 "bbox_native": [int(x1), int(y1), int(x2), int(y2)],
                                 "conf": round(float(score), 3)})
                n_crop += 1
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  ✓ 挖出 {n_crop} 个困难负样本 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

r"""把手绘图标注（格子号）变成 YOLO 数据集，并微调一个小检测器。

为什么训模型而不是继续调提示词
==============================
2026-10-21 实测：视觉模型（云端 GLM-4.6V / 本地 GLM-4.6V-Flash）给的结果
**不可复现**——同一张图同一提示，第 1 次有框、第 2 次起返回空（llama.cpp 多模态缓存），
即使绕开缓存，多次采样给的框位置也会飘；切块放大能救回小图但会误报文字笔画。
所以改走监督学习：标注 30–50 块板，训一个单类（diagram）小检测器，毫秒级、可复现。

标注怎么来
----------
``eval/make_label_sheets.py`` 生成 6×4 编号网格图；人工只填「哪个格子里有图」：

    {"data/2/boards/b01e00_s00.png": {"cells": ["F2", "F3", "F4"]},
     "data/2/boards/b00e01_s03.png": {"cells": ["E1", "F1"]},
     "data/1/boards/b00e00_s01.png": {"cells": []}}      ← 空 cells = 负样本

格子 → 像素：格子并集 + 每边 1.5% 外扩（图画通常会越过格子线）。

划分（避免泄漏）
----------------
按**父目录 + 视频号**分组切分（同一条视频的板页绝不会同时出现在训练和验证集里），
比随机切分可信得多。

用法
----
    # 1. 生成标注图
    python eval/make_label_sheets.py data/1/boards data/2/boards data/test/picture \
        --outdir labels/sheets

    # 2. 填好 labels/labels.json 后
    python eval/train_diagram_detector.py labels/labels.json \
        --base yolo11s.pt --epochs 60 --imgsz 640 --batch 4 --device 0

    # 3. 产出：runs/diagram/*/weights/best.pt + 验证集指标 + 逐图召回
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict

from PIL import Image
from pathlib import Path

COLS, ROWS = 6, 4
LABELS = "ABCDEF"


def cells_to_box(cells: list[str], w: int, h: int, pad_frac: float = 0.015):
    """格子号 → 像素框（并集 + 外扩）；返回 (x1,y1,x2,y2) 或 None。"""
    xs0, ys0, xs1, ys1 = [], [], [], []
    for cell in cells or []:
        s = str(cell).strip().upper()
        if len(s) < 2 or s[0] not in LABELS or s[1] not in "1234":
            continue
        c = LABELS.index(s[0])
        r = int(s[1]) - 1
        xs0.append(c / COLS); xs1.append((c + 1) / COLS)
        ys0.append(r / ROWS); ys1.append((r + 1) / ROWS)
    if not xs0:
        return None
    px, py = pad_frac, pad_frac
    return (max(0.0, min(xs0) - px), max(0.0, min(ys0) - py),
            min(1.0, max(xs1) + px), min(1.0, max(ys1) + py))


def entry_boxes(meta: dict, w: int, h: int) -> list[list[float]]:
    """标签条目 → 归一化框 (x1,y1,x2,y2)。

    支持两种写法（``eval/label_app.py`` 写 ``boxes``，旧的格子标注写 ``cells``）：
    - ``{"boxes": [[0.84,0.25,1.0,1.0]]}``  归一化；若值 >1.5 视为像素
    - ``{"cells": ["F2","F3"]}``            格子号
    只取第一个框（当前每个板最多一张图）；多框时取并集。
    """
    boxes = meta.get("boxes") or []
    norm = []
    for b in boxes:
        if not b or len(b) < 4:
            continue
        vals = [float(v) for v in b[:4]]
        if max(vals) > 1.5:                      # 像素坐标
            vals = [vals[0] / w, vals[1] / h, vals[2] / w, vals[3] / h]
        x1, y1, x2, y2 = (max(0.0, min(1.0, v)) for v in vals)
        if x2 > x1 and y2 > y1:
            norm.append((x1, y1, x2, y2))
    if norm:
        # ⚠️ 绝不取并集：一张图里可能有 3~7 个分散的图（实测 17.png 有 7 个），
        #    并集会把几乎整张图框成一个目标，模型就学成「整图都是图」。
        return [list(b) for b in norm]
    one = cells_to_box(meta.get("cells") or [], w, h)
    return [list(one)] if one else []


def group_key(path: str) -> str:
    """划分用的组：data 下的讲次目录（data/3/2、data/1…）。

    同一条视频的板页绝不能同时出现在训练和验证集里；data/3 下每讲一个
    子目录，只取两级（data/3）会把 16 讲并成一组、要么全训要么全验。
    """
    p = Path(path)
    parts = p.parts
    if "data" in parts:
        i = parts.index("data")
        return "/".join(parts[i:i + 3])
    return str(p.parent)


def build_dataset(labels: dict, root: Path, out: Path, val_frac: float = 0.34,
                  seed: int = 0, split_override=None) -> tuple[int, int, int]:
    """写 YOLO 数据集；返回 (训练图数, 验证图数, 正样本框数)。

    ``split_override=(train_dict, val_dict)`` 时直接用给定切分（--split random）。
    """
    if split_override:
        train_d, val_d = split_override
        pending = [("train", k, v) for k, v in train_d.items()] + \
                  [("val", k, v) for k, v in val_d.items()]
    else:
        pending = []
        groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        for img, meta in labels.items():
            groups[group_key(img)].append((img, meta))
        keys = sorted(groups)
        rng = random.Random(seed)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) > 1 else 0
        val_groups = set(keys[:n_val])
        for key, items in groups.items():
            for img, meta in items:
                pending.append(("val" if key in val_groups else "train", img, meta))

    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_train = n_val_imgs = n_boxes = 0
    for split, img, meta in pending:
        src = Path(img)
        if not src.is_absolute():
            src = root / img if (root / img).is_file() else Path(img)
        if not src.is_file():
            print(f"  ⚠️ 缺图跳过：{img}")
            continue
        with Image.open(src) as im:
            w, h = im.size
        dst = out / "images" / split / (Path(img).with_suffix("").as_posix().replace("/", "_")
                                        + src.suffix)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        lines = []
        for box in entry_boxes(meta, w, h):
            x1, y1, x2, y2 = box
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw, bh = x2 - x1, y2 - y1
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            n_boxes += 1
        (out / "labels" / split / (dst.stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if split == "train":
            n_train += 1
        else:
            n_val_imgs += 1
    return n_train, n_val_imgs, n_boxes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="用格子标注微调手绘图检测器")
    ap.add_argument("labels", type=Path, help="labels.json（图路径 → {cells: [...]}）")
    ap.add_argument("--root", default=".", help="相对路径的基准目录")
    ap.add_argument("--dataset", default="labels/dataset", type=Path)
    ap.add_argument("--base", default="yolo11s.pt", help="预训练权重（yolo11n/s/m 或 yoloe-26s-seg.pt）")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", default="runs/diagram")
    ap.add_argument("--name", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.34)
    ap.add_argument("--split", choices=("group", "random"), default="group",
                    help="group=按视频分组（默认，防泄漏）；random=按图随机（样本少时用，保证验证集有正样本）")
    args = ap.parse_args(argv)

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    root = Path(args.root).resolve()
    ds = args.dataset
    if ds.exists():
        shutil.rmtree(ds)
    if args.split == "random":
        import random as _r
        items = list(labels.items())
        pos = [kv for kv in items if (kv[1].get("boxes") or kv[1].get("cells"))]
        neg = [kv for kv in items if not (kv[1].get("boxes") or kv[1].get("cells"))]
        rng = _r.Random(args.seed)
        rng.shuffle(pos); rng.shuffle(neg)
        n_val_pos = max(1, int(round(len(pos) * args.val_frac)))
        n_val_neg = int(round(len(neg) * args.val_frac))
        val = dict(pos[:n_val_pos] + neg[:n_val_neg])
        train = dict(pos[n_val_pos:] + neg[n_val_neg:])
        labels = {"train": train, "val": val}
    n_tr, n_va, n_box = build_dataset(labels, root, ds, args.val_frac, args.seed,
                                      split_override=(labels.get("train"), labels.get("val"))
                                      if args.split == "random" else None)
    print(f"  数据集：训练 {n_tr} 张 / 验证 {n_va} 张，正样本框 {n_box} 个")
    if n_box == 0:
        print("  ❌ 没有任何正样本（cells 全空），先标几张有图的板")
        return 2

    yaml_path = ds / "data.yaml"
    yaml_path.write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: diagram\n"
        % ds.resolve().as_posix(), encoding="utf-8")

    from ultralytics import YOLO
    project = Path(args.project).resolve()
    model = YOLO(args.base)
    name = args.name or ("ft_%s" % Path(args.base).stem)
    model.train(data=str(yaml_path), epochs=args.epochs, imgsz=args.imgsz,
                batch=args.batch, device=args.device, seed=args.seed,
                project=str(project), name=name, exist_ok=True,
                patience=max(10, args.epochs // 3), plots=True,
                # 小样本 + 每图 1~7 个目标：mosaic/大角度会把目标切出画面，
                # 等于让一部分训练样本变成负样本（实测这是第一轮「学废」的主因）
                mosaic=0.0, close_mosaic=0, scale=0.3, translate=0.05,
                degrees=0.0, fliplr=0.5, hsv_v=0.3)
    best = Path(args.project) / name / "weights" / "best.pt"
    print(f"\n  训练完成 → {best}")
    print("  下一步：把 best.pt 接到 04（source=`trained-diagram`）：")
    print(f"    cp {best} models/diagram_yolo11s.pt   # 04 默认会加载这个路径")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

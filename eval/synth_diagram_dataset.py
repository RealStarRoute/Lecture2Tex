r"""用少量标注合成训练集：把手绘图抠出来贴到空板上，生成几百张带框的训练图。

为什么需要它
============
2026-10-21 实测：用 12 个正样本直接训 YOLO11s，模型完全学不会（60 epoch 后
在 ``b00e00_s01`` 上输出 107 个噪声框，mAP50≈0.006）。目标检测的经验下限是
几百个实例，而我们**全部数据只有 28 张图（12 正 / 16 负）**。

做法（贴图增强）
----------------
1. 正样本：按标注框从原图抠出图形（带一点边缘羽化，避免明显接缝）；
2. 背景：从**空板**（标注为 ``boxes: []`` 的图）里随机取一块；
3. 每个合成样本随机粘贴 1–2 个图形，随机缩放/旋转/平移/亮度对比度；
4. 生成 YOLO 数据集（图像 + 归一化框标签）。

防泄漏
------
``--holdout`` 指定的图**不参与抠图**，只用于最后测试——否则测出来的分数是
「模型认出了自己贴过的图」，没有意义。

用法
----
    python eval/synth_diagram_dataset.py labels/labels.json \
        --holdout data/2/boards/b01e00_s00.png \
        --out labels/synth --n 600
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np


def load_labels(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def boxes_of(meta: dict) -> list[list[float]]:
    out = []
    for b in meta.get("boxes") or []:
        if len(b) >= 4:
            out.append([float(v) for v in b[:4]])
    return out


def read_image(p: Path) -> np.ndarray | None:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return img


def crop_with_alpha(img: np.ndarray, box: list[float], feather: int = 6):
    """按归一化框抠图，返回 (bgr, alpha)；边缘羽化，贴上去不会有硬接缝。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(box[0] * w)), int(round(box[1] * h)),
                      int(round(box[2] * w)), int(round(box[3] * h)))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 8, x2)), min(h, max(y1 + 8, y2))
    patch = img[y1:y2, x1:x2].copy()
    ph, pw = patch.shape[:2]
    alpha = np.ones((ph, pw), np.float32)
    f = max(2, min(feather, ph // 4, pw // 4))
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    alpha[:f, :] *= ramp[:, None]
    alpha[-f:, :] *= ramp[::-1, None]
    alpha[:, :f] *= ramp[None, :]
    alpha[:, -f:] *= ramp[::-1][None, :]
    # 让透明区更"吃"背景：暗像素（粉笔线之外）也调低权重
    gray = patch.mean(axis=2)
    alpha *= np.clip((gray - 40) / 120.0, 0.15, 1.0)
    return patch, np.clip(alpha, 0, 1)


def augment(patch: np.ndarray, alpha: np.ndarray, scale: float, angle: float,
            gain: float, bias: float):
    ph, pw = patch.shape[:2]
    nw, nh = max(8, int(pw * scale)), max(8, int(ph * scale))
    patch = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    patch = np.clip(patch.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if abs(angle) > 0.5:
        m = cv2.getRotationMatrix2D((nw / 2, nh / 2), angle, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        bw, bh = int(nh * sin + nw * cos), int(nh * cos + nw * sin)
        m[0, 2] += bw / 2 - nw / 2
        m[1, 2] += bh / 2 - nh / 2
        patch = cv2.warpAffine(patch, m, (bw, bh), borderValue=(0, 0, 0))
        alpha = cv2.warpAffine(alpha, m, (bw, bh), borderValue=0)
    return patch, alpha


def paste(canvas: np.ndarray, patch: np.ndarray, alpha: np.ndarray, x: int, y: int):
    H, W = canvas.shape[:2]
    ph, pw = patch.shape[:2]
    x = max(0, min(x, W - 4)); y = max(0, min(y, H - 4))
    pw = min(pw, W - x); ph = min(ph, H - y)
    if pw < 8 or ph < 8:
        return None
    p = patch[:ph, :pw].astype(np.float32)
    a = alpha[:ph, :pw][:, :, None]
    roi = canvas[y:y + ph, x:x + pw].astype(np.float32)
    canvas[y:y + ph, x:x + pw] = np.clip(p * a + roi * (1 - a), 0, 255).astype(np.uint8)
    return x, y, x + pw, y + ph


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="合成手绘图训练集（贴图增强）")
    ap.add_argument("labels", type=Path)
    ap.add_argument("--root", default=".", type=Path)
    ap.add_argument("--out", default="labels/synth", type=Path)
    ap.add_argument("--n", type=int, default=600, help="生成多少张")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--holdout", nargs="*", default=[],
                    help="不参与抠图、只用于测试的图（防泄漏）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    labels = load_labels(args.labels)
    holdout = set(args.holdout)

    figures: list[tuple[np.ndarray, np.ndarray]] = []
    backgrounds: list[Path] = []
    for img_rel, meta in sorted(labels.items()):
        p = args.root / img_rel
        if not p.is_file():
            continue
        if img_rel in holdout or not boxes_of(meta):
            backgrounds.append(p)          # 空图 / 留出图 → 只当背景
            continue
        img = read_image(p)
        if img is None:
            continue
        for b in boxes_of(meta):
            figures.append(crop_with_alpha(img, b))
    print(f"  图形 {len(figures)} 个（抠自 {len(labels) - len(backgrounds)} 张图）"
          f"｜背景 {len(backgrounds)} 张｜留出 {len(holdout)} 张")
    if not figures or not backgrounds:
        print("  ❌ 缺少图形或背景，无法合成")
        return 2

    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_val = int(args.n * args.val_frac)
    made = 0
    for i in range(args.n):
        bg = cv2.imread(str(rng.choice(backgrounds)), cv2.IMREAD_COLOR)
        if bg is None:
            continue
        # 背景随机亮度/对比度
        bg = np.clip(bg.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255)
        canvas = bg.astype(np.uint8)
        H, W = canvas.shape[:2]
        n_fig = rng.choices([0, 1, 2], weights=[0.15, 0.65, 0.20])[0]
        lines = []
        for _ in range(n_fig):
            patch, alpha = rng.choice(figures)
            scale = rng.uniform(0.6, 1.4)
            patch, alpha = augment(patch, alpha, scale, rng.uniform(-8, 8),
                                   rng.uniform(0.8, 1.2), rng.uniform(-20, 20))
            ph, pw = patch.shape[:2]
            if ph >= H or pw >= W:
                continue
            x = rng.randint(0, W - pw); y = rng.randint(0, H - ph)
            box = paste(canvas, patch, alpha, x, y)
            if not box:
                continue
            bx1, by1, bx2, by2 = box
            cx, cy = (bx1 + bx2) / 2 / W, (by1 + by2) / 2 / H
            bw, bh = (bx2 - bx1) / W, (by2 - by1) / H
            lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        split = "val" if i < n_val else "train"
        stem = f"synth_{i:05d}"
        cv2.imwrite(str(args.out / "images" / split / (stem + ".png")), canvas)
        (args.out / "labels" / split / (stem + ".txt")).write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        made += 1

    (args.out / "data.yaml").write_text(
        "path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: diagram\n"
        % args.out.resolve().as_posix(), encoding="utf-8")
    print(f"  ✓ 合成 {made} 张（验证 {n_val}）→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
基于 1.py 的检测逻辑，把 blackboard / projection screen 的图像区域分别提取出来。

产出：
  crops_by_class["blackboard"]        -> list[np.ndarray]  原尺寸裁剪（尺寸可能不同）
  crops_by_class["projection screen"] -> list[np.ndarray]
  batch_by_class["blackboard"]        -> np.ndarray (N, 224, 224, 3) uint8 BGR 统一尺寸数组
  batch_by_class["projection screen"] -> np.ndarray (N, 224, 224, 3) uint8 BGR
  boxes_by_class[...] / confs_by_class[...] -> 对应的框与置信度

同时把裁剪图写到 materials/crops/ 下。
"""
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLOE

# ------------------ 与 1.py 一致的配置 ------------------
MODEL = "yoloe-26s-seg.pt"
SOURCE = "3.png"
CLASSES = ["blackboard", "person", "projection screen"]
CONF = 0.25
TARGETS = ["blackboard", "projection screen"]   # 只提取这两类
# -------------------------------------------------------

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--mask", action="store_true",
                 help="只保留分割掩码内的像素，掩码外的像素置 0（黑色）")
_ap.add_argument("--outdir", default=None, help="输出目录（默认按是否 --mask 自动选择）")
_args = _ap.parse_args()

USE_MASK = _args.mask   # True: 只保留分割掩码内的像素（背景置 0）；False: 直接用边界框裁剪
PAD = 0                 # 裁剪时向外扩展的像素数
SAVE_DIR = Path(_args.outdir or ("materials/crops_masked" if USE_MASK else "materials/crops"))
BATCH_SIZE = (224, 224)  # 统一尺寸数组的目标大小

model = YOLOE(MODEL)
model.set_classes(CLASSES)
results = model.predict(SOURCE, conf=CONF, verbose=False)

crops_by_class = {name: [] for name in TARGETS}
boxes_by_class = {name: [] for name in TARGETS}
confs_by_class = {name: [] for name in TARGETS}

for res in results:
    img = res.orig_img                      # BGR ndarray，检测器实际看到的图
    h, w = img.shape[:2]
    names = res.names
    masks = res.masks.data.cpu().numpy() if res.masks is not None else None

    for idx, (box, cls, cf) in enumerate(zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf)):
        name = names[int(cls)]
        print(f"{name:20s} conf={float(cf):.3f} box={[round(v, 1) for v in box.tolist()]}")
        if name not in TARGETS:
            continue

        x1, y1, x2, y2 = (int(round(v)) for v in box.tolist())
        x1, y1 = max(0, x1 - PAD), max(0, y1 - PAD)
        x2, y2 = min(w, x2 + PAD), min(h, y2 + PAD)

        if USE_MASK and masks is not None and idx < len(masks):
            m = masks[idx]
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            crop = img.copy()
            crop[m < 0.5] = 0
            crop = crop[y1:y2, x1:x2]
        else:
            crop = img[y1:y2, x1:x2]

        if crop.size == 0:
            continue
        crops_by_class[name].append(crop)
        boxes_by_class[name].append([x1, y1, x2, y2])
        confs_by_class[name].append(float(cf))

# ------------------ 整理为数组 ------------------
batch_by_class = {}
for name in TARGETS:
    crops = crops_by_class[name]
    boxes_by_class[name] = np.asarray(boxes_by_class[name], dtype=np.float32).reshape(-1, 4)
    confs_by_class[name] = np.asarray(confs_by_class[name], dtype=np.float32)
    if crops:
        batch_by_class[name] = np.stack(
            [cv2.resize(c, BATCH_SIZE, interpolation=cv2.INTER_AREA) for c in crops]
        ).astype(np.uint8)
    else:
        batch_by_class[name] = np.empty((0, *BATCH_SIZE, 3), dtype=np.uint8)

# ------------------ 落盘 ------------------
for name in TARGETS:
    safe = name.replace(" ", "_")
    out_dir = SAVE_DIR / safe
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, crop in enumerate(crops_by_class[name], 1):
        cv2.imwrite(str(out_dir / f"{safe}_{i:02d}.png"), crop)
    if len(batch_by_class[name]):
        np.save(out_dir / f"{safe}_batch.npy", batch_by_class[name])
        np.save(out_dir / f"{safe}_boxes.npy", boxes_by_class[name])
        np.save(out_dir / f"{safe}_confs.npy", confs_by_class[name])

# ------------------ 报告 ------------------
print("\n" + "=" * 56)
for name in TARGETS:
    shapes = [c.shape for c in crops_by_class[name]]
    print(f"{name:18s} 数量={len(crops_by_class[name])}  裁剪形状={shapes}")
    print(f"{'':18s} batch 数组形状={batch_by_class[name].shape}  "
          f"boxes={boxes_by_class[name].shape}  confs={confs_by_class[name].shape}")
print("=" * 56)
print(f"\n已写出到: {SAVE_DIR.resolve()}")

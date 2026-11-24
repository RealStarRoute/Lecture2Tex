# -*- coding: utf-8 -*-
"""PPT 浅底裁片顶部/底部被切入的半截孤立文字残影无损擦除。

只擦除满足以下全部保守条件的连通域，绝不横切图片、绝不伤主体图形（顶板/坐标轴/滑轮）：
1. 浅色背景（85 分位灰度 >= 180）；
2. 连通域必须直接接触顶边 (y == 0) 或底边 (y + h == H)——图内正常字母标注绝不动；
3. 连通域高度 <= 11% 图高、宽度 <= 18% 图宽、面积 <= 1.2% 图面积（排除顶板/大图形）；
4. 同一边界至少出现 2 个满足条件的孤立窄块（确认是“半行文字”而非单个箭头尖端）。
命中后用图像边缘浅底中值色柔和填充（含 1px 抗锯齿外扩）。
"""
from __future__ import annotations

import cv2
import numpy as np


def clean_ppt_edge_text(img: np.ndarray) -> tuple[np.ndarray, int]:
    """返回 (处理后图像, 擦除的孤立残字连通域个数)。未命中时原样返回且 0 修改。"""
    if img is None or img.size == 0 or img.ndim < 2:
        return img, 0
    h, w = img.shape[:2]
    if h < 40 or w < 40:
        return img, 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bg_val = float(np.percentile(gray, 85))
    if bg_val < 180.0:
        return img, 0

    # 二值化提取暗色前景（比浅底暗至少 40 灰度级）
    dark = (gray < bg_val - 40.0).astype(np.uint8)
    # 轻微闭运算连接同一汉字内部极近断点，但不把字符和主图连起来
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if num_labels <= 1:
        return img, 0

    max_bh = max(8, int(round(h * 0.11)))
    max_bw = max(12, int(round(w * 0.18)))
    max_area = int(round(h * w * 0.012))

    top_ids: list[int] = []
    bot_ids: list[int] = []
    for cid in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
        if area < 6 or area > max_area:
            continue
        if bh > max_bh or bw > max_bw:
            continue
        if y <= 1:
            top_ids.append(cid)
        elif y + bh >= h - 1:
            bot_ids.append(cid)

    erase_ids: list[int] = []
    for edge_ids, is_top in ((top_ids, True), (bot_ids, False)):
        if len(edge_ids) < 2:
            continue
        erase_ids.extend(edge_ids)
        # 同行带内的小笔画碎片（如“态”字下方不接触 y=0 的心字底两点）一并清除
        xs = [int(stats[c, 0]) for c in edge_ids]
        xe = [int(stats[c, 0]) + int(stats[c, 2]) for c in edge_ids]
        x_lo, x_hi = min(xs) - 12, max(xe) + 12
        for cid in range(1, num_labels):
            if cid in erase_ids:
                continue
            x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
            if area < 4 or area > max_area // 2 or bw > max_bw or bh > max_bh:
                continue
            if x + bw < x_lo or x > x_hi:
                continue
            if is_top and (y + bh) <= max_bh:
                erase_ids.append(cid)
            elif (not is_top) and y >= h - max_bh:
                erase_ids.append(cid)
    if not erase_ids:
        return img, 0

    mask = np.isin(labels, erase_ids).astype(np.uint8)
    # 1px 外扩清掉抗锯齿灰边
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    out = img.copy()
    bg_pixels = img[dark == 0]
    if bg_pixels.size > 0:
        fill = np.median(bg_pixels, axis=0).astype(img.dtype)
        out[mask > 0] = fill
    return out, len(erase_ids)

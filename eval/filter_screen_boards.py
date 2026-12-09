#!/usr/bin/env python3
r"""过滤 boards/ 里的「荧幕页」——照片栏里拍到的投影幕布/投屏画面。

为什么删
========
PPT 录屏课的右栏是教室实拍照片，里面常有亮着的投影幕布。幕布上放的正是
主屏正在讲的 PPT（boards/ 里已有完整清晰的大屏版本），裁出来的「板页」
内容重复且模糊；混进讲义只会出现一段说不清来源的小字。照片栏偶尔还裁到
投屏桌面、讲台照片——同样没有教学价值。

怎么判（v1 颜色启发式 + 讲次级保护）
====================================
1. **讲次级保护**：该讲 classroom 页里「绿板」(HSV 绿、饱和) 占比 ≥40% 的
   页 ≥2，才认为这一讲真的有粉笔黑板，规则才会启用。data/3/2 这类黑板
   是黑蓝色的讲（绿判据不认识它）整体跳过——宁可漏删不可误删。
2. **页级判据**：非黑板色主导的页删除——亮底(>50%)或蓝底(≥60%)且绿板
   占比 <40%、暗中性色 <40%。命中样本实测：幕布上的暗蓝 PPT 目录、
   投屏电脑桌面、讲台照片。

**黑蓝黑板 vs 深蓝幕布颜色不可分**（data/3/2 实测两者蓝占比 85~93%），
靠保护一整体跳过这类讲。要覆盖它们需要「黑板/非黑板」二分类器（用
标注服务补标几十张难样本再训），是后续工作。

用法
----
    python eval/filter_screen_boards.py data/3/2 data/3/3 ...   # 试运行，只报告
    ... --apply                                                 # 真删

删除动作：boards.json 移除该行、boards/<stem>.png 与
board_ocr/<stem>.board_ocr.json 一并删除（③⑤⑥ 重跑即得干净讲义）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def color_fracs_bgr(im: np.ndarray | None) -> tuple[float, float, float, float]:
    if im is None or im.size == 0:
        return -1.0, -1.0, -1.0, -1.0
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    green = ((H >= 35) & (H <= 85) & (S > 40) & (V > 30) & (V < 200)).mean() * 100
    bright = (V > 150).mean() * 100
    blue = (((H < 25) | (H > 110)) & (S > 60)).mean() * 100
    dark_neutral = ((V < 110) & (S < 120) & ~((H >= 35) & (H <= 85))).mean() * 100
    return green, bright, blue, dark_neutral


def color_fracs(path: Path) -> tuple[float, float, float, float]:
    return color_fracs_bgr(cv2.imread(str(path)))


def is_screen(green: float, bright: float, blue: float, dark_neutral: float) -> bool:
    """非黑板色主导：绿板和暗中性都不占优时，亮底/蓝底即幕布/投屏。"""
    if green >= 40 or dark_neutral >= 40:
        return False
    return bright >= 50 or blue >= 60


def has_main_ppt(boards: list[dict]) -> bool:
    """本讲是否存在左侧主屏全高 PPT 页（960×540 坐标系下 x0 < 200、宽 >= 450、高 >= 380、宽/高 < 2.2）。"""
    for b in boards:
        if b.get("mode") != "ppt":
            continue
        r = b.get("rect")
        if not (isinstance(r, (list, tuple)) and len(r) == 4):
            continue
        w, h = r[2] - r[0], r[3] - r[1]
        if r[0] < 200 and w >= 450 and h >= 380 and (w / max(1, h)) < 2.2:
            return True
    return False


def is_side_ppt_screen(board: dict, main_ppt_exists: bool) -> bool:
    """主屏全高 PPT 已存在时，剔除所有教室摄像头翻拍到的荧幕/全景假 ppt 页：
    1. 右侧照片栏翻拍幕布（x0 >= 500 且宽 <= 420）；
    2. 全景双幕布教室长条图（宽/高 >= 2.2，如 [0, 0, 912, 252]）；
    3. 半高/局部摄像头裁切（高 <= 340，如左侧单幕布或讲台/课桌）。
    """
    if not main_ppt_exists or board.get("mode") != "ppt":
        return False
    r = board.get("rect")
    if not (isinstance(r, (list, tuple)) and len(r) == 4):
        return False
    w, h = r[2] - r[0], r[3] - r[1]
    if w <= 0 or h <= 0:
        return False
    if r[0] >= 500 and w <= 420:
        return True
    if h <= 340 or (w / h) >= 2.2:
        return True
    return False


def lecture_has_green_board(lecture: Path) -> bool:
    """该讲是否有绿粉笔黑板：classroom 页里绿板占比 ≥40% 的页 ≥2。"""
    d = json.loads((lecture / "boards.json").read_text(encoding="utf-8"))
    votes = 0
    for b in d.get("boards", []):
        if b.get("mode") != "classroom":
            continue
        green, _, _, _ = color_fracs(lecture / b["image"])
        if green >= 40:
            votes += 1
            if votes >= 2:
                return True
    return False


def classify_page(cls_model, source: Path | np.ndarray) -> tuple[str, float]:
    """二分类：blackboard（保留）/ other（幕布、投屏、照片 → 删）。"""
    inp = str(source) if isinstance(source, Path) else source
    r = cls_model.predict(inp, imgsz=224, verbose=False)
    probs = r[0].probs
    return cls_model.names[probs.top1], float(probs.top1conf)


def filter_rendered_boards(
    boards: list[dict],
    imgs: list[np.ndarray],
    *,
    cls_model=None,
    cls_conf: float = 0.75,
) -> tuple[list[int], list[str]]:
    """内存态幕布假板过滤：在 boardscan 写盘前直接剔除假幕布页，避免先落盘再删文件。

    返回 (保留的下标列表, 被剔除的标识/原因列表)。
    """
    if not boards:
        return [], []
    main_ppt = has_main_ppt(boards)
    side_drop = {i for i, b in enumerate(boards) if is_side_ppt_screen(b, main_ppt)}

    # 讲次级绿板保护：统计所有 classroom 页中绿板占比 >= 40% 的页数
    fracs: dict[int, tuple[float, float, float, float]] = {}
    green_votes = 0
    for i, b in enumerate(boards):
        if b.get("mode") != "classroom":
            continue
        f = color_fracs_bgr(imgs[i])
        fracs[i] = f
        if f[0] >= 40:
            green_votes += 1
    has_green = green_votes >= 2

    keep_idx: list[int] = []
    dropped: list[str] = []
    for i, b in enumerate(boards):
        tag = str(b.get("stem") or f"#{i}")
        if i in side_drop:
            dropped.append(f"{tag}(side_ppt)")
            continue
        if b.get("mode") != "classroom":
            keep_idx.append(i)
            continue
        if has_green:
            g, br, bl, dn = fracs[i]
            if is_screen(g, br, bl, dn):
                dropped.append(f"{tag}(screen_color)")
                continue
        elif cls_model is not None:
            label, conf = classify_page(cls_model, imgs[i])
            if label == "other" and conf >= cls_conf:
                dropped.append(f"{tag}(cls:{conf:.2f})")
                continue
        keep_idx.append(i)
    return keep_idx, dropped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="过滤 boards/ 里的幕布/投屏假板页")
    ap.add_argument("lectures", nargs="+", help="讲目录（含 boards.json）")
    ap.add_argument("--apply", action="store_true", help="真删（默认只报告）")
    ap.add_argument("--classifier", type=Path, default=None,
                    help="黑板二分类模型（yolo11n-cls）。给定时，绿板保护跳过的讲次"
                         "改用分类器逐页判定（blackboard 保留 / other 删）")
    ap.add_argument("--cls-conf", type=float, default=0.75,
                    help="分类器判定 other 的最低置信度（低于它保守保留）")
    args = ap.parse_args(argv)

    cls_model = None
    if args.classifier:
        from ultralytics import YOLO
        cls_model = YOLO(str(args.classifier))

    total_rm = 0
    for lec in args.lectures:
        lecture = Path(lec)
        bp = lecture / "boards.json"
        if not bp.is_file():
            print(f"[skip] {lecture}: 无 boards.json")
            continue
        d = json.loads(bp.read_text(encoding="utf-8"))
        boards_all = d.get("boards", [])
        main_ppt = has_main_ppt(boards_all)
        side_rm = [b for b in boards_all if is_side_ppt_screen(b, main_ppt)]
        boards_rest = [b for b in boards_all if not is_side_ppt_screen(b, main_ppt)]

        if not lecture_has_green_board(lecture):
            if cls_model is None:
                if not side_rm:
                    print(f"[skip] {lecture}: 未检出 ≥2 页绿板（黑板可能非绿色，保守不删）")
                    continue
                keep, rm = boards_rest, side_rm
                print(f"[side] {lecture}: {len(rm)} 页右侧翻拍幕布 -> {[b['stem'] for b in rm]}")
            else:
                # 黑蓝黑板讲次：颜色不可分，改用二分类器逐页判定
                keep, rm = [], list(side_rm)
                for b in boards_rest:
                    if b.get("mode") != "classroom":
                        keep.append(b)
                        continue
                    label, conf = classify_page(cls_model, lecture / b["image"])
                    if label == "other" and conf >= args.cls_conf:
                        rm.append(b)
                    else:
                        keep.append(b)
                print(f"[cls]  {lecture}: {len(rm)} 页 -> {[b['stem'] for b in rm]}")
            if rm and args.apply:
                for b in rm:
                    png = lecture / b["image"]
                    ocr = lecture / "board_ocr" / f"{b['stem']}.board_ocr.json"
                    if png.is_file():
                        png.unlink()
                    if ocr.is_file():
                        ocr.unlink()
                d["boards"] = keep
                bp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"       已删除图/OCR 并更新 boards.json（{len(keep)} 板保留）")
            total_rm += len(rm)
            continue
        keep, rm = [], list(side_rm)
        for b in boards_rest:
            if b.get("mode") != "classroom":
                keep.append(b)
                continue
            img = lecture / b["image"]
            g, br, bl, dn = color_fracs(img)
            if is_screen(g, br, bl, dn):
                rm.append(b)
            else:
                keep.append(b)
        if not rm:
            print(f"[ok]   {lecture}: 0 幕布页")
            continue
        print(f"[hits] {lecture}: {len(rm)} 页 -> {[b['stem'] for b in rm]}")
        if args.apply:
            for b in rm:
                stem = b["stem"]
                png = lecture / b["image"]
                ocr = lecture / "board_ocr" / f"{stem}.board_ocr.json"
                if png.is_file():
                    png.unlink()
                if ocr.is_file():
                    ocr.unlink()
            d["boards"] = keep
            bp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"       已删除图/OCR 并更新 boards.json（{len(keep)} 板保留）")
        total_rm += len(rm)
    print(f"\n合计幕布页 {total_rm}" + ("（已删除）" if args.apply else "（dry-run，未删除；--apply 生效）"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

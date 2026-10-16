#!/usr/bin/env python3
"""看一次整板捕获的结果：板表摘要 + 一张"全部成品"的拼图。

    python report.py <outdir> [--width 900]

产物：<outdir>/boards_diag/_contact_sheet.jpg（每个 state 一张，按 t_done 排序）
     终端打印摘要（块数 / 结案次数 / 保留丢弃 / 墨迹 / 用时）
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--prune-empty", action="store_true",
                    help="删掉板表里 keep=false（空板/看不清）那些图，并清掉没有条目的孤儿图")
    a = ap.parse_args()

    d = json.loads((a.outdir / "boards.json").read_text(encoding="utf-8"))
    boards = d.get("boards", [])
    if a.prune_empty:
        # 只保留「keep=True 的条目」对应的那一族文件（主图 + _ocr/_src/_revealed/_ink …）
        # ⚠️ 用**前缀**匹配，别逐个字段比对：_ink.png 不在 JSON 条目里，
        #    按字段比对会把它当孤儿删掉（第一版就这么误删过）。
        keep_pref = []
        for b in boards:
            if b.get("keep") and b.get("image"):
                keep_pref.append(Path(b["image"]).name.rsplit(".", 1)[0])
        removed = []
        for f in sorted((a.outdir / "boards").glob("*.png")):
            if any(f.name.startswith(pref) for pref in keep_pref):
                continue
            f.unlink()
            removed.append(f"boards/{f.name}")
        print(f"清理：删掉 {len(removed)} 个空板/孤儿图"
              + (f"（例：{removed[:3]}）" if removed else ""))
    tm = d.get("timing", {})
    print(f"视频 {Path(d['video']).name}  处理 {d['processed']['frames']} 帧"
          f"（{tm.get('video_s_processed', 0)/60:.1f} 分钟视频）")
    if tm:
        print(f"用时 {tm.get('wall_s')}s = {tm.get('ms_per_frame')} ms/帧，"
              f"约 {tm.get('speed_vs_realtime')}× 实时")
        if tm.get("stages_s"):
            print("  分阶段：" + "  ".join(f"{k}={v}s" for k, v in tm["stages_s"].items()))
    print(f"板 {len(boards)} 块（= 板面状态数）")
    print(f"{'id':>3} {'组件#面板':>10} {'t_start':>8} {'t_done':>8} {'墨迹':>6} "
          f"{'细笔画':>6} {'覆盖':>5} {'可见':>5} {'遮挡':>5} {'rev':>4} "
          f"{'状态':>8} {'keep':>5} {'drop':>16}  图")
    for b in boards:
        pan = b.get("panel")
        key = (f"c{b.get('component')}p{pan[0]}{pan[1]}" if pan
               else f"c{b.get('component')}")
        cov = b.get("ink_coverage")
        print(f"{b['id']:>3} {key:>10} {b.get('t_start') or 0:8.1f} "
              f"{b.get('t_done') or 0:8.1f} {b.get('ink_frac', 0):6.3f} "
              f"{b.get('ink_frac_stroke', b.get('ink_frac', 0)):6.3f} "
              f"{(f'{cov:.2f}' if cov is not None else '—'):>5} "
              f"{b.get('visible_frac_at_pick', 0):5.2f} "
              f"{b.get('person_frac_at_pick', 0):5.2f} {b.get('revision', 0):>4} "
              f"{str(b.get('status') or '—'):>8} "
              f"{str(b.get('keep')):>5} {str(b.get('drop_reason')):>16}  "
              f"{b.get('image') or '—'}")

    # 拼图：每个 state 一张成品（keep=false 的空板没图，跳过）
    tiles = []
    for b in sorted(boards, key=lambda x: x["id"]):
        if not b.get("image"):
            continue
        p = a.outdir / b["image"]
        im = cv2.imread(str(p))
        if im is None:
            continue
        h = int(im.shape[0] * a.width / im.shape[1])
        im = cv2.resize(im, (a.width, h), interpolation=cv2.INTER_AREA)
        bar = np.zeros((34, a.width, 3), np.uint8)
        txt = (f"#{b['id']}  组件{b.get('component')}面板{b.get('panel')}  "
               f"t_done={b.get('t_done', 0):.0f}s  "
               f"ink={b.get('ink_frac', 0):.3f}  cov={b.get('ink_coverage', '—')}  "
               f"rev={b.get('revision')}  {b.get('status') or '?'}  "
               f"keep={b.get('keep')}" + (f"  [{b.get('drop_reason')}]"
                                          if b.get("drop_reason") else ""))
        cv2.putText(bar, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)
        tiles += [bar, im, np.full((8, a.width, 3), 40, np.uint8)]
    if tiles:
        sheet = np.vstack(tiles)
        out = a.outdir / "boards_diag" / "_contact_sheet.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"\n拼图 → {out}（{sheet.shape[1]}×{sheet.shape[0]}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""① 整板采集 v2：先粗扫、后精修（calibrate → scan → paginate → render）。

模块拆分结构：
- `scan_config.py`：全局常量
- `calibrate.py`：视频画像校准（板面颜色、ROI、PPT/画中画布局）
- `scanner.py`：1 fps 粗扫、ffmpeg 预缩放管道、批量人形检测与 `scan.npz` 缓存
- `paginate.py`：布局分段、黑板/分栏 PPT/画中画 PiP 分页
- `render.py`：内容去重、多视角无痕精修、内存态幕布假板过滤与 `boards.json` 写出

本文件作为统一 CLI 入口与兼容门面，对外导出上述模块的核心函数。

    python boardscan.py data/2/2.mp4 --outdir data/2_v2
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scan_config import *  # noqa: E402, F401, F403
from calibrate import (  # noqa: E402, F401
    _is_real_blackboard_det,
    _is_sidebar_ppt_frame,
    calibrate,
    detect_pip_corner,
    erase_pip_region,
)
from scanner import (  # noqa: E402, F401
    Feat,
    _ffmpeg_decode_segment,
    _resolve_batch_size,
    load_scan,
    save_scan,
    scan,
)
from paginate import (  # noqa: E402, F401
    _match,
    _medfilt_t,
    _runs,
    _sep_lines,
    _split_classroom_subpanels,
    _trim_bright_screen_edges,
    apply_layout_modes,
    board_pages,
    classify_pip_frames,
    classroom_board_bbox,
    is_blank_split_panel,
    is_slide_slot,
    layout_epochs,
    layout_modes,
    paginate,
    paginate_pip_video,
    paginate_slot,
    slide_bbox,
    slide_pages,
    slide_pages_stable,
    slot_brightness,
    slots_of,
    split_classroom_page,
)
from render import (  # noqa: E402, F401
    _blend_patch,
    _match_exposure,
    _merge_time_spans,
    dedup,
    deliver,
    lost_frac,
    pick_views,
    read_frames,
    render_page,
    static_mask,
    strokes,
    write_board_manifest,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sample-s", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--reuse-scan", action="store_true", help="复用 outdir/scan.npz（调分页用）")
    ap.add_argument("--no-filter-screen", action="store_true", help="关闭内置幕布假板过滤")
    ap.add_argument("--screen-cls-model", default=None, help="可选：黑板/非黑板二分类模型权重路径")
    args = ap.parse_args(argv)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    filter_screen = False if args.no_filter_screen else None
    t0 = time.time()
    from detect_board import load_detector
    det = load_detector(device=args.device)
    if args.reuse_scan and (out / "scan.npz").exists():
        cal, sc = load_scan(out / "scan.npz")
        deliver(
            args.video, cal, sc, out, det,
            filter_screen=filter_screen, screen_cls_model=args.screen_cls_model,
        )
        return 0
    cal = calibrate(args.video, det)
    if cal is None:
        write_board_manifest(out, args.video, [])
        print("[校准] 抽样帧未检出板面，交由流水线生成纯语音讲义", flush=True)
        return 0
    t1 = time.time()
    vtype = (f"ppt_{cal.get('ppt_layout')}" if cal.get("has_ppt") else "blackboard")
    pip_info = f"  PiP {cal.get('pip_box')}" if cal.get("pip_box") else ""
    print(f"[校准] {t1 - t0:.1f}s  类型={vtype}{pip_info}  ROI {cal['rois']}  Lab {np.round(cal['med'])}", flush=True)
    sc = scan(args.video, cal, args.sample_s, args.workers, det)
    t2 = time.time()
    print(f"[粗扫] {t2 - t1:.1f}s  {len(sc['t'])} 帧", flush=True)
    # 粗扫结果在分页和压缩时均只读。等待两项完成，写盘错误仍向上抛出。
    def cache_scan():
        save_scan(out / "scan.npz", cal, sc)
        print(f"[缓存] {time.time() - t2:.1f}s → {out / 'scan.npz'}", flush=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        cached = pool.submit(cache_scan)
        deliver(
            args.video, cal, sc, out, det,
            filter_screen=filter_screen, screen_cls_model=args.screen_cls_model,
        )
        cached.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
import json
import threading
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
    calibration_samples,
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


class CaptureProgress:
    """缓存和精修并行，按实际完成量合并。日志供客户端心跳读取。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.cached = False
        self.pages = 0
        self.total = 0
        self.last_scan = -float("inf")
        self.asr_notified = False

    def emit(self, points, label):
        print("BOARD_PROGRESS " + json.dumps([time.time(), points, label]), flush=True)

    def calibrating(self, done, total):
        self.emit(0.5 + done / total, f"校准黑板区域 · 抽样 {done}/{total} 帧")

    def scanning(self, done, total):
        # 默认 1 fps。短视频收益有限，超长视频则避免过早进入 ASR 等待超时。
        if not self.asr_notified and 1800 <= total <= 14400 and 3 * total <= 5 * done < 5 * total:
            self.asr_notified = True
            preview = os.environ.get("L2T_CAPTURE_PREVIEW_DIR")
            if preview:
                try:
                    (Path(preview) / "asr.prepare").touch()
                except OSError:
                    pass  # 保留后续 render.started 和 boards.json 信号
        now = time.monotonic()
        if now - self.last_scan >= 2 or done == total:
            self.last_scan = now
            self.emit(2 + 13 * done / max(total, 1), f"扫描视频 · 已处理 {done}/{total} 帧")

    def refining(self, done=None, total=None):
        with self.lock:
            if done is None:
                self.cached = True
            else:
                self.pages, self.total = done, total
            label = "板书分页"
            if self.total:
                label = f"精修候选页 · 已处理 {self.pages}/{self.total} 页"
                if self.pages == self.total:
                    label = "板书去重与保存"
            if not self.cached:
                label += " · 正在写入缓存"
            self.emit(15 + int(self.cached) + 13 * self.pages / max(self.total, 1), label)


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
    progress = CaptureProgress()
    progress.emit(0, "加载板书检测模型")
    if args.reuse_scan and (out / "scan.npz").exists():
        det = load_detector(device=args.device)
        progress.cached = True
        progress.emit(16, "读取已有扫描缓存")
        cal, sc = load_scan(out / "scan.npz")
        deliver(
            args.video, cal, sc, out, det, progress=progress.refining,
            filter_screen=filter_screen, screen_cls_model=args.screen_cls_model,
        )
        progress.emit(30, "整板采集完成")
        return 0
    # 模型在主线程初始化，额外线程只读原视频，不并发调用 GPU。
    if os.getenv("BOARDSCAN_READERS") in ("2", "3"):
        with ThreadPoolExecutor(max_workers=1) as pool:
            def sampled(done, total):
                if done == total:
                    progress.emit(1.5, "已完成抽样，正在准备板书检测模型")
                else:
                    progress.calibrating(done, total)

            sampling = pool.submit(calibration_samples, args.video, progress=sampled)
            det = load_detector(device=args.device)
            loaded = time.time()
            samples = sampling.result()
        progress.emit(1.5, "校准黑板区域")
        cal = calibrate(args.video, det, samples=samples)
        del sampling, samples
    else:
        det = load_detector(device=args.device)
        loaded = time.time()
        progress.emit(0.5, "校准黑板区域")
        cal = calibrate(args.video, det, progress=progress.calibrating)
    print(f"[校准分段] 加载模型 {loaded - t0:.1f}s，加载后校准 {time.time() - loaded:.1f}s", flush=True)
    if cal is None:
        write_board_manifest(out, args.video, [])
        print("[校准] 抽样帧未检出板面，交由流水线生成纯语音讲义", flush=True)
        return 0
    t1 = time.time()
    vtype = (f"ppt_{cal.get('ppt_layout')}" if cal.get("has_ppt") else "blackboard")
    pip_info = f"  PiP {cal.get('pip_box')}" if cal.get("pip_box") else ""
    print(f"[校准] {t1 - t0:.1f}s  类型={vtype}{pip_info}  ROI {cal['rois']}  Lab {np.round(cal['med'])}", flush=True)
    sc = scan(args.video, cal, args.sample_s, args.workers, det, progress=progress.scanning)
    progress.refining(0, 0)
    t2 = time.time()
    print(f"[粗扫] {t2 - t1:.1f}s  {len(sc['t'])} 帧", flush=True)
    # 粗扫结果在分页和压缩时均只读。等待两项完成，写盘错误仍向上抛出。
    def cache_scan():
        save_scan(out / "scan.npz", cal, sc)
        progress.refining()
        print(f"[缓存] {time.time() - t2:.1f}s → {out / 'scan.npz'}", flush=True)

    with ThreadPoolExecutor(max_workers=1) as pool:
        cached = pool.submit(cache_scan)
        deliver(
            args.video, cal, sc, out, det, progress=progress.refining,
            filter_screen=filter_screen, screen_cls_model=args.screen_cls_model,
        )
        cached.result()
    progress.emit(30, "整板采集完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

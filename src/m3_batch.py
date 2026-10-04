"""
m3_batch.py —— 按时间分段驱动队友的 m3_boards.py + m3_lines.py，合并成一份 lines.json

## 为什么需要这一层

队友的两个模块各自都很好用，但 `m3_boards.py` 的 docstring 里写明了它的前提：

    本脚本**不做什么**：不划分"板面稳定段"（A1）——现在假定整段视频里板面不动

它用 `--topk`（默认 3）张候选照片覆盖整个输入区间。**整片跑一条 34 分钟的视频**
时，这 3 张照片是 3 个孤立时刻，中间写过、擦过、重写过的内容必然丢失。

实测 data/5（2075s）：

    整片一次        →  9 行，t_first 全部 ≤ 416s（只拿到前 7 分钟）
    按 400s 分段     → 57 行，t_first 覆盖 0~2000s
    耗时 507s ≈ 8.5 min（整片一次是 168s）

所以正确用法是**按时间段驱动**，每段内部再走队友的"候选照片 → 跨照片去重"。
本文件就是那层驱动。

## 段长为什么是 400s 而不是 50s

50s 是我原先给 board_timeline.py 用的粒度，那是被"全片只出一个中值底板"逼出来的。
队友这条链靠 top-3 候选照片覆盖段内内容，不需要切那么碎：

    段长    段数   data/5 总耗时
    400s     6       507 s
    50s     42     ~25 min（每段固定的模型加载+DBNet 子进程开销被付 42 遍）

## 它做什么

1. 按 `--segment` 秒切段（跳过已完成的段，可断点续跑）
2. 每段：`m3_boards.py --start --end` → `m3_lines.py --indir`
3. 把每段的**板本地坐标** bbox 用 `boards.json` 里的 quad 反投影回**原生坐标**
   （下游 refine_lines / build_tex 要 bbox_native）
4. 跨段去重：同一个板 + 归一化本地框 IoU ≥ `--iou`，且 48x48 灰度 NCC ≥ `--ncc`
5. 按 t_first 排书写顺序，编号 line_0001.png …
6. 落盘 `<outdir>/lines/lines.json`（`{"lines": [...]}`）+ `<outdir>/lines/line_*.png`

产出格式与下游契约一致（见 `refine_lines.py` 第 274~298 行）：
每行必须有 `id` / `image`（相对 lines 目录）/ `bbox_native`。

## ⚠️ first_seen 必须用全片的，不能用段内的

`m3_boards.py` 算的 `first_seen` 是「**在本脚本这次输入里**，某像素第一次被改动的帧号」。
分段驱动时它的参考系就变成"这段的第一帧"了 —— 于是**这段一开机就已经在板上的
内容，会被记成"段开头刚写的"**。

实测 data/5：40 行里 **20 行**的 `t_first` 落在段开头 60s 内，偏移量精确等于抽帧间隔
（`404.0 = 400+4.0`、`1208.1 = 1200+8.1`…）；不分段的旧链路是 14/62。

这会直接损坏下游：`build_tex.py` 正是拿 `t_first` 决定「这几行板书配哪段讲解」，
t_first 错就**把板书和讲稿配错**——产出的是自信的错误，比丢几行更糟。

所以本脚本默认先整片跑一次 `m3_boards.py` 拿到**全局 `first_seen.npy``**，
在每段跑 `m3_lines.py` 之前覆盖掉段内的那一份（两者坐标系相同：都是
`--work-width` 下的工作帧，`quad` 也在同一系）。这样 `t_first` 恢复成
「全片第一次出现」的语义。代价是多一次整片 `m3_boards`（data/5 约 147s）。

用 `--no-global-firstseen` 关掉（只建议在调试段内行为时用）。

## 已知局限

**跨段去重依赖「板号 + 归一化本地框」可比。** 队友把每块板都透视矫正到
`rect_size` 这个规范矩形，所以同一块板在不同段里的本地坐标是可比的。
但**多板（`--expect-panels > 1`）时，各段分出来的板号不一定一一对应**
（连通域大小排序会变）。段与段之间板序错位时，去重会漏。
目前实测的数据集都是单板（`--expect-panels 1`），这条没被真正考验过。
多板视频上要先核对 `boards.json` 的 quad 是否各段一致。

**段的边界上仍可能丢一点内容。** 某一行刚好在段边界被写、且两段的最佳帧候选中
都没留下清晰版本时，会丢。实测 data/5（6 段）没有出现这种情况，
但段长调大会更容易踩到。

## 用法

    python src/m3_batch.py data/5/5.mp4 --outdir data/5 --segment 400
    python src/m3_batch.py data/5/5.mp4 --outdir data/5 --segment 400 --no-reuse
    python src/m3_batch.py data/5/5.mp4 --outdir data/5 --only-seg 2

之后照常：

    python src/ocr_lines.py data/5/lines --out data/5/lines/ocr.json
    python src/refine_lines.py data/5 --video data/5/5.mp4
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent


# --------------------------------------------------------------------------- #
# 坐标换算：板本地 → 原生
# --------------------------------------------------------------------------- #
def order_quad(pts) -> np.ndarray:
    """四点排成 左上/右上/右下/左下。必须与 m3_boards.py 的同名函数一致。"""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def local_to_native_matrix(board: dict) -> np.ndarray:
    """复现 m3_boards.py 建透视变换的约定，返回 local → native 的 3x3 逆矩阵。

    m3_boards.py 里是：
        dst = [[0,0],[W-1,0],[W-1,H-1],[0,H-1]]
        M   = getPerspectiveTransform(order_quad(quad), dst)     # native -> local
    所以要变回 native 就取逆。
    """
    W, H = int(board["rect_size"][0]), int(board["rect_size"][1])
    quad = order_quad(board["quad"])
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)          # native -> local，本身就是 3x3
    return np.linalg.inv(M)


def local_box_to_native(box, Minv, native_wh) -> list[float]:
    """把本地坐标的轴对齐框反投影成原生坐标的轴对齐框（取外接）。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    pts = np.hstack([pts, np.ones((4, 1), np.float32)]) @ Minv.T
    pts = pts[:, :2] / np.maximum(pts[:, 2:3], 1e-9)
    nw, nh = native_wh
    xs, ys = pts[:, 0], pts[:, 1]
    return [float(max(0, min(nw - 1, xs.min()))), float(max(0, min(nh - 1, ys.min()))),
            float(max(0, min(nw - 1, xs.max()))), float(max(0, min(nh - 1, ys.max())))]


# --------------------------------------------------------------------------- #
# 去重用的视觉键（沿用队友第⑦步的口径：48x48 灰度 NCC）
# --------------------------------------------------------------------------- #
def visual_key(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return g / n if n > 1e-6 else g


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    return float((a * b).sum())


def quality_score(img: np.ndarray) -> float:
    """清晰度 x (1 - 洞占比)。沿用队友第⑧步的口径。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    dark = float((g < 40).mean())
    return sharp * (1.0 - dark)


def iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 1e-9 else 0.0


# --------------------------------------------------------------------------- #
# 跑一段
# --------------------------------------------------------------------------- #
def video_meta(video: Path) -> tuple[float, tuple[int, int]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频 {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return (total / fps if fps > 0 else 0.0), (w, h)


def ensure_global_firstseen(video: Path, tmp: Path, args) -> Path | None:
    """整片跑一次 m3_boards.py，只为拿全局 first_seen.npy。

    为什么必须这样：m3_boards.py 的 first_seen 是「本次输入内第一次被改动」，
    分段跑就变成段内相对，t_first 会系统性地偏向段开头。整片跑一次拿到真值，
    再覆盖进每段的 boards/ 目录。
    """
    gdir = tmp / "global"
    gfs = gdir / "first_seen.npy"
    if args.reuse and gfs.exists():
        return gfs
    gdir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    cmd = [py, str(SRC / "m3_boards.py"), str(video),
           "--start", "0", "--end", "0",              # 0 = 到底
           "--outdir", str(gdir),
           "--expect-panels", str(args.expect_panels),
           "--topk", "1", "--work-width", str(args.work_width),
           "--yolo-weights", str(args.yolo_weights),
           "--frame-interval", str(args.frame_interval),
           "--frames-min", str(args.frames_min),
           "--frames-max", str(args.frames_max)]
    print(f"  [全局] 整片跑一次 m3_boards 取全局 first_seen …")
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"  [全局] ✗ 失败，退回段内 first_seen："
              f"{(p.stderr or p.stdout)[-300:]}")
        return None
    print(f"  [全局] ✅ {gfs.name}   ({time.time()-t0:.0f}s)")
    return gfs if gfs.exists() else None


def run_segment(video: Path, t0: float, t1: float, seg_dir: Path,
                args, global_fs: Path | None = None) -> list[dict]:
    """跑一段：m3_boards.py → m3_lines.py，返回该段的行（含原生 bbox）。"""
    py = sys.executable
    boards_out = seg_dir / "boards"
    lines_out = seg_dir / "lines"

    cmd1 = [py, str(SRC / "m3_boards.py"), str(video),
            "--start", str(t0), "--end", str(t1),
            "--outdir", str(boards_out),
            "--expect-panels", str(args.expect_panels),
            "--topk", str(args.topk_eff),
            "--work-width", str(args.work_width),
            "--yolo-weights", str(args.yolo_weights),
            "--topk-spread" if args.topk_spread else "--no-topk-spread"]
    if args.segment_frames > 0:
        cmd1 += ["--frames", str(args.segment_frames)]
    else:
        cmd1 += ["--frame-interval", str(args.frame_interval),
                 "--frames-min", str(args.frames_min),
                 "--frames-max", str(args.frames_max)]
    p1 = subprocess.run(cmd1, capture_output=True, text=True)
    if p1.returncode != 0:
        raise RuntimeError(f"m3_boards 失败（{p1.returncode}）："
                           f"{(p1.stderr or p1.stdout)[-500:]}")

    # 用全片 first_seen 覆盖段内的那一份 —— 否则 t_first 是段内相对的
    if global_fs is not None and global_fs.exists():
        shutil.copyfile(global_fs, boards_out / "first_seen.npy")

    cmd2 = [py, str(SRC / "m3_lines.py"),
            "--indir", str(boards_out), "--outdir", str(lines_out),
            "--paddle-python", str(args.paddle_python),
            "--det-helper", str(args.det_helper)]
    p2 = subprocess.run(cmd2, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"m3_lines 失败（{p2.returncode}）："
                           f"{(p2.stderr or p2.stdout)[-500:]}")

    lj = lines_out / "lines.json"
    bj = boards_out / "boards.json"
    if not lj.exists() or not bj.exists():
        return []
    rows = json.loads(lj.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        rows = rows.get("lines", [])
    bd = json.loads(bj.read_text(encoding="utf-8"))
    boards = {b["index"]: b for b in bd.get("boards", [])}

    out = []
    for r in rows:
        bi = r.get("board")
        b = boards.get(bi)
        crop = lines_out / r["crop"]
        if b is None or not crop.exists():
            continue
        Minv = local_to_native_matrix(b)
        bbox_nat = local_box_to_native(r["bbox_local"], Minv, args.native_wh)
        # 归一化本地框用于跨段几何比对：队友把每块板都矫正到 rect_size，
        # 所以不同段的本地坐标是可比的（前提是同一块板）。
        W, H = float(b["rect_size"][0]), float(b["rect_size"][1])
        lb = [float(v) for v in r["bbox_local"]]
        norm = [lb[0] / W, lb[1] / H, lb[2] / W, lb[3] / H]
        out.append({
            "src": str(crop),
            "bbox_native": bbox_nat,
            "bbox_local_norm": norm,
            "board": bi,
            "t_first": r.get("t_first"),
            "t_picked": r.get("cand_time"),
            "sharpness": r.get("sharpness"),
            "quality": r.get("quality"),
            "w": r.get("w"), "h": r.get("h"),
            "chunk": [t0, t1],
        })
    return out


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="按时间分段驱动队友的 m3_boards + m3_lines，合并成一份 lines.json",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("video")
    ap.add_argument("--outdir", required=True, help="行目录（lines.json 与 lines/ 放这里）")
    ap.add_argument("--segment", type=float, default=400.0,
                    help="每段多少秒（默认 400）。段内假定板面基本不动；"
                         "段越短越能抓住后写的内容，但每段的固定开销会被多付几次。")
    ap.add_argument("--tmp", default=None, help="中间产物目录（默认 <outdir>/.m3_tmp）")
    ap.add_argument("--reuse", action="store_true", default=True,
                    help="跳过已完成且参数一致的段（默认开）")
    ap.add_argument("--no-reuse", dest="reuse", action="store_false")
    ap.add_argument("--only-seg", default=None, help="只跑这些段号（0 起，逗号分隔）")
    ap.add_argument("--keep-tmp", action="store_true", help="保留中间产物")
    ap.add_argument("--global-firstseen", action="store_true", default=True,
                    help="先整片跑一次 m3_boards 取全局 first_seen 覆盖段内的"
                         "（默认开）。关掉会让 t_first 变成段内相对 —— 见文件头。")
    ap.add_argument("--no-global-firstseen", dest="global_firstseen",
                    action="store_false")

    ap.add_argument("--topk", type=int, default=0,
                    help="每块板保留几张候选照片。0=自动（段长/20s，至少 3）。"
                         "为什么按段长走：候选照片的时间跨度只有约 20s，"
                         "400s 的段配 topk=3 等于只看了 3%% 的视频 —— 见文件头。")
    ap.add_argument("--topk-spread", action="store_true", default=True,
                    help="透传给 m3_boards 的 --topk-spread（默认开）：候选按时间分桶取")
    ap.add_argument("--no-topk-spread", dest="topk_spread", action="store_false")
    ap.add_argument("--expect-panels", type=int, default=1,
                    help="预期几块板。直播间那种一整块黑板用 1（默认）；"
                         "四块拼接的黑板用 4。")
    ap.add_argument("--work-width", type=int, default=1280, help="工作分辨率宽度")
    ap.add_argument("--yolo-weights", default=str(ROOT / "yoloe-26s-seg.pt"))
    ap.add_argument("--segment-frames", type=int, default=0,
                    help="每段固定抽多少帧（0=按 --frame-interval 自动）")
    ap.add_argument("--frame-interval", type=float, default=4.0)
    ap.add_argument("--frames-min", type=int, default=24)
    ap.add_argument("--frames-max", type=int, default=240)

    ap.add_argument("--paddle-python",
                    default=str(Path.home() / "venvs/paddle_det/bin/python"))
    ap.add_argument("--det-helper",
                    default=str(ROOT / "yolo26/reference/dbnet_detect.py"))

    ap.add_argument("--iou", type=float, default=0.45,
                    help="跨段去重：归一化本地框 IoU 阈值")
    ap.add_argument("--ncc", type=float, default=0.72,
                    help="跨段去重：48x48 灰度 NCC 阈值")
    args = ap.parse_args(argv)

    video = Path(args.video)
    if not video.exists():
        print(f"[错误] 找不到视频 {video}")
        return 2
    duration, native_wh = video_meta(video)
    args.native_wh = native_wh

    outdir = Path(args.outdir)
    lines_dir = outdir / "lines"
    lines_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp) if args.tmp else (outdir / ".m3_tmp")
    tmp.mkdir(parents=True, exist_ok=True)

    bounds = []
    t = 0.0
    while t < duration - 1.0:
        e = min(t + args.segment, duration)
        bounds.append((t, e))
        t = e
    if not bounds:
        print("[错误] 视频太短或时长读不到")
        return 2

    # topk=0 表示自动：候选照片的时间跨度约 20s，所以每 20s 至少留一张
    args.topk_eff = args.topk if args.topk > 0 else max(3, int(round(args.segment / 20.0)))

    only = None
    if args.only_seg:
        only = {int(x) for x in str(args.only_seg).split(",") if x.strip()}

    print("=" * 72)
    print(f"视频    : {video}   {native_wh[0]}x{native_wh[1]}   时长 {duration:.1f}s")
    print(f"分段    : {len(bounds)} 段，每段 {args.segment:.0f}s")
    print(f"去重    : 归一化本地框 IoU>={args.iou}  且  视觉 NCC>={args.ncc}")
    print(f"板数    : 预期 {args.expect_panels} 块    "
          f"每板候选 {args.topk_eff} 张"
          f"（{'时间分桶' if args.topk_spread else '按画质取前 K'}，"
          f"约每 {args.segment/max(1,args.topk_eff):.0f}s 一张）")
    print("=" * 72)

    global_fs = None
    if args.global_firstseen:
        global_fs = ensure_global_firstseen(video, tmp, args)
        if global_fs is None:
            print("  ⚠️ 拿不到全局 first_seen，t_first 将是段内相对的（板书↔讲稿会配错）")

    all_rows: list[dict] = []
    n_reuse = 0
    for k, (t0, t1) in enumerate(bounds):
        if only is not None and k not in only:
            continue
        seg_dir = tmp / f"seg_{k:03d}"
        sig_p = seg_dir / "seg_sig.json"
        sig = {"video": video.name, "size": video.stat().st_size,
               "t0": t0, "t1": t1, "topk": args.topk_eff,
               "topk_spread": bool(args.topk_spread),
               "expect_panels": args.expect_panels,
               "work_width": args.work_width,
               "frame_interval": args.frame_interval,
               "frames_min": args.frames_min, "frames_max": args.frames_max,
               "segment_frames": args.segment_frames,
               "global_firstseen": bool(args.global_firstseen)}
        marker = seg_dir / "lines" / "lines.json"
        reuse_ok = False
        if args.reuse and marker.exists() and sig_p.exists():
            try:
                reuse_ok = json.loads(sig_p.read_text(encoding="utf-8")) == sig
            except Exception:
                reuse_ok = False
        if reuse_ok:
            n_reuse += 1

        if reuse_ok:
            rows = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                rows = rows.get("lines", [])
            bd = json.loads((seg_dir / "boards" / "boards.json")
                            .read_text(encoding="utf-8"))
            boards = {b["index"]: b for b in bd.get("boards", [])}
            got = []
            for r in rows:
                b = boards.get(r.get("board"))
                crop = seg_dir / "lines" / r["crop"]
                if b is None or not crop.exists():
                    continue
                W, H = float(b["rect_size"][0]), float(b["rect_size"][1])
                lb = [float(v) for v in r["bbox_local"]]
                got.append({
                    "src": str(crop),
                    "bbox_native": local_box_to_native(
                        r["bbox_local"], local_to_native_matrix(b), native_wh),
                    "bbox_local_norm": [lb[0] / W, lb[1] / H, lb[2] / W, lb[3] / H],
                    "board": r.get("board"), "t_first": r.get("t_first"),
                    "t_picked": r.get("cand_time"),
                    "sharpness": r.get("sharpness"), "quality": r.get("quality"),
                    "w": r.get("w"), "h": r.get("h"), "chunk": [t0, t1]})
            print(f"  [{k+1}/{len(bounds)}] {t0:6.0f}~{t1:6.0f}s  复用 → {len(got)} 行")
        else:
            t_start = time.time()
            try:
                got = run_segment(video, t0, t1, seg_dir, args, global_fs)
            except RuntimeError as e:
                print(f"  [{k+1}/{len(bounds)}] {t0:6.0f}~{t1:6.0f}s  ✗ {e}")
                continue
            try:
                sig_p.write_text(json.dumps(sig, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass
            print(f"  [{k+1}/{len(bounds)}] {t0:6.0f}~{t1:6.0f}s  → {len(got)} 行"
                  f"   ({time.time()-t_start:.0f}s)")
        all_rows.extend(got)

    if not all_rows:
        print("[错误] 一段都没切出内容")
        return 2
    print(f"\n  合并前共 {len(all_rows)} 行（{n_reuse} 段复用）")

    # ---------- 跨段去重 ----------
    print("\n[跨段去重]")
    items = []
    for r in all_rows:
        img = cv2.imread(r["src"])
        if img is None:
            continue
        items.append({**r, "img": img, "key": visual_key(img),
                      "q": r.get("quality") or quality_score(img)})
    # 大的框优先（同一内容往往被检出成多个大小不一的框，留最大的最完整）
    items.sort(key=lambda x: (-(x["bbox_local_norm"][2] - x["bbox_local_norm"][0])
                              * (x["bbox_local_norm"][3] - x["bbox_local_norm"][1]),
                              x["t_first"] if x["t_first"] is not None else 1e9))
    kept: list[dict] = []
    n_geo = n_vis = 0
    for it in items:
        dup = False
        for kp in kept:
            if kp["board"] != it["board"]:
                continue
            if iou(kp["bbox_local_norm"], it["bbox_local_norm"]) < args.iou:
                continue
            n_geo += 1
            if ncc(kp["key"], it["key"]) >= args.ncc:
                dup = True
                n_vis += 1
                break
        if not dup:
            kept.append(it)
    print(f"    {len(items)} → {len(kept)}"
          f"（几何命中 {n_geo} 次，视觉确认重复 {n_vis} 次）")

    # ---------- 书写顺序 + 落盘 ----------
    kept.sort(key=lambda x: (x["t_first"] if x["t_first"] is not None else 1e9,
                             x["bbox_local_norm"][1], x["bbox_local_norm"][0]))
    saved = []
    for i, r in enumerate(kept, 1):
        name = f"line_{i:04d}.png"
        cv2.imwrite(str(lines_dir / name), r["img"])
        saved.append({
            "id": i, "image": f"lines/{name}", "board": r["board"],
            "t_first": r["t_first"], "t_picked": r["t_picked"],
            # bbox_native 落盘成**整数**：下游 refine_lines 拿它当切片下标用
            # （presence_profile 里的 fr[y1:y2, x1:x2]），浮点会 TypeError。
            # 透视反投影的结果天生是浮点，所以在这里收口。
            "bbox_native": [int(round(v)) for v in r["bbox_native"]],
            "bbox_local_norm": [round(v, 4) for v in r["bbox_local_norm"]],
            "sharpness": r["sharpness"], "quality": r["quality"],
            "w": r["w"], "h": r["h"], "chunk": r["chunk"]})

    tbl = {
        "video": str(video), "duration": duration,
        "params": {"segment": args.segment, "topk": args.topk_eff,
                   "topk_spread": bool(args.topk_spread),
                   "expect_panels": args.expect_panels,
                   "work_width": args.work_width, "iou": args.iou, "ncc": args.ncc,
                   "pipeline": "m3_boards.py + m3_lines.py（队友实现，按段驱动）"},
        "n_segments": len(bounds), "n_before_dedup": len(all_rows),
        "n_lines": len(saved), "n_geo_hits": n_geo, "n_vis_dups": n_vis,
        "lines": saved,
    }
    (outdir / "lines.json").write_text(
        json.dumps(tbl, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  最终 {len(saved)} 行 → {lines_dir}/line_0001.png …")
    print(f"  行表: {outdir/'lines.json'}")

    if not args.keep_tmp:
        try:
            shutil.rmtree(tmp)
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

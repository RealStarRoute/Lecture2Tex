"""
dbnet_test.py —— 方案 B 小规模验证：用 PaddleOCR 的 DBNet 检测器做"文字在哪里"

对照组：
  A   基线：现有形态学行切分（读 m12_yolo/lines/lines.json，不重算）
  B1  整图中值图 → DBNet
  B2  逐板检测（每块黑板单独检测，等效放大分辨率）
  B3  逐板 + 反色双跑（两次结果合并，彻底绕开极性判断）

输入（复用已有产物，不重跑 M1/M2）：
  m12_yolo/median.png    M2 输出的中值图（已无老师）
  test1.mp4              用于取黑板/人掩码

用法：
  python dbnet_test.py                       # 默认：B1/B2/B3 全跑
  python dbnet_test.py --groups B2,B3
  python dbnet_test.py --mask roi            # 不用 YOLOE，退回手填 ROI 分板

产出（默认 dbnet_out/）：
  vis_B1.png / vis_B2.png / vis_B3.png   检测结果可视化（带编号）
  B1/lines/*.png · B2/lines/*.png · B3/lines/*.png   行图裁剪
  report.txt                              行数统计与对照表
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# PaddleX 默认往 ~/.paddlex 写缓存，沙箱里只读；必须在 import paddlex 之前改到工作区。
_HERE = Path(__file__).resolve().parent
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(_HERE / ".paddlex_cache"))
os.environ.setdefault("HF_HOME", str(_HERE / ".hf_cache"))
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2                                                    # noqa: E402
import numpy as np                                            # noqa: E402

WORK_W = 1280          # 与 m12test 的工作分辨率一致
ROI_DEFAULT = (10, 110, 1270, 565)   # 手填黑板区域（--mask roi 时用）


# --------------------------------------------------------------------------- #
# PaddleOCR 调用（PaddleOCR 3.7 / paddlex 模块式 API）
# --------------------------------------------------------------------------- #
class Detector:
    """封装 PaddleOCR 的文本检测模块。

    实测要点（PaddleOCR 3.7 + paddlepaddle 3.3）：
      - 参数是**构造参数**，不是 predict 参数：
        TextDetection(model_name=..., limit_side_len=..., thresh=..., box_thresh=..., unclip_ratio=...)
      - **必须 enable_mkldnn=False**，否则 paddle 3.x 的 oneDNN 会抛
        NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support ...
      - 结果是 dict 风格对象：r["res"]["dt_polys"] → (N, 4, 2) 的四点多边形
    """

    def __init__(self, model_name: str = "PP-OCRv5_mobile_det", limit_side: int = 1600,
                 thresh: float = 0.3, box_thresh: float = 0.6, unclip: float = 1.5,
                 mkldnn: bool = False):
        from paddleocr import TextDetection
        self.model = TextDetection(model_name=model_name, limit_side_len=limit_side,
                                   thresh=thresh, box_thresh=box_thresh,
                                   unclip_ratio=unclip, enable_mkldnn=mkldnn)
        print(f"  [PaddleOCR] {model_name}  limit_side_len={limit_side} "
              f"thresh={thresh} box_thresh={box_thresh} unclip={unclip} mkldnn={mkldnn}")

    def __call__(self, bgr: np.ndarray) -> list[np.ndarray]:
        res = self.model.predict(bgr)
        polys: list[np.ndarray] = []
        for r in res:
            # TextDetResult 是 dict 风格对象，但顶层键不含 'res'；
            # 多边形在 r.json["res"]["dt_polys"] 里。这里把几种取法都兜住。
            d = None
            if isinstance(r, dict) and "res" in r:
                d = r["res"]
            if d is None:
                j = getattr(r, "json", None)
                if callable(j):
                    try:
                        j = j()
                    except Exception:                            # noqa: BLE001
                        j = None
                if isinstance(j, dict):
                    d = j.get("res")
            if d is None:
                d = getattr(r, "res", None)
            if not isinstance(d, dict):
                continue
            dt = d.get("dt_polys")
            if dt is None:
                continue
            for p in np.asarray(dt, np.float32):
                polys.append(p.reshape(-1, 2))
        return polys


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def poly_to_aabb(poly: np.ndarray) -> list[int]:
    x1, y1 = poly[:, 0].min(), poly[:, 1].min()
    x2, y2 = poly[:, 0].max(), poly[:, 1].max()
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def aabb_iou(a: list[int], b: list[int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(aa + bb - inter)


def dedupe_polys(polys: list[np.ndarray], iou_thr: float = 0.6) -> list[np.ndarray]:
    """反色双跑会得到重复框，按 IoU 去重（保留面积更大的那个，通常包得更全）。"""
    boxes = sorted(polys, key=lambda p: -(np.ptp(p[:, 0]) * np.ptp(p[:, 1])))
    kept: list[np.ndarray] = []
    kept_boxes: list[list[int]] = []
    for p in boxes:
        b = poly_to_aabb(p)
        if any(aabb_iou(b, kb) > iou_thr for kb in kept_boxes):
            continue
        kept.append(p)
        kept_boxes.append(b)
    return kept


def filter_lines(polys: list[np.ndarray], min_h: int, max_h: int, min_w: int) -> list[np.ndarray]:
    out = []
    for p in polys:
        x1, y1, x2, y2 = poly_to_aabb(p)
        h, w = y2 - y1, x2 - x1
        if h < min_h or h > max_h or w < min_w:
            continue
        if w / max(1.0, h) < 1.2:        # 太方的多半不是文本行
            continue
        out.append(p)
    return out


def reading_order(polys: list[np.ndarray], row_tol_ratio: float = 0.7) -> list[np.ndarray]:
    """按 上→下、左→右 排序（用行高做 y 量化，避免同一行被拆开）。"""
    if not polys:
        return []
    hs = [(poly_to_aabb(p)[3] - poly_to_aabb(p)[1]) for p in polys]
    row_tol = max(8.0, float(np.median(hs)) * row_tol_ratio)
    return sorted(polys, key=lambda p: (round(poly_to_aabb(p)[1] / row_tol), poly_to_aabb(p)[0]))


def draw_vis(bgr: np.ndarray, polys: list[np.ndarray], title: str) -> np.ndarray:
    img = bgr.copy()
    for i, p in enumerate(polys, 1):
        cv2.polylines(img, [p.astype(np.int32)], True, (0, 220, 0), 2)
        x, y = poly_to_aabb(p)[:2]
        cv2.putText(img, str(i), (x, max(12, y - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 26), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def crop_poly(bgr: np.ndarray, poly: np.ndarray, pad: int = 2) -> np.ndarray:
    x1, y1, x2, y2 = poly_to_aabb(poly)
    h, w = bgr.shape[:2]
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2, y2 = min(w, x2 + pad), min(h, y2 + pad)
    return bgr[y1:y2, x1:x2].copy()


# --------------------------------------------------------------------------- #
# 黑板分板
# --------------------------------------------------------------------------- #
def split_panels(median_bgr: np.ndarray, mode: str, yolo_weights: str,
                  yolo_classes: str, video: Path | None) -> list[tuple[int, int, int, int]]:
    """返回板面矩形列表 [(x1,y1,x2,y2), ...]（工作分辨率坐标）。"""
    h, w = median_bgr.shape[:2]

    if mode == "yolo" and video is not None:
        try:
            from ultralytics import YOLOE
            model = YOLOE(yolo_weights)
            model.set_classes([c.strip() for c in yolo_classes.split(",")])
            cap = cv2.VideoCapture(str(video))
            board = np.zeros((h, w), bool)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            for fi in np.linspace(0, max(0, n - 2), 4).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if not ok:
                    continue
                fr = cv2.resize(fr, (w, h))
                res = model.predict(fr, conf=0.25, verbose=False)[0]
                if res.masks is None:
                    continue
                for k, cl in enumerate(res.boxes.cls):
                    if res.names[int(cl)] != "blackboard":
                        continue
                    mk = res.masks.data.cpu().numpy()[k]
                    if mk.shape != (h, w):
                        mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
                    board |= mk > 0.5
            cap.release()
            if board.any():
                m = cv2.morphologyEx(board.astype(np.uint8) * 255, cv2.MORPH_CLOSE,
                                     np.ones((9, 9), np.uint8))
                ncc, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                panels = []
                for i in range(1, ncc):
                    x, y, bw, bh, area = stats[i]
                    if area < 0.01 * h * w:
                        continue
                    panels.append((int(x), int(y), int(x + bw), int(y + bh)))
                panels.sort(key=lambda b: b[0])
                if len(panels) >= 2:
                    print(f"  [分板] YOLOE 黑板掩码 → {len(panels)} 块板")
                    return panels
                if len(panels) == 1:
                    print("  [分板] YOLOE 只得 1 块（四块板连成一片），按竖向空隙切分")
                    return _split_by_gaps(median_bgr, panels[0])
            print("  [分板] YOLOE 未得到黑板掩码，退回手填 ROI")
        except Exception as e:                                   # noqa: BLE001
            print(f"  [分板] YOLOE 不可用（{e}），退回手填 ROI")

    return _split_by_gaps(median_bgr, ROI_DEFAULT)


def _split_by_gaps(median_bgr: np.ndarray, roi: tuple[int, int, int, int],
                   n_expect: int = 4) -> list[tuple[int, int, int, int]]:
    """在给定区域内按竖向空隙切成若干块（板与板之间通常是暗缝）。"""
    x1, y1, x2, y2 = roi
    sub = median_bgr[y1:y2, x1:x2]
    g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
    col = g.mean(axis=0)
    thr = np.percentile(col, 20)
    is_gap = col <= thr
    panels, start = [], None
    for i, v in enumerate(is_gap):
        if not v and start is None:
            start = i
        elif v and start is not None:
            if i - start > (x2 - x1) * 0.08:
                panels.append((x1 + start, y1, x1 + i, y2))
            start = None
    if start is not None and (len(is_gap) - start) > (x2 - x1) * 0.08:
        panels.append((x1 + start, y1, x2, y2))
    if len(panels) < 2:
        print(f"  [分板] 空隙法只得 {len(panels)} 块，改为等分 {n_expect} 块")
        ws = (x2 - x1) // n_expect
        panels = [(x1 + i * ws, y1, x1 + (i + 1) * ws, y2) for i in range(n_expect)]
    else:
        print(f"  [分板] 空隙法切出 {len(panels)} 块板")
    return panels


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="方案 B 验证：DBNet 文字检测")
    ap.add_argument("--median", default="m12_yolo/median.png", help="M2 中值图（已无老师）")
    ap.add_argument("--video", default="test1.mp4", help="原视频，用于取黑板掩码（可留空）")
    ap.add_argument("--mask", default="yolo", choices=["yolo", "roi"], help="分板方式")
    ap.add_argument("--groups", default="B1,B2,B3", help="要跑哪几组，逗号分隔")
    ap.add_argument("--limit-side", type=int, default=1600, help="检测输入长边")
    ap.add_argument("--det-thresh", type=float, default=0.3, help="概率图阈值")
    ap.add_argument("--box-thresh", type=float, default=0.6, help="框置信度阈值")
    ap.add_argument("--unclip", type=float, default=1.5, help="框外扩比例")
    ap.add_argument("--model", default="PP-OCRv5_mobile_det", help="检测模型名")
    ap.add_argument("--mkldnn", action="store_true", help="启用 oneDNN（paddle 3.x 上常报错，默认关）")
    ap.add_argument("--outdir", default="dbnet_out")
    args = ap.parse_args()

    median_path = Path(args.median)
    if not median_path.exists():
        print(f"[错误] 找不到中值图 {median_path}。请先跑：python m12test.py test1.mp4 --outdir m12_yolo")
        return 2
    median = cv2.imread(str(median_path))
    h, w = median.shape[:2]
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"中值图: {median_path}  {w}x{h}")
    print(f"检测参数: limit_side={args.limit_side} thresh={args.det_thresh} "
          f"box_thresh={args.box_thresh} unclip={args.unclip}")
    print("=" * 70)

    video = Path(args.video) if args.video else None
    panels = split_panels(median, args.mask, "yoloe-26s-seg.pt",
                          "blackboard,person,projection screen",
                          video if video and video.exists() else None)
    for i, p in enumerate(panels, 1):
        print(f"    板{i}: {p}  尺寸 {p[2]-p[0]}x{p[3]-p[1]}")

    det = Detector(model_name=args.model, limit_side=args.limit_side, thresh=args.det_thresh,
                   box_thresh=args.box_thresh, unclip=args.unclip, mkldnn=args.mkldnn)
    groups = [g.strip().upper() for g in args.groups.split(",") if g.strip()]
    results: dict[str, list[np.ndarray]] = {}

    def run_det(img: np.ndarray) -> list[np.ndarray]:
        return det(img)

    # ---- B1 整图 ----
    if "B1" in groups:
        print("\n[B1] 整图中值图检测 ...")
        polys = run_det(median)
        print(f"  原始检出 {len(polys)} 个框")
        polys = filter_lines(polys, min_h=8, max_h=int(h * 0.25), min_w=20)
        results["B1"] = reading_order(polys)
        print(f"  过滤排序后 {len(results['B1'])} 行")

    # ---- B2 逐板 ----
    if "B2" in groups:
        print("\n[B2] 逐板检测 ...")
        allp: list[np.ndarray] = []
        for i, (px1, py1, px2, py2) in enumerate(panels, 1):
            sub = median[py1:py2, px1:px2]
            ps = run_det(sub)
            for p in ps:
                allp.append(p + np.array([px1, py1], np.float32))
            print(f"  板{i}: 检出 {len(ps)} 个框")
        print(f"  合计 {len(allp)} 个框")
        allp = filter_lines(allp, min_h=8, max_h=int(h * 0.25), min_w=20)
        results["B2"] = reading_order(allp)
        print(f"  过滤排序后 {len(results['B2'])} 行")

    # ---- B3 逐板 + 反色双跑 ----
    if "B3" in groups:
        print("\n[B3] 逐板 + 反色双跑 ...")
        allp = []
        for i, (px1, py1, px2, py2) in enumerate(panels, 1):
            sub = median[py1:py2, px1:px2]
            inv = 255 - sub
            ps = run_det(sub); pi = run_det(inv)
            off = np.array([px1, py1], np.float32)
            merged = dedupe_polys([p + off for p in ps] + [p + off for p in pi])
            print(f"  板{i}: 正色 {len(ps)} + 反色 {len(pi)} → 去重后 {len(merged)}")
            allp.extend(merged)
        allp = filter_lines(allp, min_h=8, max_h=int(h * 0.25), min_w=20)
        results["B3"] = reading_order(allp)
        print(f"  过滤排序后 {len(results['B3'])} 行")

    # ---- A 基线（读已有结果，不重算）----
    base_json = Path("m12_yolo/lines/lines.json")
    n_base = None
    if base_json.exists():
        try:
            n_base = len(json.loads(base_json.read_text(encoding="utf-8")))
        except Exception:                                        # noqa: BLE001
            n_base = None

    # ---- 落盘 ----
    report = [f"中值图: {median_path}  {w}x{h}",
              f"检测参数: limit_side={args.limit_side} thresh={args.det_thresh} "
              f"box_thresh={args.box_thresh} unclip={args.unclip}",
              f"分板: {panels}", ""]
    for g, polys in results.items():
        gdir = outdir / g / "lines"
        gdir.mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(polys, 1):
            cv2.imwrite(str(gdir / f"line_{i:02d}.png"), crop_poly(median, p))
        cv2.imwrite(str(outdir / f"vis_{g}.png"),
                    draw_vis(median, polys, f"{g}: {len(polys)} lines"))
        rows = [poly_to_aabb(p) for p in polys]
        report.append(f"[{g}] 行数={len(polys)}")
        for i, b in enumerate(rows, 1):
            report.append(f"    line_{i:02d}  bbox={b}  {b[2]-b[0]}x{b[3]-b[1]}")
        report.append("")

    report.append("对照：")
    report.append(f"  A  形态学基线      行数={n_base if n_base is not None else '未找到 m12_yolo/lines/lines.json'}")
    for g in ("B1", "B2", "B3"):
        if g in results:
            report.append(f"  {g} DBNet           行数={len(results[g])}")
    (outdir / "report.txt").write_text("\n".join(report), encoding="utf-8")

    print("\n" + "=" * 70)
    print("结果对照：")
    print(f"  A  形态学基线      行数={n_base}")
    for g in ("B1", "B2", "B3"):
        if g in results:
            print(f"  {g} DBNet           行数={len(results[g])}")
    print(f"\n产出目录: {outdir.resolve()}")
    print("  请打开 vis_B1/B2/B3.png 目视对比：框是否落在真正的板书文字行上")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

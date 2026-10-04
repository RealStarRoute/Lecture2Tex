"""
m3_lines.py —— 阶段 ⑤~⑨ 的实践代码：逐板检测 → 照片内清理 → 跨照片去重 → 选优 → 书写顺序输出

输入：m3_boards.py 的产出（m3_out/）
    boards.json     每块板的四边形、规范矩形尺寸、候选照片及其遮挡率
    first_seen.npy  对齐坐标系下"每像素最早出现的帧号"
    board_XX_candK.png  每块板的候选照片（已透视矫正到板本地坐标系）

流程：
    ⑤ 逐板 DBNet 检测：对每个候选照片跑 DBNet（子进程调 .venv_paddle）
    ⑥ 照片内清理：形状过滤 → 合并同行碎片（严格判据）→ 包含关系去重
    ⑦ 跨照片去重：几何键（板本地像素框 IoU）筛候选 → 视觉键（48x48 灰度 NCC）确认
    ⑧ 质量选优：清晰度 x (1 - 遮挡率)，同一条内容保留最优那份
    ⑨ 书写顺序：t_first 取自 first_seen 的中位帧号 → 排序编号 → 掩码隔离 + 增强 → 存盘

产出（默认 m3_lines/）：
    lines/line_0001.png        按书写顺序编号的文本框
    lines/line_0001_mask.png   对应的笔画掩码
    lines.json                 行表：t_first / 板号 / 本地框 / 质量分 / 视觉键相似度 / dup_group
    vis_board_XX.png           该板上最终保留的框（带编号）
    report.txt

用法：
    python m3_lines.py --indir m3_out --outdir m3_lines
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# DBNet（子进程调用，避免 conda 与 venv 两个环境互相污染）
# --------------------------------------------------------------------------- #
def run_dbnet(paddle_python: str, helper: Path, img_path: Path, args) -> list[np.ndarray]:
    cmd = [paddle_python, str(helper), str(img_path),
           "--model", args.det_model, "--limit-side", str(args.det_limit_side),
           "--thresh", str(args.det_thresh), "--box-thresh", str(args.det_box_thresh),
           "--unclip", str(args.det_unclip)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"dbnet_detect.py 退出码 {proc.returncode}: {(proc.stderr or '')[-300:]}")
    lines = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError(f"dbnet_detect.py 无 JSON 输出: {(proc.stdout or '')[-200:]}")
    d = json.loads(lines[-1])
    if not d.get("ok"):
        raise RuntimeError(d.get("error", "未知错误"))
    return [np.asarray(p, np.float32) for p in d.get("polys", [])]


# --------------------------------------------------------------------------- #
# 几何工具
# --------------------------------------------------------------------------- #
def poly_bbox(poly: np.ndarray) -> list[int]:
    return [int(round(float(poly[:, 0].min()))), int(round(float(poly[:, 1].min()))),
            int(round(float(poly[:, 0].max()))), int(round(float(poly[:, 1].max())))]


def bbox_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(aa + bb - inter)


def containment(inner, outer) -> float:
    """inner 有多大比例落在 outer 里。"""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return (iw * ih) / float(max(1, area))


def filter_shape(polys: list[np.ndarray], W: int, H: int,
                 min_h: int, max_h_ratio: float, min_w: int, min_aspect: float):
    """形状先验：行高/行宽/长宽比。返回 (保留的 polys, 丢弃数)。"""
    kept, dropped = [], 0
    for p in polys:
        x1, y1, x2, y2 = poly_bbox(p)
        bh, bw = y2 - y1, x2 - x1
        if bh < min_h or bh > H * max_h_ratio or bw < min_w or bw / max(1.0, bh) < min_aspect:
            dropped += 1
            continue
        kept.append(p)
    return kept, dropped


def merge_fragments(boxes: list[list[int]], polys: list[np.ndarray]):
    """合并同一行被 DBNet 切碎的相邻片段。

    【严格判据】之前用宽松判据（gap 为负也算相邻）会链式吞并，把整块板合成一个大框。
    这里要求：y 重叠 > 0.7*min(h) 且 0 <= gap <= 1.0*min(h) 且高度相近 且 合并后不超宽。
    """
    if not boxes:
        return [], []
    idx = sorted(range(len(boxes)), key=lambda i: (boxes[i][1], boxes[i][0]))
    out_boxes: list[list[int]] = []
    out_polys: list[np.ndarray] = []
    for i in idx:
        b = boxes[i]
        placed = False
        for j, ob in enumerate(out_boxes):
            hb, ho = b[3] - b[1], ob[3] - ob[1]
            mh = max(1, min(hb, ho))
            ov = min(ob[3], b[3]) - max(ob[1], b[1])
            gap = b[0] - ob[2]
            similar = max(hb, ho) <= 1.5 * mh
            if ov > 0.7 * mh and 0 <= gap <= 1.0 * mh and similar:
                out_boxes[j] = [min(ob[0], b[0]), min(ob[1], b[1]),
                                max(ob[2], b[2]), max(ob[3], b[3])]
                placed = True
                break
        if not placed:
            out_boxes.append(list(b))
            out_polys.append(polys[i])
    return out_boxes, out_polys


def containment_dedup(boxes: list[list[int]], polys: list[np.ndarray], ratio: float = 0.8):
    """一个框有 >ratio 的面积落在另一个 y 范围相近的大框里 → 丢掉小的（嵌套框）。"""
    keep = [True] * len(boxes)
    for i in range(len(boxes)):
        if not keep[i]:
            continue
        for j in range(len(boxes)):
            if i == j or not keep[j]:
                continue
            ai = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            aj = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])
            if aj <= ai:
                continue
            hi, hj = boxes[i][3] - boxes[i][1], boxes[j][3] - boxes[j][1]
            ov = min(boxes[i][3], boxes[j][3]) - max(boxes[i][1], boxes[j][1])
            if ov > 0.7 * max(1, min(hi, hj)) and containment(boxes[i], boxes[j]) > ratio:
                keep[i] = False
                break
    return [b for b, k in zip(boxes, keep) if k], [p for p, k in zip(polys, keep) if k]


# --------------------------------------------------------------------------- #
# 视觉键
# --------------------------------------------------------------------------- #
def visual_key(crop: np.ndarray) -> np.ndarray:
    """统一预处理后的视觉键：灰度 → 48x48 → 零均值单位化。

    用归一化灰度向量而非 pHash：哈希只有 64bit，对模糊/光照差异极敏感。
    """
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (48, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = (g - g.mean()) / (g.std() + 1e-6)
    v = g.ravel()
    return v / (np.linalg.norm(v) + 1e-6)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """两个视觉键的相似度（都是零均值单位向量，点积即归一化互相关）。"""
    return float(np.dot(a, b))


def quantize_lines(items: list[dict], board_bgr: np.ndarray,
                   thr_ratio: float = 0.10, min_gap_ratio: float = 0.25,
                   min_h: int = 10, max_hgap_ratio: float = 2.5, pad: int = 2,
                   max_h_factor: float = 1.8, band_pad_y: int = 8,
                   min_band_ratio: float = 1.0, grow_to_ink: bool = True,
                   allow_overlap: bool = True, band_max_grow_ratio: float = 0.8):
    """把"一堆检测框"量化成"一行一个框"。

    为什么需要这一步：DBNet 的输出天然不按行——同一行会被切成几段、相邻几行也可能被并成一块。
    这里改用**行结构**定义框：
        把所有框填成一张文字掩码 → 水平投影 → 投影低谷处切行带
        → 每个行带只出一个框（碎的自然被合、跨行的自然被切）
    返回新的 items 列表，每个元素继承贡献最大的那个原始框的元数据。
    """
    if not items or board_bgr is None:
        return items
    H, W = board_bgr.shape[:2]
    box_mask = np.zeros((H, W), np.uint8)
    for it in items:
        cv2.fillPoly(box_mask, [np.asarray(it["poly"], np.float32).astype(np.int32)], 255)

    # 【关键】投影必须用**真实墨迹**，不能用"框的并集"：
    # 几十个框几乎铺满整块板，用框投影时行间空隙也有值，永远切不出行带
    # （实测 32 个框被并成了 1 个 595px 高的框）。这里取"框内 且 实际是笔画"的像素。
    gray = cv2.cvtColor(board_bgr, cv2.COLOR_BGR2GRAY)
    blk = max(15, (min(H, W) // 20) | 1)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, blk, -8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = ((ink > 0) & (box_mask > 0))
    mask = (m.astype(np.uint8)) * 255
    proj = m.sum(axis=1)
    if proj.max() <= 0:
        return items

    thr = max(1, int(thr_ratio * proj.max()))
    bands: list[list[int]] = []
    in_b, start = False, 0
    for y, v in enumerate(proj):
        if v > thr and not in_b:
            start, in_b = y, True
        elif v <= thr and in_b:
            if y - start >= min_h:
                bands.append([start, y])
            in_b = False
    if in_b and H - start >= min_h:
        bands.append([start, H])
    if not bands:
        return items

    # 间隙过小的相邻行带合成一行（同一行的上下两个字块）
    med_h = float(np.median([b[1] - b[0] for b in bands]))
    min_gap = max(2, int(min_gap_ratio * med_h))
    merged = [bands[0]]
    for b in bands[1:]:
        if b[0] - merged[-1][1] < min_gap:
            merged[-1][1] = b[1]
        else:
            merged.append(b)

    # 【强制拆分】字挨得近时投影谷不够深，行带会被合并成"一框多行"。
    # 凡是高度超过 max_h_factor × 行高中位 的行带，就在其内部投影最低处切开，递归到达标为止。
    med_merged = float(np.median([b[1] - b[0] for b in merged]))
    max_band_h = max(min_h + 1, int(max_h_factor * med_merged))

    def split_band(a: int, b: int, depth: int = 0):
        if b - a <= max_band_h or depth > 6:
            return [(a, b)]
        seg = proj[a + 1:b - 1]
        if seg.size < 3:
            return [(a, b)]
        k = int(np.argmin(seg)) + a + 1
        if k - a < min_h or b - k < min_h:
            return [(a, b)]
        return split_band(a, k, depth + 1) + split_band(k, b, depth + 1)

    bands_final: list[tuple[int, int]] = []
    for (y1, y2) in merged:
        bands_final.extend(split_band(y1, y2))

    # 【纵向留边 + 过薄行带补齐】
    # 有些行带只有十几像素高（被上下切掉的薄片），直接送去 OCR 会丢笔画。
    # 这里：① 每个行带上下各留 band_pad_y；② 高度不足 min_band_ratio×行高中位 的，
    # 在相邻行带之间的空隙里对称补足（不越界、不与邻行重叠）。
    bands_core = list(bands_final)      # 原始行带：只用它算水平范围，避免纵向扩张把别段带进来
    if bands_final:
        med_band = float(np.median([b[1] - b[0] for b in bands_final]))
        target_h = max(min_h + 2, int(min_band_ratio * med_band))
        ink_thr = max(1.0, 0.005 * float(proj.max()))
        fixed: list[tuple[int, int]] = []
        for i, (a, b) in enumerate(bands_final):
            a2, b2 = a, b
            if grow_to_ink:
                # ① 向外扩张，但**走到投影的局部谷底就停**（即两行之间的最低点），
                #    不能"长到墨迹消失"——密集板面上行间处处有墨迹，会一路并成整块大框
                #    （实测失控成 294px 高、只剩 15 行）。另加每侧最大扩张量兜底。
                max_grow = max(2, int(band_max_grow_ratio * (b - a)))
                ga = 0
                while (a2 > 0 and ga < max_grow and proj[a2 - 1] > ink_thr
                       and proj[a2 - 1] <= proj[a2]):
                    a2 -= 1
                    ga += 1
                gb = 0
                while (b2 < H and gb < max_grow and proj[b2] > ink_thr
                       and proj[b2] <= proj[b2 - 1]):
                    b2 += 1
                    gb += 1
            a2 -= band_pad_y                            # ② 再各留一段边
            b2 += band_pad_y
            if b2 - a2 < target_h:                      # ③ 仍然太薄就对称补足
                need = target_h - (b2 - a2)
                a2 -= need // 2
                b2 += need - need // 2
            a2, b2 = max(0, a2), min(H, b2)
            if not allow_overlap:                       # 默认允许相交：只夹在画面内
                prev_b = fixed[-1][1] if fixed else 0
                nxt_a = bands_final[i + 1][0] if i + 1 < len(bands_final) else H
                a2, b2 = max(prev_b, a2), min(nxt_a, b2)
            if b2 - a2 < 4:
                a2, b2 = a, b
            fixed.append((a2, b2))
        bands_final = fixed

    out: list[dict] = []
    for idx_band, (y1, y2) in enumerate(bands_final):
        cy1_core, cy2_core = bands_core[idx_band] if idx_band < len(bands_core) else (y1, y2)
        sub = mask[cy1_core:cy2_core]
        xs = np.where((sub > 0).sum(axis=0) > 0)[0]
        if xs.size == 0:
            continue
        segs = [(int(xs.min()), int(xs.max()) + 1)]
        if max_hgap_ratio > 0:                        # 可选：超大水平间隙处再切
            gap_thr = max_hgap_ratio * (y2 - y1)
            segs, cur = [], xs[0]
            for a, b in zip(xs[:-1], xs[1:]):
                if b - a > gap_thr:
                    segs.append((int(cur), int(a) + 1))
                    cur = b
            segs.append((int(cur), int(xs[-1]) + 1))

        for (x1, x2) in segs:
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
            if cx2 - cx1 < 8 or cy2 - cy1 < 6:
                continue
            # 继承贡献最大的原始框（质量分、来源帧、遮挡率等）
            best, best_ov, n_src = None, -1.0, 0
            for it in items:
                bx1, by1, bx2, by2 = it["bbox"]
                ov = (max(0, min(by2, cy2) - max(by1, cy1)) *
                      max(0, min(bx2, cx2) - max(bx1, cx1)))
                if ov <= 0:
                    continue
                n_src += 1
                if ov > best_ov:
                    best_ov, best = ov, it
            nb = dict(best) if best else dict(items[0])
            nb["bbox"] = [cx1, cy1, cx2, cy2]
            # 行带是正矩形，poly 就用它的四角；残余倾斜由 lines_tune 的摆正处理
            nb["poly"] = np.array([[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]], np.float32)
            nb["n_src"] = n_src
            out.append(nb)
    return out


def crop_with_pad(img: np.ndarray, box: list[int], pad: int) -> tuple[np.ndarray, list[int]]:
    h, w = img.shape[:2]
    x1, y1 = max(0, box[0] - pad), max(0, box[1] - pad)
    x2, y2 = min(w, box[2] + pad), min(h, box[3] + pad)
    return img[y1:y2, x1:x2].copy(), [x1, y1, x2, y2]


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="⑤~⑨：检测 / 清理 / 去重 / 选优 / 书写顺序输出")
    ap.add_argument("--indir", default="m3_out", help="m3_boards.py 的产出目录")
    ap.add_argument("--outdir", default="m3_lines")
    # ⚠️ 队友原版默认是 .venv_paddle/bin/python（他 Windows 侧的相对路径）。
    #    本仓库的 paddle 环境按 环境搭建.md §3.6 约定放 Linux 侧 ~/venvs/paddle_det。
    ap.add_argument("--paddle-python",
                    default=str(Path.home() / "venvs/paddle_det/bin/python"))
    # 队友原版默认是同目录的 dbnet_detect.py；本仓库把它作为队友原始件存档在
    # yolo26/reference/ 下（见该目录 README），所以默认指过去。
    ap.add_argument("--crop-source", choices=("clean", "candidate"), default="candidate",
                    help="行图从哪张图裁。candidate（默认）=从**检测到这一行的那张候选照片**裁；"
                         "clean=一律从 board_XX_clean.png（唯一最佳帧）裁（原行为）。"
                         "原行为会让「不在最佳帧上」的内容裁出空白 —— 见裁剪处的长注释。")
    ap.add_argument("--quantize-scope", choices=("photo", "global"), default="photo",
                    help="行带量化的作用范围。photo（默认）=每张候选照片各自量化；"
                         "global=把全部候选照片的框叠在一张掩模上量化（原行为）。"
                         "为什么改成 photo：global 会让不同时刻写的内容互相挤占行带 —— "
                         "见 quantize 调用处的长注释。")
    ap.add_argument("--det-helper",
                    default=str(Path(__file__).resolve().parent.parent
                               / "yolo26/reference/dbnet_detect.py"))
    ap.add_argument("--det-model", default="PP-OCRv5_mobile_det")
    ap.add_argument("--det-limit-side", type=int, default=1600)
    ap.add_argument("--det-thresh", type=float, default=0.3)
    ap.add_argument("--det-box-thresh", type=float, default=0.6)
    ap.add_argument("--det-unclip", type=float, default=1.5)
    ap.add_argument("--min-line-height", type=int, default=10)
    ap.add_argument("--max-line-height-ratio", type=float, default=0.22, help="行高上限（占板高）")
    ap.add_argument("--min-line-width", type=int, default=16)
    ap.add_argument("--min-aspect", type=float, default=1.1, help="宽高比下限（太方的不是文本行）")
    ap.add_argument("--line-iou", type=float, default=0.4, help="几何键：判为候选的 IoU 阈值")
    ap.add_argument("--sim-merge", type=float, default=0.80, help="视觉键：判为同一行的相似度")
    ap.add_argument("--sim-reject", type=float, default=0.50, help="视觉键：判为不同内容的相似度下限")
    ap.add_argument("--line-upscale", type=float, default=2.0)
    ap.add_argument("--line-sharpen", type=float, default=0.6)
    ap.add_argument("--crop-pad", type=int, default=3)
    ap.add_argument("--quantize", dest="quantize", action="store_true", default=True,
                    help="按行带量化成一行一个框（默认开）")
    ap.add_argument("--no-quantize", dest="quantize", action="store_false")
    ap.add_argument("--band-thr-ratio", type=float, default=0.10,
                    help="行带切分阈值（占投影峰值比例）")
    ap.add_argument("--band-min-gap-ratio", type=float, default=0.25,
                    help="间隙小于 该比例×行高中位 时合并为一行")
    ap.add_argument("--band-max-hgap-ratio", type=float, default=2.5,
                    help="同一行内水平间隙大于 该比例×行高 时再切一个框；0=不切")
    ap.add_argument("--band-pad", type=int, default=2, help="行带框的留边像素")
    ap.add_argument("--band-max-height-factor", type=float, default=1.8,
                    help="行带高度超过 该倍数×行高中位 就在内部最低处强制切开")
    ap.add_argument("--band-pad-y", type=int, default=8, help="行带上下各留几像素（默认 8）")
    ap.add_argument("--band-min-height-ratio", type=float, default=1.0,
                    help="行带高度不足 该比例×行高中位 就补齐（默认 1.0）")
    ap.add_argument("--band-grow-to-ink", dest="band_grow_to_ink", action="store_true",
                    default=True, help="向外扩张到墨迹消失处，保证不漏笔画（默认开）")
    ap.add_argument("--no-band-grow-to-ink", dest="band_grow_to_ink", action="store_false")
    ap.add_argument("--band-allow-overlap", dest="band_allow_overlap", action="store_true",
                    default=True, help="允许相邻框相交，以保证完整包含文字（默认开）")
    ap.add_argument("--no-band-allow-overlap", dest="band_allow_overlap", action="store_false")
    ap.add_argument("--band-max-grow-ratio", type=float, default=0.8,
                    help="向外扩张时每侧最多长 该比例×原行带高（默认 0.8）")
    args = ap.parse_args()

    indir, outdir = Path(args.indir), Path(args.outdir)
    meta_path = indir / "boards.json"
    if not meta_path.exists():
        print(f"[错误] 找不到 {meta_path}，请先跑： python m3_boards.py test1.mp4 --topk 3")
        return 2
    if not Path(args.paddle_python).exists():
        print(f"[错误] 找不到 paddle python: {args.paddle_python}")
        return 2
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    times = meta.get("times", [])
    n_frames = len(times)
    first_seen = np.load(str(indir / "first_seen.npy")) if (indir / "first_seen.npy").exists() else None
    (outdir / "lines").mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print(f"输入 {indir}    板数 {len(meta['boards'])}    帧时间表 {n_frames} 项")
    print("=" * 76)

    all_lines: list[dict] = []
    t_start = time.time()

    for b in meta["boards"]:
        bi, W, H = b["index"], b["rect_size"][0], b["rect_size"][1]
        quad = np.asarray(b["quad"], np.float32)
        dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
        M = cv2.getPerspectiveTransform(quad, dst)
        fs_local = None
        if first_seen is not None:
            fs_local = cv2.warpPerspective(first_seen.astype(np.float32), M, (W, H),
                                           flags=cv2.INTER_NEAREST)
        print(f"\n[板{bi}] {W}x{H}  候选 {len(b['candidates'])} 张")

        # 量化参数只写一处，photo / global 两种范围共用
        def _quantize(items: list[dict], bgr):
            return quantize_lines(items, bgr, thr_ratio=args.band_thr_ratio,
                                  min_gap_ratio=args.band_min_gap_ratio,
                                  min_h=args.min_line_height // 2,
                                  max_hgap_ratio=args.band_max_hgap_ratio,
                                  pad=args.band_pad,
                                  max_h_factor=args.band_max_height_factor,
                                  band_pad_y=args.band_pad_y,
                                  min_band_ratio=args.band_min_height_ratio,
                                  grow_to_ink=args.band_grow_to_ink,
                                  allow_overlap=args.band_allow_overlap,
                                  band_max_grow_ratio=args.band_max_grow_ratio)

        # ---- ⑤ 逐候选检测 + ⑥ 照片内清理 ----
        per_cand: list[list[dict]] = []
        for c in b["candidates"]:
            img_path = indir / c["file"]
            img = cv2.imread(str(img_path))
            if img is None:
                per_cand.append([])
                continue
            try:
                polys = run_dbnet(args.paddle_python, Path(args.det_helper), img_path, args)
            except Exception as e:                                  # noqa: BLE001
                print(f"    {c['file']} 检测失败: {e}")
                per_cand.append([])
                continue
            polys, drop_shape = filter_shape(polys, W, H, args.min_line_height,
                                             args.max_line_height_ratio, args.min_line_width,
                                             args.min_aspect)
            boxes = [poly_bbox(p) for p in polys]
            boxes, polys = merge_fragments(boxes, polys)
            n_before = len(boxes)
            boxes, polys = containment_dedup(boxes, polys)

            items = []
            for bx, pl in zip(boxes, polys):
                crop, _ = crop_with_pad(img, bx, pad=0)
                if crop.size == 0:
                    continue
                g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
                quality = sharp * (1.0 - float(c["occlusion"]))
                items.append(dict(board=bi, bbox=bx, poly=pl, cand=c["rank"], cand_file=c["file"],
                                  frame=c["frame"], t_cand=c["time"], occlusion=c["occlusion"],
                                  sharpness=round(sharp, 1), quality=quality,
                                  vis=visual_key(crop)))
            n_pre_q = len(items)
            if args.quantize and args.quantize_scope == "photo" and items:
                items = _quantize(items, img)
                q_note = f"，行带量化 {n_pre_q}→{len(items)}"
            else:
                q_note = ""
            per_cand.append(items)
            print(f"    {c['file']}: 检出→过滤后 {len(polys) if items else 0}  "
                  f"（形状丢弃 {drop_shape}，合并后 {n_before}，包含去重后 {len(items)}）"
                  f"{q_note}"
                  f"  遮挡 {c['occlusion'] * 100:.1f}%  清晰度 {c['sharpness']:.0f}")

        flat = [it for items in per_cand for it in items]
        print(f"    候选合计 {len(flat)} 个框")

        # ---- ⑦ 跨照片去重 + ⑧ 质量选优 ----
        flat.sort(key=lambda d: -d["quality"])
        kept: list[dict] = []
        dup_merges = dup_gray = 0
        group_id = 0
        for it in flat:
            hit = None
            for k in kept:
                if bbox_iou(it["bbox"], k["bbox"]) <= args.line_iou:
                    continue
                sim = ncc(it["vis"], k["vis"])
                if sim > args.sim_merge:
                    hit = ("merge", k, sim)
                    break
                if sim >= args.sim_reject:
                    hit = ("gray", k, sim)
                    break
                hit = ("diff", k, sim)      # 位置重叠但内容不同 → 擦除重写，两份都留
                break
            if hit is None:
                it["dup_group"] = None
                kept.append(it)
                continue
            kind, k, sim = hit
            if kind == "merge":
                dup_merges += 1
                k["merged_from"] = k.get("merged_from", []) + [
                    dict(cand=it["cand"], quality=round(it["quality"], 1), sim=round(sim, 3))]
            else:
                if kind == "gray":
                    dup_gray += 1
                    group_id += 1
                    it["dup_group"] = k.get("dup_group") or group_id
                    k["dup_group"] = it["dup_group"]
                it["bbox_overlap_with"] = k["bbox"]
                it["sim_to_kept"] = round(sim, 3)
                kept.append(it)
        print(f"    去重：合并 {dup_merges} 个、灰色地带 {dup_gray} 个、保留 {len(kept)} 行")

        # ---- 量化成"一行一个框" ----
        #
        # ⚠️ 与原实现的偏差（--quantize-scope photo，默认）：
        #
        # 原实现在**跨照片去重之后**把全部候选照片的框叠在同一张掩模上量化。
        # 板面 1600x867、行高中位 88px，竖着只塞得下约 10 条带 —— 于是**不同时刻**
        # 写的内容被硬压进同一批行带，互相挤占。
        #
        # 实测 data/5 第 1200~1600s 段（20 张候选铺满整段）：
        #     候选合计 181 个框 → 跨照片去重保留 115 行 → 行带量化 115 个框 → 10 行
        # 一步砍掉 91%，而段尾 1439~1488s 的复合映射公式 (f∘g)(x)=f[g(x)] 就在被砍掉的那部分。
        #
        # 为什么按单张照片量化才对：**一张照片里板面是一个连贯状态**，行结构是真实的；
        # 不同时刻的照片之间，同一条 y 带上是**不同的内容**，合并它们没有依据。
        # 所以改成 ⑤ 里逐照片量化 → 再跨照片去重（去重的判据本来就是几何+视觉，
        # 不依赖量化）。--quantize-scope global 可退回原行为。
        if args.quantize and args.quantize_scope == "global" and kept:
            before = len(kept)
            board_clean = cv2.imread(str(indir / f"board_{bi:02d}_clean.png"))
            kept = _quantize(kept, board_clean)
            hs = [it["bbox"][3] - it["bbox"][1] for it in kept]
            print(f"    行带量化(全局)：{before} 个框 → {len(kept)} 行"
                  f"（行高中位 {np.median(hs):.0f}px）")

        # ---- ⑨ t_first（书写顺序）----
        board_img = cv2.imread(str(indir / f"board_{bi:02d}_clean.png"))
        for it in kept:
            t_first = None
            if fs_local is not None:
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [it["poly"].astype(np.int32)], 255)
                vals = fs_local[m > 0]
                vals = vals[vals < n_frames]
                if vals.size:
                    fi = int(np.median(vals))
                    it["first_frame"] = fi
                    t_first = times[fi] if fi < len(times) else None
            it["t_first"] = t_first
            # 最终像素来源。原实现一律用 clean 图（该板最清晰、无老师的那一帧），
            # 但候选照片**也已经用中值补过遮挡**（见 m3_boards 的 comp[prec] = med_rect[prec]），
            # 所以改从"检测到这一行的那张候选照片"取像素，信息只会更多不会更少。
            if args.crop_source == "candidate" and it.get("cand_file"):
                it["board_img_file"] = it["cand_file"]
            else:
                it["board_img_file"] = f"board_{bi:02d}_clean.png"
            _ = board_img
        all_lines.extend(kept)

    if not all_lines:
        print("\n[结果] 没有保留任何行")
        return 1

    # ---- 全局按书写顺序排序并编号 ----
    def sort_key(d):
        t = d["t_first"]
        return (0, t, d["board"], d["bbox"][1], d["bbox"][0]) if t is not None \
            else (1, 0.0, d["board"], d["bbox"][1], d["bbox"][0])

    all_lines.sort(key=sort_key)
    print(f"\n[⑨] 共 {len(all_lines)} 行，按书写顺序编号")

    table = []
    # ⚠️ 与原实现的偏差（--crop-source candidate，默认）：
    #
    # 原实现这里一律读 board_XX_clean.png —— **整块板只有一帧的像素**。
    # 候选照片只参与"检测"，不参与"取像素"。后果：任何**不在那一帧上**的内容，
    # 即使候选照片检测到了、行带也切出来了，剪出来也是一张空白图。
    #
    # 实测 data/5 第 1200~1600s 段：把量化改成逐照片后行数 10 → 107，看似大好，
    # 但 OCR 这 107 行里 1400~1600s 的那 10 行只出 7 个字符（几乎全空）
    # —— 因为那段内容不在最佳帧上，裁的就是空白。**这才是内容丢失的真正根因**：
    # 前面查到的候选照片覆盖不足（3%）和全局行带量化（115→10）都是它的上游表现。
    #
    # 改成从 it["cand_file"]（检测到该行的那张候选照片）裁，坐标系天然一致
    # （所有候选都透视矫正到同一个 rect_size），且候选已补过遮挡。
    # --crop-source clean 可退回原行为。
    for i, it in enumerate(all_lines, 1):
        bi = it["board"]
        img = cv2.imread(str(indir / it["board_img_file"]))
        if img is None:                     # 候选图缺失时退回 clean 图
            img = cv2.imread(str(indir / f"board_{bi:02d}_clean.png"))
        crop, box = crop_with_pad(img, it["bbox"], args.crop_pad)
        if crop.size == 0:
            continue
        # 掩码隔离：用该行多边形（膨胀 2px），背景置 0
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(m, [it["poly"].astype(np.int32)], 255)
        m = cv2.dilate(m, np.ones((5, 5), np.uint8))
        mcrop = m[box[1]:box[3], box[0]:box[2]]
        iso = crop.copy()
        iso[mcrop == 0] = 0
        # 增强：USM + 放大（只为 OCR 输入尺寸，不产生新信息）
        if args.line_sharpen > 0:
            iso = cv2.addWeighted(iso, 1 + args.line_sharpen,
                                  cv2.GaussianBlur(iso, (0, 0), 1.0), -args.line_sharpen, 0)
        mask_out = mcrop
        if args.line_upscale and abs(args.line_upscale - 1.0) > 1e-6:
            iso = cv2.resize(iso, None, fx=args.line_upscale, fy=args.line_upscale,
                             interpolation=cv2.INTER_LANCZOS4)
            mask_out = cv2.resize(mcrop, (iso.shape[1], iso.shape[0]), interpolation=cv2.INTER_NEAREST)
        name = f"line_{i:04d}"
        cv2.imwrite(str(outdir / "lines" / f"{name}.png"), iso)
        cv2.imwrite(str(outdir / "lines" / f"{name}_mask.png"), mask_out)
        table.append(dict(
            id=i, board=bi,
            t_first=round(it["t_first"], 2) if it["t_first"] is not None else None,
            first_frame=it.get("first_frame"),
            cand_frame=it["frame"], cand_time=it["t_cand"], cand_rank=it["cand"],
            bbox_local=it["bbox"], bbox_local_norm=[round(it["bbox"][0] / max(1, img.shape[1]), 4),
                                                    round(it["bbox"][1] / max(1, img.shape[0]), 4),
                                                    round(it["bbox"][2] / max(1, img.shape[1]), 4),
                                                    round(it["bbox"][3] / max(1, img.shape[0]), 4)],
            poly=[[round(float(x), 1), round(float(y), 1)] for x, y in it["poly"]],
            quality=round(it["quality"], 1), sharpness=it["sharpness"], occlusion=it["occlusion"],
            n_src_boxes=it.get("n_src"),
            dup_group=it.get("dup_group"), merged_from=it.get("merged_from"),
            sim_to_kept=it.get("sim_to_kept"),
            crop=f"lines/{name}.png", mask=f"lines/{name}_mask.png",
            w=int(iso.shape[1]), h=int(iso.shape[0]),
        ))

    (outdir / "lines.json").write_text(json.dumps(table, ensure_ascii=False, indent=2),
                                       encoding="utf-8")

    # ---- 每块板可视化（最终保留的框 + 编号）----
    for b in meta["boards"]:
        bi = b["index"]
        img = cv2.imread(str(indir / f"board_{bi:02d}_clean.png"))
        if img is None:
            continue
        rows = [r for r in table if r["board"] == bi]
        for r in rows:
            x1, y1, x2, y2 = r["bbox_local"]
            color = (0, 220, 0) if r["dup_group"] is None else (0, 165, 255)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, str(r["id"]), (x1, max(12, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.imwrite(str(outdir / f"vis_board_{bi:02d}.png"), img)

    # ---- 报告 ----
    per_board = {}
    for r in table:
        per_board.setdefault(r["board"], []).append(r)
    ordered = [r for r in table if r["t_first"] is not None]
    rep = [f"输入 {indir}   输出 {outdir}",
           f"板数 {len(meta['boards'])}   最终行数 {len(table)}",
           f"有明确书写时间的行 {len(ordered)} / {len(table)}（其余为分析窗口开始前已存在）", ""]
    for bi, rows in sorted(per_board.items()):
        rep.append(f"[板{bi}] {len(rows)} 行")
        for r in rows:
            rep.append(f"    #{r['id']:04d}  t_first={r['t_first']}  "
                       f"local={r['bbox_local']}  {r['w']}x{r['h']}  "
                       f"quality={r['quality']}  dup_group={r['dup_group']}")
        rep.append("")
    rep.append("说明：")
    rep.append("  - 排序依据 t_first（取自 first_seen 的中位帧号）→ 即书写顺序")
    rep.append("  - dup_group 非空表示处于灰色地带（视觉相似度介于两阈值之间），建议人工复核")
    rep.append("  - vis_board_XX.png 中绿框=确定、橙框=灰色地带")
    (outdir / "report.txt").write_text("\n".join(rep), encoding="utf-8")

    print(f"\n产出: {outdir.resolve()}")
    print(f"  lines/line_0001..{len(table):04d}.png   按书写顺序编号的文本框")
    print("  lines.json / vis_board_XX.png / report.txt")
    print(f"耗时 {time.time() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

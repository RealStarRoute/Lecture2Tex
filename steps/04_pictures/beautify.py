r"""beautify.py —— ④c 手绘图美化：剔掉混进来的正文字 → 笔画平滑 → 矢量化成 PDF。

为什么
======
④b 的白底纸面图只是「把粉笔变黑」：边上还挂着半行正文（1/x 图左边的「有界」「部有界」、
数轴图下面一整行「不妨构造 (0,1) 的开覆盖」），笔画是放大出来的像素，锯齿、粗细不匀，
印在讲义里一眼就是截图。本步全在本地完成：

1. **剔正文**（本地 DBNet，PP-OCRv5_mobile_det，``~/venvs/paddle_det``）：在整块板上检测
   文字行。**一行字的框伸出了图的裁框**，说明它是接着往外写的正文，不是图里的标注；
   完全落在裁框里的框（$\xi$、刻度、端点名字）是图的一部分，保留。删除按**连通笔画**
   做：一条笔画大部分（≥60%）落在正文框里、又基本不在保留框里才删，所以穿过正文框
   的坐标轴不会被截断。
2. **收紧画框**：剔完正文后按剩下的墨迹重新取外接框（留 4% 边）。
3. **重描 + 矢量化**：放大 6 倍的软墨迹低阈值取笔画、闭运算接上粉笔断笔，
   **骨架化后按平均笔宽统一加粗**（粉笔粗细不匀，直接描边会结墨疙瘩）；
   轮廓（含字母里的洞）沿弧长平滑、Douglas-Peucker 简化，用 PyMuPDF 画成填充路径
   写 ``fig_XXXX_vec.pdf``（矢量，任意缩放不糊），同时出一张预览 ``fig_XXXX_vec.png``。

全部是确定性的本地计算（DBNet 推理 + OpenCV + PyMuPDF），不调云端。
文字检测不可用（没有 paddle 环境）时跳过第 1 步，照样平滑矢量化。

用法
====
    python steps/04_pictures/beautify.py <V> [--no-textdet] [--ink "#1f2937"]

读写 ``<V>/pictures.json``：每张图加 ``image_vec``（PDF）、``image_vec_png``、
``bbox_beautified``、``beautify``（审计：删了几条笔画、哪些正文框）。⑥ 优先用 ``image_vec``。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from refine_figures import CROP_PAD, chalk_to_paper, pad_box  # noqa: E402

VEC_SCALE = 6            # 矢量化前放大倍数：板面 1 px → 6 px，轮廓够平滑
PROSE_SHARE = 0.6        # 一条笔画 ≥60% 落在正文框里才删
KEEP_SHARE = 0.3         # ……且落在「图内文字框」里的不到 30%
OUTSIDE_SHARE = 0.3      # 文字框 ≥30% 面积在图框外 → 正文
INK_DEFAULT = "#1f2937"  # 深石板灰：比纯黑柔和，打印也清楚
TEXTDET_PY = Path.home() / "venvs" / "paddle_det" / "bin" / "python"


# ─────────────────────────────────────────────── 文字检测（本地 DBNet）

def detect_text(images: list[Path], cache: Path) -> dict[str, list]:
    """整板文字行框（原图坐标），按板图路径缓存到 cache（同一块板多张图只测一次）。"""
    have: dict[str, list] = {}
    if cache.is_file():
        try:
            have = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            have = {}
    todo = sorted({str(p) for p in images} - set(have))
    py = Path(os.environ.get("TEXTDET_PY", str(TEXTDET_PY)))
    if todo and py.is_file():
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "det.json"
            r = subprocess.run([str(py), str(HERE / "textdet_paddle.py"), str(out), *todo],
                               capture_output=True, text=True, timeout=900)
            if r.returncode == 0 and out.is_file():
                have.update(json.loads(out.read_text(encoding="utf-8")))
                cache.write_text(json.dumps(have, ensure_ascii=False), encoding="utf-8")
            else:
                print("  ⚠️ 文字检测失败（跳过剔正文）：%s" % (r.stderr or "")[-300:])
    return have


def split_text_boxes(polys: list, box) -> tuple[list, list]:
    """正文框（伸出图框）与图内文字框（完全在图框里）。与图框不相交的不要。"""
    x0, y0, x1, y1 = box
    prose, inner = [], []
    for p in polys:
        a = np.asarray(p, np.float32)
        px0, py0 = a.min(axis=0)
        px1, py1 = a.max(axis=0)
        if px1 <= x0 or px0 >= x1 or py1 <= y0 or py0 >= y1:
            continue
        # 按面积算伸出去多少：≥30% 在图框外才是「接着往外写的正文」。
        # data/2 开集图里圈着的 ξ 贴着板边、框只伸出 4 px（20%），是图内标注
        area = max(1.0, float((px1 - px0) * (py1 - py0)))
        ix = max(0.0, min(px1, x1) - max(px0, x0))
        iy = max(0.0, min(py1, y1) - max(py0, y0))
        (prose if 1.0 - ix * iy / area >= OUTSIDE_SHARE else inner).append(a)
    return prose, inner


# ─────────────────────────────────────────────── 墨迹与剔正文

def soft_ink(region: np.ndarray, scale: int) -> np.ndarray:
    """0~1 的软墨迹（1=粉笔），口径同 chalk_to_paper。"""
    return 1.0 - chalk_to_paper(region, scale=scale).astype(np.float32) / 255.0


def drop_prose_strokes(ink: np.ndarray, origin, prose: list, inner: list,
                       scale: int = 1) -> tuple[np.ndarray, int]:
    """按连通笔画删掉正文字：返回 (新软墨迹, 删掉的笔画数)。ink 与 origin 同一坐标系。"""
    if not prose:
        return ink, 0
    h, w = ink.shape
    ox, oy = origin

    def _mask(polys):
        m = np.zeros((h, w), np.uint8)
        for a in polys:
            pts = ((a - (ox, oy)) * scale).round().astype(np.int32)
            cv2.fillPoly(m, [pts], 1)
        return m

    pm, im = _mask(prose), _mask(inner)
    binary = (ink > 0.25).astype(np.uint8)
    # 轻微膨胀把同一笔里断开的粉笔连上，但只在原墨迹上计数
    n, lab = cv2.connectedComponents(cv2.dilate(binary, np.ones((3, 3), np.uint8)))
    lab = lab * binary
    out = ink.copy()
    dropped = 0
    for i in range(1, n):
        sel = lab == i
        tot = int(sel.sum())
        if tot == 0:
            continue
        if pm[sel].sum() >= PROSE_SHARE * tot and im[sel].sum() < KEEP_SHARE * tot:
            out[cv2.dilate(sel.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = 0
            dropped += 1
    return out, dropped


def tight_box(ink: np.ndarray, margin: float = 0.04) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(ink > 0.25)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = int(round(max(x1 - x0, y1 - y0) * margin)) + 1
    h, w = ink.shape
    return (int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)),
            int(min(h, y1 + m)))


# ─────────────────────────────────────────────── 平滑与矢量化

def smooth_mask(ink: np.ndarray, scale: int) -> np.ndarray:
    """软墨迹 → 统一笔宽的平滑笔画（像钢笔重描一遍）。

    粉笔笔画粗细不匀、边缘毛糙，直接描轮廓会画出一团团墨疙瘩（data/2 初版：
    交叉处结块、虚线全丢）。改成：低阈值取笔画（虚线是暗的，阈值高了就没了）→
    闭运算接断笔 → 去噪点 → **骨架化** → 按估计的平均笔宽统一加粗 → 再平滑一次。
    """
    from skimage.morphology import skeletonize

    s = cv2.GaussianBlur(ink, (0, 0), 0.25 * scale)
    m = (s > 0.2).astype(np.uint8)
    k = max(3, int(scale * 0.6) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    m = _drop_specks(m, (1.2 * scale) ** 2 * 2)
    skel = skeletonize(m > 0).astype(np.uint8)
    skel = _drop_specks(skel, 1.5 * scale, connectivity=8)     # 骨架上的孤立短刺
    length = max(1, int(skel.sum()))
    thick = float(m.sum()) / length                           # 平均笔宽（放大后像素）
    w = float(np.clip(0.6 * thick, 0.9 * scale, 1.6 * scale))
    r = max(1, int(round(w / 2)))
    pen = cv2.dilate(skel, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    pen = cv2.GaussianBlur(pen.astype(np.float32), (0, 0), 0.3 * scale)
    return drop_islands((pen > 0.5).astype(np.uint8))


def drop_islands(m: np.ndarray, share: float = 0.02, gap: float = 0.12) -> np.ndarray:
    """删掉远离主体的小墨点（擦除残粉、邻近正文的一个标点）。

    小 = 面积不到全部墨迹的 2%；远 = 离**每一块**像样的笔画（≥2%）的外接框都超过
    图对角线的 12%。只跟最大那块比时，数轴图把左边「例 (0,1)」拆掉了一半
    （它离数轴远、但离「例」字本身很近）。
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 2:
        return m
    total = float(st[1:, cv2.CC_STAT_AREA].sum())
    main = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= share * total]
    diag = float(np.hypot(*m.shape))
    out = m.copy()
    for i in range(1, n):
        if i in main:
            continue
        x, y, w, h = st[i, :4]
        near = False
        for j in main:
            bx, by, bw, bh = st[j, :4]
            dx = max(0, bx - (x + w), x - (bx + bw))
            dy = max(0, by - (y + h), y - (by + bh))
            if np.hypot(dx, dy) <= gap * diag:
                near = True
                break
        if not near:
            out[lab == i] = 0
    return out


def _drop_specks(m: np.ndarray, min_area: float, connectivity: int = 8) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=connectivity)
    out = m.copy()
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            out[lab == i] = 0
    return out


def _smooth_ring(pts: np.ndarray, win: int) -> np.ndarray:
    if len(pts) < 2 * win + 3:
        return pts.astype(np.float32)
    k = np.ones(win * 2 + 1, np.float32) / (win * 2 + 1)
    pad = np.concatenate([pts[-win:], pts, pts[:win]]).astype(np.float32)
    return np.stack([np.convolve(pad[:, 0], k, "valid"),
                     np.convolve(pad[:, 1], k, "valid")], axis=1)


def mask_paths(mask: np.ndarray, scale: int) -> list[list[np.ndarray]]:
    """二值图 → [[外轮廓, 洞, 洞…], …]（像素坐标，已平滑简化）。"""
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return []
    hier = hier[0]
    win = max(2, scale)          # 沿轮廓平滑一个笔宽左右，抹掉骨架的锯齿抖动
    eps = 0.25 * scale / 2

    def _ring(c):
        r = _smooth_ring(c[:, 0, :], win)
        r = cv2.approxPolyDP(r.reshape(-1, 1, 2).astype(np.float32), eps, True)[:, 0, :]
        return r if len(r) >= 3 else None

    groups = []
    for i, h in enumerate(hier):
        if h[3] != -1:                       # 洞跟着外轮廓走
            continue
        outer = _ring(contours[i])
        if outer is None:
            continue
        rings = [outer]
        j = h[2]
        while j != -1:
            hole = _ring(contours[j])
            if hole is not None:
                rings.append(hole)
            j = hier[j][0]
        groups.append(rings)
    return groups


def _rgb(hexcolor: str) -> tuple[float, float, float]:
    h = hexcolor.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def write_vector(mask: np.ndarray, scale: int, pdf_path: Path, png_path: Path,
                 ink: str = INK_DEFAULT) -> int:
    """把平滑笔画写成矢量 PDF（1 板面像素 = 1pt）+ 预览 PNG，返回路径组数。"""
    import pymupdf as fitz
    h, w = mask.shape
    groups = mask_paths(mask, scale)
    doc = fitz.open()
    page = doc.new_page(width=w / scale, height=h / scale)
    shape = page.new_shape()
    color = _rgb(ink)
    for rings in groups:
        for r in rings:
            pts = [fitz.Point(float(x) / scale, float(y) / scale) for x, y in r]
            shape.draw_polyline(pts + [pts[0]])
        shape.finish(fill=color, color=None, even_odd=True, closePath=True, width=0)
    shape.commit()
    doc.save(str(pdf_path), garbage=3, deflate=True)
    pix = doc[0].get_pixmap(dpi=300)
    pix.save(str(png_path))
    doc.close()
    return len(groups)


# ─────────────────────────────────────────────── 一张图

def beautify_one(v: Path, pic: dict, polys: list | None, ink: str = INK_DEFAULT) -> dict:
    board = cv_image_io.imread(str(v / pic["source_image"]))
    if board is None:
        return {"beautify": {"error": "读不到板图"}}
    H, W = board.shape[:2]
    box = [int(x) for x in (pic.get("bbox_refined") or pic["bbox_native"])]
    audit: dict = {}
    # 在补全后的框外再留一圈，再按剔完正文的墨迹收紧
    pb = pad_box(box, W, H, pad=0.08)
    region = board[pb[1]:pb[3], pb[0]:pb[2]]
    s = VEC_SCALE
    ink_hi = soft_ink(region, s)
    if polys is not None:
        prose, inner = split_text_boxes(polys, box)
        ink_hi, n_drop = drop_prose_strokes(ink_hi, (pb[0], pb[1]), prose, inner, scale=s)
        audit.update({"prose_boxes": len(prose), "inner_text_boxes": len(inner),
                      "strokes_dropped": n_drop})
    else:
        audit["textdet"] = "不可用，未剔正文"
    # 图框外（余量区）的墨迹不要：只在原图框里取紧框
    keep = np.zeros_like(ink_hi)
    bx0, by0 = (box[0] - pb[0]) * s, (box[1] - pb[1]) * s
    bx1, by1 = (box[2] - pb[0]) * s, (box[3] - pb[1]) * s
    keep[by0:by1, bx0:bx1] = ink_hi[by0:by1, bx0:bx1]
    tb = tight_box(keep)
    if tb is None:
        audit["error"] = "剔完正文没有墨迹了，保留纸面图"
        return {"beautify": audit}
    x0, y0, x1, y1 = tb
    crop = keep[y0:y1, x0:x1]
    mask = smooth_mask(crop, s)
    stem = Path(pic["image"]).stem
    pdf_rel, png_rel = "pictures/%s_vec.pdf" % stem, "pictures/%s_vec.png" % stem
    n = write_vector(mask, s, v / pdf_rel, v / png_rel, ink)
    audit["paths"] = n
    return {"image_vec": pdf_rel, "image_vec_png": png_rel, "beautify": audit,
            "bbox_beautified": [pb[0] + x0 // s, pb[1] + y0 // s,
                                pb[0] + -(-x1 // s), pb[1] + -(-y1 // s)]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="④c 手绘图美化（本地：剔正文/平滑/矢量化）")
    ap.add_argument("workdir")
    ap.add_argument("--pictures", default="pictures.json")
    ap.add_argument("--no-textdet", dest="textdet", action="store_false")
    ap.add_argument("--ink", default=INK_DEFAULT, help="笔画颜色（#rrggbb）")
    args = ap.parse_args(argv)

    v = Path(args.workdir).resolve()
    pj = v / args.pictures
    if not pj.is_file():
        print("没有 %s，跳过" % pj)
        return 0
    doc = json.loads(pj.read_text(encoding="utf-8"))
    pics = [p for p in doc.get("pictures") or []
            if isinstance(p, dict) and p.get("image") and p.get("source_image")
            and p.get("bbox_native") and p.get("figure", True)]
    # PPT 图不做美化：剔正文/重描/矢量化都会改动电子画面；优先采信 ④b 视觉判别出的 figure_source。
    def _is_ppt_pic(p: dict) -> bool:
        src = str(p.get("figure_source") or "").strip().lower()
        if src == "ppt":
            return True
        if src == "hand_drawn":
            return False
        if str(p.get("figure_mode") or "").startswith("ppt"):
            return True
        return p.get("board_mode") == "ppt"

    ppt = [p for p in pics if _is_ppt_pic(p)]
    pics = [p for p in pics if not _is_ppt_pic(p)]
    for pic in ppt:
        for k in ("image_vec", "image_vec_png", "bbox_beautified", "beautify"):
            pic.pop(k, None)
        if not str(pic.get("figure_mode") or "").startswith("ppt"):
            pic["figure_mode"] = "ppt-direct"
    if ppt:
        print("  ℹ️ 跳过 %d 张 PPT 图（原图直接贴，不美化/不矢量化）" % len(ppt))
    if not pics:
        pj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print("pictures.json 里没有需要美化的图，跳过")
        return 0
    det: dict[str, list] = {}
    if args.textdet:
        boards = [v / p["source_image"] for p in pics]
        det = detect_text(boards, v / "pictures" / "textdet.json")
    for pic in pics:
        for k in ("image_vec", "image_vec_png", "bbox_beautified", "beautify"):
            pic.pop(k, None)
        polys = det.get(str(v / pic["source_image"])) if det else None
        try:
            pic.update(beautify_one(v, pic, polys, args.ink))
        except Exception as exc:                        # noqa: BLE001
            pic["beautify"] = {"error": "美化异常：%s" % exc}
        a = pic["beautify"]
        print("  %s  剔正文笔画 %s  路径 %s%s" % (
            Path(pic["image"]).stem, a.get("strokes_dropped", "—"), a.get("paths", "—"),
            ("  ⚠️ " + a["error"]) if a.get("error") else ""))
    pj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("④c 美化 %d 张：矢量图 %d 张" % (len(pics), sum(bool(p.get("image_vec")) for p in pics)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

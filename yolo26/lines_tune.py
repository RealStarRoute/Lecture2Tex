"""
lines_tune.py —— 调整 lines/ 里的文本框照片，使其更容易被 OCR 识别（**不使用 mask**）

思路：板书照片是"深色板面 + 亮色粉笔"，而 OCR 通常期望"浅底深字"，所以要做三件事：
    1) 估出板面背景做**除法归一化** → 压掉光照不均、板面纹理、以及 m3_lines 留下的纯黑无效区
    2) 把"笔画强度"提出来，再**反色成白底黑字**
    3) 局部对比度 + 去噪 + 锐化 + 收紧边距 + 统一字高

全程只依赖图像本身：不用 `_mask.png`，纯黑边界靠"近零像素不参与背景估计 + 之后填成背景值"来消化。

用法：
    python lines_tune.py                                  # 处理 m3_lines/lines → m3_lines/lines_tuned
    python lines_tune.py --indir m3_lines/lines --outdir m3_lines/lines_tuned
    python lines_tune.py --mode gray        # 只出灰度版；both=灰度+二值（默认）
    python lines_tune.py --bin-c 45         # 二值版太黑就调大 C（>45 会吃掉淡笔画）
    python lines_tune.py --preview 8        # 另出一张 8 组的前后对比图

产出：
    <outdir>/line_0001.png …        灰度版（白底黑字，便于识别）
    <outdir>/bin/line_0001.png …    二值版（--mode both 时）
    <outdir>/contact_sheet.png      前后对比（--preview > 0）
    <outdir>/tune_report.txt        每张的极性、对比度变化、尺寸
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# 核心：单张文本框的增强
# --------------------------------------------------------------------------- #
def order_quad(pts) -> np.ndarray:
    """四点排成 左上/右上/右下/左下。"""
    q = np.asarray(pts, np.float32).reshape(-1, 2)
    if q.shape[0] != 4:
        x1, y1 = q[:, 0].min(), q[:, 1].min()
        x2, y2 = q[:, 0].max(), q[:, 1].max()
        q = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    sm = q.sum(axis=1)
    df = np.diff(q, axis=1).ravel()
    return np.array([q[np.argmin(sm)], q[np.argmin(df)], q[np.argmax(sm)], q[np.argmax(df)]], np.float32)


def warp_poly(img: np.ndarray, poly, upscale: float = 1.0):
    """把四边形区域透视变换成正矩形（真正的"摆正"：倾斜 + 透视一起解决）。

    与"先正矩形裁切、再估角度旋转"的区别：
      - 后者只能修旋转，修不了梯形失真，而且会把框外的板框边缘一起裁进来（那圈暗边）
      - 这里直接按四边形取样，框外的东西根本不进画面
    """
    q = order_quad(poly)
    tl, tr, br, bl = q
    W = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    H = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    W, H = max(8, int(round(W * upscale))), max(8, int(round(H * upscale)))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE), (W, H)


def load_poly_map(lines_json: Path) -> dict:
    """从 lines.json 建 "文件名 → (板号, 四边形)" 映射。"""
    if not lines_json.exists():
        return {}
    try:
        data = json.loads(lines_json.read_text(encoding="utf-8"))
    except Exception as e:                                       # noqa: BLE001
        # 别静默吞异常：之前就是这里把 NameError 咽掉，导致"0 个四边形"查不出原因
        print(f"  [警告] 读取 {lines_json} 失败：{type(e).__name__}: {e}")
        return {}
    out = {}
    for r in data if isinstance(data, list) else []:
        crop = Path(str(r.get("crop", ""))).name
        poly = r.get("poly")
        if crop and poly:
            out[crop] = (int(r.get("board", 1)), poly)
    return out


def _stroke_score(gray: np.ndarray, valid: np.ndarray, kernel, polarity: str,
                  gain: float, floor: float, ceil: float):
    """按给定极性提一遍笔画，返回 (评分, ink)。

    评分依据"结果像不像文字"：
      - 前景占比要落在合理区间（0.5%~40%）—— 太少是没提出字，太多是抓到了背景
      - 笔画要**细**：用距离变换衡量笔画半宽，越细越像文字
        （板面阴影、暗纹理这类是粗块，半宽大 → 分数低）
    """
    gray_f = gray.astype(np.float32)
    bg = (cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel) if polarity == "light"
          else cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)).astype(np.float32)
    bg = cv2.GaussianBlur(bg, (0, 0), max(3.0, kernel.shape[0] / 2.0))
    bg = np.maximum(bg, 1.0)
    g_f = np.where(valid, gray_f, bg)
    norm = np.clip(g_f / bg, 0.0, 2.0)
    dev = (norm - 1.0) if polarity == "light" else (1.0 - norm)
    dev = np.clip(dev - floor, 0.0, None)
    ink = np.clip(dev / max(1e-6, ceil - floor) * gain, 0.0, 1.0)

    m = ink > 0.5
    frac = float(m.mean())
    if frac < 0.005 or frac > 0.40 or m.sum() < 30:
        return -1.0, ink
    dist = cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)
    half_width = float(np.percentile(dist[m], 95))          # 笔画半宽（像素）
    score = frac / (half_width + 0.5)                        # 细且占比合理 → 分高
    return float(score), ink


def estimate_polarity(gray: np.ndarray, valid: np.ndarray,
                      gain: float = 1.0, floor: float = 0.05, ceil: float = 0.40,
                      ksize: int | None = None) -> str:
    """判断亮字暗底 / 暗字亮底：**两种极性都试一遍，挑提取结果更像文字的**。

    为什么不再用"百分位尾长"这类灰度分布判据：
    实测 line_0047 这种框里粉笔很淡（上尾短），而板面有暗纹理（下尾长），
    尾长判据会把背景纹理误认成暗色文字 → 极性判反 → 真正的字一个都提不出来。
    """
    if ksize is None:
        ksize = max(15, (min(gray.shape) // 5) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    s_light, _ = _stroke_score(gray, valid, kernel, "light", gain, floor, ceil)
    s_dark, _ = _stroke_score(gray, valid, kernel, "dark", gain, floor, ceil)
    return "light" if s_light >= s_dark else "dark"


def estimate_skew(binimg: np.ndarray, max_angle: float,
                  coarse: float = 0.5, fine: float = 0.1) -> float:
    """估计**单行文字**的倾斜角（度）。白底黑字输入，文字像素=1。

    判据：让文字的**纵向跨度最小**（一行字摆平时，所有笔画都挤在很小的 y 范围内）。

    【关键】用**解析坐标变换**打分，不要在固定画布里旋转再统计：
    固定画布下角度一大，部分文字被转出画布，剩下的墨迹纵向跨度自然变小，
    分数会一路"变好"，于是角度必然顶到搜索边界（实测 line_0002 被转成 -10°，反而更歪）。

    旋转后坐标：y' = sin(θ)·x + cos(θ)·y（相对中心；中心偏移不影响跨度）
    """
    ys, xs = np.nonzero(binimg)
    if ys.size < 30:
        return 0.0
    x = xs.astype(np.float64) - binimg.shape[1] / 2.0
    y = ys.astype(np.float64) - binimg.shape[0] / 2.0

    def spread(angle_deg: float) -> float:
        t = np.deg2rad(angle_deg)
        yp = np.sin(t) * x + np.cos(t) * y
        return float(np.percentile(yp, 95) - np.percentile(yp, 5))

    best_a, best_s = 0.0, spread(0.0)
    a = -max_angle
    while a <= max_angle + 1e-9:                      # 粗搜
        sc = spread(a)
        if sc < best_s:
            best_s, best_a = sc, a
        a += coarse
    a = best_a - coarse                                # 细搜
    while a <= best_a + coarse + 1e-9:
        sc = spread(a)
        if sc < best_s:
            best_s, best_a = sc, a
        a += fine
    return float(np.clip(best_a, -max_angle, max_angle))


def rotate_expand(img: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    """按角度旋转并扩边（避免四角被裁掉）。"""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW, nH = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nW / 2.0 - w / 2.0
    M[1, 2] += nH / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def tune_one(bgr: np.ndarray, args) -> tuple[np.ndarray, np.ndarray, dict]:
    """返回 (灰度增强图, 二值图, 统计信息)。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # ---- 0) 标出无效区：m3_lines 把多边形外置成纯黑，这些像素不能参与背景估计 ----
    lo = float(np.percentile(gray, 2))
    valid = gray > max(6.0, lo + 2.0)

    # ---- 1) 背景估计 + 除法归一化 ----
    k = max(15, (min(gray.shape) // 5) | 1)          # 核要比笔画粗、比板面小
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    # 背景估计的算子不能搞反：
    #   亮字（粉笔）→ 用**开运算**：抹掉比核细的亮结构，留下暗板面
    #   暗字（幻灯片）→ 用**闭运算**：抹掉比核细的暗结构，留下亮底
    # 之前写成"亮字用闭运算"，而闭运算取局部最大值 → 直接把粉笔当成了背景，
    # 结果 dev 恒为 0、输出全白（实测对比度 0.0）。
    s_light, s_dark = 0.0, 0.0     # 双极性评分，供报告使用（要先于下面的分支初始化）
    if args.polarity == "auto":
        kernel_try = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        s_light, _ = _stroke_score(gray, valid, kernel_try, "light", args.gain, args.floor, args.ceil)
        s_dark, _ = _stroke_score(gray, valid, kernel_try, "dark", args.gain, args.floor, args.ceil)
        polarity = "light" if s_light >= s_dark else "dark"
    else:
        polarity = args.polarity
    bg = (cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel) if polarity == "light"
          else cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)).astype(np.float32)
    # 形态学算子取的是局部极值，偏低且不平滑；再重模糊一次得到平滑背景场，
    # 否则残余波动会在反色后变成一片灰底（实测 line_0002/0004 就是这样）。
    bg = cv2.GaussianBlur(bg, (0, 0), max(3.0, k / 2.0))
    bg = np.maximum(bg, 1.0)

    # 无效区填成背景值，避免后面被当成"极暗文字"或"极亮背景"
    g_f = np.where(valid, gray.astype(np.float32), bg)

    norm = np.clip(g_f / bg, 0.0, 2.0)               # 板面≈1.0，笔画偏离 1.0
    dev = (norm - 1.0) if polarity == "light" else (1.0 - norm)
    # 噪声地板：先把背景残留的小波动扣掉，再把笔画拉伸到 0..1，
    # 这样背景才会干净地变成纯白，而不是带灰斑。
    dev = np.clip(dev - args.floor, 0.0, None)
    ink = np.clip(dev / max(1e-6, args.ceil - args.floor) * args.gain, 0.0, 1.0)

    # ---- 2) 转成白底黑字 ----
    out = (255.0 * (1.0 - ink)).astype(np.uint8)
    # 无效区（m3_lines 置黑的区域、板外纯黑角）直接置白，否则会留一圈暗边，
    # 那圈暗边还会让后面的"收紧"失效（每行每列都有暗像素 → 裁不动）。
    out[~valid] = 255

    # ---- 2b) 白点归一化：把背景（占多数像素）拉到接近纯白 ----
    if args.white_percentile > 0:
        wp = float(np.percentile(out, args.white_percentile))
        if wp > 1.0:
            out = np.clip(out.astype(np.float32) * (250.0 / wp), 0, 255).astype(np.uint8)

    # ---- 2c) 摆正：估计文字行倾角并旋转（纯图像法，不依赖元数据）----
    # 只有"像一行的框"才做摆正：接近方块的小框（单字/碎片）摆正没有意义，
    # 反而会被判据乱转（实测 4 张 1.18~2.06 的方框都顶到了角度上限）。
    hh, ww = out.shape[:2]
    aspect = ww / max(1.0, float(hh))
    if args.deskew and aspect >= args.min_aspect_deskew:
        tmask = (out < 128).astype(np.uint8)          # 白底黑字 → 文字=1
        if tmask.sum() > 50:
            ang = estimate_skew(tmask, args.max_skew)
            if abs(ang) >= args.min_skew:
                out = rotate_expand(out, ang, border=255)
                info_skew = round(ang, 2)
            else:
                info_skew = 0.0
        else:
            info_skew = 0.0
    else:
        info_skew = 0.0

    # ---- 3) 局部对比度 ----
    if args.clahe > 0:
        out = cv2.createCLAHE(clipLimit=args.clahe, tileGridSize=(8, 8)).apply(out)

    # ---- 4) 去噪（保边）后锐化 ----
    if args.denoise > 0:
        out = cv2.bilateralFilter(out, 5, args.denoise, args.denoise)
    if args.sharpen > 0:
        out = cv2.addWeighted(out, 1 + args.sharpen,
                              cv2.GaussianBlur(out, (0, 0), 1.0), -args.sharpen, 0)

    # ---- 5) 收紧到内容范围（摆正后可能带入白边，这里再收一次），再补白边 ----
    # 用**投影法**而不是"任意一个深色像素"的包围盒：
    # CLAHE 之后背景会残留暗斑，用 min/max 会把整张图都框进来（等于没裁）。
    # 这里要求某一行/列至少有 2% 的深色像素才算"有内容"。
    thr = max(10, int(255 * args.trim_thresh))
    dark = (out < thr).astype(np.uint8)
    if dark.sum() > 20:
        rows = dark.sum(axis=1)
        cols = dark.sum(axis=0)
        ry = np.where(rows >= max(2, int(0.02 * dark.shape[1])))[0]
        rx = np.where(cols >= max(2, int(0.02 * dark.shape[0])))[0]
        if len(ry) and len(rx):
            out = out[ry[0]:ry[-1] + 1, rx[0]:rx[-1] + 1]
    if args.pad > 0:
        out = cv2.copyMakeBorder(out, args.pad, args.pad, args.pad, args.pad,
                                 cv2.BORDER_CONSTANT, value=255)

    # ---- 6) 统一字高（便于 OCR；只在需要放大时放大，并设上限）----
    h0, w0 = out.shape
    info = dict(polarity=polarity, in_size=(bgr.shape[1], bgr.shape[0]),
                trimmed=(w0, h0), scaled=1.0)
    if args.target_height > 0 and h0 > 0:
        s = args.target_height / float(h0)
        s = min(s, args.max_upscale)                 # 不放太大，放大不产生新信息
        s = max(s, 1.0) if args.only_upscale else s
        if abs(s - 1.0) > 0.01:
            out = cv2.resize(out, (max(1, int(round(w0 * s))), max(1, int(round(h0 * s)))),
                             interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
            info["scaled"] = round(float(s), 3)

    # ---- 7) 对比度统计（用于报告）----
    info["skew"] = info_skew
    info["stroke_score"] = (round(s_light, 2), round(s_dark, 2))
    info["in_contrast"] = round(float(gray[valid].std()) if valid.sum() > 10 else 0.0, 1)
    info["out_contrast"] = round(float(out.std()), 1)
    info["out_size"] = (out.shape[1], out.shape[0])

    # ---- 8) 二值版（可选的第二个候选）----
    # C 是"比局部均值严格多少"：T = 局部均值 - C。C 太小（如 10）会把笔画边缘的
    # 抗锯齿晕圈一起判成墨 → 字发胖发黑；C=30 左右笔画粗细最接近灰度版，
    # C>45 开始吃掉淡粉笔笔画（实测 line_0005/0006 这类淡字会断）。
    binimg = np.zeros_like(out)
    if args.mode in ("bin", "both"):
        blk = max(15, (min(out.shape) // 3) | 1)
        binimg = cv2.adaptiveThreshold(out, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, blk, args.bin_c)
        binimg = cv2.morphologyEx(binimg, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return out, binimg, info


# --------------------------------------------------------------------------- #
# 前后对比图
# --------------------------------------------------------------------------- #
def make_contact_sheet(pairs: list[tuple[str, np.ndarray, np.ndarray]], path: Path, max_w: int = 1400):
    rows = []
    for name, before, after in pairs:
        h = max(before.shape[0], after.shape[0], 40)
        def fit(im):
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            s = h / im.shape[0]
            w = max(1, int(im.shape[1] * s))
            im = cv2.resize(im, (min(w, max_w // 2), h), interpolation=cv2.INTER_AREA)
            return im
        b, a = fit(before), fit(after)
        bar = np.full((h, 6, 3), (0, 0, 255), np.uint8)
        row = np.hstack([b, bar, a])
        # 行宽统一到 max_w：宽了裁掉，窄了补边（否则 vstack 会因宽度不一致失败）
        if row.shape[1] > max_w:
            row = row[:, :max_w]
        elif row.shape[1] < max_w:
            row = cv2.copyMakeBorder(row, 0, 0, 0, max_w - row.shape[1],
                                     cv2.BORDER_CONSTANT, value=(30, 30, 30))
        cv2.putText(row, name, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(row)
        rows.append(np.full((6, row.shape[1], 3), (30, 30, 30), np.uint8))
    if rows:
        cv2.imwrite(str(path), np.vstack(rows))


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description="把 lines/ 里的文本框调成更易识别的样子（不使用 mask）")
    ap.add_argument("--indir", default="m3_lines/lines")
    ap.add_argument("--outdir", default="m3_lines/lines_tuned")
    ap.add_argument("--mode", default="both", choices=["gray", "bin", "both"],
                    help="输出哪几种：gray=灰度白底黑字；bin=二值；both=都出")
    ap.add_argument("--polarity", default="auto", choices=["auto", "light", "dark"],
                    help="light=亮字暗底(粉笔)；dark=暗字亮底")
    ap.add_argument("--gain", type=float, default=1.0, help="笔画强度增益（越大对比越强）")
    ap.add_argument("--floor", type=float, default=0.05, help="噪声地板：扣掉背景残留波动")
    ap.add_argument("--ceil", type=float, default=0.40, help="饱和度上限：dev 达到该值即判为满笔画")
    ap.add_argument("--white-percentile", type=float, default=70.0,
                    help="白点归一化的分位（背景占多数像素）；0=关闭")
    ap.add_argument("--clahe", type=float, default=1.0, help="CLAHE 强度，0=不做")
    ap.add_argument("--deskew", dest="deskew", action="store_true", default=True,
                    help="摆正：估计文字行倾角并旋转（默认开）")
    ap.add_argument("--no-deskew", dest="deskew", action="store_false", help="不做摆正")
    ap.add_argument("--max-skew", type=float, default=8.0, help="倾角搜索上限（度）")
    ap.add_argument("--min-skew", type=float, default=0.3, help="小于该角度就不转（度）")
    ap.add_argument("--min-aspect-deskew", type=float, default=2.5,
                    help="宽高比低于该值就不做摆正（单字/碎片框摆正无意义）")
    ap.add_argument("--denoise", type=float, default=12.0, help="双边滤波 sigmaColor，0=不去噪")
    ap.add_argument("--sharpen", type=float, default=0.6, help="USM 强度，0=不锐化")
    ap.add_argument("--trim-thresh", type=float, default=0.5, help="收紧边距的阈值（占 255 比例）")
    ap.add_argument("--pad", type=int, default=12, help="四周补白边像素")
    ap.add_argument("--target-height", type=int, default=96, help="统一到该高度；0=不缩放")
    ap.add_argument("--max-upscale", type=float, default=3.0, help="放大的倍数上限")
    ap.add_argument("--only-upscale", action="store_true", help="只放大不缩小")
    ap.add_argument("--bin-c", type=int, default=30,
                    help="自适应二值化的 C 值；阈值 T=局部均值-C，C 越大字越细越白（太黑就调大，10 会发胖，>45 会吃掉淡笔画）")
    ap.add_argument("--preview", type=int, default=8, help="前后对比图里放几组（0=不出）")
    ap.add_argument("--poly", dest="poly", action="store_true", default=True,
                    help="用 lines.json 的四点多边形做透视矫正（默认开，需 m3_out/ 板图）")
    ap.add_argument("--no-poly", dest="poly", action="store_false", help="退回正矩形裁图")
    ap.add_argument("--lines-json", default="m3_lines/lines.json", help="m3_lines 的行表")
    ap.add_argument("--board-dir", default="m3_out", help="m3_boards 的板图目录")
    ap.add_argument("--poly-upscale", type=float, default=1.0, help="透视矫正时的额外放大")
    args = ap.parse_args()

    indir, outdir = Path(args.indir), Path(args.outdir)
    if not indir.exists():
        print(f"[错误] 找不到输入目录 {indir}")
        return 2
    poly_map = load_poly_map(Path(args.lines_json)) if args.poly else {}
    board_dir = Path(args.board_dir)
    board_cache: dict[int, np.ndarray] = {}
    n_poly = 0
    if args.poly:
        print(f"[透视矫正] lines.json 提供 {len(poly_map)} 个四边形；板图目录 {board_dir}")
        if not poly_map:
            print("  [警告] 没读到四边形，退回正矩形裁图模式")
    files = sorted(p for p in indir.glob("*.png") if not p.stem.endswith("_mask"))
    if not files:
        print(f"[错误] {indir} 里没有可处理的图片（已排除 *_mask.png）")
        return 2
    outdir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("bin", "both"):
        (outdir / "bin").mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"输入 {indir}  共 {len(files)} 张（不使用 mask）")
    print(f"输出 {outdir}  模式={args.mode}  gain={args.gain} clahe={args.clahe} "
          f"sharpen={args.sharpen} 目标高={args.target_height} bin_c={args.bin_c}")
    print("=" * 70)

    rep = [f"输入 {indir}  共 {len(files)} 张", f"模式 {args.mode}", ""]
    previews = []
    n_light = n_dark = 0
    for p in files:
        src_img, src_note = None, ""
        hit = poly_map.get(p.name)
        if hit is not None:
            bi, poly = hit
            if bi not in board_cache:
                bp = board_dir / f"board_{bi:02d}_clean.png"
                board_cache[bi] = cv2.imread(str(bp)) if bp.exists() else None
            board_img = board_cache.get(bi)
            if board_img is not None:
                src_img, wh = warp_poly(board_img, poly, args.poly_upscale)
                src_note = f"透视矫正(板{bi} {wh[0]}x{wh[1]})"
                n_poly += 1
        if src_img is None:
            src_img = cv2.imread(str(p))
            src_note = "正矩形裁图"
        if src_img is None:
            print(f"  [跳过] 读不到 {p.name}")
            continue
        bgr = src_img
        gray, binimg, info = tune_one(bgr, args)
        info["src"] = src_note
        cv2.imwrite(str(outdir / p.name), gray)
        if args.mode in ("bin", "both"):
            cv2.imwrite(str(outdir / "bin" / p.name), binimg)
        if info["polarity"] == "light":
            n_light += 1
        else:
            n_dark += 1
        rep.append(f"{p.name}  [{info.get('src', '')}]  极性={info['polarity']}  "
                   f"摆正={info.get('skew', 0.0)}°  "
                   f"输入 {info['in_size'][0]}x{info['in_size'][1]} → 收紧 {info['trimmed'][0]}x{info['trimmed'][1]}"
                   f" → 输出 {info['out_size'][0]}x{info['out_size'][1]} (x{info['scaled']})  "
                   f"对比度 {info['in_contrast']} → {info['out_contrast']}  "
                   f"笔画分(亮/暗)={info['stroke_score']}")
        if args.preview > 0 and len(previews) < args.preview:
            previews.append((p.stem, bgr, gray))
    if previews:
        make_contact_sheet(previews, outdir / "contact_sheet.png")
        print(f"\n前后对比图: {outdir / 'contact_sheet.png'}（左=原图，右=调后）")

    rep.insert(2, f"取样方式: 透视矫正 {n_poly} 张，正矩形裁图 {len(files) - n_poly} 张")
    rep.insert(3, f"极性统计: 亮字暗底 {n_light} 张，暗字亮底 {n_dark} 张")
    rep.insert(4, "（极性判据=双极性比笔画：分别按两种极性提取，取笔画更细、占比更合理的那个）")
    (outdir / "tune_report.txt").write_text("\n".join(rep), encoding="utf-8")

    print(f"\n处理完成：{len(files)} 张")
    print(f"  灰度版 {outdir}/*.png")
    if args.mode in ("bin", "both"):
        print(f"  二值版 {outdir}/bin/*.png")
    print(f"  报告   {outdir / 'tune_report.txt'}")
    print("\n建议：先看 contact_sheet.png 判断极性/对比度是否合适；")
    print("      若字太糊就加大 --sharpen，若噪点多就加大 --denoise，若字太小就加大 --target-height。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

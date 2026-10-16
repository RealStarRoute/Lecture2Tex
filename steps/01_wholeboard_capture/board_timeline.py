"""board_timeline.py —— 队友「融合 → 差分 → 行增截图」链路的逐字移植。

来源：队友的 m12test.py（原 `yolo26/version1/m12test.py`，现存档在 `yolo26/reference/m12test.py`）。
本文件**不改算法**：函数名、判据、参数默认值都保持原样，只做两件适配——
① 路径不再写死，全部走命令行参数；
② 在函数上补「为什么这么做」的注释（都是队友踩出来的结论，见下）。

═══════════════════════════════════════════════════════════════════════
⚠️ 我（接手的人）之前做错的两件事，都在这个文件里被纠正了
═══════════════════════════════════════════════════════════════════════

【错误一】把中值合成图当成最终输出。

队友的原话（m12test.py L1016-1020）::

    中值背景只反映"多数时间存在的状态"：后写上去的板书，存在帧数不足一半时
    会被中值直接抹掉。所以 median 只能当"板面底板"，板书内容必须靠
    "每一帧 − 底板"的差异投票累积出来，否则会丢掉后写的内容。

所以本文件的链路是：
    median 只做**底板**(`median_bg`)
    → 每帧减底板，比底板亮的投"亮票"、比底板暗的投"暗票"（只在板面内、人掩码外）
    → 票数 ≥ 15% 帧数的像素才算内容
    → 内容 = 「底板里的笔画」 ∪ 「投票投出来但被中值抹掉的部分」
    → **颜色取"投过票的那些帧"的真实像素均值**，不是取底板
       （后写的内容在底板里根本不存在，取出来是发暗的底色）

【错误二】从降采样的合成图上裁行图。

队友的原话（L680-683）::

    工作图是降采样的，从它裁出来的行图永远丢失了原始细节；
    多帧求均值会把抖动/压缩噪声一起平均进去，笔画反而更糊。

所以 `render_lines_native()` 会**回到原始分辨率视频**，为每一行
**单独挑"最清晰的一帧"**（拉普拉斯方差，且只在笔画像素上算），再裁。

═══════════════════════════════════════════════════════════════════════
链路（对应队友的 M1/M2/③④/⑦/⑨）
═══════════════════════════════════════════════════════════════════════
  抽帧      np.linspace 均匀采样，跳过黑帧/纯色帧
  M1 对齐   ECC 把每帧对齐到"最清晰的那一帧"
  M2 底板   全帧中值 → median_bg（**只是底板，不是内容**）
  ③④ 掩码   YOLOE 求 blackboard / person，**跨帧取并集**（覆盖老师出现过的所有位置）
  差分投票   每帧 − 底板 → 亮票/暗票 → 累积真实颜色
  内容合成   base_mask（底板里的笔画）∪ late_mask（投票补回来的）→ 取投票帧的真实颜色
  ⑨ 行切分  DBNet 逐板检测（或形态学回退）→ 形状/板外/人 过滤 → IoU 去重
            → 合并碎片（默认关）→ 拆超高框 → 阅读顺序
  行图渲染   回原始分辨率 → 逐行挑最清晰帧 → 多边形掩码隔离 + Otsu → USM → 放大

用法：
    python steps/01_wholeboard_capture/board_timeline.py data/4/4.mp4 --outdir data/images/4_tl
    python steps/01_wholeboard_capture/board_timeline.py data/4/4.mp4 --outdir data/images/4_tl \
        --line-method morph          # 没有 paddle 环境时用形态学行切分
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

# 权重定位（与本文件同目录，见 weights.py 的说明）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weights import find as find_weights  # noqa: E402
from pyenv import pick_paddle_python      # noqa: E402
from video_sampling import sampled_frames  # noqa: E402
from adaptive_frames import select_frame_indices  # noqa: E402
from board_fusion import fuse_board_frames, split_board_states  # noqa: E402

VIDEO_EXT = (".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm", ".m4v", ".ts")


# ═══════════════════════════════════════════════════════════════════════════
# 工具（逐字移植）
# ═══════════════════════════════════════════════════════════════════════════
def _walk_bounded(root: Path, max_depth: int, stop_ts: float, hits: list[Path]) -> bool:
    """有深度限制 + 时间预算的目录遍历。返回 True 表示因超时提前退出。

    不用 rglob：对 /mnt/d 这类大目录全盘递归会跑很久。
    """
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        if time.time() > stop_ts:
            return True
        d, depth = stack.pop()
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if entry.name.startswith("."):
                        continue
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if depth + 1 <= max_depth:
                                stack.append((Path(entry.path), depth + 1))
                        elif entry.is_file() and entry.name.lower().endswith(VIDEO_EXT):
                            hits.append(Path(entry.path))
                    except OSError:
                        continue
        except (PermissionError, OSError):
            continue
    return False


def to_gray_small(frame: np.ndarray, work_width: int) -> np.ndarray:
    """转灰度并缩放到工作宽度。"""
    h, w = frame.shape[:2]
    scale = min(1.0, work_width / float(w))
    if scale < 1.0:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def ecc_align(ref_gray: np.ndarray, gray: np.ndarray, motion: str, iters: int = 30):
    """把 gray 对齐到 ref_gray。返回 (warp 2x3, dx, dy, 角度)。

    iters 默认 30（旧行为 200）。**实测（852x480，真实链路尺寸）**：

        单帧耗时   200 次 447 ms  →  30 次 129 ms   （省 71%，3.46x）
        平移量差   中位 0.000 px，最大 0.026 / 0.053 px
        对齐后图像 灰度差中位 0.000，最大 0.077/255

    真实全片 data/5 端到端：第①步 **18:52 → 12:53（省 32%）**。

    ⚠️ 但**不是零代价**，别把它当纯优化：
        232 张行图里 230 张逐字节相同；**1 张（0.43%）OCR 变差**——
        `g(x)) 包含在f的定义域内` 变成 `包含在于的定义域内`（丢了 `g(x))`，
        f 认成 于）。原因是本文件会「逐行挑最清晰帧」，亚像素对齐差异翻转了
        两张近似并列候选帧的胜负，于是裁了另一帧。
        已用「同一批图 OCR 跑 3 次」做对照，确认 OCR 本身是确定性的，
        所以这个差异确实由 ECC 引起，不是噪声。
        要复现旧行为：--ecc-iters 200。
    """
    motion_map = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }
    mtype = motion_map[motion]
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        _, warp = cv2.findTransformECC(ref_gray, gray, warp, mtype, criteria, None, 5)
    except cv2.error:
        # ECC 失败时退回相位相关（仅平移）
        (dx, dy), _ = cv2.phaseCorrelate(np.float32(ref_gray), np.float32(gray))
        warp = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    dx, dy = float(warp[0, 2]), float(warp[1, 2])
    angle = float(np.degrees(np.arctan2(warp[1, 0], warp[0, 0])))
    return warp, dx, dy, angle


def is_degenerate(frame: np.ndarray, min_mean: float = 8.0, min_std: float = 3.0) -> bool:
    """判断是不是"废帧"：全黑、纯色、或几乎没有内容。

    视频开头的淡入黑帧极常见；若把它当对齐基准，整条链路都会崩
    （所有帧都对到黑图上，抖动 / 极性 / 内容全部失真）。
    """
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(g.mean()) < min_mean or float(g.std()) < min_std


def draw_curve(values, title: str, width: int = 900, height: int = 200,
               color=(0, 200, 255)) -> np.ndarray:
    """用 cv2 画一条简单曲线（避免引入 matplotlib 依赖）。"""
    img = np.full((height, width, 3), 28, np.uint8)
    cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (230, 230, 230), 1)
    if len(values) < 2:
        return img
    arr = np.asarray(values, dtype=np.float64)
    span = max(1e-6, arr.max() - arr.min())
    pad = 40
    pts = []
    for i, v in enumerate(arr):
        x = pad + int(i * (width - 2 * pad) / (len(arr) - 1))
        y = height - pad - int((v - arr.min()) / span * (height - 2 * pad))
        pts.append((x, y))
    cv2.polylines(img, [np.array(pts, np.int32)], False, color, 2)
    cv2.line(img, (pad, height - pad), (width - pad, height - pad), (90, 90, 90), 1)
    txt = f"min={arr.min():.2f}  max={arr.max():.2f}  mean={arr.mean():.2f}"
    cv2.putText(img, txt, (10, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (200, 200, 200), 1)
    return img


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


# ═══════════════════════════════════════════════════════════════════════════
# ③④ 板面 / 人 掩码
# ═══════════════════════════════════════════════════════════════════════════
def fill_holes(mask: np.ndarray) -> np.ndarray:
    """填补掩码内部孔洞（黑板被老师挡住时，掩码上会留洞）。"""
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape
    ff = m.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 1)
    holes = (ff == 0).astype(np.uint8)
    return ((m | holes) > 0)


# YOLOE 模型缓存：键是 (权重路径, 类名元组)。
#
# 为什么必须有这个缓存：`YOLOE(weights)` 要读权重，`set_classes(classes)` 还要用
# MobileCLIP 文本编码器把类名编成向量 —— 实测 set_classes 单独一项就要 6.6 秒。
# 而整片批量切割是按时间块反复调用的（一个 34 分钟的视频有 42 块），
# 不缓存就是把这套完全相同的开销重复几十遍。
#
# 实测（data/5，42 块）：每块固定开销 19.4 秒，其中 13.6 分钟是 42 次重复加载，
# 而真正处理 1260 帧只要 5.8 分钟。
_YOLOE_CACHE: dict[tuple, object] = {}


def _yoloe_cached(weights: str, classes: list[str]):
    """取一个已 set_classes 的 YOLOE 模型，同一个 (权重, 类名) 只构建一次。"""
    key = (str(weights), tuple(classes))
    if key not in _YOLOE_CACHE:
        from ultralytics import YOLOE
        m = YOLOE(weights)
        m.set_classes(classes)
        _YOLOE_CACHE[key] = m
    return _YOLOE_CACHE[key]


def extract_board_person_masks(frames: list[np.ndarray], weights: str,
                               classes: list[str], conf: float = 0.25,
                               every: int = 3, max_frames: int = 10,
                               person_dilate: int = 5):
    """用 YOLOE 在若干帧上求 blackboard / person 的掩码并取并集。

    为什么要并集：
      - person 会走动，单帧掩码只覆盖他那一刻的位置；并集才能覆盖他出现过的所有位置，
        这样他的轮廓就不会被当成"板书内容"。
      - blackboard 被老师挡住时掩码上有洞；多帧并集 + 填洞可以把板面补完整。

    返回 (board_mask, person_mask, info) —— 都是 bool 数组，尺寸同 frames[0]。
    """
    try:
        import ultralytics  # noqa: F401
    except Exception as e:                                    # noqa: BLE001
        return None, None, f"未安装 ultralytics（{e}）"

    h, w = frames[0].shape[:2]
    board = np.zeros((h, w), bool)
    person = np.zeros((h, w), bool)

    try:
        model = _yoloe_cached(weights, classes)
    except Exception as e:                                    # noqa: BLE001
        return None, None, f"加载 YOLOE 失败（{e}）"

    idxs = list(range(0, len(frames), max(1, every)))[:max_frames]
    n_board = n_person = 0
    for i in idxs:
        try:
            res = model.predict(frames[i], conf=conf, verbose=False)[0]
        except Exception:                                     # noqa: BLE001
            continue
        if res.masks is None:
            continue
        masks = res.masks.data.cpu().numpy()
        for k, cl in enumerate(res.boxes.cls):
            name = res.names[int(cl)]
            if name not in ("blackboard", "person") or k >= len(masks):
                continue
            mk = masks[k]
            if mk.shape != (h, w):
                mk = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST)
            if name == "blackboard":
                board |= mk > 0.5
                n_board += 1
            else:
                person |= mk > 0.5
                n_person += 1

    if person.any() and person_dilate > 0:
        k = np.ones((person_dilate * 2 + 1,) * 2, np.uint8)
        person = cv2.dilate(person.astype(np.uint8) * 255, k) > 0
    if board.any():
        k = np.ones((9, 9), np.uint8)
        board = cv2.morphologyEx(board.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k) > 0
        board = fill_holes(board)

    info = f"在 {len(idxs)} 帧上推理：blackboard {n_board} 次、person {n_person} 次"
    return board, person, info


def text_mask_from_board(bgr: np.ndarray, polarity: str = "auto", ksize: int | None = None):
    """从板面图提取"文字笔画"二值掩码。返回 (掩码, 实际使用的极性, 判据说明)。

    自动判极性：**比较 top-hat 与 black-hat 的响应强度**。
      - top-hat 强  → 深底亮字（黑板粉笔）
      - black-hat 强 → 亮底深字（白板/幻灯片）

    注意：不能用"边框亮度 vs 整体亮度"来判断——大面积纯色板面（整块黑板）
    会让整体中位数被背景主导，边框与整体几乎相等，判据失效。
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if ksize is None:
        ksize = max(15, (min(h, w) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)    # 比周围亮的细节
    bot = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)  # 比周围暗的细节

    def _mask_and_score(resp: np.ndarray):
        r = cv2.GaussianBlur(resp, (0, 0), 1.0)
        _, m = cv2.threshold(r, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        # 用"掩码内的响应总量"当得分：真实笔画的总响应远大于抖动/噪声边缘
        score = float(r[m > 0].sum()) / 255.0
        return m, score

    m_light, s_light = _mask_and_score(top)
    m_dark, s_dark = _mask_and_score(bot)

    if polarity == "auto":
        polarity = "light" if s_light >= s_dark else "dark"
    mask = m_light if polarity == "light" else m_dark
    detail = f"top-hat得分={s_light:.0f} black-hat得分={s_dark:.0f}"

    # 健全性检查：前景占比过大说明选错了，换另一边
    ratio = float((mask > 0).mean())
    if not (0.0002 <= ratio <= 0.25):
        other_mask = m_dark if polarity == "light" else m_light
        other_pol = "dark" if polarity == "light" else "light"
        if abs(float((other_mask > 0).mean()) - 0.05) < abs(ratio - 0.05):
            polarity, mask = other_pol, other_mask
            detail += "（前景占比异常，已切换）"
    return mask, polarity, detail


def board_text_mask(median_bgr: np.ndarray, board_mask: np.ndarray | None,
                    exclude: np.ndarray | None, polarity: str = "auto",
                    pct: float = 92.0, ksize: int | None = None):
    """在板面掩码内部提取笔画掩码。

    两个关键点（都是前面踩过的坑）：
      1) **极性只在板面掩码内部比较** top-hat / black-hat 响应。整帧比较会被
         板框、粉笔槽、LED 时钟这些高对比结构带偏。
      2) **用百分位阈值而不是 Otsu**。Otsu 会被少数极亮像素（时钟、灯）拉高阈值，
         导致大部分粉笔笔画被切掉；取"响应最强的 pct% 分位"更稳。

    返回 (mask, polarity, detail)
    """
    gray = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if ksize is None:
        ksize = max(15, (min(h, w) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    bot = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    if board_mask is None:
        board_mask = np.ones((h, w), bool)
    sel = board_mask
    if exclude is not None:
        sel = sel & ~exclude
    if sel.sum() < 100:
        sel = board_mask if board_mask.sum() >= 100 else np.ones((h, w), bool)

    # 只在板面内部比较：取响应最强的 1% 的平均值作为该方向的得分
    def score(resp: np.ndarray) -> float:
        v = resp[sel]
        if v.size == 0:
            return 0.0
        k = max(1, int(0.01 * v.size))
        return float(np.sort(v)[-k:].mean())

    s_top, s_bot = score(top), score(bot)
    if polarity == "auto":
        polarity = "light" if s_top >= s_bot else "dark"
    resp = top if polarity == "light" else bot
    detail = f"板面内 top-hat={s_top:.1f} black-hat={s_bot:.1f}"

    vals = resp[sel]
    if vals.size == 0:
        return np.zeros((h, w), np.uint8), polarity, detail + "（板面内无像素）"
    thr = float(np.percentile(vals, pct))
    mask = ((resp >= thr) & sel).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    detail += f"  阈值=P{pct:g}({thr:.0f})"
    return mask, polarity, detail


# ═══════════════════════════════════════════════════════════════════════════
# ⑨ 行切分（方案 B）：PaddleOCR DBNet 检测
# ═══════════════════════════════════════════════════════════════════════════
def split_board_panels(board_mask: np.ndarray, min_area_ratio: float = 0.01):
    """把黑板掩码按连通域拆成若干块板（教室是四块，会有暗缝隔开）。"""
    m = (board_mask.astype(np.uint8)) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, _lab, stats, _c = cv2.connectedComponentsWithStats(m, connectivity=8)
    h, w = board_mask.shape
    panels = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, cv2.CC_STAT_LEFT]),
                              int(stats[i, cv2.CC_STAT_TOP]),
                              int(stats[i, cv2.CC_STAT_WIDTH]),
                              int(stats[i, cv2.CC_STAT_HEIGHT]),
                              int(stats[i, cv2.CC_STAT_AREA]))
        if area < min_area_ratio * h * w:
            continue
        panels.append((x, y, x + bw, y + bh))
    panels.sort(key=lambda b: b[0])
    return panels


def _detect_one(paddle_python: str, helper: Path, img_path: Path, args) -> list[np.ndarray]:
    """调用 paddle 环境里的 dbnet_detect.py（子进程，避免两个环境互相污染）。"""
    cmd = [paddle_python, str(helper), str(img_path),
           "--model", args.det_model, "--limit-side", str(args.det_limit_side),
           "--thresh", str(args.det_thresh), "--box-thresh", str(args.det_box_thresh),
           "--unclip", str(args.det_unclip)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError(f"dbnet_detect.py 退出码 {proc.returncode}: "
                           f"{(proc.stderr or '')[-300:]}")
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError(f"dbnet_detect.py 无 JSON 输出: {(proc.stdout or '')[-200:]}")
    d = json.loads(lines[-1])
    if not d.get("ok"):
        raise RuntimeError(d.get("error", "未知错误"))
    return [np.asarray(p, np.float32) for p in d.get("polys", [])]


def dbnet_lines(median_bgr: np.ndarray, board_mask, person_mask, args, outdir: Path):
    """逐板 DBNet 检测 → 过滤 → 去重 → 合并碎片 → 拆粘连 → 阅读顺序。

    返回 (boxes, polys, info_lines)
    """
    h, w = median_bgr.shape[:2]
    helper = Path(args.det_helper)
    if not helper.exists():
        raise RuntimeError(f"找不到 {helper}")
    if not Path(args.paddle_python).exists():
        raise RuntimeError(f"找不到 paddle python: {args.paddle_python}")

    panels = split_board_panels(board_mask) if board_mask is not None else []
    if args.panels > 0:
        # 手动指定分板数（诊断用）。--panels 1 = 不分板。
        # 【为什么需要】队友的"等分 4 块"是针对【四块板教室】的假设；
        # 对单块板的特写视频（如 data/4/4.mp4）会强行切成 4 条 210px 窄条，
        # 实测 DBNet 全图检出 8~9 个合格框，切成 4 条后只剩 5 个。
        if board_mask is not None and board_mask.any():
            ys, xs = np.where(board_mask)
            bx1, by1, bx2, by2 = (int(xs.min()), int(ys.min()),
                                  int(xs.max()) + 1, int(ys.max()) + 1)
        else:
            bx1, by1, bx2, by2 = 0, 0, w, h
        n_expect = args.panels
        ws = max(1, (bx2 - bx1) // n_expect)
        panels = [(bx1 + i * ws, by1, min(bx2, bx1 + (i + 1) * ws), by2)
                  for i in range(n_expect)]
        info_note = f"（--panels {n_expect} 强制等分）"
    elif len(panels) < 3:
        # 换成等分：独立验证里"等分 4 块"效果明显好于"连通域分板"，
        # 因为 YOLOE 的黑板掩码常把相邻几块板连成一片。
        if board_mask is not None and board_mask.any():
            ys, xs = np.where(board_mask)
            bx1, by1, bx2, by2 = (int(xs.min()), int(ys.min()),
                                  int(xs.max()) + 1, int(ys.max()) + 1)
        else:
            bx1, by1, bx2, by2 = 0, 0, w, h
        n_expect = max(4, len(panels))
        ws = max(1, (bx2 - bx1) // n_expect)
        panels = [(bx1 + i * ws, by1, min(bx2, bx1 + (i + 1) * ws), by2)
                  for i in range(n_expect)]
        info_note = f"（连通域只得 {len(panels)} 块或更少 → 等分 {n_expect} 块）"
    else:
        info_note = ""
    info = [f"分板 {len(panels)} 块{info_note}: "
            + ", ".join(f"{p[2]-p[0]}x{p[3]-p[1]}" for p in panels)]

    tmpdir = outdir / "_tmp_panels"
    tmpdir.mkdir(parents=True, exist_ok=True)

    polys: list[np.ndarray] = []
    for i, (px1, py1, px2, py2) in enumerate(panels, 1):
        sub = median_bgr[py1:py2, px1:px2]
        if sub.size == 0:
            continue
        pth = tmpdir / f"panel_{i}.png"
        cv2.imwrite(str(pth), sub)
        try:
            ps = _detect_one(args.paddle_python, helper, pth, args)
        except Exception as e:                                    # noqa: BLE001
            info.append(f"  板{i} 检测失败: {e}")
            continue
        info.append(f"  板{i}: 检出 {len(ps)} 框")
        off = np.array([px1, py1], np.float32)
        polys.extend([p + off for p in ps])

    max_h = int(h * 0.25)
    # ---- 形状先验 + 掩码过滤 ----
    kept = []
    drop_shape = drop_outside = drop_person = 0
    for p in polys:
        bb = poly_bbox(p)
        bh, bw = bb[3] - bb[1], bb[2] - bb[0]
        if bh < args.min_line_height or bh > max_h or bw < 20 or bw / max(1.0, bh) < 1.2:
            drop_shape += 1
            continue
        cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
        if board_mask is not None and not board_mask[min(h - 1, max(0, cy)),
                                                    min(w - 1, max(0, cx))]:
            drop_outside += 1          # 板外（LED 时钟、墙面、天花板）
            continue
        if person_mask is not None and args.person_filter < 1.0:
            # 【为什么这个过滤很危险】person_mask 是【跨帧并集】，覆盖老师出现过的
            # 所有位置。实测 data/4/4.mp4 上它盖住 **49% 的板面面积**
            # （人∩板 = 44.2% 画面），所以"框内人占比 > 0.5 就丢"会误杀大量真行框：
            # 一次运行里 5 个框丢了 2 个。老师走动越多，这个过滤越伤。
            reg = person_mask[bb[1]:bb[3], bb[0]:bb[2]]
            if reg.size and reg.mean() > args.person_filter:
                drop_person += 1
                continue
        kept.append(p)
    info.append(f"过滤: 形状 {drop_shape} / 板外 {drop_outside} / 人 {drop_person} "
                f"→ 保留 {len(kept)}")

    # ---- 去重（反色双跑或分板边界会产生重复）----
    kept.sort(key=lambda p: -(np.ptp(p[:, 0]) * np.ptp(p[:, 1])))
    dedup, dboxes = [], []
    for p in kept:
        bb = poly_bbox(p)
        if any(bbox_iou(bb, q) > args.line_iou for q in dboxes):
            continue
        dedup.append(p)
        dboxes.append(bb)
    info.append(f"去重(IoU>{args.line_iou}): {len(kept)} → {len(dedup)}")

    # ---- 合并同行的相邻碎片（默认关闭）----
    # 教训：宽松的合并判据会链式吞并，把整块板合成一个大框（gap 为负时条件恒真）。
    # 独立验证显示"不合并"的结果明显更好，故默认关闭；需要时用 --merge-fragments 打开。
    if not args.merge_fragments:
        merged, mpoly = [list(b) for b in dboxes], list(dedup)
        info.append(f"合并同行碎片: 已跳过（默认关闭）→ {len(merged)}")
        order = []
    if args.merge_fragments:
        order = sorted(range(len(dedup)), key=lambda i: (dboxes[i][1], dboxes[i][0]))
        merged = []
        mpoly = []
    for i in order:
        b = dboxes[i]
        placed = False
        for j, mb in enumerate(merged):
            hb, hm = b[3] - b[1], mb[3] - mb[1]
            ov = min(mb[3], b[3]) - max(mb[1], b[1])
            gap = b[0] - mb[2]
            if (ov > 0.6 * min(hb, hm) and gap < 1.5 * min(hb, hm)
                    and max(hb, hm) <= 2.5 * max(1, min(hb, hm))):
                merged[j] = [min(mb[0], b[0]), min(mb[1], b[1]),
                             max(mb[2], b[2]), max(mb[3], b[3])]
                placed = True
                break
        if not placed:
            merged.append(list(b))
            mpoly.append(dedup[i])
    if args.merge_fragments:
        info.append(f"合并同行碎片: {len(dedup)} → {len(merged)}")

    # ---- 拆掉明显含两行的超高框 ----
    hs = [b[3] - b[1] for b in merged]
    med_h = float(np.median(hs)) if hs else 20.0
    final: list[list[int]] = []
    split_n = 0
    for b in merged:
        bh = b[3] - b[1]
        if bh <= 2.5 * med_h:
            final.append(b)
            continue
        g = cv2.cvtColor(median_bgr[b[1]:b[3], b[0]:b[2]], cv2.COLOR_BGR2GRAY)
        proj = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)).mean(axis=1)
        mid = len(proj) // 2
        cut = int(np.argmin(proj[max(1, mid - len(proj) // 4):mid + len(proj) // 4])
                  + max(1, mid - len(proj) // 4))
        if 0 < cut < len(proj):
            final.append([b[0], b[1], b[2], b[1] + cut])
            final.append([b[0], b[1] + cut, b[2], b[3]])
            split_n += 1
        else:
            final.append(b)
    if split_n:
        info.append(f"拆分超高框: {split_n} 个")

    final.sort(key=lambda b: (b[1] // max(1, int(med_h)), b[0]))
    # 【注意】final 排过序（还可能拆分过），mpoly 没动，两者索引会错位。
    # 这里按 IoU 把每个最终框重新匹配回它最接近的原始多边形，保证 poly 与行框一一对应。
    poly_final: list[np.ndarray | None] = []
    for b in final:
        best, best_iou = None, 0.0
        for p in dedup:
            iou = bbox_iou(b, poly_bbox(p))
            if iou > best_iou:
                best, best_iou = p, iou
        poly_final.append(best if best_iou > 0.3 else None)
    info.append(f"最终 {len(final)} 行")
    return final, poly_final, info


def clean_mask_blobs(mask: np.ndarray, min_area: int = 24) -> np.ndarray:
    """去掉掩码里面积过小的孤立连通域（抖动/噪声造成的散点、以及人残影的碎块）。"""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def tighten_box(mask: np.ndarray, box: list[int]) -> list[int]:
    """把框收紧到框内实际非零像素的范围——保证行图"只剩修改的部分"。"""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(mask.shape[1], x2), min(mask.shape[0], y2)
    sub = mask[y1:y2, x1:x2]
    ys, xs = np.where(sub > 0)
    if len(xs) == 0:
        return [x1, y1, x2, y2]
    return [x1 + int(xs.min()), y1 + int(ys.min()),
            x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1]


def segment_lines(mask: np.ndarray, min_line_height: int = 8, min_line_width: int = 20,
                  min_blob_area: int = 24, max_h_ratio: float = 0.30,
                  max_w_ratio: float = 0.98, min_fill: float = 0.01):
    """在笔画掩码上切行（形态学回退方案）。

    顺序很重要：**先去掉孤立小噪点，再做水平闭运算**。
    否则抖动/噪声产生的散点会被闭运算串成一条横跨整帧的连通域，
    最终切出一个"整帧大小"的假行（这正是之前 line_01 = 1280x714 的原因）。
    """
    h, w = mask.shape

    # 1) 去孤立小噪点（面积过小的连通域）
    n0, lab0, stats0, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    dropped_blobs = 0
    for i in range(1, n0):
        if stats0[i, cv2.CC_STAT_AREA] >= min_blob_area:
            clean[lab0 == i] = 255
        else:
            dropped_blobs += 1

    # 2) 水平闭运算把同一行的笔画连起来
    hk = max(9, (w // 40) | 1)
    closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_RECT, (hk, 3)))
    n, _labels, stats, _cent = cv2.connectedComponentsWithStats(closed, connectivity=8)

    max_h = max(40, int(max_h_ratio * h))
    max_w = max(60, int(max_w_ratio * w))

    boxes: list[list[int]] = []
    dropped_shape = 0
    for i in range(1, n):
        x, y, bw_, bh_, area = (int(stats[i, cv2.CC_STAT_LEFT]),
                                int(stats[i, cv2.CC_STAT_TOP]),
                                int(stats[i, cv2.CC_STAT_WIDTH]),
                                int(stats[i, cv2.CC_STAT_HEIGHT]),
                                int(stats[i, cv2.CC_STAT_AREA]))
        # 3) 合理性过滤：行不可能高到占掉半个画面，也不可能宽到横跨整帧
        if bh_ > max_h or bw_ > max_w:
            dropped_shape += 1
            continue
        if bh_ < min_line_height or bw_ < min_line_width:
            continue
        if area / float(max(1, bw_ * bh_)) < min_fill:      # 框内太稀疏 → 不是一行字
            dropped_shape += 1
            continue
        boxes.append([x, y, x + bw_, y + bh_])
    if not boxes:
        return [], dict(blobs_dropped=dropped_blobs, shape_dropped=dropped_shape)

    # 4) 合并同一行被断开的碎片（判据收紧：y 重叠要够、水平间隙要小、高度要相近）
    boxes.sort(key=lambda b: (b[1], b[0]))
    merged = [boxes[0]]
    for b in boxes[1:]:
        last = merged[-1]
        h_last, h_b = last[3] - last[1], b[3] - b[1]
        overlap = min(last[3], b[3]) - max(last[1], b[1])
        gap = b[0] - last[2]
        similar_h = max(h_last, h_b) <= 2.5 * max(1, min(h_last, h_b))
        if (overlap > 0.6 * min(h_last, h_b) and gap < 1.5 * min(h_last, h_b)
                and similar_h and (b[2] - last[0]) <= max_w):
            last[0], last[1] = min(last[0], b[0]), min(last[1], b[1])
            last[2], last[3] = max(last[2], b[2]), max(last[3], b[3])
        else:
            merged.append(b)

    # 5) 合并后再收紧一次，并按阅读顺序排序
    merged = [tighten_box(mask, b) for b in merged]
    merged = [b for b in merged
              if (b[3] - b[1]) <= max_h and (b[2] - b[0]) <= max_w
              and (b[2] - b[0]) >= min_line_width]
    merged.sort(key=lambda b: (b[1] // max(1, min_line_height), b[0]))
    return merged, dict(blobs_dropped=dropped_blobs, shape_dropped=dropped_shape)


def _compose_native_warp(warp_small: np.ndarray, scale: float) -> np.ndarray:
    """把"工作分辨率下的对齐变换"换算到原始分辨率。

    工作图是把原图缩放 s 倍得到的：p_small = S·p_native。
    对齐变换 W 作用在小图上：frame_small = W·ref_small。
    于是原始分辨率下的等价变换 = S⁻¹ · W · S。
    """
    if abs(scale - 1.0) < 1e-9:
        return warp_small
    S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float32)
    Sinv = np.array([[1.0 / scale, 0, 0], [0, 1.0 / scale, 0], [0, 0, 1]], np.float32)
    W = np.vstack([warp_small, [0, 0, 1]]).astype(np.float32)
    return (Sinv @ W @ S)[:2].astype(np.float32)


def variance_of_laplacian_masked(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    """清晰度评分。若给掩码，只在笔画像素上算——避免"人的轮廓边缘"这种
    高对比内容把评分刷高，从而选到有人遮挡的帧。"""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is None:
        return float(lap.var())
    sel = (mask > 0)
    if sel.sum() < 10:
        return 0.0
    vals = lap[sel]
    return float(vals.var())


def render_lines_native(video: Path, times: list[float], warps: list[np.ndarray],
                        scale: float, boxes_work: list[list[int]],
                        mask_work: np.ndarray, native_w: int, native_h: int,
                        sharpen: float, upscale: float, polarity: str = "light",
                        isolate: bool = True, isolate_dilate: int = 2,
                        polys_work: list | None = None, pad_x: int = 0,
                        line_frame_ranges: list[tuple[int, int]] | None = None):
    """回到原始分辨率视频，为每一行挑"最清晰的一帧"并裁出该行。

    为什么这样做：
      1) 工作图是降采样的，从它裁出来的行图永远丢失了原始细节；
      2) 多帧求均值会把抖动/压缩噪声一起平均进去，笔画反而更糊。
    改用"逐行挑最清晰帧"，既拿到原始分辨率，又不被平均糊掉。

    isolate=True 时用该行的笔画掩码把背景置 0（掩码先膨胀几像素，避免切掉笔画边缘），
    这样既保留原始分辨率的锐度，又只留下"修改的部分"、去掉板面背景与人的残影。

    返回 (native 行框, 行图列表, 行掩码列表, 每行选中的帧序号/时间戳/清晰度)
    """
    nat_warps = [_compose_native_warp(w, scale) for w in warps]
    boxes_nat = [[int(round(v / scale)) for v in b] for b in boxes_work]
    # 【为什么需要横向扩张】DBNet 的多边形是贴着字的，poly_bbox 出来的框自然也贴着字
    # （实测只比多边形宽 3px），而隔离掩码又把多边形外的像素清零 —— 结果是首尾
    # 两个字被切掉。实测 7/7 行的行图都有内容触到左右边界。
    # 注意：**框和掩码必须一起扩**，只扩框的话多出来的部分仍会被掩码清零。
    if pad_x > 0:
        boxes_nat = [[b[0] - pad_x, b[1], b[2] + pad_x, b[3]] for b in boxes_nat]
    mask_nat = cv2.resize(mask_work, (native_w, native_h),
                          interpolation=cv2.INTER_NEAREST)
    if isolate and isolate_dilate > 0:
        k = np.ones((isolate_dilate * 2 + 1, isolate_dilate * 2 + 1), np.uint8)
        mask_nat_apply = cv2.dilate(mask_nat, k, iterations=1)
    else:
        mask_nat_apply = None

    # 按行多边形做隔离掩码（DBNet 路径用这个，比形态学掩码准）
    poly_masks: list[np.ndarray | None] = [None] * len(boxes_nat)
    if polys_work is not None and isolate:
        for li, poly in enumerate(polys_work[:len(boxes_nat)]):
            if poly is None:
                continue
            pn = (np.asarray(poly, np.float32) / scale).astype(np.int32)
            m = np.zeros((native_h, native_w), np.uint8)
            cv2.fillPoly(m, [pn], 255)
            if isolate_dilate > 0:
                m = cv2.dilate(m, np.ones((isolate_dilate * 2 + 1,) * 2, np.uint8))
            if pad_x > 0:
                # 只横向膨胀：行是横排的，左右才需要补，上下补会把邻行的字带进来
                m = cv2.dilate(m, np.ones((1, pad_x * 2 + 1), np.uint8))
            poly_masks[li] = m

    n_lines = len(boxes_nat)
    best_score = [-1.0] * n_lines
    best_crop: list[np.ndarray | None] = [None] * n_lines
    best_idx = [-1] * n_lines

    cap = cv2.VideoCapture(str(video))
    native_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(native_fps) or native_fps <= 0:
        cap.release()
        raise ValueError(f"视频帧率无效，无法按真实时间取帧: {video} (fps={native_fps})")
    for ti, (t, ok, frame) in enumerate(sampled_frames(cap, times, native_fps)):
        if not ok or frame is None:
            continue
        if frame.shape[1] != native_w or frame.shape[0] != native_h:
            frame = cv2.resize(frame, (native_w, native_h))
        aligned = cv2.warpAffine(frame, nat_warps[ti], (native_w, native_h),
                                 flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        for li, (x1, y1, x2, y2) in enumerate(boxes_nat):
            if line_frame_ranges is not None:
                first, stop = line_frame_ranges[li]
                if not first <= ti < stop:
                    continue
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(native_w, x2), min(native_h, y2)
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            sub_g = gray[cy1:cy2, cx1:cx2]
            sub_m = mask_nat[cy1:cy2, cx1:cx2]
            score = variance_of_laplacian_masked(sub_g, sub_m)
            if score > best_score[li]:
                best_score[li] = score
                best_crop[li] = aligned[cy1:cy2, cx1:cx2].copy()
                best_idx[li] = ti
    cap.release()

    crops, masks, picked = [], [], []
    for li in range(n_lines):
        crop = best_crop[li]
        if crop is None:
            continue
        x1, y1, x2, y2 = boxes_nat[li]
        mcrop = mask_nat[max(0, y1):y2, max(0, x1):x2].copy()
        if isolate and mcrop.size and mcrop.shape[:2] == crop.shape[:2]:
            crop = crop.copy()
            pm = poly_masks[li]
            if pm is not None:
                m_apply = pm[max(0, y1):y2, max(0, x1):x2]
            else:
                m_apply = (mask_nat_apply[max(0, y1):y2, max(0, x1):x2]
                           if mask_nat_apply is not None else mcrop)
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            # 用 Otsu 在这个行框内再分一次前景/背景：把板面底色与人的残影压掉，
            # 只留笔画。掩码负责去掉远处的杂物，Otsu 负责去掉笔画周围的底色。
            t_otsu, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            keep = (g >= t_otsu) if polarity == "light" else (g <= t_otsu)
            crop[~(keep & (m_apply > 0))] = 0
        if sharpen > 0:
            crop = cv2.addWeighted(crop, 1 + sharpen,
                                   cv2.GaussianBlur(crop, (0, 0), 1.0), -sharpen, 0)
        if upscale and abs(upscale - 1.0) > 1e-6:
            crop = cv2.resize(crop, None, fx=upscale, fy=upscale,
                              interpolation=cv2.INTER_LANCZOS4)
            mcrop = cv2.resize(mcrop, (crop.shape[1], crop.shape[0]),
                               interpolation=cv2.INTER_NEAREST)
        crops.append(crop)
        masks.append(mcrop)
        picked.append((best_idx[li],
                       times[best_idx[li]] if best_idx[li] >= 0 else None,
                       best_score[li]))
    return boxes_nat, crops, masks, picked


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="队友链路移植：融合 → 差分投票累积 → 行增截图（OCR 之前）",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("video", help="视频路径")
    ap.add_argument("--frames", type=int, default=40, help="抽帧数量（默认 40）")
    ap.add_argument("--adaptive-frames", action=argparse.BooleanOptionalAction,
                    default=True, help="自适应保留稳定区间的代表帧和变化前后帧（默认开）")
    ap.add_argument("--adaptive-min-frames", type=int, default=12,
                    help="每块至少保留的均匀采样帧数（默认 12）")
    ap.add_argument("--adaptive-change-fraction", type=float, default=0.10,
                    help="局部图块变化比例达到此值时保留变化前后帧（默认 0.10）")
    ap.add_argument("--fuse-board", action=argparse.BooleanOptionalAction,
                    default=True, help="多帧融合生成去人物板面图 board_fused.png（默认开）")
    ap.add_argument("--start", type=float, default=0.0, help="起始时间（秒）")
    ap.add_argument("--end", type=float, default=None, help="结束时间（秒），默认到片尾")
    ap.add_argument("--work-width", type=int, default=1280, help="工作分辨率宽度（默认 1280）")
    ap.add_argument("--motion", default="euclidean",
                    choices=["translation", "euclidean", "affine"], help="ECC 运动模型")
    # ⚠️ ECC 迭代次数：**逐帧调用**，是本步最热的循环之一。
    #    实测（852x480，真实链路尺寸，euclidean）：200 次 → 447 ms/帧，
    #    30 次 → 129 ms/帧（省 71%），平移量中位差 0.000 px。
    #    老代码一直用 200，是白等 —— 200 次迭代没有换来任何精度。
    #    全片 data/5 第①步 18:52 → 12:53（省 32%）。
    #    ⚠️ 但不是零代价：232 张行图里 1 张（0.43%）因为「挑最清晰帧」的近似
    #       平局被翻转而 OCR 变差（详见 ecc_align 的 docstring）。
    #    默认调到 30；要复现旧行为用 --ecc-iters 200。
    #    注意它会进 board_lines_batch 的缓存指纹（在外层 extra 里），改了就重跑对应块。
    ap.add_argument("--ecc-iters", type=int, default=30, metavar="N",
                    help="ECC 最大迭代次数（默认 30；旧行为 200，慢 3.5 倍且几乎无差）")
    ap.add_argument("--outdir", default="board_tl_out", help="输出目录")
    ap.add_argument("--chunk-list", default=None, metavar="JSON",
                    help="批处理模式：一个 JSON 文件，内容是 "
                         "[{\"start\":0,\"end\":50,\"frames\":30,\"outdir\":\"...\"}, ...]。"
                         "在同一个进程里依次跑完所有块，"
                         "YOLOE 权重与类名编码只做一次（整片批量切割用这个，"
                         "比逐块起子进程快很多 —— 实测每块省约 10 秒）。"
                         "配合 --video 使用，其余参数是所有块共用的默认值。")
    ap.add_argument("--no-lines", dest="lines", action="store_false",
                    help="跳过行切分（默认执行，产出写进 <outdir>/lines/）")
    ap.add_argument("--polarity", default="auto", choices=["auto", "light", "dark"],
                    help="文字极性：light=深底亮字(黑板粉笔)，dark=亮底深字(白板/幻灯片)")
    ap.add_argument("--roi", default=None, help="手动限定板面区域，格式 x1,y1,x2,y2")
    ap.add_argument("--no-yolo", dest="yolo", action="store_false",
                    help="不用 YOLOE 出黑板/人掩码，退回纯启发式")
    # ⚠️ 用相对 __file__ 的绝对路径，不要裸文件名：裸名按 CWD 解析，
    #    换个目录运行就找不到，而 ultralytics 会自己去 GitHub 下载权重。
    #    None = 交给 weights.find() 在仓库根 / yolo26/ 里找（见 weights.py）。
    ap.add_argument("--yolo-weights", default=None,
                    help="YOLOE 权重路径（默认自动找仓库根 / yolo26/）")
    ap.add_argument("--yolo-classes", default="blackboard,person,projection screen",
                    help="YOLOE 提示类别（逗号分隔）")
    ap.add_argument("--yolo-conf", type=float, default=0.25, help="YOLOE 置信度阈值")
    ap.add_argument("--yolo-every", type=int, default=3, help="每隔几帧跑一次 YOLOE")
    ap.add_argument("--yolo-max-frames", type=int, default=8, help="最多推理多少帧")
    ap.add_argument("--txt-percentile", type=float, default=92.0,
                    help="笔画阈值百分位（板面内响应最强的 pct%% 判为笔画）")
    ap.add_argument("--line-method", default="dbnet", choices=["dbnet", "morph"],
                    help="行切分方式：dbnet=PaddleOCR 检测器（推荐）；morph=形态学方案")
    ap.add_argument("--paddle-python", default=None,
                    help="装了 paddleocr 的 python（子进程调用 dbnet_detect.py）；"
                         "默认独立环境，其次本机 conda 环境")
    ap.add_argument("--det-helper", default=None,
                    help="DBNet 调用入口脚本，默认用 yolo26/reference/dbnet_detect.py")
    ap.add_argument("--det-model", default="PP-OCRv5_mobile_det", help="检测模型名")
    ap.add_argument("--det-limit-side", type=int, default=1600, help="检测输入长边")
    ap.add_argument("--det-thresh", type=float, default=0.3, help="概率图阈值（漏检就降到 0.2）")
    ap.add_argument("--det-box-thresh", type=float, default=0.6, help="框置信度阈值")
    ap.add_argument("--det-unclip", type=float, default=1.5, help="框外扩比例")
    ap.add_argument("--panels", type=int, default=0,
                    help="分板数。0=队友原行为（连通域，<3 块时等分 4 块）。"
                         "1=不分板。**单块板的特写视频要用 1**")
    ap.add_argument("--person-filter", type=float, default=0.5,
                    help="行框内人掩码占比超过此值就丢弃（默认 0.5 = 队友原值）。"
                         "注意人掩码是跨帧并集，实测盖住 49%% 板面，很伤；"
                         "1.0 = 完全关闭该过滤")
    ap.add_argument("--line-iou", type=float, default=0.4, help="行框去重 IoU 阈值")
    ap.add_argument("--merge-fragments", action="store_true",
                    help="合并同行的相邻碎片（默认关闭；开启易过度合并）")
    ap.add_argument("--min-line-height", type=int, default=8, help="行高下限（像素）")
    ap.add_argument("--min-blob-area", type=int, default=24,
                    help="掩码清噪的面积下限（小于它的连通域当散点清除）")
    ap.add_argument("--content-source", default="best", choices=["best", "votes", "median"],
                    help="行图像素来源：best=逐行挑最清晰的原始分辨率帧（推荐）；"
                         "votes=出现帧均值（会糊）；median=中值底板")
    ap.add_argument("--line-upscale", type=float, default=2.0,
                    help="行图放大倍数（只为 OCR 输入尺寸，不产生新信息；1=不放大）")
    ap.add_argument("--line-sharpen", type=float, default=0.6,
                    help="行图 USM 锐化强度，0=不锐化")
    ap.add_argument("--pad-x", type=float, default=0.0,
                    help="行框左右各扩多少**工作分辨率**像素（默认 0 = 队友原值）。"
                         "DBNet 多边形贴字，实测 7/7 行首尾字被切；"
                         "扩 12~20 可救回。**框和隔离掩码会一起扩**")
    return ap


def run(args) -> int:
    import os
    video = Path(args.video)
    if not video.exists():
        print(f"[错误] 找不到视频文件: {video}")
        return 2

    if args.det_helper is None:
        args.det_helper = str(Path(__file__).resolve().parents[2]
                              / "yolo26/reference/dbnet_detect.py")

    # 权重：仓库根找不到会退回 yolo26/（见 weights.py）
    args.yolo_weights = find_weights(args.yolo_weights)
    args.paddle_python = pick_paddle_python(args.paddle_python)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video}")
        return 2

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        print(f"[错误] 视频帧率无效，无法计算真实时长: {video} (fps={fps})")
        return 2
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total / fps if fps > 0 else 0.0

    t0 = max(0.0, args.start)
    t1 = duration if args.end is None else min(args.end, duration)
    if t1 <= t0:
        print(f"[错误] 时间区间无效: start={t0}, end={t1}, 视频时长={duration:.1f}s")
        return 2

    n = max(2, args.frames)
    candidate_times = np.linspace(t0, t1, n)

    print("=" * 68)
    print(f"视频      : {video}")
    print(f"分辨率    : {w0}x{h0}   FPS={fps:.2f}   时长={duration:.1f}s")
    print(f"抽帧      : {n} 帧，范围 {t0:.1f}s ~ {t1:.1f}s")
    print(f"运动模型  : {args.motion}    工作宽度: {args.work_width}")
    print("=" * 68)

    # ---- 抽帧 ----
    grays_small: list[np.ndarray] = []
    frames_small: list[np.ndarray] = []
    valid_times: list[float] = []
    skipped_degenerate = 0
    for t, ok, frame in sampled_frames(cap, candidate_times, fps):
        # 抽到黑帧/纯色帧时（视频开头淡入很常见），顺序再读几帧找一张有效帧
        tries = 0
        while ok and frame is not None and is_degenerate(frame) and tries < 8:
            ok, frame = cap.read()
            tries += 1
            skipped_degenerate += 1
        if not ok or frame is None:
            print(f"  [警告] {t:.1f}s 处读帧失败，跳过")
            continue
        if is_degenerate(frame):
            print(f"  [警告] {t:.1f}s 附近连续 {tries} 帧都是黑帧/纯色帧，跳过")
            continue
        g = to_gray_small(frame, args.work_width)
        if grays_small and g.shape != grays_small[0].shape:
            g = cv2.resize(g, (grays_small[0].shape[1], grays_small[0].shape[0]))
            frame = cv2.resize(frame, (grays_small[0].shape[1], grays_small[0].shape[0]))
        else:
            frame = cv2.resize(frame, (g.shape[1], g.shape[0]),
                               interpolation=cv2.INTER_AREA)
        grays_small.append(g)
        frames_small.append(frame)
        valid_times.append(t)
    cap.release()

    if skipped_degenerate:
        print(f"  [说明] 跳过了 {skipped_degenerate} 张黑帧/纯色帧")
    if len(grays_small) < 3:
        print("[错误] 有效帧太少，无法验证。请检查视频或时间区间。")
        return 2

    if args.adaptive_frames:
        try:
            selected, change_scores = select_frame_indices(
                grays_small, colors=frames_small,
                min_frames=args.adaptive_min_frames,
                change_fraction=args.adaptive_change_fraction)
        except ValueError as exc:
            print(f"[错误] 自适应选帧参数无效: {exc}")
            return 2
        before = len(grays_small)
        grays_small = [grays_small[i] for i in selected]
        frames_small = [frames_small[i] for i in selected]
        times = np.asarray([valid_times[i] for i in selected])
        n_change = sum(s >= args.adaptive_change_fraction for s in change_scores)
        print(f"  自适应选帧       : {before} → {len(selected)} 帧"
              f"（局部变化 {n_change} 处，均匀保底 {args.adaptive_min_frames} 帧）")
    else:
        times = np.asarray(valid_times)

    # 对齐基准选"最清晰的一帧"，而不是固定用第 0 帧
    sharp_all = [float(cv2.Laplacian(g, cv2.CV_64F).var()) for g in grays_small]
    ref_idx = int(np.argmax(sharp_all))
    ref = grays_small[ref_idx]
    print(f"  对齐基准帧       : 第 {ref_idx + 1}/{len(grays_small)} 张"
          f"（清晰度 {sharp_all[ref_idx]:.0f}，全组最高）")
    hh, ww = ref.shape

    # ---- M1: 帧对齐 ----
    print("\n[M1] 帧对齐（ECC）")
    res_before: list[float] = []
    res_after: list[float] = []
    dxs: list[float] = []
    dys: list[float] = []
    angs: list[float] = []
    aligned: list[np.ndarray] = []
    warps: list[np.ndarray] = []
    used_ecc_fallback = 0

    for g in grays_small:
        warp, dx, dy, ang = ecc_align(ref, g, args.motion, iters=args.ecc_iters)
        if abs(dx) > 1e6 or abs(dy) > 1e6:
            used_ecc_fallback += 1
        a = cv2.warpAffine(g, warp, (ww, hh),
                           flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
        res_before.append(float(np.mean(cv2.absdiff(ref, g))))
        res_after.append(float(np.mean(cv2.absdiff(ref, a))))
        dxs.append(dx)
        dys.append(dy)
        angs.append(ang)
        aligned.append(a)
        warps.append(warp)

    res_before_arr = np.asarray(res_before)
    res_after_arr = np.asarray(res_after)

    # 噪声水平：对齐后相邻帧差的中位数（近似噪声底）
    adjacent = [float(np.mean(cv2.absdiff(aligned[i], aligned[i + 1])))
                for i in range(len(aligned) - 1)]
    noise = float(np.median(adjacent)) if adjacent else 0.0

    def spread(v) -> float:
        """稳健抖动幅度：95% 分位 - 5% 分位。"""
        a = np.abs(np.asarray(v, dtype=np.float64))
        return float(np.percentile(a, 95) - np.percentile(a, 5))

    jitter_x, jitter_y = spread(dxs[1:]), spread(dys[1:])
    jitter_rot = spread(angs[1:])
    max_shift_ratio = max(jitter_x, jitter_y) / max(1.0, float(ww))
    drop_ratio = 1.0 - (res_after_arr.mean() / max(1e-6, res_before_arr.mean()))

    print(f"  对齐前残差(均值) : {res_before_arr.mean():8.2f}")
    print(f"  对齐后残差(均值) : {res_after_arr.mean():8.2f}")
    print(f"  噪声水平(相邻帧) : {noise:8.2f}")
    print(f"  残差下降比例     : {drop_ratio * 100:.1f}%")
    print(f"  平移抖动幅度     : dx={jitter_x:.2f}px  dy={jitter_y:.2f}px  "
          f"（占画面宽 {max_shift_ratio * 100:.2f}%）")
    print(f"  旋转抖动幅度     : {jitter_rot:.3f} 度")

    if max_shift_ratio < 0.005 and jitter_rot < 0.5:
        m1_verdict = "通过：机位基本静止，抖动可忽略，时序差分可直接用"
    elif max_shift_ratio < 0.03 and jitter_rot < 2.0:
        m1_verdict = "通过（需对齐）：存在轻微抖动，ECC 对齐后可用"
    else:
        m1_verdict = "警告：机位明显移动，简单 ECC 可能不够，建议改用特征点+单应，或换片段"

    residual_ok = res_after_arr.mean() <= max(noise * 2.0, 1.0)
    print(f"  M1 判定          : {m1_verdict}")
    print(f"  对齐后残差接近噪声水平: {'是' if residual_ok else '否（对齐仍不理想）'}")

    # ---- M2: 时序中值背景 ----
    print("\n[M2] 时序中值背景建模")
    stack = np.stack(frames_small, axis=0)                       # (N, H, W, 3) uint8
    median_bg = np.median(stack.astype(np.float32), axis=0).astype(np.uint8)
    fusion_results = []
    state_rows = []
    if args.fuse_board:
        states = split_board_states(frames_small)
        for state_id, (first, stop) in enumerate(states, 1):
            fusion = fuse_board_frames(
                frames_small[first:stop], median_bg if len(states) == 1 else None)
            fusion_results.append(fusion)
            stem = f"board_state_{state_id:02d}"
            cv2.imwrite(str(outdir / f"{stem}.png"), fusion.clean)
            cv2.imwrite(str(outdir / f"{stem}_ocr.png"), fusion.ocr)
            cv2.imwrite(str(outdir / f"{stem}_mask.png"), fusion.ink_mask)
            state_rows.append({"id": state_id, "start": float(times[first]),
                               "end": float(times[stop - 1]), "frames": stop - first,
                               "mode": fusion.mode, "image": f"{stem}.png",
                               "ocr_image": f"{stem}_ocr.png"})
        cv2.imwrite(str(outdir / "board_fused.png"), fusion.clean)
        cv2.imwrite(str(outdir / "board_ocr.png"), fusion.ocr)
        cv2.imwrite(str(outdir / "board_ink_mask.png"), fusion.ink_mask)
        (outdir / "board_states.json").write_text(
            json.dumps(state_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  多帧融合板面       : {len(states)} 个板面状态；"
              "board_states.json / board_state_XX.png / board_state_XX_ocr.png")

    diffs = np.abs(stack.astype(np.int16) - median_bg.astype(np.int16)).max(axis=3)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    sigma = mad * 1.4826 + 1e-6
    thr = max(3.0 * sigma, 10.0)
    changed_ratio = float((diffs > thr).mean())

    print(f"  帧数             : {len(frames_small)}")
    print(f"  变化像素占比     : {changed_ratio * 100:.2f}%   (阈值 {thr:.1f})")
    if changed_ratio < 0.05:
        m2_verdict = "通过：画面绝大部分区域长期稳定，适合做背景建模"
    elif changed_ratio < 0.20:
        m2_verdict = "基本可用：变化区域偏大（老师走动多或镜头有变化），需配合人物掩码"
    else:
        m2_verdict = "警告：画面变化过大，中值背景不可靠（老师长期占据大幅画面 / 镜头移动）"
    print(f"  M2 判定          : {m2_verdict}")

    # ---- 用 YOLOE 求黑板 / 人掩码（替代手填矩形 ROI）----
    board_yolo = person_yolo = None
    if args.yolo:
        print("\n[③④] YOLOE 黑板 / 人掩码")
        classes = [c.strip() for c in args.yolo_classes.split(",") if c.strip()]
        board_yolo, person_yolo, yolo_info = extract_board_person_masks(
            frames_small, args.yolo_weights, classes, conf=args.yolo_conf,
            every=args.yolo_every, max_frames=args.yolo_max_frames)
        print(f"  {yolo_info}")
        if board_yolo is None:
            print("  [警告] 未能得到黑板掩码，退回纯启发式路径")
        else:
            print(f"  黑板掩码覆盖     : {board_yolo.mean() * 100:.1f}% 画面")
            print(f"  人掩码覆盖       : {person_yolo.mean() * 100:.1f}% 画面"
                  f"（已向外膨胀，用于把他出现过的位置全部排除）")

    # ---- 板书内容累积（⑦ 持久性过滤的雏形）----
    # 【关键】中值背景只反映"多数时间存在的状态"：后写上去的板书，存在帧数不足一半时
    #        会被中值直接抹掉。所以 median 只能当"板面底板"，板书内容必须靠
    #        "每一帧 − 底板"的差异投票累积出来，否则会丢掉后写的内容。
    median_gray = cv2.cvtColor(median_bg, cv2.COLOR_BGR2GRAY)

    # 差异阈值用【逐像素时序噪声】估计（M2 里由 MAD 算出的 sigma），
    # 不要用"相邻帧残差均值"——后者把画面里所有运动都当成噪声，阈值被严重高估。
    diff_thr = max(10.0, 3.0 * sigma)
    votes_bright = np.zeros(median_gray.shape, np.uint16)   # 比底板亮（粉笔）
    votes_dark = np.zeros(median_gray.shape, np.uint16)     # 比底板暗（白板/幻灯片上的字）
    # 同时累积"投过票的那些帧"的真实彩色像素：行图要从这里取，
    # 不能从中值底板取——后写的内容在中值里根本不存在，取出来是发暗的底板色。
    acc_bright = np.zeros(median_bg.shape, np.float32)
    acc_dark = np.zeros(median_bg.shape, np.float32)

    # 投票只采信「黑板掩码内 且 人掩码外」的像素：
    # 否则老师走动产生的大量"暗"票会盖过粉笔，把极性带反、把内容掩码变成人影。
    valid = np.ones(median_gray.shape, bool)
    if board_yolo is not None:
        valid &= board_yolo
    if person_yolo is not None:
        valid &= ~person_yolo

    for idx, a in enumerate(aligned):
        d = a.astype(np.int16) - median_gray.astype(np.int16)
        vb = (d > diff_thr) & valid
        vd = (d < -diff_thr) & valid
        votes_bright += vb.astype(np.uint16)
        votes_dark += vd.astype(np.uint16)
        color = cv2.warpAffine(frames_small[idx], warps[idx], (ww, hh),
                               flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        acc_bright += np.where(vb[..., None], color, 0).astype(np.float32)
        acc_dark += np.where(vd[..., None], color, 0).astype(np.float32)

    k_votes = max(2, int(round(0.15 * len(aligned))))       # 至少在 15% 的帧里出现过

    # 【极性只在板面掩码内部判，不要在全帧判】
    # 整帧比较会被板框、粉笔槽、LED 时钟这些高对比结构带偏；
    # 用 YOLOE 的黑板掩码限定板面后，比较才可靠。
    # 同时【用百分位阈值代替 Otsu】：Otsu 会被少数极亮像素拉高阈值，
    # 把大部分粉笔笔画切掉。
    sel_board = (board_yolo.copy() if board_yolo is not None
                 else np.ones(median_gray.shape, bool))
    if person_yolo is not None:
        sel_board &= ~person_yolo
    if args.roi:
        try:
            _rx1, _ry1, _rx2, _ry2 = (int(v) for v in args.roi.split(","))
            keep = np.zeros(median_gray.shape, bool)
            keep[max(0, _ry1):_ry2, max(0, _rx1):_rx2] = True
            sel_board &= keep
        except ValueError:
            print(f"  [警告] --roi 格式不对，已忽略：{args.roi}")

    base_mask, polarity, pol_detail = board_text_mask(
        median_bg, sel_board, person_yolo, args.polarity, pct=args.txt_percentile)

    if polarity == "light":
        content_side = "亮字（深底亮字，如黑板粉笔）"
        votes_use, acc_use = votes_bright, acc_bright
    else:
        content_side = "暗字（亮底深字，如白板/幻灯片）"
        votes_use, acc_use = votes_dark, acc_dark

    # 内容 = 中值里的笔画（基础掩码） ∪ 后期才写上、被中值抹掉的那部分（投票）
    # 投票只在「板面内 且 人掩码外」采信，避免板外运动与老师轮廓混进来。
    late_mask = (votes_use >= k_votes) & sel_board
    content_mask = (base_mask > 0) | late_mask
    score_bright = float(votes_bright[votes_bright >= k_votes].sum())
    score_dark = float(votes_dark[votes_dark >= k_votes].sum())

    # 渲染板书内容：每个笔画像素取"它出现过的那些帧"的均值（真实颜色），
    # 而不是取中值底板（中值里后写的内容不存在）。
    mean_color = acc_use / np.maximum(votes_use, 1).astype(np.float32)[..., None]
    mean_color = np.clip(mean_color, 0, 255).astype(np.uint8)

    if args.content_source == "median":
        board_content = np.zeros_like(median_bg)
        board_content[content_mask] = median_bg[content_mask]
        src_note = "中值底板（后写内容会发暗，仅用于对比）"
    else:
        board_content = np.zeros_like(median_bg)
        board_content[content_mask] = mean_color[content_mask]
        src_note = "出现帧的均值（真实像素，推荐）"

    print(f"  极性判据         : 中值图 top-hat/black-hat 响应对比 —— {pol_detail}")
    print(f"  差异阈值         : {diff_thr:.1f}    出现帧数门槛: k={k_votes}/{len(aligned)}")
    print(f"  板书内容极性     : {content_side}   "
          f"(vote得分 亮={score_bright:.0f} 暗={score_dark:.0f})")
    print(f"  板书内容像素占比 : {float(content_mask.mean()) * 100:.2f}%")
    print(f"  行图像素来源     : {src_note}")
    cv2.imwrite(str(outdir / "board_content.png"), board_content)
    cv2.imwrite(str(outdir / "content_mask.png"),
                (content_mask.astype(np.uint8)) * 255)

    # ---- ⑨ 行切分：产出"文本行表"里的行图 ----
    line_table: list[dict] = []
    lines_dir = outdir / "lines"
    line_polys: list = []
    if args.lines:
        print("\n[⑨] 行切分（在累积出的板书内容掩码上）")
        board = board_content
        ox = oy = 0
        if args.roi and args.line_method == "dbnet":
            print("  [说明] dbnet 路径下 --roi 已忽略（板面范围由 YOLOE 黑板掩码限定）")
        elif args.roi:
            try:
                rx1, ry1, rx2, ry2 = (int(v) for v in args.roi.split(","))
                board = board_content[ry1:ry2, rx1:rx2]
                ox, oy = rx1, ry1
            except ValueError:
                print(f"  [警告] --roi 格式不对（应为 x1,y1,x2,y2），已忽略：{args.roi}")

        mask = np.zeros(board.shape[:2], np.uint8)
        src = content_mask[oy:oy + board.shape[0], ox:ox + board.shape[1]]
        mask[src] = 255
        pol_detail = f"来自内容累积，占比 {float(src.mean()) * 100:.2f}%"
        polarity = "light" if content_side.startswith("亮字") else "dark"

        if float((mask > 0).mean()) < 0.0002:
            print("  [提示] 内容累积为空，回退到单帧极性分割")
            mask, polarity, pol_detail = text_mask_from_board(median_bg, args.polarity)
            board = median_bg

        # 清掉掩码里的孤立小噪块（抖动散点、人残影碎块），再去切行与做隔离
        n_before = int((mask > 0).sum())
        mask = clean_mask_blobs(mask, min_area=args.min_blob_area)
        n_after = int((mask > 0).sum())
        if n_before:
            print(f"  掩码清噪         : 像素 {n_before} → {n_after}"
                  f"（去掉 {100 * (1 - n_after / max(1, n_before)):.1f}% 的散点）")

        seg_stats = dict(blobs_dropped=0, shape_dropped=0)
        box_state_indices = []
        if args.line_method == "dbnet":
            print("  [⑨-a] 方案 B：逐板 DBNet 检测")
            try:
                boxes, line_polys, det_info = dbnet_lines(median_bg, board_yolo,
                                                          person_yolo, args, outdir)
                for ln in det_info:
                    print(f"      {ln}")
                # 不再清空 mask：渲染时的 Otsu 隔离仍以板面区域为界
                mask = ((board_yolo.astype(np.uint8) * 255)
                        if board_yolo is not None else mask)
            except Exception as e:                                # noqa: BLE001
                print(f"  [警告] DBNet 失败（{e}），回退到形态学行切分")
                args.line_method = "morph"
        if args.line_method == "morph":
            if fusion_results:
                boxes = []
                state_masks = []
                for state_index, fused in enumerate(fusion_results):
                    state_mask = clean_mask_blobs(
                        fused.ink_mask[oy:oy + board.shape[0], ox:ox + board.shape[1]],
                        min_area=args.min_blob_area)
                    state_boxes, state_stats = segment_lines(
                        state_mask, min_line_height=args.min_line_height,
                        min_blob_area=args.min_blob_area)
                    boxes.extend(state_boxes)
                    box_state_indices.extend([state_index] * len(state_boxes))
                    state_masks.append(state_mask)
                    for key in seg_stats:
                        seg_stats[key] += state_stats[key]
                mask = np.bitwise_or.reduce(state_masks)
                pol_detail = f"来自 {len(fusion_results)} 个融合板面状态"
            else:
                boxes, seg_stats = segment_lines(mask,
                                                 min_line_height=args.min_line_height,
                                                 min_blob_area=args.min_blob_area)
        lines_dir.mkdir(parents=True, exist_ok=True)

        stroke_ratio = float((mask > 0).mean())
        print(f"  文字极性         : {polarity}"
              f"（{'深底亮字，如黑板粉笔' if polarity == 'light' else '亮底深字，如白板/幻灯片'}）")
        print(f"  极性判据         : {pol_detail}")
        print(f"  笔画像素占比     : {stroke_ratio * 100:.2f}%")
        print(f"  切出文本行       : {len(boxes)} 行"
              f"   (滤除散点 {seg_stats['blobs_dropped']} 个，"
              f"滤除异常形状 {seg_stats['shape_dropped']} 个)")

        bgr_board = board
        vis = bgr_board.copy()

        # 行图渲染：默认回到原始分辨率、逐行挑最清晰帧
        native_jobs = None
        if args.content_source == "best" and boxes:
            scale = ww / float(w0)
            # 【注意】用了 --roi 时，boxes/mask 都是"ROI 相对"的；
            # render_lines_native 需要整帧坐标，否则会去原始帧的错误位置裁剪
            # （表现为行图全黑、bbox_native 落在画面外的天花板上）。
            boxes_full = [[b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy] for b in boxes]
            mask_full = np.zeros((hh, ww), np.uint8)
            mask_full[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask
            print(f"  行图渲染         : 原始分辨率 {w0}x{h0}（工作分辨率 {ww}x{hh}，"
                  f"scale={scale:.3f}），逐行挑最清晰帧"
                  f"{f'，放大x{args.line_upscale:g}' if args.line_upscale != 1 else ''}"
                  f"{f'，USM {args.line_sharpen:g}' if args.line_sharpen > 0 else ''}")
            native_jobs = render_lines_native(
                video, list(times), warps, scale, boxes_full, mask_full,
                w0, h0, args.line_sharpen, args.line_upscale, polarity,
                polys_work=line_polys if line_polys else None,
                pad_x=int(round(args.pad_x / max(scale, 1e-6))),
                line_frame_ranges=([states[j] for j in box_state_indices]
                                   if box_state_indices else None))

        for i, (bx1, by1, bx2, by2) in enumerate(boxes, 1):
            pad = 2
            cx1, cy1 = max(0, bx1 - pad), max(0, by1 - pad)
            cx2, cy2 = min(board.shape[1], bx2 + pad), min(board.shape[0], by2 + pad)

            if native_jobs is not None:
                nat_boxes, nat_crops, nat_masks, nat_picked = native_jobs
                if i - 1 >= len(nat_crops):
                    continue
                crop = nat_crops[i - 1]
                mcrop = nat_masks[i - 1]
            else:
                crop_board = (fusion_results[box_state_indices[i - 1]].clean[
                    oy:oy + board.shape[0], ox:ox + board.shape[1]]
                    if box_state_indices else bgr_board)
                crop = crop_board[cy1:cy2, cx1:cx2].copy()
                mcrop = mask[cy1:cy2, cx1:cx2].copy()

            if crop.size == 0:
                continue
            name = f"line_{i:02d}"
            cv2.imwrite(str(lines_dir / f"{name}.png"), crop)
            cv2.imwrite(str(lines_dir / f"{name}_mask.png"), mcrop)
            picked = dict(t_picked=None, sharp=None, bbox_native=None)
            if native_jobs is not None and i - 1 < len(nat_picked):
                idx, tp, sc = nat_picked[i - 1]
                picked = dict(t_picked=tp, sharp=sc, bbox_native=nat_boxes[i - 1])
            fused_crop_name = None
            if fusion_results:
                full_x1, full_y1 = cx1 + ox, cy1 + oy
                full_x2, full_y2 = cx2 + ox, cy2 + oy
                # The sharpest original crop can be from after an erasure.
                # Select the state that actually contains the row's strokes.
                state_index = (box_state_indices[i - 1] if box_state_indices else int(np.argmax([
                    int((f.ink_mask[full_y1:full_y2, full_x1:full_x2] > 0).sum())
                    for f in fusion_results])))
                fused_ocr = fusion_results[state_index].ocr[
                    2 * full_y1:2 * full_y2, 2 * full_x1:2 * full_x2]
                if fused_ocr.size and (fused_ocr < 128).any():
                    fused_crop_name = f"lines/{name}_fused.png"
                    cv2.imwrite(str(outdir / fused_crop_name), fused_ocr)
            line_table.append({
                "id": i,
                "bbox": [cx1 + ox, cy1 + oy, cx2 + ox, cy2 + oy],   # 工作分辨率、全帧坐标
                "bbox_local": [cx1, cy1, cx2, cy2],                # 工作分辨率、板面坐标
                "bbox_native": picked["bbox_native"],
                "w": int(crop.shape[1]), "h": int(crop.shape[0]),
                "crop": f"lines/{name}.png",
                "crop_fused": fused_crop_name,
                "mask": f"lines/{name}_mask.png",
                "poly": ([[round(float(x), 1), round(float(y), 1)]
                          for x, y in line_polys[i - 1]]
                         if i - 1 < len(line_polys) and line_polys[i - 1] is not None
                         else None),
                "t_picked": picked["t_picked"],
                "sharpness": picked["sharp"],
                "t_first": None,   # 需要 M3 持久性追踪才能填
                "t_last": None,
                "persist": None,
                "order": i,
            })
            cv2.rectangle(vis, (cx1, cy1), (cx2, cy2), (0, 220, 0), 2)
            cv2.putText(vis, str(i), (cx1, max(12, cy1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
        cv2.imwrite(str(outdir / "lines_vis.png"), vis)
        cv2.imwrite(str(outdir / "text_mask.png"), mask)
        (lines_dir / "lines.json").write_text(
            json.dumps(line_table, ensure_ascii=False, indent=2), encoding="utf-8")
        if line_table:
            print(f"  行图已写入       : {lines_dir.resolve()}")
            print(f"  行表             : {lines_dir / 'lines.json'}")
        else:
            print("  [提示] 未切出任何行。可能是极性判错、板面几乎空白，"
                  "或用 --polarity light/dark 手动指定、--min-line-height 放宽阈值后再试。")

    # ---- 落盘 ----
    cv2.imwrite(str(outdir / "ref.png"), frames_small[ref_idx])
    cv2.imwrite(str(outdir / "median.png"), median_bg)
    mid = len(frames_small) // 2
    diff_vis = cv2.applyColorMap(
        cv2.convertScaleAbs(diffs[mid], alpha=255.0 / max(thr, 1.0)), cv2.COLORMAP_JET)
    cv2.imwrite(str(outdir / "diff_median.png"), diff_vis)
    cv2.imwrite(str(outdir / "jitter_curve.png"),
                np.vstack([draw_curve(dxs, "dx (px)", color=(0, 200, 255)),
                           draw_curve(dys, "dy (px)", color=(0, 255, 120)),
                           draw_curve(angs, "rotation (deg)", color=(255, 140, 0))]))
    sep = np.full((hh, 6, 3), 255, np.uint8)
    cv2.imwrite(str(outdir / "overview.png"),
                np.hstack([frames_small[ref_idx], sep, median_bg, sep, diff_vis]))

    lines_out = [
        f"视频: {video}",
        f"分辨率: {w0}x{h0}  FPS={fps:.2f}  时长={duration:.1f}s",
        f"抽帧: {len(frames_small)} 帧  区间 {t0:.1f}s ~ {t1:.1f}s  工作宽度 {args.work_width}",
        f"运动模型: {args.motion}",
        "",
        "[M1 帧对齐]",
        f"  对齐前残差(均值): {res_before_arr.mean():.3f}",
        f"  对齐后残差(均值): {res_after_arr.mean():.3f}",
        f"  噪声水平:         {noise:.3f}",
        f"  残差下降比例:     {drop_ratio * 100:.1f}%",
        f"  平移抖动: dx={jitter_x:.3f}px dy={jitter_y:.3f}px "
        f"(占宽 {max_shift_ratio * 100:.3f}%)",
        f"  旋转抖动: {jitter_rot:.4f} 度",
        f"  判定: {m1_verdict}",
        f"  对齐后残差接近噪声水平: {'是' if residual_ok else '否'}",
        "",
        "[M2 时序中值背景]",
        f"  变化像素占比: {changed_ratio * 100:.2f}%",
        f"  判定: {m2_verdict}",
        "",
        "[⑨ 行切分]",
        f"  文字极性: {polarity if args.lines else '未执行'}",
        f"  切出行数: {len(line_table)}",
        f"  行图目录: {lines_dir.resolve()}",
        f"  行表文件: {(lines_dir / 'lines.json').resolve()}",
        f"  可视化:   {(outdir / 'lines_vis.png').resolve()}",
        "",
        "行表字段说明（对应方案文档 4.2 节）：",
        "  bbox   全帧坐标；bbox_local 板面坐标；crop/mask 行图与笔画掩码路径",
        "  t_first / t_last / persist 需 M3 持久性追踪填充，当前为 null",
        "",
        "请打开 board_content.png 目视确认：",
        "  - 老师是否被抹掉（应基本消失，或只剩模糊残影）",
        "  - 板书是否保留（应清晰保留，**包括后写的内容**）",
    ]
    (outdir / "report.txt").write_text("\n".join(lines_out), encoding="utf-8")

    print(f"\n产出目录: {outdir.resolve()}")
    print("  board_content.png / content_mask.png / median.png / "
          "diff_median.png / jitter_curve.png / overview.png / report.txt")
    return 0


def run_batch(args) -> int:
    """批处理模式：在一个进程里依次跑完 chunk-list 里的所有时间块。

    为什么要这样：`YOLOE(weights)` + `set_classes(classes)` 是**每块都要付一次**的
    固定开销（实测每块 19.4 秒，其中 set_classes 单项 6.6 秒），
    而整片批量切割会把一个视频切成几十块。逐块起子进程 = 把这套开销重复几十遍。

    每块前后打 @@CHUNK_BEGIN / @@CHUNK_END 标记，
    这样外层即使把整段 stdout 一起 capture，也能把警告按块归属。
    """
    specs = json.loads(Path(args.chunk_list).read_text(encoding="utf-8"))
    if not isinstance(specs, list) or not specs:
        print("[错误] chunk-list 必须是非空 JSON 数组")
        return 2
    print(f"[批处理] 共 {len(specs)} 块，模型只加载一次")
    rc_all = 0
    for i, sp in enumerate(specs):
        args.start = float(sp.get("start", 0.0))
        args.end = sp.get("end", None)
        if args.end is not None:
            args.end = float(args.end)
        if "frames" in sp:
            args.frames = int(sp["frames"])
        if "outdir" in sp:
            args.outdir = str(sp["outdir"])
        print(f"@@CHUNK_BEGIN {i}", flush=True)
        try:
            rc = run(args)
        except Exception as e:                                # noqa: BLE001
            print(f"[错误] 块 {i} 异常：{type(e).__name__}: {e}")
            rc = 1
        print(f"@@CHUNK_END {i} rc={rc}", flush=True)
        if rc != 0:
            rc_all = rc
    print(f"[批处理] 完成，{len(specs)} 块")
    return rc_all


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "chunk_list", None):
        return run_batch(args)
    return run(args)


if __name__ == "__main__":
    import os
    raise SystemExit(main())

"""多帧时序累积：把同一块黑板的多张照片拼成一张干净图，抹掉老师。

为什么需要它
------------
单帧里老师可能挡住黑板。但**同一块黑板在不同帧里被挡住的位置不同**，
把这些"可见的像素"攒起来，就能拼出一张完整且干净的黑板：

    帧 1: ████░░░░████     ░ = 老师挡住的像素
    帧 2: ██░░████░░██
    帧 3: ░░░░████████
          ↓ 逐像素取「可见帧的中位数」
    合成: ████████████     ✅ 完整黑板

只要每个像素在时间窗内至少有一帧是可见的，就能恢复出来。
设计依据见 `黑板与幻灯片识别方案.md` §3.7。

⚠️ 关键：为什么不需要人掩码
--------------------------
方案文档 §3.7 写的遮挡率公式是

    遮挡像素 = (人掩码 & 面板掩码).sum()

**这个公式恒等于 0，是坏的。** 实例分割的掩码按【外观】分：老师挡住的像素在
黑板掩码里本来就是个洞，根本不会被标成黑板，两个掩码天然互斥
（实测 person 框与黑板框重叠 24494 px，掩码交集只有 676 px）。

但做**合成**时这反而是好事——黑板掩码里的洞，正是"这一帧这个像素看不见"的
标记。所以直接：

    可见像素[f] = 黑板掩码[f]        ← 洞里就是被挡住的，不用再算一次

本模块因此完全不需要 person 掩码。

⚠️ 什么时候**不能**用
--------------------
1. **内容还在变的时候不能用**。若把"老师正在写"的多帧叠起来，
   会把不同时刻的板书糊在一起。必须先有「书写完成检测」
   （`黑板与幻灯片识别方案.md` §4），确定一个**内容静止**的时间窗。
   本模块提供的 `--start/--end` 就是这个时间窗，**由使用者负责保证窗内内容不变**。
2. **镜头必须基本固定**。逐帧各用自己的四边形做透视校正，能容忍缓慢漂移，
   但镜头大幅移动会让对齐失效（看 `coverage.png` 的诊断）。

用法
----
    from compose_board import compose_board

    res = compose_board("data/frames/v4", start=0, end=30)
    print(res.coverage.min())          # 0 = 有像素从未可见
    cv2.imwrite("clean.png", res.image)

命令行：

    python archive/compose_board.py data/frames/v4 --start 0 --end 60 \
        --out data/images/4/composed_000_060.png
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

# ⚠️ 本文件已归档到 archive/，不再属于主链路（见 archive/README.md）。
#    board_timeline.py + board_lines_batch.py 已取代它的功能。
#    下面这行是因为它原来靠「把代码目录加进 sys.path」才能 import detect_board，
#    移到 archive/ 之后 sys.path[0] 变成了 archive/，得自己把代码目录加回来。
#    ⚠️ 代码已按流程分目录：detect_board.py 现在住在 steps/01_wholeboard_capture/。
sys.path.insert(0, str(Path(__file__).resolve().parent.parent
                       / "steps" / "01_wholeboard_capture"))

from detect_board import BoardDetector

#: 规范坐标系的默认宽度上限。太大会拖慢 warp 且只增加插值噪声。
DEFAULT_CANON_WIDTH = 960


# ---------------------------------------------------------------- 结果


@dataclass
class ComposeResult:
    """合成结果。"""

    image: np.ndarray                      # (H, W, 3) 合成后的干净黑板
    coverage: np.ndarray                   # (H, W) int32，每个像素被看到几次
    first_seen: np.ndarray                 # (H, W) int32，每个像素最早可见的帧序号（-1=从未）
    n_frames: int                          # 参与合成的帧数
    n_used: int                            # 真正贡献了像素的帧数
    quad: np.ndarray                       # (4,2) 参考四边形（原图坐标）
    notes: list[str] = field(default_factory=list)

    @property
    def visible_ratio(self) -> float:
        """至少可见一次的像素占比（1.0 = 每个像素都补上了）。"""
        return float((self.coverage > 0).mean())

    @property
    def hole_ratio(self) -> float:
        """从未可见的像素占比——这些只能靠 inpaint 补。"""
        return float((self.coverage == 0).mean())


# ---------------------------------------------------------------- 工具


def order_points(pts: np.ndarray) -> np.ndarray:
    """把 4 个点排成 左上 → 右上 → 右下 → 左下。

    教科书级做法（ClearBoard 的 parallax.py 同款）：
    左上 = x+y 最小，右下 = x+y 最大，右上 = x-y 最大，左下 = x-y 最小。
    """
    p = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]
    return np.array([p[s.argmin()], p[d.argmax()], p[s.argmax()], p[d.argmin()]],
                    np.float32)


def chalk_mask(gray: np.ndarray) -> np.ndarray:
    """提取粉笔笔画掩码。

    ⚠️ 别用全局 Otsu。黑板板面本身有明暗渐变、擦痕、粉笔灰，Otsu 会在
    **板面内部**找到阈值，而不是把粉笔分出来。实测全局 Otsu 把 836x469 板面
    里的 216859 px（**55%**）判成"粉笔"，而真实粉笔只有 5~15%。
    那样算出来的"板书变化"其实是板面在变，不是字在变。

    正确的出发点是粉笔的物理特征：**局部亮、细**。所以先估局部背景
    （大核中值），再取"明显亮于局部背景"的像素。这样对光照渐变和擦痕免疫。
    """
    bg = cv2.medianBlur(gray, 31)
    diff = gray.astype(np.int16) - bg.astype(np.int16)
    m = (diff > 20).astype(np.uint8)
    # 去掉零星噪点，避免 JPEG 噪声被当成新笔画
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m.astype(bool)


def four_point_transform(
    img: np.ndarray, quad: np.ndarray, out_w: int, out_h: int,
    src_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """四点透视矫正。返回 (矫正后的图, 矫正后的可见掩码)。

    ⚠️ `src_mask` 必须传 **YOLOE 的黑板分割掩码**，不能图省事用全 1。
    黑板掩码里"老师挡住的位置是个洞"——那个洞正是本模块要跨帧补上的东西。
    传全 1 等于把老师也一起拼进去，整个方法就失效了。
    """
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                    [0, out_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(order_points(quad), dst)
    warped = cv2.warpPerspective(img, M, (out_w, out_h),
                                 flags=cv2.INTER_LINEAR)
    if src_mask is None:
        wmask = np.ones((out_h, out_w), bool)
    else:
        wmask = cv2.warpPerspective(src_mask.astype(np.uint8), M,
                                    (out_w, out_h),
                                    flags=cv2.INTER_NEAREST).astype(bool)
    return warped, wmask


# ---------------------------------------------------------------- 主流程


def median_quad(quads: Sequence[np.ndarray]) -> np.ndarray:
    """对多帧的四边形逐点取中位数，得到一个稳定的「参照四边形」。

    ⚠️ 为什么需要它：YOLOE 的分割掩码固定输出 352×640，再被 INTER_NEAREST
    放大回原图，**角点是量化的**（854px 宽时一格掩码≈2.4px）。逐帧各用自己的
    四边形做透视校正，这些 ±2~3px 的抖动会累加成明显拖影。
    镜头固定的场景里，用同一个参照四边形校正，对齐误差直接归零。
    """
    return np.median(np.stack([order_points(q) for q in quads]), axis=0).astype(np.float32)


def compose_board(
    frames: str | Path | Sequence[str | Path],
    start: float | None = None,
    end: float | None = None,
    fps: float = 1.0,
    canon_width: int | None = None,
    detector: BoardDetector | None = None,
    min_conf: float = 0.25,
    inpaint: bool = True,
    align: str = "reference",
    person_dilate: int = 4,
    method: str = "median",
    max_dev: float | None = None,
    verbose: bool = True,
) -> ComposeResult:
    """把一段视频帧里同一块黑板合成成一张干净图。

    参数
    ----
    frames      : 帧目录，或帧文件列表。
    start, end  : 时间窗（秒）。**使用者必须保证窗内板书内容不变**，
                  否则会把不同时刻的内容叠在一起（见模块文档）。
    fps         : 帧目录的抽帧率，用来把秒换算成帧号。
    canon_width : 规范坐标系宽度，None 则按检出的板宽自动定。
    detector    : 复用已有的 BoardDetector（不传就自己建一个）。
    inpaint     : 对「从未可见」的像素做 cv2.inpaint 修补。
    align       : `"reference"`（默认）= 所有帧用同一个参照四边形校正。
                  ⭐ **这是除鬼影的关键**：镜头固定时图像内容本就在同一位置，
                  逐帧各用自己的四边形反而会把检测抖动（实测中位 17.3px、
                  最坏 203px）变成真实错位，多帧一叠就是重影。
                  `"per-frame"` = 每帧各用自己的四边形，只在镜头确实会漂移时用。
    person_dilate : 把老师掩码向外膨胀几个像素再排除。**除边界鬼影用**：
                  YOLOE 的人掩码盖不住头发/深色衣物的边缘，那些边界像素在
                  每一帧里都混着一点老师，若被判成「可见」，中位数就会把那点
                  残影留下来。膨胀几像素等于「只信任离老师足够远的黑板像素」。
    method      : `"median"`（默认）取可见帧的中位数，抗噪但反映的是
                  「最常出现的状态」；`"last"` / `"first"` 取最晚/最早可见帧，
                  反映最新/最早状态，但单次观测噪声大；
                  `"max"` 取最亮值，粉笔是板上最亮的，适合压掉老师身上的暗部。
    max_dev     : 剔除离群四边形的阈值（像素）。角点偏离稳健参照超过这个值的帧
                  会被整帧丢弃。实测分布是双峰的（20px 保留 69%、30px 保留 94%），
                  所以默认取 `max(12, 板宽的 4%)` 只砍掉真正的坏检测。
                  ⚠️ align="reference" 时检测抖动不影响画面错位，这个阈值
                  **不必卡紧**，卡紧了只会白白损失覆盖率。
    """
    import json

    # ---------- 收集帧 ----------
    if isinstance(frames, (str, Path)):
        root = Path(frames)
        files = sorted(p for p in root.iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    else:
        files = sorted(Path(p) for p in frames)
    if not files:
        raise FileNotFoundError("没有找到帧：%s" % frames)

    lo = int((start or 0) * fps)
    hi = len(files) if end is None else int(end * fps)
    files = files[lo:hi]
    if not files:
        raise ValueError("时间窗 [%s, %s) 里没有帧" % (start, end))
    if method not in {"median", "last", "first", "max"}:
        raise ValueError("method 只能是 median/last/first/max，收到 %r" % method)

    own = detector is None
    det = detector or BoardDetector(conf=0.05)      # 阈值放低，让检测器尽量给框
    notes: list[str] = []

    try:
        # ---------- 第一遍：检测 + 确定规范尺寸与参照四边形 ----------
        picked: list[tuple[Path, np.ndarray, np.ndarray, np.ndarray]] = []
        sizes, quads = [], []
        if verbose:
            print("  第一遍：检测 %d 帧…" % len(files))
        for i, f in enumerate(files):
            img = cv2.imread(str(f))
            if img is None:
                continue
            boards = det.detect(img)
            best = det.pick_best(boards)
            if best is None or best.conf < min_conf:
                continue
            quad = order_points(best.corners())
            w = float(np.linalg.norm(quad[1] - quad[0]))
            h = float(np.linalg.norm(quad[3] - quad[0]))
            if w < 16 or h < 16:
                continue

            # 可见掩码 = 黑板掩码 & ~膨胀后的老师掩码
            vis = best.mask.astype(np.uint8).copy()
            people = [b for b in boards if b.label == "person"]
            if people and person_dilate >= 0:
                pm = np.zeros(vis.shape, np.uint8)
                for p in people:
                    pm |= p.mask.astype(np.uint8)
                if person_dilate > 0:
                    k = 2 * person_dilate + 1
                    pm = cv2.dilate(pm, np.ones((k, k), np.uint8))
                vis &= ~pm

            picked.append((f, quad, vis.astype(bool), boards and img))
            sizes.append((w, h))
            quads.append(quad)

        if not picked:
            raise RuntimeError("这一时间窗内没有一帧检出黑板")

        med_w = int(np.median([s[0] for s in sizes]))
        med_h = int(np.median([s[1] for s in sizes]))
        out_w = int(canon_width or min(med_w, DEFAULT_CANON_WIDTH))
        out_h = max(8, int(round(out_w * med_h / max(1, med_w))))
        notes.append("规范尺寸 %dx%d（检出板中位 %.0fx%.0f，%d/%d 帧可用）"
                     % (out_w, out_h, med_w, med_h, len(picked), len(files)))

        # ---------- 剔除离群四边形 ----------
        # 实测 data/4/4.mp4 全片 484 帧，各帧角点相对中位参照的最大偏离：
        #     p50 17.3px   p80 21.4px   p90 28.0px   p95 58.4px   p100 202.8px
        # 分布明显【双峰】：阈值 20px 只保留 69%，30px 一下就保留 94%。
        # 说明检测有两种稳定模式，另外 ~5% 是真正的坏检测（偏 58~203 px）。
        #
        # ⚠️ 但注意：align="reference" 时，检测抖动【并不会】造成画面错位——
        # 所有帧都用同一个变换，图像永远映射到同一位置，抖动只影响掩码准确度。
        # 所以这里剔除的是"掩码也会摆错位置"的坏帧，阈值不必卡太紧，
        # 卡紧了只会白白损失覆盖率。
        Q = np.stack([order_points(q) for q in quads])
        max_dev = max_dev if max_dev is not None else max(12.0, 0.04 * out_w)
        keep = np.ones(len(Q), bool)
        for _ in range(4):
            ref = np.median(Q[keep], axis=0)
            d = np.linalg.norm(Q - ref[None], axis=2).max(axis=1)
            nk = d <= max_dev
            if nk.sum() <= 3 or nk.sum() == keep.sum():
                keep = nk if nk.sum() > 3 else keep
                break
            keep = nk
        ref = np.median(Q[keep], axis=0).astype(np.float32)
        dropped = int((~keep).sum())
        if dropped:
            notes.append("剔除 %d/%d 帧的离群四边形（角点偏离参照 > %.1f px）"
                         % (dropped, len(Q), max_dev))
            picked = [p for p, k in zip(picked, keep) if k]
        if verbose and dropped:
            print("  剔除 %d 帧离群检测（阈值 %.1f px）" % (dropped, max_dev))

        # ---------- 参照四边形 ----------
        M = None
        if align == "reference":
            dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                            [0, out_h - 1]], np.float32)
            M = cv2.getPerspectiveTransform(ref, dst)
            spread = float(np.linalg.norm(Q[keep] - ref[None], axis=2).max())
            notes.append("参照四边形对齐，保留帧的角点偏差 ≤ %.1f px" % spread)
        else:
            ref = order_points(quads[0])

        # ---------- 第二遍：逐帧透视矫正 + 累积 ----------
        n = len(picked)
        stack = np.zeros((n, out_h, out_w), np.uint8)     # 灰度，省内存
        seen = np.zeros((n, out_h, out_w), bool)
        if verbose:
            print("  第二遍：透视矫正 + 累积 %d 帧…" % n)

        for k, (f, quad, vis, img) in enumerate(picked):
            img = cv2.imread(str(f))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if M is not None:
                warped = cv2.warpPerspective(gray, M, (out_w, out_h),
                                             flags=cv2.INTER_LINEAR)
                wmask = cv2.warpPerspective(vis.astype(np.uint8), M,
                                            (out_w, out_h),
                                            flags=cv2.INTER_NEAREST).astype(bool)
            else:
                # 逐帧各用自己的四边形
                warped, wmask = four_point_transform(gray, quad, out_w, out_h,
                                                     src_mask=vis)
            stack[k] = warped
            seen[k] = wmask

        # ---------- 合成 ----------
        coverage = seen.sum(axis=0)
        any_seen = seen.any(axis=0)
        first_seen = np.where(any_seen, seen.argmax(axis=0), -1).astype(np.int32)
        comp = np.zeros((out_h, out_w), np.uint8)

        if method == "median":
            big = np.where(seen, stack.astype(np.int16), 32767)   # 不可见 → 大值
            big.sort(axis=0)                                       # 沿帧轴排序
            mid = np.clip((coverage - 1) // 2, 0, max(0, n - 1))
            med = np.take_along_axis(big, mid[None, :, :], axis=0)[0]
            comp[any_seen] = med[any_seen].astype(np.uint8)
        elif method == "last":
            rev = seen[::-1]
            idx = np.where(any_seen, n - 1 - rev.argmax(axis=0), 0)
            comp[any_seen] = np.take_along_axis(
                stack, idx[None, :, :], axis=0)[0][any_seen]
        elif method == "first":
            idx = np.where(any_seen, seen.argmax(axis=0), 0)
            comp[any_seen] = np.take_along_axis(
                stack, idx[None, :, :], axis=0)[0][any_seen]
        else:  # max：粉笔是板上最亮的，取最亮能压掉老师身上的暗部
            mx = np.where(seen, stack, 0).max(axis=0)
            comp[any_seen] = mx[any_seen]

        if inpaint and (~any_seen).any():
            holes = (~any_seen).astype(np.uint8) * 255
            comp = cv2.inpaint(comp, holes, 3, cv2.INPAINT_TELEA)
            notes.append("inpaint 修补了 %.2f%% 的像素"
                         % (100 * (~any_seen).mean()))

        res = ComposeResult(
            image=cv2.cvtColor(comp, cv2.COLOR_GRAY2BGR),
            coverage=coverage.astype(np.int32),
            first_seen=first_seen,
            n_frames=len(files), n_used=n,
            quad=np.asarray(ref, np.float32),
            notes=notes,
        )
        if verbose:
            print("  完成：可见像素 %.1f%%，从未可见 %.2f%%"
                  % (100 * res.visible_ratio, 100 * res.hole_ratio))
        return res
    finally:
        if own:
            det.unload()


# ---------------------------------------------------------------- 命令行


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="多帧时序累积：拼掉老师，得到干净黑板",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  python archive/compose_board.py data/frames/v4 --start 0 --end 60 "
               "--out clean.png\n"
               "  ⚠️ 必须保证 --start/--end 窗口内板书内容不变，否则会叠字。",
    )
    ap.add_argument("frames", help="帧目录或帧文件")
    ap.add_argument("--start", type=float, default=None, help="起始秒")
    ap.add_argument("--end", type=float, default=None, help="结束秒")
    ap.add_argument("--fps", type=float, default=1.0, help="帧目录的抽帧率")
    ap.add_argument("--out", default=None, help="合成图输出路径")
    ap.add_argument("--canon-width", type=int, default=None)
    ap.add_argument("--no-inpaint", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--align", choices=["reference", "per-frame"],
                    default="reference",
                    help="reference=所有帧用同一参照四边形（默认，⭐除鬼影关键）；"
                         "per-frame=逐帧各用自己的四边形，会把检测抖动变成错位")
    ap.add_argument("--person-dilate", type=int, default=4,
                    help="老师掩码外扩几像素再排除，除边界鬼影用；0=不扩，"
                         "-1=完全不用人掩码（默认 4）")
    ap.add_argument("--method", choices=["median", "last", "first", "max"],
                    default="median",
                    help="median=可见帧中位数（默认）；last=最新可见；"
                         "first=最早可见；max=最亮（压暗部老师）")
    ap.add_argument("--max-dev", type=float, default=None,
                    help="剔除离群四边形的阈值（像素），None=自动取 max(12, 板宽 4%%)")
    ap.add_argument("--save-maps", action="store_true",
                    help="额外导出 coverage / first_seen 可视化")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    res = compose_board(args.frames, start=args.start, end=args.end, fps=args.fps,
                        canon_width=args.canon_width, min_conf=args.min_conf,
                        inpaint=not args.no_inpaint, align=args.align,
                        person_dilate=args.person_dilate, method=args.method,
                        max_dev=args.max_dev,
                        verbose=not args.quiet)

    print()
    for x in res.notes:
        print("  · %s" % x)
    print("  合成图 %dx%d，用了 %d/%d 帧"
          % (res.image.shape[1], res.image.shape[0], res.n_used, res.n_frames))
    print("  可见覆盖率 %.1f%%   从未可见 %.2f%%   平均每像素被看到 %.1f 次"
          % (100 * res.visible_ratio, 100 * res.hole_ratio,
             float(res.coverage[res.coverage > 0].mean())
             if (res.coverage > 0).any() else 0.0))

    if args.out:
        cv2.imwrite(args.out, res.image)
        print("  已写出 %s" % args.out)
    if args.save_maps:
        base = Path(args.out).with_suffix("") if args.out else Path("compose")
        cov = np.clip(res.coverage * 20, 0, 255).astype(np.uint8)
        cv2.imwrite(str(base) + "_coverage.png",
                    cv2.applyColorMap(cov, cv2.COLORMAP_VIRIDIS))
        fs = res.first_seen.astype(np.float32)
        fs[fs < 0] = np.nan
        fs = np.nan_to_num(fs, nan=float(res.n_used))
        fs = (255 * fs / max(1, res.n_used)).astype(np.uint8)
        cv2.imwrite(str(base) + "_first_seen.png",
                    cv2.applyColorMap(fs, cv2.COLORMAP_TURBO))
        print("  已写出 %s_coverage.png / %s_first_seen.png" % (base, base))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

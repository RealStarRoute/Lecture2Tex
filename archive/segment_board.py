"""按【内容】把板书切段，每段合成一张干净图，并标注时间区间。

为什么不用时间窗法
------------------
上一版 `extract_frames.py` 是「以每个 ASR 时间戳为中心取 ±10s 窗口做中位数」。
问题是**窗口会把该时刻之外的内容也拉进来**——实测 154.88s 那张（讲「映射」）
就把后面才写的字也带上了。

根因：时间窗是**按时间**切的，而板书的「状态」是**按内容**变的。老师写一行字
可能花 10 秒，也可能停在第 3 秒，窗口边界跟内容边界根本对不齐。

所以换个思路：**先按内容找状态边界，再在段内融合**。

算法
----
1. 每个时刻 t 取一小段帧做签名图（median 合成 + 覆盖率），得到
   `sig[t]`（灰度）和 `good[t]`（该像素观测足够的区域）
2. 相邻签名比相似度，**只在 `good[t] & good[t+1]` 上比**——
   洞的区域两边都不可信，拿它们比就是在比 inpaint 的猜测
3. 差异超过阈值就切一刀 → 得到若干内容段
4. 每段用自己的**全部帧**重新融合（段内内容一致，可以用很长的窗口，
   老师让开的机会多、洞少）
5. 输出：`seg_0001_0154.9-0207.1.png`（文件名自带时间区间）+ manifest

⚠️ 为什么相似度只在「共同可见区」上算
------------------------------------
合成图有 5~40% 的抖动地板，主要来自**洞（inpaint 区域）**：不同时刻的窗口
参与帧不同，洞的位置就不同。拿整幅图比，比的是两边的 inpaint 猜测；
只在共同可见区比，比的是两边的真实观测。这是上一版三种去重判据全部失败的
根因。

用法
----
    python archive/segment_board.py data/frames/v4 --out data/images/4_seg \
        --fps 1.0 --sig-window 6 --step 1 --change 0.12
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
import sys
from pathlib import Path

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
from compose_board import order_points, chalk_mask


# ---------------------------------------------------------------- 结构


@dataclass
class Segment:
    """一个内容稳定的板书状态。"""

    index: int
    start: float                 # 起始秒
    end: float                   # 结束秒
    frame_range: tuple[int, int]  # 参与融合的帧号区间 [lo, hi)
    image: np.ndarray | None = None
    coverage: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


# ---------------------------------------------------------------- 工具


def _composite(gray_list, mask_list, method="median", inpaint=True):
    """把若干帧融合成一张。返回 (图, 覆盖次数)。"""
    stack = np.stack(gray_list)
    seen = np.stack(mask_list)
    cov = seen.sum(axis=0)
    any_seen = cov > 0
    out = np.zeros(stack.shape[1:], np.uint8)
    if method == "median":
        big = np.where(seen, stack.astype(np.int16), 32767)
        big.sort(axis=0)
        mid = np.clip((cov - 1) // 2, 0, max(0, len(gray_list) - 1))
        med = np.take_along_axis(big, mid[None, :, :], axis=0)[0]
        out[any_seen] = med[any_seen].astype(np.uint8)
    elif method == "max":
        out[any_seen] = np.where(seen, stack, 0).max(axis=0)[any_seen]
    elif method == "last":
        rev = seen[::-1]
        j = np.where(any_seen, len(gray_list) - 1 - rev.argmax(axis=0), 0)
        out[any_seen] = np.take_along_axis(stack, j[None], axis=0)[0][any_seen]
    else:
        j = np.where(any_seen, seen.argmax(axis=0), 0)
        out[any_seen] = np.take_along_axis(stack, j[None], axis=0)[0][any_seen]
    if inpaint and (~any_seen).any():
        out = cv2.inpaint(out, (~any_seen).astype(np.uint8) * 255, 3,
                          cv2.INPAINT_TELEA)
    return out, cov


def _chalk_change(a_gray, a_good, b_gray, b_good):
    """两幅合成图在【共同可见区】上的粉笔差异比例。

    返回 (共同区变化率, 共同区占比, 全图变化率)。全图那个只用来对比，
    说明"在洞上比"会差多少。
    """
    both = a_good & b_good
    if both.sum() < 100:
        return 1.0, 0.0, 1.0
    ca, cb = chalk_mask(a_gray), chalk_mask(b_gray)
    chg = np.logical_xor(ca, cb)
    full = float(chg.mean())
    sub = float(chg[both].sum() / both.sum())
    return sub, float(both.mean()), full


# ---------------------------------------------------------------- 主流程


def segment_board(
    frames: str | Path,
    fps: float = 1.0,
    sig_window: float = 6.0,
    step: float = 1.0,
    horizon: float | None = None,
    change: float = 0.02,
    min_seg: float = 4.0,
    max_seg: float = 30.0,
    canon_width: int | None = None,
    person_dilate: int = 0,
    min_cov_frac: float = 0.25,
    inpaint: bool = True,
    verbose: bool = True,
) -> tuple[list[Segment], dict]:
    """按内容切段并逐段融合。返回 (段列表, 诊断信息)。"""
    root = Path(frames)
    files = sorted(p for p in root.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise FileNotFoundError("没有找到帧：%s" % root)
    n = len(files)

    # ---------- 检测一遍，缓存四边形 + 黑板掩码 ----------
    det = BoardDetector(conf=0.05)
    try:
        if verbose:
            print("  检测 %d 帧…" % n)
        quads, masks, shapes = [], [], []
        for f in files:
            img = cv2.imread(str(f))
            boards = det.detect(img) if img is not None else []
            best = det.pick_best(boards) if boards else None
            if best is None or (np.linalg.norm(order_points(best.corners())[1]
                                              - order_points(best.corners())[0]) < 16):
                quads.append(None); masks.append(None); shapes.append(None)
                continue
            m = best.mask.astype(bool)
            quads.append(order_points(best.corners()))
            shapes.append(m.shape)
            masks.append(np.packbits(m))
    finally:
        det.unload()

    ok = [i for i, q in enumerate(quads) if q is not None]
    if not ok:
        raise RuntimeError("一帧都没检出黑板")

    # ---------- 统一参照四边形 ----------
    Q = np.stack([quads[i] for i in ok])
    med_w = float(np.median(np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1)))
    med_h = float(np.median(np.linalg.norm(Q[:, 3] - Q[:, 0], axis=1)))
    md = max(12.0, 0.04 * med_w)
    keep = np.ones(len(Q), bool)
    for _ in range(4):
        ref = np.median(Q[keep], axis=0)
        d = np.linalg.norm(Q - ref[None], axis=2).max(axis=1)
        nk = d <= md
        if nk.sum() <= 3 or nk.sum() == keep.sum():
            keep = nk if nk.sum() > 3 else keep
            break
        keep = nk
    ref = np.median(Q[keep], axis=0).astype(np.float32)
    good_idx = [ok[i] for i in range(len(ok)) if keep[i]]
    if verbose:
        print("  可用帧 %d/%d（剔除 %d 帧离群检测）"
              % (len(good_idx), n, int((~keep).sum())))

    out_w = int(canon_width or min(med_w, 960))
    out_h = max(8, int(round(out_w * med_h / max(1, med_w))))
    M = cv2.getPerspectiveTransform(
        ref, np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                       [0, out_h - 1]], np.float32))

    # ---------- 预 warp ----------
    if verbose:
        print("  预 warp %d 帧…" % len(good_idx))
    G, Mk = {}, {}
    for i in good_idx:
        img = cv2.imread(str(files[i]))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        G[i] = cv2.warpPerspective(g, M, (out_w, out_h), flags=cv2.INTER_LINEAR)
        h, w = shapes[i]
        m = np.unpackbits(masks[i])[:h * w].reshape(h, w).astype(bool)
        Mk[i] = cv2.warpPerspective(m.astype(np.uint8), M, (out_w, out_h),
                                    flags=cv2.INTER_NEAREST).astype(bool)

    # ---------- 步 1：每个时刻一张签名图 ----------
    sw = max(1, int(round(sig_window * fps)))
    if horizon is None:
        horizon = sig_window
    st = max(1, int(round(step * fps)))
    times = list(range(0, n, st))
    sig, sgood = {}, {}
    if verbose:
        print("  算 %d 个签名图（窗口 %.0fs，步长 %.0fs）…"
              % (len(times), sig_window, step))
    for t in times:
        idx = [i for i in good_idx if t <= i < t + sw]
        if not idx:
            idx = sorted(good_idx, key=lambda i: abs(i - t))[:max(1, sw)]
        if not idx:
            continue
        g, cov = _composite([G[i] for i in idx], [Mk[i] for i in idx],
                            inpaint=inpaint)
        sig[t] = g
        sgood[t] = cov >= max(1, int(min_cov_frac * len(idx)))

    # ---------- 步 2：比对签名，差异大的地方切一刀 ----------
    #
    # ⚠️ 必须比【非重叠】的两段窗。第一版比的是 t 和 t+1（相邻 1 秒）：
    # 两个 6 秒窗共享 5/6 的帧，天然几乎相同，而且中位数会把"6 帧里只有 1 帧
    # 出现的新笔画"直接吃掉 —— 结果全片 0 刀。
    # 改成 t 的窗 vs t+horizon 的窗（默认 horizon = sig_window，即不重叠）。
    #
    # 实测 data/4/4.mp4 的 B 信号（共同可见区上的粉笔变化率）：
    #     p50 0.31%   p75 0.50%   p90 0.67%   p95 0.81%   p99 7.65%   max 8.00%
    # 基线不到 1%，而两个真实内容切换点是 8.00%（150s 开始写定义）
    # 和 7.57%（360s 擦黑板）。**中间有干净的鸿沟**，阈值卡 2% 上非常稳。
    ts = sorted(sig)
    hz = max(1, int(round(horizon * fps)))
    diffs = []
    for t in ts:
        u = t + hz
        if u not in sig:
            continue
        sub, both, full = _chalk_change(sig[t], sgood[t], sig[u], sgood[u])
        diffs.append((t, u, sub, both, full))

    # ⚠️ diffs 可能为空：帧数太少、或没有任何一对帧满足"共同可见区足够"
    #    的条件时，一个 pair 都凑不出来。原代码直接往下走，
    #    在 np.percentile(空数组, 95) 处抛
    #      IndexError: index -1 is out of bounds for axis 0 with size 0
    #    报错完全看不出是"输入帧不够"（实测 6 帧必崩、12 帧正常）。
    if not diffs:
        raise RuntimeError(
            "没有任何一对可比较的帧（diffs 为空）—— 抽帧太少，或者各帧之间"
            "没有足够大的共同可见区域。请给更长的片段或更高的抽帧率"
            "（实测至少需要约 12 帧）。")

    cuts = [t for (t, u, sub, both, full) in diffs if sub >= change]
    if verbose:
        subs = np.array([d[2] for d in diffs])
        fulls = np.array([d[4] for d in diffs])
        print("  共同可见区上的变化率：中位 %.2f%%  p95 %.2f%%  最大 %.2f%%"
              % (100 * np.median(subs), 100 * np.percentile(subs, 95),
                 100 * subs.max()))
        print("  全图（含洞）上的变化率：中位 %.2f%%  p95 %.2f%%  最大 %.2f%%"
              % (100 * np.median(fulls), 100 * np.percentile(fulls, 95),
                 100 * fulls.max()))
        print("  → 切 %d 刀" % len(cuts))

    # ---------- 步 3：合并成段（过短的并进邻居，过长的按最大变化点劈开）----------
    def _split_long(lo: int, hi: int) -> list[tuple[int, int]]:
        """段太长就劈开，劈在「内部变化最大」的位置，不劈在固定时刻。"""
        if max_seg <= 0 or (hi - lo) <= max_seg * fps:
            return [(lo, hi)]
        inner = [(t, s_) for (t, u, s_, b_, f_) in diffs
                 if lo + min_seg * fps <= t <= hi - min_seg * fps]
        if not inner:
            return [(lo, hi)]
        tbest = max(inner, key=lambda x: x[1])[0]
        return _split_long(lo, tbest) + _split_long(tbest, hi)

    bounds = [0] + cuts + [n]
    bounds = sorted(set(bounds))
    segs: list[Segment] = []
    for k in range(len(bounds) - 1):
        for (lo, hi) in _split_long(bounds[k], bounds[k + 1]):
            if segs and (hi - segs[-1].frame_range[0]) < min_seg * fps:
                segs[-1].frame_range = (segs[-1].frame_range[0], hi)
                segs[-1].end = hi / fps
                continue
            segs.append(Segment(index=len(segs), start=lo / fps, end=hi / fps,
                                frame_range=(lo, hi)))

    # ---------- 步 4：每段用自己的全部帧融合 ----------
    if verbose:
        print("  逐段融合 %d 段…" % len(segs))
    for s in segs:
        lo, hi = s.frame_range
        idx = [i for i in good_idx if lo <= i < hi]
        if not idx:
            idx = sorted(good_idx, key=lambda i: abs(i - (lo + hi) / 2))[:3]
        s.image, s.coverage = _composite([G[i] for i in idx], [Mk[i] for i in idx],
                                         inpaint=inpaint)
        hole = float((s.coverage == 0).mean())
        s.notes.append("%d 帧，洞 %.2f%%" % (len(idx), 100 * hole))

    diag = {"n_frames": n, "n_usable": len(good_idx), "canonical": [out_w, out_h],
            "n_signatures": len(sig), "n_cuts": len(cuts),
            "diff_sub": [round(d[2], 5) for d in diffs],
            "diff_full": [round(d[4], 5) for d in diffs],
            "diff_t": [d[0] for d in diffs]}
    return segs, diag


# ---------------------------------------------------------------- 命令行


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="按内容把板书切段，每段融合成一张干净图并标注时间区间",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("frames", help="帧目录")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--fps", type=float, default=1.0)
    ap.add_argument("--sig-window", type=float, default=6.0,
                    help="签名图用的窗口长度（秒，默认 6）")
    ap.add_argument("--step", type=float, default=1.0, help="步长（秒，默认 1）")
    ap.add_argument("--horizon", type=float, default=None,
                    help="和多久之后的签名比（秒）。None = 等于 --sig-window，"
                         "即不重叠比较。**不能比相邻窗**，见段首注释")
    ap.add_argument("--change", type=float, default=0.02,
                    help="共同可见区上粉笔变化率超过此值就切段（默认 0.02）。"
                         "实测本片基线 <1%%、真实切换点 8%%，阈值卡 2%% 很稳")
    ap.add_argument("--min-seg", type=float, default=4.0, help="最短段长（秒）")
    ap.add_argument("--max-seg", type=float, default=30.0,
                    help="最长段长（秒），超了就劈在内部变化最大的位置（0=不限）")
    ap.add_argument("--person-dilate", type=int, default=0)
    ap.add_argument("--canon-width", type=int, default=None)
    ap.add_argument("--no-inpaint", action="store_true")
    ap.add_argument("--save-diag", action="store_true", help="导出变化率曲线")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    segs, diag = segment_board(
        args.frames, fps=args.fps, sig_window=args.sig_window, step=args.step,
        horizon=args.horizon, change=args.change, min_seg=args.min_seg,
        max_seg=args.max_seg, person_dilate=args.person_dilate,
        canon_width=args.canon_width, inpaint=not args.no_inpaint,
        verbose=not args.quiet)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("seg_*.png"):
        f.unlink()

    man = []
    for s in segs:
        if s.image is None:
            continue
        name = "seg_%04d_%07.2f-%07.2f.png" % (s.index + 1, s.start, s.end)
        cv2.imwrite(str(out / name), s.image)
        man.append({"index": s.index + 1, "start": round(s.start, 2),
                    "end": round(s.end, 2), "duration": round(s.duration, 2),
                    "frames": s.frame_range[1] - s.frame_range[0],
                    "image": name, "notes": s.notes})
    (out / "manifest.json").write_text(json.dumps(
        {"source": str(args.frames), "params": vars(args), "diagnostics": diag,
         "n_segments": len(man), "segments": man},
        ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("  %d 段" % len(man))
    for m in man[:40]:
        print("    %-40s %7.1fs ~ %7.1fs  (%.1fs, %d 帧)"
              % (m["image"], m["start"], m["end"], m["duration"], m["frames"]))
    if len(man) > 40:
        print("    …还有 %d 段" % (len(man) - 40))
    if args.save_diag:
        import numpy as np
        d = np.array(diag["diff_sub"])
        t = np.array(diag["diff_t"])
        rows = []
        for tt, v, vf in zip(t, d, diag["diff_full"]):
            bar1 = "#" * int(min(50, v * 100))
            rows.append("%6.0fs sub=%5.1f%% full=%5.1f%%  %s"
                        % (tt, 100 * v, 100 * vf, bar1))
        (out / "diff_curve.txt").write_text("\n".join(rows), encoding="utf-8")
        print("  变化率曲线已写入 %s" % (out / "diff_curve.txt"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

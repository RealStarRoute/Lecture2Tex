"""按 ASR 时间戳抽帧：每个语音片段出一张「拼干净的黑板」。

为什么用 ASR 时间戳而不是固定间隔抽帧
------------------------------------
本项目抽帧不是为了做视频摘要，而是为了给笔记生成提供**视觉锚点**：
哪句话对应黑板上哪块内容。所以采样点应该落在**有人说话的时刻**，
而不是均匀撒点。ASR 的分段天然给出了这个序列（`asr_whisper.py --json`）。

但单帧里老师可能挡着黑板，所以每个采样点用 `compose_board` 的多帧时序累积
拼一张干净的板图（默认 B 方案：**统一参照四边形对齐、不膨胀人掩码**）。

⚠️ 时间窗的取法有取舍
---------------------
每个采样点 t 要用多长的一段帧来累积？窗口越长，老师让开的机会越多、
洞越少；但**窗口内板书内容一旦变化，中位数就会取到「最常出现的状态」**，
不一定等于 t 时刻的状态。用 `--window` 控制（默认 20 秒，以 t 为中心）。

    t=100s, --window 20  →  用 90~110s 的帧合成这张图

**推荐**：先跑默认值看效果；如果发现某张图上的公式明显不是那句话对应的，
说明窗口里内容变了，把窗口调小，或者等 §4「书写完成检测」做完后用它的
时间窗（那才是正路）。

用法
----
    # 1) 先要 ASR 的时间戳
    python src/asr_whisper.py 讲座.mp4 --language zh \
        --json data/videos/4.asr.json --srt data/videos/4.srt

    # 2) 按时间戳抽帧
    python src/extract_frames.py 讲座.mp4 --asr data/videos/4.asr.json \
        --out data/images/4

产出
----
    <out>/board_0001.png ...      每个采样点一张干净板图
    <out>/manifest.json           段号 -> 时间 -> 语音文本 -> 图片 -> 是否重复
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from detect_board import BoardDetector
from compose_board import order_points

#: 去重判据：相邻采样点的合成图里，**粉笔笔画**的变化占比低于这个值就算
#: 「同一块板书」。**默认关闭**（0.0），理由见下。
#:
#: ⚠️ 我试过三种判据，**没有一个能把「老师在写字」和「合成图自身的噪声」分开**：
#: 1. 「全图平均灰度差 < 4」——一行字只占板面 1~2%，差异被稀释到噪声水平，
#:    阈值卡在噪声中间，去重决定基本随机。实测把 168.6~270.1s
#:    「正在写映射定义」整段判成了重复。
#: 2. 「变化像素占比 < 0.4%」——好一些，但仍响应老师走动：0~150s 老师没写字，
#:    却每段都判出 1~8% 的变化。
#: 3. 「粉笔掩码变化占比」——粉笔掩码本身是对的（占板面 3.4%，符合直觉），
#:    但 0~152s 纯聊天段仍判出 5~40% 的变化。
#:
#: 根因：合成图是 ±10s 窗口的中位数，采样点一动窗口就动，参与合成的帧集合变了，
#: 加上老师掩码边界每帧不同，**合成图本身就有 5~40% 的抖动地板**。
#: 不先做好「书写完成检测」（`黑板与幻灯片识别方案.md` §4），这个噪声下界
#: 就下不来，任何阈值都是在噪声里划线。
#:
#: 所以：**默认一个 ASR 段出一张图（112 段 -> 112 张），不做去重**，
#: 但每段的变化率都记在 manifest 里（`chalk_changed_frac`），
#: 需要去重的下游自己按它筛。要强行启用就传 `--dedup 0.05`。
DUP_CHANGED_FRAC = 0.0

#: 「明显变化」的灰度阈值（仅在降级到灰度比对时用）。
DUP_PIXEL_DELTA = 30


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


# ---------------------------------------------------------------- 读 ASR


def load_asr(path: str | Path) -> list[dict]:
    """读 ASR 结果，返回 [{start, end, text}, ...]。支持 JSON 和 SRT。"""
    p = Path(path)
    text = p.read_text(encoding="utf-8")

    if p.suffix.lower() == ".json":
        d = json.loads(text)
        segs = d["segments"] if isinstance(d, dict) and "segments" in d else d
        out = []
        for s in segs:
            st = s.get("start", s.get("start_time", 0.0))
            en = s.get("end", s.get("end_time", st))
            out.append({"start": float(st), "end": float(en),
                        "text": (s.get("text") or "").strip()})
        return out

    # SRT：00:00:00,040 --> 00:00:01,600
    pat = re.compile(
        r"(\d+):(\d+):([\d,\.]+)\s*-->\s*(\d+):(\d+):([\d,\.]+)\s*\n(.*?)(?=\n\s*\n|\Z)",
        re.S)
    out = []
    for m in pat.finditer(text):
        def sec(h, mi, s):
            return int(h) * 3600 + int(mi) * 60 + float(s.replace(",", "."))
        out.append({"start": sec(m.group(1), m.group(2), m.group(3)),
                    "end": sec(m.group(4), m.group(5), m.group(6)),
                    "text": " ".join(m.group(7).split())})
    return out


# ---------------------------------------------------------------- 抽帧


def extract_by_asr(
    video: str | Path,
    asr: str | Path,
    out_dir: str | Path,
    frame_dir: str | Path | None = None,
    fps: float = 1.0,
    window: float = 20.0,
    person_dilate: int = 0,
    align: str = "reference",
    max_dev: float | None = None,
    method: str = "median",
    inpaint: bool = True,
    min_conf: float = 0.25,
    dedup: float = DUP_CHANGED_FRAC,
    verbose: bool = True,
) -> dict:
    """按 ASR 时间戳抽帧，每个片段一张合成好的干净板图。"""
    video = Path(video)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    segs = load_asr(asr)
    if not segs:
        raise ValueError("ASR 文件里没读到任何片段：%s" % asr)

    # ---------- 帧：优先复用已有帧目录，否则从视频抽 ----------
    if frame_dir is None:
        frame_dir = Path("/tmp") / ("frames_%s" % video.stem)
        frame_dir.mkdir(parents=True, exist_ok=True)
        if verbose:
            print("  ffmpeg 抽帧 %.2f fps -> %s" % (fps, frame_dir))
        import subprocess
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
             "-vf", "fps=%g" % fps, "-q:v", "2",
             str(frame_dir / "f%05d.jpg"), "-y"], check=True)
    frame_dir = Path(frame_dir)
    files = sorted(p for p in frame_dir.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise FileNotFoundError("帧目录是空的：%s" % frame_dir)
    if verbose:
        print("  帧 %d 张（%.2f fps 时覆盖 %.1f 秒）"
              % (len(files), fps, len(files) / fps))

    # ---------- 检测一遍，缓存四边形与黑板掩码（打包成 bit 省内存）----------
    det = BoardDetector(conf=0.05)
    try:
        if verbose:
            print("  检测 %d 帧…" % len(files))
        quads: list[np.ndarray | None] = []
        masks: list[np.ndarray | None] = []      # packbits 后的一维数组
        shapes: list[tuple[int, int] | None] = []
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                quads.append(None); masks.append(None); shapes.append(None)
                continue
            boards = det.detect(img)
            best = det.pick_best(boards)
            if best is None or best.conf < min_conf:
                quads.append(None); masks.append(None); shapes.append(None)
                continue
            q = order_points(best.corners())
            if (np.linalg.norm(q[1] - q[0]) < 16
                    or np.linalg.norm(q[3] - q[0]) < 16):
                quads.append(None); masks.append(None); shapes.append(None)
                continue
            m = best.mask.astype(bool)
            quads.append(q)
            shapes.append(m.shape)
            masks.append(np.packbits(m))
    finally:
        det.unload()

    ok = [i for i, q in enumerate(quads) if q is not None]
    if not ok:
        raise RuntimeError("一帧都没检出黑板")
    if verbose:
        print("  检出黑板 %d/%d 帧" % (len(ok), len(files)))

    # ---------- 统一参照四边形（逐点中位数 + 迭代剔离群）----------
    Q = np.stack([quads[i] for i in ok])
    md = max_dev if max_dev is not None else max(12.0, 0.04 * float(
        np.median(np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1))))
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
    good = [ok[i] for i in range(len(ok)) if keep[i]]
    if verbose:
        print("  参照四边形确定，剔除 %d 帧离群，可用 %d 帧"
              % (int((~keep).sum()), len(good)))

    med_w = float(np.median(np.linalg.norm(Q[keep][:, 1] - Q[keep][:, 0], axis=1)))
    med_h = float(np.median(np.linalg.norm(Q[keep][:, 3] - Q[keep][:, 0], axis=1)))
    out_w = int(min(med_w, 960))
    out_h = max(8, int(round(out_w * med_h / max(1, med_w))))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1],
                    [0, out_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(ref, dst)
    if verbose:
        print("  规范尺寸 %dx%d" % (out_w, out_h))

    # ---------- 预 warp 所有可用帧（后面每个采样点直接取用）----------
    gray_w: dict[int, np.ndarray] = {}
    mask_w: dict[int, np.ndarray] = {}
    for i in good:
        img = cv2.imread(str(files[i]))
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_w[i] = cv2.warpPerspective(g, M, (out_w, out_h),
                                        flags=cv2.INTER_LINEAR)
        h, w = shapes[i]
        m = np.unpackbits(masks[i])[:h * w].reshape(h, w).astype(bool)
        mask_w[i] = cv2.warpPerspective(m.astype(np.uint8), M, (out_w, out_h),
                                        flags=cv2.INTER_NEAREST).astype(bool)

    # ---------- 逐段合成 ----------
    manifest = []
    prev_state = None
    n_written = 0
    n_dup = 0
    if verbose:
        print("  逐段合成（窗口 ±%.1fs）…" % (window / 2))
    for k, s in enumerate(segs):
        tc = 0.5 * (s["start"] + s["end"])
        lo = int(max(0.0, tc - window / 2) * fps)
        hi = int((tc + window / 2) * fps) + 1
        idx = [i for i in good if lo <= i < hi]
        if not idx:                                   # 窗口内没有可用帧 → 放宽
            idx = sorted(good, key=lambda i: abs(i - tc * fps))[:max(1, int(fps * 2))]
        if not idx:
            continue

        stack = np.stack([gray_w[i] for i in idx])
        seen = np.stack([mask_w[i] for i in idx])
        cov = seen.sum(axis=0)
        any_seen = cov > 0
        comp = np.zeros((out_h, out_w), np.uint8)
        if method == "median":
            big = np.where(seen, stack.astype(np.int16), 32767)
            big.sort(axis=0)
            mid = np.clip((cov - 1) // 2, 0, max(0, len(idx) - 1))
            med = np.take_along_axis(big, mid[None, :, :], axis=0)[0]
            comp[any_seen] = med[any_seen].astype(np.uint8)
        elif method == "last":
            rev = seen[::-1]
            j = np.where(any_seen, len(idx) - 1 - rev.argmax(axis=0), 0)
            comp[any_seen] = np.take_along_axis(stack, j[None], axis=0)[0][any_seen]
        elif method == "first":
            j = np.where(any_seen, seen.argmax(axis=0), 0)
            comp[any_seen] = np.take_along_axis(stack, j[None], axis=0)[0][any_seen]
        else:
            mx = np.where(seen, stack, 0).max(axis=0)
            comp[any_seen] = mx[any_seen]
        if inpaint and (~any_seen).any():
            comp = cv2.inpaint(comp, (~any_seen).astype(np.uint8) * 255,
                               3, cv2.INPAINT_TELEA)

        # 去重：在【粉笔掩码】上比对，而不是整幅灰度图
        cm = chalk_mask(comp)
        if prev_state is None:
            changed_frac, mean_d, n_chalk = 1.0, 0.0, int(cm.sum())
        else:
            pm, pg = prev_state
            xor = np.logical_xor(cm, pm)
            changed_frac = float(xor.sum() / max(1, int(pm.sum())))
            mean_d = float(np.abs(comp.astype(np.int16)
                                  - pg.astype(np.int16)).mean())
            n_chalk = int(cm.sum())
        if dedup > 0 and prev_state is not None and changed_frac < dedup:
            n_dup += 1
            last_img = next((x["image"] for x in reversed(manifest) if x["image"]),
                            None)
            manifest.append({"seg": k, "start": round(s["start"], 2),
                             "end": round(s["end"], 2), "text": s["text"],
                             "image": None, "dup_of": last_img,
                             "chalk_changed_frac": round(changed_frac, 5),
                             "mean_diff": round(mean_d, 2),
                             "chalk_px": n_chalk})
            continue

        name = "board_%04d_%07.2f.png" % (k + 1, s["start"])
        cv2.imwrite(str(out_dir / name), comp)
        n_written += 1
        prev_state = (cm, comp)
        manifest.append({"seg": k, "start": round(s["start"], 2),
                         "end": round(s["end"], 2), "text": s["text"],
                         "image": name, "dup_of": None,
                         "chalk_changed_frac": round(changed_frac, 5),
                         "mean_diff": round(mean_d, 2),
                         "chalk_px": n_chalk})
        if verbose and n_written % 20 == 0:
            print("    已写 %d 张…" % n_written)

    (out_dir / "manifest.json").write_text(
        json.dumps({"video": str(video), "asr": str(asr), "fps": fps,
                    "window": window, "align": align,
                    "person_dilate": person_dilate, "method": method,
                    "canonical": [out_w, out_h],
                    "n_segments": len(segs), "n_images": n_written,
                    "n_duplicates": n_dup, "segments": manifest},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print()
        print("  段数 %d  →  写出 %d 张，去重合并 %d 段"
              % (len(segs), n_written, n_dup))
        print("  manifest: %s" % (out_dir / "manifest.json"))
    return {"n_segments": len(segs), "n_images": n_written,
            "n_duplicates": n_dup, "out_dir": str(out_dir)}


# ---------------------------------------------------------------- 命令行


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="按 ASR 时间戳抽帧，每个片段一张合成干净的黑板图",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("video", help="视频文件")
    ap.add_argument("--asr", required=True, help="ASR 结果（--json 或 --srt 的产出）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--frame-dir", default=None,
                    help="复用一个已抽好的帧目录，省掉 ffmpeg 那一步")
    ap.add_argument("--fps", type=float, default=1.0, help="抽帧率（默认 1.0）")
    ap.add_argument("--window", type=float, default=20.0,
                    help="每个采样点用的时间窗长度（秒，默认 20）")
    ap.add_argument("--person-dilate", type=int, default=0,
                    help="老师掩码外扩像素数；B 方案 = 0（默认）")
    ap.add_argument("--align", choices=["reference", "per-frame"],
                    default="reference")
    ap.add_argument("--method", choices=["median", "last", "first", "max"],
                    default="median")
    ap.add_argument("--max-dev", type=float, default=None)
    ap.add_argument("--no-inpaint", action="store_true")
    ap.add_argument("--dedup", type=float, default=DUP_CHANGED_FRAC,
                    help="粉笔变化率低于此值的段与前一张合并（**默认 0 = 不去重**）。"
                         "合成图自身有 5~40%% 的噪声地板，没有书写完成检测之前"
                         "阈值都是在噪声里划线，试着用 0.05 看看")
    ap.add_argument("--min-conf", type=float, default=0.25)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    extract_by_asr(
        args.video, args.asr, args.out, frame_dir=args.frame_dir, fps=args.fps,
        window=args.window, person_dilate=args.person_dilate, align=args.align,
        max_dev=args.max_dev, method=args.method, inpaint=not args.no_inpaint,
        min_conf=args.min_conf, dedup=args.dedup,
        verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

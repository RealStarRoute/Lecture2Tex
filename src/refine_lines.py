"""refine_lines.py —— 对 `m3_batch.py` 的产出做两道后处理。

═══════════════════════════════════════════════════════════════════════
这一步补的是队友第 ⑥ 步里最容易被跳过的一环
═══════════════════════════════════════════════════════════════════════
上游现在是队友自己的 m3_boards.py + m3_lines.py（由 m3_batch.py 按段驱动）。
他的第 ⑥ 步「照片内清理」做了形状过滤、合并同行碎片，但**没有做包含关系去重**：
DBNet 会把同一行拆成「残缺部分行 + 完整行」两个框，两者几何上重叠不到能判重的
程度，于是都被保留下来。
实测 4.mp4 的 24 行里因此留下 4 组这样的重复。

本脚本做两件事：

**① 静止叠加元素剔除。**
   实测发现：24 行里 10 行根本不是板书，而是 **B 站水印**（`宋浩老师官方
   Bilibili`）和**片头标题卡**（`《高等数学》` / `2.0版` / `主讲：宋浩`）。
   根因：YOLOE 的黑板掩码占 88.8% 画面（板面填满画面），水印和标题卡都落在
   掩码**内部**；而它们**静止不动**，所以进了中值底板，DBNet 就在底板上把它们
   检出来了。**任何静止的叠加元素都会被当成板书。**

   判据：该行内容在**全片 >= --static-frac 比例的帧**里都存在且位置不变。
   实测板书内容会随擦写消失（定义域那批只在 157~360s 存在，约 42%），
   而水印/标题卡是 100%，两者分得很开。

**② 包含关系去重。**
   若框 A 基本落在框 B 内，且两者**内容相同或 A 是 B 的一部分**（文字相似度
   高，或视觉 NCC 高），则判为重复，**保留更完整的那份**（文字更长 -> 框更大）。

用法：
    # 先看诊断（不写文件）
    python src/refine_lines.py data/4 --video data/4/4.mp4 --dry-run
    # 确认阈值后落盘
    python src/refine_lines.py data/4 --video data/4/4.mp4
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

# ── 视觉键沿用队友第⑦步的 48x48 灰度 NCC 口径（m3_batch.py 同）──────────
_KEY_N = 32


def _norm_patch(bgr: np.ndarray, n: int = _KEY_N) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(bgr, (n, n), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    s = float(g.std())
    return g / s if s > 1e-6 else g


_LATEX = re.compile(r"\\[a-zA-Z]+")
_LATEX_SYM = re.compile(r"[{}\\$_^~]")
_NOT_WORD = re.compile(r"[^\w\u4e00-\u9fff]")


def norm_text(t: str) -> str:
    """把 OCR 文本归一化成可比较的形式。

    OCR 对同一行公式会给出不同写法（`Df,` / `\\(D_{f},` / `D_f=X,`），
    所以必须先把 LaTeX 语法剥掉再比，否则同一行会被判成不同内容。
    """
    t = _LATEX.sub("", t or "")
    t = _LATEX_SYM.sub("", t)
    t = _NOT_WORD.sub("", t)
    return t.replace("_", "").lower()


def text_sim(a: str, b: str) -> float:
    """归一化文本相似度。先看包含关系（最短也够长时直接算重复），再算编辑相似度。"""
    na, nb = norm_text(a), norm_text(b)
    if not na or not nb:
        return 0.0
    if len(na) >= 4 and len(nb) >= 4 and (na in nb or nb in na):
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def contains_ratio(inner, outer) -> float:
    """inner 框有多大比例落在 outer 框内。"""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    ai = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return (iw * ih) / float(ai) if ai > 0 else 0.0


def overlap_ratio(a, b) -> float:
    """两框交集 / 较小框面积——包含与相交统一成一个量。"""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    small = min(aa, bb)
    return inter / float(small) if small > 0 else 0.0


# ── ① 静止叠加元素：全片存在比例 ──────────────────────────────────────
def presence_profile(video: Path, crops: list[np.ndarray],
                     boxes: list[list[int]], fps: float,
                     thresh: float = 0.45, verbose: bool = True):
    """返回 (t_first, t_last, present_frac)。

    t_first / t_last : 该行**内容**最早 / 最晚出现的时刻
    present_frac     : 它在全片的存在比例

    判据与该行内容的「首次出现」判定一致：拿该行自己的图
    （32x32 归一化灰度）去和每一时刻框内的图做互相关，NCC >= thresh 即算出现。
    """
    keys = [_norm_patch(c) for c in crops]
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dur = total / vfps if vfps > 0 else 0.0
    n = max(2, int(dur * fps))
    ts = np.linspace(0, max(0.0, dur - 1.0 / max(vfps, 1)), n)

    hits = np.zeros((len(boxes), len(ts)), dtype=bool)
    gray = [dict() for _ in boxes]
    seen = 0
    for ti, t in enumerate(ts):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ok, fr = cap.read()
        if not ok or fr is None:
            continue
        seen += 1
        H, W = fr.shape[:2]
        for bi, (x1, y1, x2, y2) in enumerate(boxes):
            # ⚠️ 必须取整：上游（m3_batch/board_lines_batch）的 bbox_native 可能是
            #    浮点（透视反投影的结果天生是浮点），而切片下标只接受整数。
            x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W, x2), min(H, y2)
            if x2c - x1c < 6 or y2c - y1c < 6:
                continue
            patch = fr[y1c:y2c, x1c:x2c]
            if float((_norm_patch(patch) * keys[bi]).mean()) >= thresh:
                hits[bi, ti] = True
                gray[bi][ti] = cv2.resize(
                    cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), (24, 24),
                    interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    cap.release()

    t_first, t_last, frac, flux = [], [], [], []
    for bi in range(len(boxes)):
        row = hits[bi]
        idx = np.where(row)[0]
        t_first.append(float(ts[idx[0]]) if idx.size else None)
        t_last.append(float(ts[idx[-1]]) if idx.size else None)
        frac.append(float(row.mean()))
        # 时间抖动：该行「在场」的相邻帧之间，框内灰度的平均绝对变化（相对自身对比度）
        # 合成上去的图形（水印）逐帧几乎不变 -> 很小；
        # 实拍板书有压缩噪声/阴影/老师走动 -> 大得多。比单纯看存在比例更本质。
        vals = [gray[bi][t] for t in idx if gray[bi].get(t) is not None]
        if len(vals) >= 3:
            a = np.asarray(vals, dtype=np.float32)
            base = float(np.abs(a - a.mean()).mean()) or 1.0
            flux.append(float(np.abs(np.diff(a)).mean() / base))
        else:
            flux.append(None)
    if verbose:
        print(f"  存在比例扫描：{seen} 帧 × {len(boxes)} 行（NCC>={thresh}）")
    return t_first, t_last, frac, flux


# ── ② 包含关系去重 ────────────────────────────────────────────────────
def ui_overlay(box, w, h, frac, band: float, corner: float, corner_y: float,
               min_frac: float):
    """判据三：**播放器 UI / 台标**。

    为什么判据一（存在比例 >= 90%）不够：B 站的**水印**是常驻的（100%），
    但**播放器控制栏**（弹幕开关/设置/全屏/投屏那些图标）会随鼠标自动隐藏，
    存在比例只有 63~75%，**正好卡在 90% 阈值下面逃掉**。

    实测 `5.mp4`：13 个垃圾行全是水印或控制栏，它们的共性是**位置固定**——
    要么在底部条带（cy >= 0.90），要么在右上角（cx >= 0.80 且 cy <= 0.15）。
    而 95 个真板书行的 cy 全都在 [0.17, 0.64]。

    所以用「**位置 + 持续性**」双条件：光看位置不够（板书可能占满整帧），
    光看比例也不够（控制栏只有 63%）。两个一起就非常干净。
    实测这条规则在 `5.mp4` 上命中 9 行、在 `4.mp4` 的 11 行上命中 0 行。
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / max(w, 1)
    cy = (y1 + y2) / 2.0 / max(h, 1)
    in_band = band > 0 and cy >= band
    in_corner = corner > 0 and cx >= corner and cy <= corner_y
    return (in_band or in_corner) and frac >= min_frac


def dedup_containment(idx: list[int], boxes, texts, keys,
                      overlap_thr: float, sim_thr: float, vis_thr: float,
                      names=None, verbose: bool = True):
    """返回 {被丢弃的 idx: (保留的 idx, 原因)}。

    从「内容最完整」的往「最残缺」的扫（文字长度降序）：
    残缺的那份如果和已保留的某份重叠且内容一致/被包含，就丢掉。
    这样天然保证同一组重复里留下最长的那份。
    """
    order = sorted(idx, key=lambda i: (-len(norm_text(texts[i])),
                                       -(boxes[i][2] - boxes[i][0]) *
                                       (boxes[i][3] - boxes[i][1])))
    drop: dict[int, tuple[int, str]] = {}
    kept: list[int] = []
    for i in order:
        hit = None
        for k in kept:
            ov = overlap_ratio(boxes[i], boxes[k])
            if ov < overlap_thr:
                continue
            ts = text_sim(texts[i], texts[k])
            vs = (float((keys[i] * keys[k]).mean())
                  if keys[i].shape == keys[k].shape else 0.0)
            if ts >= sim_thr or vs >= vis_thr:
                hit = (k, f"重叠{ov:.0%}/文字{ts:.2f}/视觉{vs:.2f}")
                break
        if hit is None:
            kept.append(i)
        else:
            drop[i] = hit
    if verbose:
        lb = (lambda j: names[j]) if names is not None else (lambda j: f"#{j}")
        for i, (k, why) in drop.items():
            print(f"    丢 {lb(i)} -> 保留 {lb(k)}   ({why})")
    return drop


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="行表后处理：剔静止叠加元素 + 包含关系去重")
    ap.add_argument("lines_dir", help="m3_batch.py 的输出目录（含 lines.json 与 lines/）")
    ap.add_argument("--video", required=True, help="原视频（用于扫存在比例）")
    ap.add_argument("--fps", type=float, default=1.0, help="存在比例采样率（默认 1fps）")
    ap.add_argument("--static-frac", type=float, default=0.90,
                    help="【判据一】内容存在比例 >= 此值判为静止叠加（水印/台标），默认 0.90")
    ap.add_argument("--intro-t", type=float, default=-1.0,
                    help="【判据二，默认关闭(-1)】t_first <= 此值（秒）表示视频一开始就在"
                         "画面上。⚠️ **实测这个判据是错的**：4.mp4 开头 156s 老师就在黑板上"
                         "写了标题《高等数学》2.0版 主讲：宋浩，157s 擦掉开讲 —— 那是真板书，"
                         "却被这条判据当成'片头图形卡'删掉了。留着仅供实验")
    ap.add_argument("--intro-until", type=float, default=0.6,
                    help="【判据二】且 t_last <= 此比例×时长（即中途就消失了），默认 0.6")
    ap.add_argument("--presence-ncc", type=float, default=0.45,
                    help="判「这一行此刻在不在」的 NCC 阈值（默认 0.45）")
    ap.add_argument("--overlap", type=float, default=0.60,
                    help="两框交集/较小框面积 >= 此值才算候选重复（默认 0.60）")
    ap.add_argument("--text-sim", type=float, default=0.72,
                    help="归一化文本相似度 >= 此值判为同内容（默认 0.72）")
    ap.add_argument("--vis-ncc", type=float, default=0.72,
                    help="视觉 NCC >= 此值判为同内容（默认 0.72）")
    ap.add_argument("--ui-band", type=float, default=0.90,
                    help="【判据三】底部条带阈值 cy>=此值 且存在比例>=--ui-min-frac "
                         "判为播放器 UI（0 关闭，默认 0.90）")
    ap.add_argument("--ui-corner", type=float, default=0.80,
                    help="【判据三】右上角阈值 cx>=此值（默认 0.80，0 关闭）")
    ap.add_argument("--ui-min-frac", type=float, default=0.50,
                    help="【判据三】位置命中时还要求的最小存在比例（默认 0.50）")
    ap.add_argument("--dry-run", action="store_true", help="只打印诊断，不写文件")
    ap.add_argument("--prune", action="store_true",
                    help="清理：删掉被剔除的行图，并把 lines.json/ocr.json 精简成"
                         "只剩保留的行（被剔除的审计信息收进顶层 `dropped` 字段，"
                         "不丢信息）")
    ap.add_argument("--only-id", default=None, help="只处理这些 id，逗号分隔（调试）")
    args = ap.parse_args(argv)

    lines_dir = Path(args.lines_dir)
    video = Path(args.video)
    if not video.exists():
        print(f"[错误] 找不到视频 {video}")
        return 2
    tbl_p = lines_dir / "lines.json"
    ocr_p = lines_dir / "ocr.json"
    if not tbl_p.exists():
        print(f"[错误] 找不到 {tbl_p}")
        return 2
    tbl = json.loads(tbl_p.read_text(encoding="utf-8"))
    rows = tbl["lines"]
    ocr, od = {}, None
    if ocr_p.exists():
        od = json.loads(ocr_p.read_text(encoding="utf-8"))
        ocr = {r["id"]: r for r in od["lines"]}
    images, texts, boxes = [], [], []
    keep_idx = []
    only = None
    if args.only_id:
        only = {int(x) for x in str(args.only_id).split(",") if x.strip()}
    for i, r in enumerate(rows):
        if only is not None and r["id"] not in only:
            continue
        img = cv2.imread(str(lines_dir / r["image"]))
        if img is None:
            continue
        images.append(img)
        texts.append((ocr.get(r["id"]) or {}).get("text", ""))
        boxes.append(r["bbox_native"])
        keep_idx.append(i)
    N = len(images)
    print("=" * 70)
    print(f"行目录 : {lines_dir}")
    print(f"视频   : {video}")
    print(f"行数   : {N}")
    print("=" * 70)

    # ── ① 静止叠加元素 ──
    print("\n[① 静止叠加元素剔除]")
    tf, tl, frac, flux = presence_profile(video, images, boxes, args.fps,
                                          thresh=args.presence_ncc)
    dur = 0.0
    _c = cv2.VideoCapture(str(video))
    _f = _c.get(cv2.CAP_PROP_FPS) or 25.0
    _n = int(_c.get(cv2.CAP_PROP_FRAME_COUNT))
    FRAME_W = int(_c.get(cv2.CAP_PROP_FRAME_WIDTH))
    FRAME_H = int(_c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # ⚠️ CAP_PROP_FRAME_WIDTH/HEIGHT 在某些容器/后端会返回 0，而且不 open
    #    也不报错。这两个值直接喂给判据三的位置计算：
    #    若 h==0，ui_overlay 里 cy=(y1+y2)/2/max(h,1) 会变成几十上百，
    #    `cy >= ui_band(0.9)` 恒真 -> **所有 frac>=ui_min_frac 的行会被
    #    静默判成播放器 UI 删掉**（大规模误删，无任何提示）。
    #    所以以「真读一帧的 shape」为准，读不到就直接失败。
    _ok, _fr = _c.read()
    _c.release()
    if _ok and _fr is not None:
        FRAME_H, FRAME_W = _fr.shape[:2]
    if FRAME_W <= 0 or FRAME_H <= 0:
        print("[错误] 读不出视频尺寸，判据三无法工作")
        return 2
    dur = _n / _f if _f > 0 else 0.0
    intro_cut = args.intro_until * dur

    print()
    print("  %-16s %8s %8s %8s %8s  %s"
          % ("行", "t_first", "t_last", "存在比例", "时间抖动", "OCR"))
    static, intro, ui = set(), set(), set()
    for i in range(N):
        gi = keep_idx[i]
        if frac[i] >= args.static_frac:
            mark = "  <== 静止叠加(水印)"
            static.add(gi)
        elif ui_overlay(boxes[i], FRAME_W, FRAME_H, frac[i], args.ui_band,
                        args.ui_corner, 0.15, args.ui_min_frac):
            mark = "  <== 播放器UI(位置)"
            ui.add(gi)
        elif (args.intro_t >= 0 and tf[i] is not None and tf[i] <= args.intro_t
              and tl[i] is not None and tl[i] <= intro_cut):
            mark = "  <== 片头叠加"
            intro.add(gi)
        else:
            mark = ""
        print("  %-16s %7s %7s %7.0f%% %8s  %-30s%s"
              % (rows[gi]["image"],
                 ("%.0fs" % tf[i]) if tf[i] is not None else "?",
                 ("%.0fs" % tl[i]) if tl[i] is not None else "?",
                 100 * frac[i],
                 ("%.3f" % flux[i]) if flux[i] is not None else "?",
                 texts[i][:30], mark))
    print(f"\n  【判据一】存在比例 >= {args.static_frac:.0%}   -> 静止叠加 {len(static)} 行")
    if args.intro_t >= 0:
        print(f"  【判据二】t_first <= {args.intro_t:.0f}s 且 t_last <= {intro_cut:.0f}s"
              f"   -> 片头叠加 {len(intro)} 行")
    else:
        print("  【判据二】已关闭（实测它在 4.mp4 上会把真板书标题删掉）")
    if args.ui_band > 0 or args.ui_corner > 0:
        print(f"  【判据三】cy>={args.ui_band:.2f} 或 "
              f"(cx>={args.ui_corner:.2f} 且 cy<=0.15)，"
              f"且存在比例>={args.ui_min_frac:.0%}"
              f"   -> 播放器UI {len(ui)} 行")
    overlay = static | intro | ui
    print(f"  合计剔除 {len(overlay)}/{N} 行")

    # ── ② 包含关系去重 ──
    print("\n[② 包含关系去重]  （只在非静止叠加的行之间做）")
    surv = [i for i in range(N) if keep_idx[i] not in overlay]
    keys = [_norm_patch(images[i]) for i in range(N)]
    sub_boxes = [boxes[i] for i in surv]
    sub_texts = [texts[i] for i in surv]
    sub_keys = [keys[i] for i in surv]
    drop_local = dedup_containment(list(range(len(surv))), sub_boxes, sub_texts,
                                   sub_keys, args.overlap, args.text_sim,
                                   args.vis_ncc,
                                   names=[rows[keep_idx[i]]["image"].replace(".png", "")
                                          for i in surv])
    dup = {keep_idx[surv[j]] for j in drop_local}
    dup_keep = {keep_idx[surv[j]]: keep_idx[surv[k]]
                for j, (k, _) in drop_local.items()}
    print(f"  丢掉 {len(dup)} 行重复")

    # ⚠️ 这里必须装**全局行号 gi**（= keep_idx[i]），不能装局部下标 i。
    #    下游一律按 gi 用：`rows[i]["id"]`、`rows[i]["image"]`、
    #    `tf[keep_idx.index(i)]`。装了 li 的话——
    #      · 只要有一行图读不出来（keep_idx != range(N)），kept_ids 就会
    #        混进已删行的 id、漏掉真实保留的 id（数量对、身份错，最难发现）；
    #      · `keep_idx.index(i)` 会抛 ValueError。
    #    这是和「ui 条件写漏」同一族的索引口径 bug。
    kept = [keep_idx[i] for i in range(N) if keep_idx[i] not in overlay
            and keep_idx[i] not in dup]
    print(f"\n  最终保留 {N} -> {len(kept)} 行")

    # ── 落盘 ──
    for i, r in enumerate(rows):
        if i not in keep_idx:
            r["keep"] = False
            r["drop_reason"] = "image_missing"
            continue
        li = keep_idx.index(i)
        r["present_frac"] = round(frac[li], 4)
        r["t_first"] = tf[li]
        r["t_last"] = tl[li]
        r["temporal_flux"] = round(flux[li], 4) if flux[li] is not None else None
        # ⚠️ 这里必须把 ui 也列进条件。我第一版只改了 drop_reason 的表达式、
        # 忘了加 `or i in ui`，结果 5 行播放器 UI 全落到 else 分支 keep=True，
        # 于是 kept_ids 记 62 行、lines 里却有 67 行，对不上。
        if i in static or i in ui:
            r["keep"] = False
            r["drop_reason"] = "static_overlay" if i in static else "player_ui"
        elif i in intro:
            r["keep"] = False
            r["drop_reason"] = "intro_overlay"
        elif i in dup:
            r["keep"] = False
            r["drop_reason"] = "duplicate_of_%d" % (rows[dup_keep[i]]["id"])
        else:
            r["keep"] = True
            r["drop_reason"] = None
    if not args.dry_run:
        tbl["refine"] = {
            "static_frac": args.static_frac, "presence_ncc": args.presence_ncc,
            "intro_t": args.intro_t, "intro_until": args.intro_until,
            "overlap": args.overlap, "text_sim": args.text_sim,
            "vis_ncc": args.vis_ncc, "n_before": N, "n_kept": len(kept),
            # 判据三的参数也要记 —— 否则换个 --ui-band 重跑之后，
            # 从 lines.json 里看不出这 N 行是按什么参数删的
            "fps": args.fps, "ui_band": args.ui_band,
            "ui_corner": args.ui_corner, "ui_min_frac": args.ui_min_frac,
        }
        tbl["kept_ids"] = [rows[i]["id"] for i in kept]
        tbl_p.write_text(json.dumps(tbl, ensure_ascii=False, indent=2),
                         encoding="utf-8")
        for lid, r in ocr.items():
            row = next((x for x in rows if x["id"] == lid), None)
            if row:
                r["keep"] = row["keep"]
                r["drop_reason"] = row["drop_reason"]
                r["present_frac"] = row.get("present_frac")
                r["t_first"] = row.get("t_first")
                r["t_last"] = row.get("t_last")
                r["temporal_flux"] = row.get("temporal_flux")
        if od is not None:      # 没有 ocr.json 时不能无条件写 od
            od["n_kept"] = len(kept)
            od["kept_ids"] = [rows[i]["id"] for i in kept]
        ocr_p.write_text(json.dumps(od, ensure_ascii=False, indent=2),
                         encoding="utf-8")
        # ── --prune：删掉被剔除的行图，并把两个表精简成只剩保留的行 ──
        if args.prune:
            dropped = [r for r in rows if not r.get("keep")]
            for r in dropped:
                f = lines_dir / r["image"]
                if f.exists():
                    f.unlink()
            keep_rows = [r for r in rows if r.get("keep")]
            tbl["lines"] = keep_rows
            tbl["dropped"] = dropped          # 审计信息保留在顶层，不丢
            tbl["n_lines"] = len(keep_rows)
            tbl_p.write_text(json.dumps(tbl, ensure_ascii=False, indent=2),
                             encoding="utf-8")
            d_ids = {d["id"] for d in dropped}
            od["lines"] = [r for r in od.get("lines", []) if r["id"] not in d_ids]
            od["n_lines"] = len(od["lines"])
            od["dropped"] = [{"id": d["id"], "reason": d.get("drop_reason")}
                             for d in dropped]
            ocr_p.write_text(json.dumps(od, ensure_ascii=False, indent=2),
                             encoding="utf-8")
            print(f"\n  [--prune] 删掉 {len(dropped)} 张被剔除的行图，"
                  f"两张表精简为 {len(keep_rows)} 行（审计信息收进 dropped 字段）")
        print(f"\n  已更新 {tbl_p}")
        print(f"  已更新 {ocr_p}")
        print(f"  ===== 最终 {len(kept)} 行板书 =====")
        for rank, i in enumerate(kept, 1):
            r = rows[i]
            print("  %2d. %-16s t=%-6s %4d%% %dx%-4d  %s"
                  % (rank, r["image"],
                     ("%.0fs" % tf[keep_idx.index(i)])
                     if tf[keep_idx.index(i)] is not None else "?",
                     100 * frac[keep_idx.index(i)], r["w"], r["h"],
                     texts[keep_idx.index(i)]))
    else:
        print("\n  （--dry-run，未写文件）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

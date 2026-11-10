"""page_dedup.py —— 收尾去重：同一块板上两页内容相同（或一页被另一页包含）→ 只留内容全的那页。

为什么
======
擦板判定会被遮挡骗：老师指着板讲、学生从板前走过，粉笔被挡住的那几秒在累积器里
就是「墨迹被移除」。data/2 整课里 b01e01 在 3268s / 3772s / 3838s 三次误判擦板，
板上内容一个字没变，却交付了 s01~s04 四张几乎一样的页（下游 OCR 读四遍、
⑥ 分节还得再去重）。运行时的续页判定只在新页**开页那一刻**跟闭页环比，
误判后新页一开始几乎是空的（人还挡着），比不上；之后就再也没人比。

本步在 boards.json 落盘后，对每块板的页两两比**成品图**（不只相邻页：几秒的残片
夹在中间时，它两边的真重复照样要并）：

- SIFT + RANSAC 内点足够多（同一板面、同一批字）；
- 按单应对齐后**逐格**比墨迹：墨迹少的那页必须被另一页包含——它有字的格子里，
  对不上的（改写过）加上另一页没有的（被擦掉）≤8%。一样的页、续写的页都满足；
  部分擦除后改写的页过不了（只比整体覆盖率骗得过，同几行位置换写别的字照样大面积重叠）；
- 只活了不到 30 s 的页放宽到 20%（假翻页的残片，路过的人会造成几格冲突）；
- 满足 → 留独有字格多的那页（内容更全），另一页挪到 ``boards_dup/``、记 ``duplicate_of``，
  留下那页的时间范围扩到两页的并集。

用法
====
    python steps/01_wholeboard_capture/page_dedup.py <V>       # 原地改 <V>/boards.json
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from dedup_states import _ink

# data/2 实测：内容不同的页内点 0~9；真重复 124~508（稀疏页少：两行字的 b01e01_s01 ⊂ s02
# 只有 124）。门槛只用来排除「根本不是同一块板面」，留足余量；同一板面上
# 是不是同一内容由下面的逐格包含判定（部分擦除改写的页 165 内点，靠它拒掉）。
MIN_INLIERS = 60
MIN_RATIO = 0.15
CELL_CORR = 0.6          # 一格两边墨迹相关系数 ≥0.6 算一致
CELL_INK = 0.01          # 一格模糊墨迹均值 ≥0.01 算有字
# 并页后丢掉的格子（冲突 + 少的那页独有）≤ 少的那页有字格的 8%。data/2 真重复 0.00~0.01；
# 合成测试只改写一行 = 0.10、改写半板 = 0.23。宁可漏并（⑥ 通读分节还会去重），不许丢字。
MAX_LOST = 0.08
# 只活了几秒的页（data/2 慢擦误触发：b00e00_s02 5 s、s05 6 s）几乎都是假翻页的残片，
# 放宽：路过的人会造成几格冲突（s04/s05 丢格 0.125）。
SHORT_PAGE_S = 30.0
MAX_LOST_SHORT = 0.2


def _ink_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 90)).astype(np.uint8)


def _match(a: np.ndarray, b: np.ndarray):
    """SIFT + RANSAC：返回 (内点数, 内点比例, b→a 的单应)。"""
    clahe = cv2.createCLAHE(2.0, (8, 8))
    ga = clahe.apply(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY))
    gb = clahe.apply(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    sift = cv2.SIFT_create(nfeatures=800)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return 0, 0.0, None
    good = [m for m, n in cv2.BFMatcher().knnMatch(db, da, k=2)
            if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0, 0.0, None
    src = np.float32([kb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([ka[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inl = int(mask.sum()) if mask is not None else 0
    # 按**较少**那页的特征点算比例：稀疏页（两行字）被满页包含时，
    # 按满页算永远过不了门槛（data/2 b01e01_s01⊂s02：124 内点 / 满页特征）
    return inl, inl / max(min(len(ka), len(kb)), 1), H


def cell_compare(a: np.ndarray, b: np.ndarray, H, grid=(6, 16)) -> dict:
    """b 按 H 对齐到 a 后逐格比墨迹，数四类格子：

    ``agree``（两边都有字且一致）、``conflict``（两边都有字但对不上 = 改写过）、
    ``only_a`` / ``only_b``（只有一边有字 = 擦掉了或续写了）。

    只看整体覆盖率骗得过：同几行位置换写别的字，膨胀后照样大面积重叠（合成测试：
    后半板全部重写，双向覆盖仍 0.87/0.89）。逐格算模糊墨迹的相关系数，改写过的
    格子相关性掉到 0.3 以下。
    """
    ma = _ink_mask(a).astype(np.float32)
    mb = cv2.warpPerspective(_ink_mask(b), H, (a.shape[1], a.shape[0]),
                             flags=cv2.INTER_NEAREST).astype(np.float32)
    ma = cv2.GaussianBlur(ma, (0, 0), 2.0)
    mb = cv2.GaussianBlur(mb, (0, 0), 2.0)
    h, w = ma.shape
    rows, cols = grid
    n = {"agree": 0, "conflict": 0, "only_a": 0, "only_b": 0}
    for r in range(rows):
        for c in range(cols):
            ya, yb = r * h // rows, (r + 1) * h // rows
            xa, xb = c * w // cols, (c + 1) * w // cols
            pa, pb = ma[ya:yb, xa:xb].ravel(), mb[ya:yb, xa:xb].ravel()
            ia, ib = pa.mean() >= CELL_INK, pb.mean() >= CELL_INK
            if ia and ib:
                same = (pa.std() > 1e-6 and pb.std() > 1e-6
                        and float(np.corrcoef(pa, pb)[0, 1]) >= CELL_CORR)
                n["agree" if same else "conflict"] += 1
            elif ia:
                n["only_a"] += 1
            elif ib:
                n["only_b"] += 1
    return n


def same_page(a, b, max_lost: float = MAX_LOST) -> tuple[bool, dict]:
    """两页是否同一内容（任一方向的单纯重复 / 包含）。"""
    if a is None or b is None:
        return False, {}
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    inl, ratio, H = _match(a, b)
    ev = {"inliers": inl, "ratio": round(ratio, 4),
          "ink_a": round(_ink(a), 4), "ink_b": round(_ink(b), 4)}
    if inl < MIN_INLIERS or ratio < MIN_RATIO or H is None:
        return False, ev
    n = cell_compare(a, b, H)
    # 字少的那页必须被另一页「包含」：它有字的格子里，冲突的 + 另一页没有的 ≤ max_lost。
    # 一样的页、续写的页（b = a + 新写的几行）都满足；部分擦除改写的页冲突格多，不满足。
    # 「字少」按格子数判，不按总墨迹：裁框偏了的页会把板框/边缘算成墨迹（data/2
    # b00e00_s02 墨迹是 s01 的 4 倍，内容反而少）。
    a_more = n["only_a"] >= n["only_b"]
    small_only = n["only_b"] if a_more else n["only_a"]
    small_inked = n["agree"] + n["conflict"] + small_only
    lost = (n["conflict"] + small_only) / max(1, small_inked)
    ev.update(n)
    ev["lost"] = round(lost, 3)
    ev["keep"] = "a" if a_more else "b"
    return small_inked > 0 and lost <= max_lost, ev


#: contained()：细笔画（白顶帽）掩码、6×16 格、对方笔画膨胀 2 px 后盖住本格 ≥50% 才算还在。
#: data/2 选图（ev4）同内容的 7 对：丢格 0~5.6%；合成「右侧 30% 改写」：13~19%，
#: 「右侧 15% 改写」3~9%——改得比这更少的分不出来，阈值取 6%，宁可漏并。
STROKE_DILATE = 2
STROKE_COVER = 0.5
STROKE_MIN_PX = 40
MAX_LOST_STROKE = 0.06


def _strokes(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    return (th > 35).astype(np.uint8)


def contained(a, b, grid=(6, 16)) -> tuple[float, dict]:
    """a 的字有多少**不在** b 里（0 = a ⊆ b）。单向：b 多写的字不影响。

    same_page 的逐格相关在两张不同时刻的单帧之间太严：同一板面 77 格里 14 格「冲突」
    （光照、模糊、裁框差几像素），data/2 ev4 七对明显重复一对都没并上。这里只问 a 的
    每一笔在 b 里附近有没有笔画；a 有字、却落在 b 画面以外的格子也算丢（b 没拍到）。
    """
    if a is None or b is None:
        return 1.0, {}
    if a.shape[:2] != b.shape[:2]:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    inl, ratio, H = _match(a, b)
    ev = {"inliers": inl, "ratio": round(ratio, 4)}
    if inl < MIN_INLIERS or ratio < MIN_RATIO or H is None:
        return 1.0, ev
    h, w = a.shape[:2]
    sa = _strokes(a)
    sb = cv2.warpPerspective(_strokes(b), H, (w, h), flags=cv2.INTER_NEAREST)
    db = cv2.dilate(sb, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * STROKE_DILATE + 1, 2 * STROKE_DILATE + 1)))
    cover = cv2.warpPerspective(np.ones(b.shape[:2], np.uint8), H, (w, h),
                                flags=cv2.INTER_NEAREST)
    rows, cols = grid
    n = {"had": 0, "lost": 0, "out": 0}
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * h // rows, (r + 1) * h // rows),
                  slice(c * w // cols, (c + 1) * w // cols))
            na = int(sa[sl].sum())
            if na < STROKE_MIN_PX:
                continue
            n["had"] += 1
            # 裁框差几像素时边上一圈格子只被盖住一部分：过半在画面里就只比画面里的那部分笔画
            inside = sa[sl] & cover[sl]
            if cover[sl].mean() < 0.5 or inside.sum() < STROKE_MIN_PX // 2:
                n["out"] += 1
            elif (inside & db[sl]).sum() / inside.sum() < STROKE_COVER:
                n["lost"] += 1
    ev.update(n)
    if not n["had"]:
        return 0.0, ev
    lost = (n["lost"] + n["out"]) / n["had"]
    ev["lost_frac"] = round(lost, 3)
    return lost, ev


def dedup_boards(v: Path, log=print) -> int:
    """原地改 <v>/boards.json，返回并掉的页数。"""
    bj = v / "boards.json"
    doc = json.loads(bj.read_text(encoding="utf-8"))
    pages = doc.get("boards") or []
    by_tag: dict[str, list[dict]] = {}
    for p in pages:
        tag = str(p.get("stem") or "").rsplit("_s", 1)[0]
        by_tag.setdefault(tag, []).append(p)
    dropped: list[dict] = []
    def _img(p):
        return cv2.imread(str(v / str(p["image"]))) if p.get("image") else None

    def _short(p):
        t0, t1 = p.get("t_start"), p.get("t_done")
        return t0 is not None and t1 is not None and float(t1) - float(t0) < SHORT_PAGE_S

    for tag, lst in by_tag.items():
        lst.sort(key=lambda p: (p.get("state_id") or 0))
        # 不只比相邻页：一张几秒的残片夹在中间时，它两边的真重复就比不到了
        # （data/2 b00e00 s01 ⊃ s03，中间隔着 5 s 的 s02）。每并一次从头再比。
        merged = True
        while merged:
            merged = False
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    a, b = lst[i], lst[j]
                    lim = MAX_LOST_SHORT if (_short(a) or _short(b)) else MAX_LOST
                    ok, ev = same_page(_img(a), _img(b), max_lost=lim)
                    if not ok:
                        continue
                    keep, drop = (a, b) if ev["keep"] == "a" else (b, a)
                    log(f"  ⇢ {a['stem']} 与 {b['stem']} 内容相同（内点 {ev['inliers']}，"
                        f"丢格 {ev['lost']:.2f}）→ 留 {keep['stem']}")
                    drop["keep"] = False
                    drop["drop_reason"] = "duplicate"
                    drop["duplicate_of"] = keep["stem"]
                    drop["dedup"] = ev
                    for k, pick in (("t_start", min), ("t_done", max),
                                    ("t_last_change", max)):
                        vals = [x for x in (a.get(k), b.get(k)) if x is not None]
                        if vals:
                            keep[k] = pick(vals)
                    keep.setdefault("merged_pages", []).append(drop["stem"])
                    dropped.append(drop)
                    lst.remove(drop)
                    merged = True
                    break
                if merged:
                    break
    if not dropped:
        return 0
    dup_dir = v / "boards_dup"
    dup_dir.mkdir(exist_ok=True)
    for a in dropped:
        for k in ("image", "image_ocr", "image_src", "image_revealed"):
            rel = a.get(k)
            if rel and (v / rel).is_file():
                shutil.move(str(v / rel), str(dup_dir / Path(rel).name))
            a[k] = None
        ink = v / "boards" / f"{a['stem']}_ink.png"
        if ink.is_file():
            shutil.move(str(ink), str(dup_dir / ink.name))
    keep_ids = {id(a) for a in dropped}
    doc["boards"] = [p for p in pages if id(p) not in keep_ids]
    doc.setdefault("dropped_pages", []).extend(dropped)
    doc["n_boards"] = len(doc["boards"])
    bj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(dropped)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("workdir", type=Path)
    a = ap.parse_args(argv)
    n = dedup_boards(a.workdir.resolve())
    print(f"收尾去重：并掉 {n} 页重复")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

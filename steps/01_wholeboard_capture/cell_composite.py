#!/usr/bin/env python
"""按 cell_segment.py 的切页逐格拼整板图：每格取「擦之前最后一次看得见」的那一帧。

不修补：整页都没露出过的格子留着原样（选中底图里的样子，多半是人），并在
``unseen_cells`` / ``complete_frac`` 里报出来，交给下游决定。

    python cell_composite.py --cells data/2_cells/cells.npz --video data/2/2.mp4 \\
        --boxes ... --frames ... --tracks ... --out data/2_cells/v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from board_io import load_boxes, nearest_box, stroke_ink  # noqa: E402
from boardloc import board_homography, rect_quad  # noqa: E402
from cell_segment import Params, observations, segment  # noqa: E402
from cell_timeline import BOX_PAD, COLS, ROWS  # noqa: E402
from select_state_images import CANVAS, _cabinet_map, _panel_for  # noqa: E402

#: 擦板开始前留这么多秒，不拿正在擦的帧
CUT_MARGIN = 3.0
#: 每格只在页末这么长的时间里找最后一次露脸；更早的那次可能还没写完
LOOKBACK = 900.0
#: 一页最多读这么多帧（贪心覆盖），其余格子找已读帧里最晚可见的
MAX_FRAMES = 24
#: 页里有字的格子少于这么多 → 擦后残迹 / 误切，不出图
MIN_PAGE_CELLS = 12


def plan_frames(valid_tc: np.ndarray, ts: np.ndarray, lo: float, hi: float):
    """valid_tc (T,R,C) bool → (每格选中的帧号 (R,C)，-1 = 窗口内没露过；用到的帧号列表)。

    先给每格找窗口内最晚的可见帧；用到的帧超过 MAX_FRAMES 时贪心地挑覆盖最多的晚帧，
    剩下的格子退到已选帧里它最晚可见的那张。
    """
    idx = np.where((ts >= max(lo, hi - LOOKBACK)) & (ts <= hi))[0]
    pick = np.full(valid_tc.shape[1:], -1, np.int64)
    if not len(idx):
        return pick, []
    sub = valid_tc[idx]                                    # (n,R,C)
    seen = sub.any(0)
    last = len(idx) - 1 - np.argmax(sub[::-1], axis=0)    # 每格最晚可见的位置
    want = np.unique(last[seen])
    if len(want) <= MAX_FRAMES:
        pick[seen] = idx[last[seen]]
        return pick, sorted(idx[want].tolist())
    chosen: list[int] = []
    left = seen.copy()
    while left.any() and len(chosen) < MAX_FRAMES:
        # 覆盖数 × 晚的优先：同样能盖住的，取更接近页末的
        gain = (sub & left).sum((1, 2)) * (1.0 + 0.5 * np.arange(len(idx)) / len(idx))
        j = int(np.argmax(gain))
        if gain[j] <= 0:
            break
        chosen.append(j)
        left &= ~sub[j]
    ch = np.array(sorted(chosen))
    vs = sub[ch]                                           # (k,R,C)
    has = vs.any(0)
    lastk = len(ch) - 1 - np.argmax(vs[::-1], axis=0)
    pick[has] = idx[ch[lastk[has]]]
    return pick, sorted(idx[ch].tolist())


def _align(base_g: np.ndarray, g: np.ndarray) -> np.ndarray:
    """平移对齐到底图（四角每帧抖几个像素，逐格拼会错缝）。"""
    try:
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = cv2.findTransformECC(base_g.astype(np.float32), g.astype(np.float32), warp,
                                       cv2.MOTION_TRANSLATION,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3),
                                       None, 1)
        if np.abs(warp[:, 2]).max() > 12:
            return np.eye(2, 3, dtype=np.float32)
        return warp
    except cv2.error:
        return np.eye(2, 3, dtype=np.float32)


class Warper:
    def __init__(self, video, boxes_json, frames_json, tracks_json):
        self.boxes = load_boxes(Path(boxes_json))
        tracks = json.loads(Path(tracks_json).read_text(encoding="utf-8"))
        self.cabinets = {k: [float(v) for v in r["box"]] for k, r in tracks["cabinets"].items()}
        self.by_cab: dict[str, list] = {}
        for f in json.loads(Path(frames_json).read_text(encoding="utf-8"))["frames"]:
            self.by_cab.setdefault(f["cabinet"], []).append(f)
        for v in self.by_cab.values():
            v.sort(key=lambda x: x["t"])
        self.cmap = _cabinet_map(self.boxes, self.cabinets)
        os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")   # 随机跳帧的解码告警刷屏
        self.cap = cv2.VideoCapture(str(video))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25

    def canvas(self, tag: str, t: float):
        """与 cell_timeline 同一套四角 → 规范画布；读不到返回 None。"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * self.fps)))
        ok, frame = self.cap.read()
        if not ok:
            return None
        cab = self.cmap.get(tag)
        cab_box = self.cabinets.get(cab, [0, 0, frame.shape[1], frame.shape[0]])
        bx = nearest_box(self.boxes.get(tag, []), t, 4.0)
        target_y = (bx[1] + bx[3]) / 2 if bx is not None else (cab_box[1] + cab_box[3]) / 2
        pq = _panel_for(self.by_cab.get(cab, []), cab, t, target_y, cab_box)
        if pq is None:
            if bx is None:
                return None
            pq = rect_quad(bx[0] + BOX_PAD[0], bx[1] + BOX_PAD[1],
                           bx[2] + BOX_PAD[2], bx[3] + BOX_PAD[3])
        return cv2.warpPerspective(frame, board_homography(pq, CANVAS), CANVAS)


def compose(warper: Warper, tag: str, pick: np.ndarray, frames: list[int], ts: np.ndarray):
    W, H = CANVAS
    ch, cw = H // ROWS, W // COLS
    imgs = {}
    for j in frames:
        c = warper.canvas(tag, float(ts[j]))
        if c is not None:
            imgs[j] = c
    if not imgs:
        return None, 0
    # 底图 = 覆盖格子最多的那帧；其余帧平移对齐到它再按格贴
    counts = {j: int((pick == j).sum()) for j in imgs}
    base_j = max(counts, key=lambda j: (counts[j], j))
    out = imgs[base_j].copy()
    base_g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    aligned = {base_j: out}
    for j, im in imgs.items():
        if j != base_j and counts[j]:
            warp = _align(base_g, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
            aligned[j] = cv2.warpAffine(im, warp, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderMode=cv2.BORDER_REPLICATE)
    filled = 0
    for r in range(ROWS):
        for c in range(COLS):
            j = int(pick[r, c])
            if j in aligned:
                filled += 1
                if j != base_j:
                    out[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw] = \
                        aligned[j][r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
    return out, filled


def pages_for(events: list[dict], duration: float):
    """切页事件 → [(lo, hi)]：hi 取这次擦板最早被擦的格子之前 CUT_MARGIN 秒。"""
    evs = sorted((e for e in events if e.get("name") in ("erase", "swap")),
                 key=lambda e: e["t"])
    out, lo = [], 0.0
    for e in evs:
        first = float(e.get("t_first", e["t"]))
        out.append((lo, max(lo, first - CUT_MARGIN)))
        lo = float(e["t"])
    out.append((lo, duration))
    return out


#: 复核：擦前那页的有字格在擦后还留着这么多（可平移）→ 不是擦板
KEEP_SELF = 0.65
#: 擦后在同柜另一块板上找到这么多 → 推拉板换位
KEEP_SIBLING = 0.65
#: 擦后取多长时间拼「擦后」图（人走开、格子都露出来）
AFTER_S = 120.0
BEFORE_MIN_S = 60.0
#: 擦前图（6×16 格）有字格少于这么多 → 本来就是空板
MIN_BEFORE_CELLS = 6


def _ink_cells(img, grid=(6, 16)) -> int:
    from page_dedup import CELL_INK, _ink_mask
    if img is None:
        return 0
    m = cv2.GaussianBlur(_ink_mask(img).astype(np.float32), (0, 0), 2.0)
    h, w = m.shape
    r, c = grid
    return int((m[:h // r * r, :w // c * c].reshape(r, h // r, c, w // c).mean((1, 3))
                >= CELL_INK).sum())


def kept_frac(before, after, grid=(6, 16)) -> tuple[float, dict]:
    """擦前那页的字在擦后图里还留着多少（SIFT 对齐，容许整体平移 / 换框 / 推拉板滑动）。

    只把「对齐后落在擦后画面里、那里却没字」的格子算丢：推拉板滑动、四角换成板框时
    画布会平移，滑出画面的那几行字没被擦。两边都有字但对不上（page_dedup 的 conflict）
    也不算丢——拼图接缝、粉笔反光会让相关系数掉下去，真擦后重写的板 SIFT 根本对不上。
    """
    from page_dedup import CELL_INK, MIN_INLIERS, _ink_mask, _match
    if before is None or after is None:
        return 0.0, {}
    inl, _, H = _match(before, after)                      # H: after → before
    if inl < MIN_INLIERS or H is None:
        return 0.0, {"inliers": inl}
    h, w = before.shape[:2]
    ma = cv2.GaussianBlur(_ink_mask(before).astype(np.float32), (0, 0), 2.0)
    mb = cv2.GaussianBlur(cv2.warpPerspective(_ink_mask(after), H, (w, h),
                                              flags=cv2.INTER_NEAREST).astype(np.float32),
                          (0, 0), 2.0)
    cover = cv2.warpPerspective(np.ones(after.shape[:2], np.uint8), H, (w, h),
                                flags=cv2.INTER_NEAREST)
    rows, cols = grid
    n = {"had": 0, "kept": 0, "lost": 0, "out": 0}
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * h // rows, (r + 1) * h // rows),
                  slice(c * w // cols, (c + 1) * w // cols))
            if ma[sl].mean() < CELL_INK:
                continue
            n["had"] += 1
            if cover[sl].mean() < 0.9:
                n["out"] += 1
            elif mb[sl].mean() >= CELL_INK:
                n["kept"] += 1
            else:
                n["lost"] += 1
    return 1.0 - n["lost"] / max(1, n["had"]), {"inliers": inl, **n}


class Pages:
    """一块板的观测 + 读图：按时间窗拼「擦前」「擦后」图。"""

    def __init__(self, cells, warper: Warper, p: Params, debug: Path | None = None):
        self.debug = debug
        if debug:
            debug.mkdir(parents=True, exist_ok=True)
        d = np.load(cells)
        self.d, self.w, self.p = d, warper, p
        self.ts = d["t"].astype(float)
        self.tags = [str(x) for x in d["tags"]]
        self.obs = {}
        for tag in self.tags:
            self.obs[tag] = observations(d[f"{tag}_ink"].astype(np.float32),
                                         d[f"{tag}_vis"].astype(np.float32),
                                         d[f"{tag}_src"], d[f"{tag}_cy"].astype(float), p)

    def image(self, tag, lo, hi, lookback=LOOKBACK):
        _, _, clutter, valid = self.obs[tag]
        idx = (self.ts >= max(lo, hi - lookback)) & (self.ts <= hi)
        if not idx.any():
            return None, None
        pick, fr = plan_frames(valid & ~clutter[None], self.ts, max(lo, hi - lookback), hi)
        img, _ = compose(self.w, tag, pick, fr, self.ts)
        return img, pick

    def after_image(self, tag, t0):
        """擦后 AFTER_S 秒内的拼图（每格取最后一次露脸）。擦后新写的字补不回被擦掉的字，
        只有内容根本没被擦（被挡、画布平移）时擦前的字才会在这里出现。"""
        return self.image(tag, t0, t0 + AFTER_S, lookback=AFTER_S)[0]

    def siblings(self, tag):
        cab = self.w.cmap.get(tag)
        return [x for x in self.tags if x != tag and self.w.cmap.get(x) == cab]

    def verifier(self, tag, log):
        reframe = [0.0]

        def verify(page_lo, t_first, t_conf):
            # 擦前图至少拼 BEFORE_MIN_S 秒：刚判过平移时窗口会被压得太短、拼不出图
            page_lo = min(max(page_lo, reframe[0]), t_first - CUT_MARGIN - BEFORE_MIN_S)
            before = self.image(tag, page_lo, t_first - CUT_MARGIN)[0]
            after = self.after_image(tag, t_conf)
            k_self, ev = kept_frac(before, after)
            if self.debug and before is not None and after is not None:
                cv2.imwrite(str(self.debug / f"{tag}_{int(t_first):05d}.jpg"),
                            cv2.resize(np.vstack([before, np.full((6, before.shape[1], 3), 255,
                                                                  np.uint8), after]),
                                       None, fx=0.5, fy=0.5))
            rec = {"tag": tag, "t_first": t_first, "t_confirm": t_conf,
                   "kept_self": round(k_self, 3), "self": ev}
            kind = "erase"
            had = _ink_cells(before)
            rec["before_cells"] = had
            if had < MIN_BEFORE_CELLS:
                kind = "none"                  # 擦前就是空板：擦的是残迹/反光，没有内容可丢
            elif k_self >= KEEP_SELF:
                kind = "none"
            else:
                for sib in self.siblings(tag):
                    k_sib, ev2 = kept_frac(before, self.after_image(sib, t_conf))
                    rec[f"kept_{sib}"] = round(k_sib, 3)
                    if k_sib >= KEEP_SIBLING:
                        kind = "swap"
            rec["verdict"] = kind
            if kind == "none":
                reframe[0] = t_conf
            log.append(rec)
            return kind
        return verify


def segment_verified(pages: Pages) -> tuple[list[dict], list[dict]]:
    events, log = [], []
    for tag in pages.tags:
        oi, ob, _, _ = pages.obs[tag]
        evs, _ = segment(pages.ts, oi, ob, pages.p, verify=pages.verifier(tag, log))
        for e in evs:
            e["tag"] = tag
        events += evs
    events.sort(key=lambda e: e["t"])
    return events, log


def run(pages: Pages, events: list[dict], outdir) -> dict:
    ts = pages.ts
    out = Path(outdir)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    result = {"duration_s": float(ts[-1]), "boards": {}}
    for tag in pages.tags:
        oi, ob, clutter, valid = pages.obs[tag]
        evs = [e for e in events if e.get("tag") == tag]
        rows = []
        reframes = sorted(float(e["confirmed_at"]) for e in evs if e["name"] == "rejected")
        for lo, hi in pages_for(evs, float(ts[-1])):
            if hi - lo < 20:
                continue
            # 画布平移过：只拿平移之后的帧拼，前后两套格子位置对不上
            lo = max([lo] + [r for r in reframes if r < hi - 60])
            win = (ts >= max(lo, hi - LOOKBACK)) & (ts <= hi)
            # 页里有字的格子：页末窗口里「有字」观测占多数的格子
            n_i, n_b = oi[win].sum(0), ob[win].sum(0)
            inked = (n_i >= 3) & (n_i > n_b)
            if int(inked.sum()) < MIN_PAGE_CELLS:
                rows.append({"t": round(lo, 1), "t_end": round(hi, 1), "empty": True,
                             "image_clean": None, "ink_cells": int(inked.sum())})
                continue
            img, pick = pages.image(tag, lo, hi)
            if img is None:
                rows.append({"t": round(lo, 1), "t_end": round(hi, 1), "incomplete": True,
                             "image_clean": None})
                continue
            unseen = int((inked & (pick < 0)).sum())
            rel = f"pages/{tag}_s{len([r for r in rows if r.get('image_clean')]):02d}.png"
            cv2.imwrite(str(out / rel), img)
            rows.append({"t": round(lo, 1), "t_end": round(hi, 1), "image_clean": rel,
                         "frames_used": len(np.unique(pick[pick >= 0])),
                         "ink_cells": int(inked.sum()), "unseen_cells": unseen,
                         "complete_frac": round(1 - unseen / max(1, int(inked.sum())), 3),
                         "stroke_ink": round(stroke_ink(img), 4)})
        for i, r in enumerate(rows):
            r["index"] = i
        result["boards"][tag] = rows
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for k in ("cells", "video", "boxes", "frames", "tracks", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--no-images", action="store_true", help="只切页、不拼图")
    ap.add_argument("--debug", action="store_true", help="存每次复核的擦前/擦后图")
    a = ap.parse_args()
    out = Path(a.out)
    pages = Pages(a.cells, Warper(a.video, a.boxes, a.frames, a.tracks), Params(),
                  debug=out / "verify" if a.debug else None)
    events, log = segment_verified(pages)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"duration_s": float(pages.ts[-1]), "events": events, "verify": log,
           "boards": [{"stem": f"{t}_s00"} for t in pages.tags]}
    (out / "wipes.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: sum(e["name"] == k for e in events) for k in ("erase", "swap", "rejected")})
    if not a.no_images:
        r = run(pages, events, out)
        (out / "pages.json").write_text(json.dumps(r, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
        for tag, rows in r["boards"].items():
            print(tag, [(x["t"], x["t_end"], x.get("complete_frac"))
                        for x in rows if x.get("image_clean")])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""在格子时间线（cell_timeline.py）上离线判擦板、切页。

每格一个两态（空 / 有字）状态，只在「看得见」时更新、连续 K 次一致才翻转：
人挡着的格子保持原状态，不会因为被挡住就算成擦掉——这是累积器误报的主要来源。
一页 = 自上次擦板以来写上去的格子 P；被擦集合 E = P 里翻回空的格子。最近 WIN 秒里
新被擦的格子够多（相对本页峰值墨迹格数）→ 擦板，时间取这批格子被擦时刻的中位数。

看的是**哪些格子的字没了**，不是总墨迹量：边擦边写时新写的字补不回被擦格子的计数。

    python cell_segment.py data/2_cells/cells.npz --out data/2_cells/wipes.json
    python check_wipes.py data/2/clear.txt data/2_cells/wipes.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class Params:
    ink_hi: float = 0.06       # 格内细笔画占比 ≥ 此值 → 这次看到「有字」
    ink_lo: float = 0.015      # ≤ 此值 → 「空」；中间的不算数
    vis_min: float = 0.8       # 格子至少这么多没被人挡、在画面内才算一次观测
    k_ink: int = 6             # 连续这么多次有字 → 翻成有字
    k_blank: int = 6           # 连续这么多次空 → 翻成空
    slide_px: float = 4.0      # 板框中心 ±3 s 内移动超过这么多像素 → 板在滑，不观测
    clutter: float = 0.9       # 整课 90% 观测都是「有字」的格子 = 边框/话筒，剔除
    win: float = 180.0         # 被擦格子在这么长的窗口里累计
    frac: float = 0.35         # 窗口内被擦格数 ≥ 本页峰值格数 × frac
    abs_cells: int = 20        # 且 ≥ 这么多格（400 格的 5%）
    refractory: float = 60.0   # 两次擦板至少隔这么久


def observations(ink, vis, src, cy, p: Params):
    """→ (obs_ink, obs_blank, clutter, valid)：本次可信地看到有字 / 空、杂物格、可观测。"""
    T = ink.shape[0]
    stable = src > 0
    stable[1:] &= src[1:] == src[:-1]                    # 面板四角 ↔ 板框切换时画布会错位
    c = np.where(np.isnan(cy), np.nan, cy)
    for k in (1, 2, 3):
        d_back = np.zeros(T)
        d_back[k:] = np.abs(c[k:] - c[:-k])
        d_fwd = np.zeros(T)
        d_fwd[:-k] = np.abs(c[:-k] - c[k:])
        stable &= ~(np.nan_to_num(d_back) > p.slide_px)
        stable &= ~(np.nan_to_num(d_fwd) > p.slide_px)
    valid = (vis >= p.vis_min) & stable[:, None, None]
    obs_ink = valid & (ink >= p.ink_hi)
    obs_blank = valid & (ink <= p.ink_lo)
    n_valid = (obs_ink | obs_blank).sum(0)
    clutter = obs_ink.sum(0) > p.clutter * np.maximum(n_valid, 1)
    obs_ink &= ~clutter
    obs_blank &= ~clutter
    return obs_ink, obs_blank, clutter, valid


def segment(t, obs_ink, obs_blank, p: Params, verify=None) -> tuple[list[dict], np.ndarray]:
    """→ (事件, 每帧确认后的有字格数)。

    ``verify(page_lo, t_first, t_confirm)`` 可选，拿图像复核候选擦板，返回
    "erase"（真擦）/ "swap"（内容换到同柜另一块板上：切页但不算擦）/ "none"（内容还在，
    只是画面平移或被挡）。"none" 不切页，这批被擦格子作废。
    """
    shape = obs_ink.shape[1:]
    state = np.zeros(shape, bool)
    run_i = np.zeros(shape, np.int32)
    run_b = np.zeros(shape, np.int32)
    first_b = np.zeros(shape)                 # 这一轮连续「空」从哪一帧开始
    in_page = np.zeros(shape, bool)           # P：本页写过字的格子
    erased_at = np.full(shape, np.nan)        # E：本页被擦的时刻
    peak = 0
    last_evt = -1e9
    page_lo = float(t[0]) if len(t) else 0.0
    events = []
    n_ink = np.zeros(len(t), np.int32)
    for i, ti in enumerate(t):
        oi, ob = obs_ink[i], obs_blank[i]
        run_i = np.where(oi, run_i + 1, np.where(ob, 0, run_i))
        first_b = np.where(ob & (run_b == 0), ti, first_b)
        run_b = np.where(ob, run_b + 1, np.where(oi, 0, run_b))
        to_ink = ~state & (run_i >= p.k_ink)
        to_blank = state & (run_b >= p.k_blank)
        state |= to_ink
        state &= ~to_blank
        in_page |= to_ink
        newly = to_blank & in_page & np.isnan(erased_at)
        erased_at[newly] = first_b[newly]
        n_ink[i] = int(state.sum())
        peak = max(peak, int((state & in_page).sum()))
        recent = ~np.isnan(erased_at) & (erased_at >= ti - p.win)
        k = int(recent.sum())
        if (k >= p.abs_cells and k >= p.frac * max(peak, 1)
                and ti - last_evt >= p.refractory):
            te = float(np.median(erased_at[recent]))
            t_first = float(np.min(erased_at[recent]))
            kind = verify(page_lo, t_first, float(ti)) if verify else "erase"
            ev = {"name": kind if kind != "none" else "rejected", "t": round(te, 1),
                  "confirmed_at": float(ti), "t_first": t_first,
                  "erased_cells": k, "page_peak": peak}
            events.append(ev)
            if kind == "none":
                # 内容还在、只是画布平移（推拉板滑动、四角换板框）：按当前画面重新起算本页，
                # 否则平移前后两套格子叠成的峰值会把之后真擦板的比例压下去
                in_page = state.copy()
                erased_at[:] = np.nan
                peak = int(state.sum())
                continue
            last_evt = ti
            page_lo = te
            # 新一页只认擦板之后新写上去的格子：残留的旧字接着被擦（慢擦、分几下擦）
            # 属于同一次擦板，不能再凑出一次
            in_page[:] = False
            erased_at[:] = np.nan
            peak = 0
    return events, n_ink


def run(npz: Path, p: Params) -> dict:
    d = np.load(npz)
    t = d["t"].astype(float)
    out = {"duration_s": float(t[-1]) if len(t) else 0.0, "params": asdict(p),
           "events": [], "boards": []}
    for tag in [str(x) for x in d["tags"]]:
        oi, ob, clutter, _ = observations(d[f"{tag}_ink"].astype(np.float32),
                                       d[f"{tag}_vis"].astype(np.float32),
                                       d[f"{tag}_src"], d[f"{tag}_cy"].astype(float), p)
        evs, _ = segment(t, oi, ob, p)
        for e in evs:
            e["tag"] = tag
        out["events"] += evs
        out["boards"].append({"stem": f"{tag}_s00", "clutter_cells": int(clutter.sum())})
    out["events"].sort(key=lambda e: e["t"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cells", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    for k, v in asdict(Params()).items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    a = ap.parse_args()
    p = Params(**{k: getattr(a, k) for k in asdict(Params())})
    out = run(a.cells, p)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(out["events"]), "erase events ->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

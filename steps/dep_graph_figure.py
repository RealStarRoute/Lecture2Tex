#!/usr/bin/env python3
"""画 `依赖图.md` 里那张 PNG：文件夹 = 节点、文件位置 = 边权。

被 `build_dep_graph.py` import；不单独运行（它要用那边的 NODES / EDGES 表）。

版面：**5 列，每列垂直居中**
    第1列 00_env / 01_wholeboard_capture / 02_asr /（外部视频）
    第2列 03_ocr / 04_pictures / 05_refine
    第3列 06_tuneOcrAsr
    第4列 07_tier1_tex / 08_tier2_llm
    第5列 09_test（不主动连边，只被只读总线指到）

布线（保证不重叠、不穿盒子）
--------------------------
* 竖线一律走**列与列之间的空档**，永远不压节点盒子；同一空档里的竖线各占一个 x。
* 两端都在同一个空档里的总线 → **竖干线（trunk）**：一根竖线，按各端点的 y 横向分支。
* 跨空档的总线 → **轨道（rail）**：先上/下到顶部或底部的横向轨道，沿轨道横穿，
  再下到目标列的空档。轨道按「x 区间不重叠」打包共用，轨道数量少、离内容近。
* 标签：干线总线折行放进空档；轨道总线放在轨道上（横向空间大）。
* 出图前 `validate()` 自检：空档内 x 唯一、共用轨道区间不重叠、**任何线段不得穿过盒子**。
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lecture2tex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
if Path(CJK_FONT).exists():
    font_manager.fontManager.addfont(CJK_FONT)
plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
plt.rcParams["axes.unicode_minus"] = False

C_STEP, E_STEP = "#e3edfb", "#2f66ad"
C_OPT, E_OPT = "#f4f4f4", "#8a8a8a"
C_EXT, E_EXT = "#e6f4e6", "#2e7d32"
C_PRE, E_PRE = "#eef6ff", "#5b8ec9"
PURPLE = "#8e6bbf"
GRAY = "#7a7a7a"
RED = "#c0392b"

BUS_COLORS = ["#2f66ad", "#c0392b", "#7d3c98", "#0e7c7b", "#b9770e",
              "#1f6f8b", "#8e44ad", "#a04000"]

# ── 版面 ──
COLUMNS = [
    (1, ["00_env", "01_wholeboard_capture", "02_asr", "__video__"]),
    (2, ["03_ocr", "04_pictures", "05_refine"]),
    (3, ["06_tuneOcrAsr"]),
    (4, ["07_tier1_tex", "08_tier2_llm"]),
    (5, ["09_test"]),
]
COL_X = {1: 18.0, 2: 66.0, 3: 114.0, 4: 162.0, 5: 210.0}
W, H = 24.0, 12.0          # 盒子宽高
Y_C = 74.0                 # 每列共同的垂直中心
ROW_GAP = 6.0              # 同列相邻盒子的间距
TOP_TRACKS = [110.0, 114.0, 118.0, 122.0, 126.0]
BOT_TRACKS = [38.0, 34.0, 30.0, 26.0, 22.0]

SHORT = {
    "00_env": "环境自检 / 资源就位",
    "01_wholeboard_capture": "整板捕获（现状按行切）",
    "02_asr": "语音转写（带时间戳）",
    "03_ocr": "板书行 OCR",
    "04_pictures": "抽手绘图（未就位）",
    "05_refine": "精筛（就地改写）",
    "06_tuneOcrAsr": "OCR×ASR 互证（未就位）",
    "07_tier1_tex": "档1 素材稿 + 切点",
    "08_tier2_llm": "档2 本地 LLM 笔记",
    "09_test": "逐步骤评测（只读）",
    "__video__": "原始视频（外部）",
}

BUSES: list[tuple[str, list[str], str]] = [
    ("01_wholeboard_capture", ["03_ocr", "04_pictures", "05_refine", "06_tuneOcrAsr",
                        "07_tier1_tex", "08_tier2_llm"],
     "<V>/lines.json（行表：id / t_first / bbox_native）"),
    ("03_ocr", ["04_pictures", "05_refine", "06_tuneOcrAsr", "07_tier1_tex",
                "08_tier2_llm"],
     "<V>/ocr.json（逐行文字，按 id 与 lines.json 1:1）"),
    ("02_asr", ["06_tuneOcrAsr", "07_tier1_tex", "08_tier2_llm"],
     "<V>/asr.json（segments[start,end) 讲解）"),
    ("05_refine", ["06_tuneOcrAsr", "07_tier1_tex", "08_tier2_llm"],
     "<V>/lines.json、<V>/ocr.json（⑤ 就地改写 keep/dropped）"),
    ("01_wholeboard_capture", ["03_ocr", "05_refine"],
     "<V>/lines/*.png（行图）+ _fused.png"),
    ("06_tuneOcrAsr", ["07_tier1_tex", "08_tier2_llm"],
     "<V>/ocr.json、<V>/asr.json（就地校正）"),
    ("01_wholeboard_capture", ["04_pictures"],
     "<V>/_chunks/board_state_*.png、board_ink_mask.png"),
    ("07_tier1_tex", ["08_tier2_llm"],
     "<V>/cuts.json（硬切点缓存）"),
]

COL_OF = {fid: c for c, fids in COLUMNS for fid in fids}


def _pos() -> dict[str, tuple[float, float]]:
    """每列内部等距排列，整列以 Y_C 为中心。"""
    out = {}
    for c, fids in COLUMNS:
        n = len(fids)
        pitch = H + ROW_GAP
        for k, fid in enumerate(fids):
            out[fid] = (COL_X[c], Y_C + (n - 1) / 2 * pitch - k * pitch)
    return out


POS = _pos()


def _gap_span(g: int) -> tuple[float, float]:
    """第 g 个空档（第 g 列与第 g+1 列之间）的可用 x 范围。"""
    return COL_X[g] + W / 2 + 1.5, COL_X[g + 1] - W / 2 - 1.5


def _text_w(s: str) -> float:
    """粗估文字宽度（坐标单位；fs 9.3、约 0.088 in/单位）。"""
    return sum(1.35 if ord(c) > 0x2E80 else 0.72 for c in s)


class Measurer:
    """用真实渲染器量文字宽度（换算成坐标单位）——估算的宽度会偏小，导致标签压到盒子。"""

    def __init__(self, fig, ax) -> None:
        self.ax = ax
        self.renderer = fig.canvas.get_renderer()

    def width(self, s: str, fontsize: float) -> float:
        t = self.ax.text(0, 0, s, fontsize=fontsize)
        bb = t.get_window_extent(renderer=self.renderer)
        t.remove()
        inv = self.ax.transData.inverted()
        (x0, _), (x1, _) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return abs(x1 - x0)

    def wrap(self, s: str, max_w: float, fontsize: float) -> str:
        """按真实宽度折行；中文按字符断，拉丁串尽量整词保留。"""
        lines, cur = [], ""
        for ch in s:
            if cur and self.width(cur + ch, fontsize) > max_w:
                lines.append(cur)
                cur = ch
            else:
                cur += ch
        if cur:
            lines.append(cur)
        return "\n".join(lines)


def _buses(edges) -> list[dict]:
    video_dsts = list(dict.fromkeys(e.dst for e in edges if e.src == "__video__"))
    res_dsts = list(dict.fromkeys(e.dst for e in edges if e.kind == "resource"))
    out: list[dict] = []
    for src, taps, label in BUSES:
        out.append({"kind": "data", "src": src, "taps": list(taps), "label": label})
    out.append({"kind": "external", "src": "__video__", "taps": video_dsts,
                "label": "<V>/<name>.mp4（用户提供的原始视频）"})
    # ⚠️ 按需求「09 不用连边」：只读引用（01/02/03/05/07/08 → 09）**不画进图**，
    #    明细仍在 依赖图.md 的入边表里。
    out.append({"kind": "resource", "src": "00_env",
                "taps": [d for d in res_dsts if d in POS],
                "label": "模型 / 权重 / DBNet 解释器 / tectonic / llama-server 就位"
                         "（清单见 00_env/MODELS.md）"})
    return out


# ══════════════════════════════════════════════════════════════════ 布线规划
def plan(edges) -> dict:
    buses = _buses(edges)

    # ① 入口：每条 (总线, 目标) 走哪一侧、落在目标哪个 y、在哪个空档
    inc: dict[str, list[int]] = {}
    for i, b in enumerate(buses):
        for t in b["taps"]:
            inc.setdefault(t, []).append(i)

    entry: dict[tuple[int, str], tuple[str, float, int]] = {}
    for t, idxs in inc.items():
        c_t = COL_OF[t]
        cy = POS[t][1]
        idxs = sorted(idxs, key=lambda i: (COL_OF[buses[i]["src"]],
                                           POS[buses[i]["src"]][1]))
        left, right = [], []
        for i in idxs:
            c_s = COL_OF[buses[i]["src"]]
            (right if (c_s >= c_t or c_t == 1) else left).append(i)
        if c_t == 5:                              # 最右列没有右空档
            left, right = left + right, []
        while len(left) > 5 and len(right) < 5:   # 一侧最多 5 个落点
            right.insert(0, left.pop())
        for side, group in (("L", left), ("R", right)):
            k = len(group)
            offs = [0.0] if k == 1 else [-4.8 + 9.6 * j / (k - 1) for j in range(k)]
            for i, off in zip(group, offs):
                entry[(i, t)] = (side, cy + off, c_t - 1 if side == "L" else c_t)

    # ② 空档集合：全在一个空档 → 竖干线；否则 → 轨道
    for i, b in enumerate(buses):
        gaps = {COL_OF[s] for s in [b["src"]] + b.get("extra_srcs", [])}
        gaps |= {entry[(i, t)][2] for t in b["taps"]}
        b["gaps"] = gaps
        b["mode"] = "trunk" if len(gaps) == 1 else "rail"
        b["g"] = min(gaps) if b["mode"] == "trunk" else None

    # ③ 空档内的竖线 x：每个空档一次分完、等距排开
    need: dict[int, list[tuple]] = {}
    for i, b in enumerate(buses):
        if b["mode"] == "trunk":
            need.setdefault(b["g"], []).append(("trunk", i, b["src"]))
        else:
            for s in [b["src"]] + b.get("extra_srcs", []):
                need.setdefault(COL_OF[s], []).append(("exit", i, s))
            for t in b["taps"]:
                need.setdefault(entry[(i, t)][2], []).append(("entry", i, t))

    riser: dict[tuple[str, int, str], float] = {}
    for g, items in need.items():
        lo, hi = _gap_span(g)
        items = sorted(items, key=lambda it: POS[it[2]][1])   # 按对端 y 排序
        n = len(items)
        step = (hi - lo) / (n - 1) if n > 1 else 0.0
        for k, (kind, i, fid) in enumerate(items):
            riser[(kind, i, fid)] = lo + step * k
    trunk = {i: riser[("trunk", i, b["src"])]
             for i, b in enumerate(buses) if b["mode"] == "trunk"}

    # ④ 轨道分配：区间不重叠的总线共用一条轨道
    rails = [(i, b) for i, b in enumerate(buses) if b["mode"] == "rail"]

    def span_of(i: int) -> tuple[float, float]:
        b = buses[i]
        xs = [riser[("exit", i, s)] for s in [b["src"]] + b.get("extra_srcs", [])]
        xs += [riser[("entry", i, t)] for t in b["taps"]]
        return min(xs), max(xs)

    for i, b in rails:
        b["span"] = span_of(i)
        ys = [POS[b["src"]][1]] + [POS[t][1] for t in b["taps"]]
        b["mean_y"] = sum(ys) / len(ys)

    used: dict[float, float] = {}                 # 轨道 y -> 已占用到的最右 x
    n_top = 0
    for i, b in sorted(rails, key=lambda ib: (-ib[1]["mean_y"], ib[1]["span"][0])):
        x0, x1 = b["span"]
        top = b["mean_y"] >= Y_C and n_top < 3
        pool = TOP_TRACKS if top else BOT_TRACKS
        if top:
            n_top += 1
        free = [t for t in pool if used.get(t, -1e9) <= x0 + 0.5]
        if not free:                              # 池子用完就往外加一条
            extra = max(pool) + 4.0 if top else min(pool) - 4.0
            free = [extra]
            (TOP_TRACKS if top else BOT_TRACKS).append(extra)
        rail_y = min(free) if top else max(free)
        used[rail_y] = x1
        b["rail_y"] = rail_y

    return {"buses": buses, "entry": entry, "riser": riser, "trunk": trunk}


# ══════════════════════════════════════════════════════════════════ 自检
def validate(pd: dict) -> None:
    buses, entry, riser = pd["buses"], pd["entry"], pd["riser"]

    # 1) 空档内的竖线：不越界、不共线
    per_gap: dict[int, list[float]] = {}
    for (kind, i, fid), x in riser.items():
        g = COL_OF[fid] if kind in ("exit", "trunk") else entry[(i, fid)][2]
        lo, hi = _gap_span(g)
        assert lo - 1e-6 <= x <= hi + 1e-6, f"空档{g} 的竖线越界：{x:.1f}"
        per_gap.setdefault(g, []).append(x)
    for g, xs in per_gap.items():
        assert len({round(x, 3) for x in xs}) == len(xs), \
            f"空档{g} 里有共线的竖线：{sorted(round(x, 1) for x in xs)}"

    # 2) 共用同一条轨道的总线，x 区间不得重叠
    by_track: dict[float, list] = {}
    for b in buses:
        if b["mode"] == "rail":
            by_track.setdefault(b["rail_y"], []).append(b)
    for y, group in by_track.items():
        segs = sorted(b["span"] for b in group)
        for (a0, a1), (b0, b1) in zip(segs, segs[1:]):
            assert a1 <= b0 + 1e-6, f"轨道 y={y} 上有重叠区间：{segs}"

    # 3) 线段不得穿过盒子
    rects = {fid: (POS[fid][0] - W / 2, POS[fid][1] - H / 2,
                   POS[fid][0] + W / 2, POS[fid][1] + H / 2) for fid in POS}
    eps = 1e-6

    def seg_free(x0, y0, x1, y1, what):
        for fid, (bx0, by0, bx1, by1) in rects.items():
            if abs(y1 - y0) < eps:
                assert not (by0 + eps < y0 < by1 - eps
                            and min(x0, x1) < bx1 - eps
                            and max(x0, x1) > bx0 + eps), \
                    f"{what}：水平段 y={y0:.1f} 穿过 {fid}"
            else:
                assert abs(x1 - x0) < eps, f"{what}：非正交线段"
                assert not (bx0 + eps < x0 < bx1 - eps
                            and min(y0, y1) < by1 - eps
                            and max(y0, y1) > by0 + eps), \
                    f"{what}：竖线段 x={x0:.1f} 穿过 {fid}"

    for i, b in enumerate(buses):
        srcs = [b["src"]] + b.get("extra_srcs", [])
        if b["mode"] == "trunk":
            tx = pd["trunk"][i]
            ys = [POS[b["src"]][1]] + [entry[(i, t)][1] for t in b["taps"]]
            seg_free(tx, min(ys), tx, max(ys), f"总线{i} 干线")
            for s in srcs:
                sx, sy = POS[s]
                seg_free(sx + W / 2, sy, tx, sy, f"总线{i} 源引线")
            for t in b["taps"]:
                side, ty, _ = entry[(i, t)]
                ex = POS[t][0] + (W / 2 if side == "R" else -W / 2)
                seg_free(tx, ty, ex, ty, f"总线{i} 分支")
        else:
            ry = b["rail_y"]
            seg_free(b["span"][0], ry, b["span"][1], ry, f"总线{i} 轨道")
            for s in srcs:
                ex = riser[("exit", i, s)]
                sx, sy = POS[s]
                seg_free(sx + W / 2, sy, ex, sy, f"总线{i} 源引线")
                seg_free(ex, min(sy, ry), ex, max(sy, ry), f"总线{i} 源竖线")
            for t in b["taps"]:
                side, ty, _ = entry[(i, t)]
                ex = riser[("entry", i, t)]
                seg_free(ex, min(ty, ry), ex, max(ty, ry), f"总线{i} 落点竖线")
                tx0 = POS[t][0] + (W / 2 if side == "R" else -W / 2)
                seg_free(ex, ty, tx0, ty, f"总线{i} 落点引线")


# ══════════════════════════════════════════════════════════════════ 绘制
def draw(nodes, edges, out: Path) -> None:
    pd = plan(edges)
    validate(pd)
    buses, entry, riser, trunk = (pd["buses"], pd["entry"], pd["riser"],
                                  pd["trunk"])

    fig, ax = plt.subplots(figsize=(18, 13.5), dpi=115)
    ax.set_xlim(-6, 234)
    ax.set_ylim(0, 160)
    ax.axis("off")

    M = Measurer(fig, ax)
    info = {n.fid: n for n in nodes}

    for fid, (cx, cy) in POS.items():
        n = info.get(fid)
        fc, ec, ls = C_STEP, E_STEP, "-"
        if fid == "__video__":
            fc, ec = C_EXT, E_EXT
        elif fid == "00_env":
            fc, ec, ls = C_PRE, E_PRE, (0, (5, 4))
        elif n is not None and not n.impl:
            fc, ec, ls = C_OPT, E_OPT, (0, (5, 4))
        ax.add_patch(FancyBboxPatch(
            (cx - W / 2, cy - H / 2), W, H,
            boxstyle="round,pad=0.35,rounding_size=1.4",
            fc=fc, ec=ec, lw=1.9, ls=ls, zorder=4))
        ax.text(cx, cy + 2.4, fid, ha="center", va="center", fontsize=11.5,
                fontweight="bold", color="#14304f", zorder=5)
        ax.text(cx, cy - 2.6, SHORT[fid], ha="center", va="center", fontsize=9.3,
                color="#444", zorder=5)

    def line(x0, y0, x1, y1, color, ls, lw):
        ax.plot([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, zorder=1)

    def arrow(x0, y0, x1, y1, color, ls, lw):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=lw,
            color=color, ls=ls, shrinkA=0, shrinkB=0, zorder=3))

    def style(kind: str):
        if kind == "external":
            return E_EXT, "-", 1.6
        if kind == "readonly":
            return PURPLE, (0, (2, 3)), 1.3
        if kind == "resource":
            return GRAY, (0, (5, 4)), 1.3
        return None, "-", 1.7

    covered = set()
    trunk_labels: list[tuple[int, float, str, str]] = []
    for i, b in enumerate(buses):
        if b["kind"] == "data":
            col, ls, lw = BUS_COLORS[i % len(BUS_COLORS)], "-", 1.7
        else:
            col, ls, lw = style(b["kind"])
        srcs = [b["src"]] + b.get("extra_srcs", [])

        if b["mode"] == "trunk":
            tx = trunk[i]
            ys = [POS[b["src"]][1]] + [entry[(i, t)][1] for t in b["taps"]]
            line(tx, min(ys), tx, max(ys), col, ls, lw)
            for s in srcs:
                sx, sy = POS[s]
                line(sx + W / 2, sy, tx, sy, col, ls, lw)
            for t in b["taps"]:
                side, ty, _ = entry[(i, t)]
                ex = POS[t][0] + (W / 2 if side == "R" else -W / 2)
                arrow(tx, ty, ex, ty, col, ls, lw)
            gap_lo, gap_hi = _gap_span(b["g"])
            room = (gap_hi - gap_lo) - 4.0
            label = M.wrap(b["label"], room, 8.5)
            for ln in label.split("\n"):
                assert M.width(ln, 8.5) <= gap_hi - gap_lo - 1.0, \
                    f"干线标签太长会压到盒子：{ln}"
            trunk_labels.append((b["g"], (min(ys) + max(ys)) / 2, label, col))
        else:
            ry = b["rail_y"]
            line(b["span"][0], ry, b["span"][1], ry, col, ls, lw)
            for s in srcs:
                ex = riser[("exit", i, s)]
                sx, sy = POS[s]
                line(sx + W / 2, sy, ex, sy, col, ls, lw)
                line(ex, sy, ex, ry, col, ls, lw)
            for t in b["taps"]:
                side, ty, _ = entry[(i, t)]
                ex = riser[("entry", i, t)]
                line(ex, ry, ex, ty, col, ls, lw)
                tx0 = POS[t][0] + (W / 2 if side == "R" else -W / 2)
                arrow(ex, ty, tx0, ty, col, ls, lw)
            ax.text((b["span"][0] + b["span"][1]) / 2, ry, b["label"],
                    ha="center", va="center", fontsize=9.2, color=col, zorder=6,
                    bbox=dict(fc="white", ec="none", alpha=0.95, pad=1.0))
        if b["kind"] == "data":
            covered |= {(b["src"], t) for t in b["taps"]}

    occ: dict[int, list[tuple[float, float]]] = {}
    for g, ymid, text, col in sorted(trunk_labels, key=lambda t: (t[0], t[1])):
        lo, hi = _gap_span(g)
        h = (text.count("\n") + 1) * 2.1 + 1.8
        y = ymid
        taken = occ.setdefault(g, [])
        for _ in range(80):
            clash = [t for t in taken if not (y + h / 2 <= t[0] or y - h / 2 >= t[1])]
            if not clash:
                break
            y = max(t[1] for t in clash) + h / 2 + 0.8
        taken.append((y - h / 2, y + h / 2))
        ax.text((lo + hi) / 2, y, text, ha="center", va="center",
                fontsize=8.5, color=col, zorder=6, linespacing=1.5,
                bbox=dict(fc="white", ec="none", alpha=0.95, pad=1.2))

    missing = {(e.src, e.dst) for e in edges if e.kind == "data"} - covered
    assert not missing, f"这些 data 边没画进任何总线：{sorted(missing)}"

    # ── 代码依赖：08 import 07 的 build_tex.py ──
    x1 = POS["07_tier1_tex"][0] + W / 2
    x2 = POS["08_tier2_llm"][0] - W / 2
    y07 = POS["07_tier1_tex"][1]
    y08 = POS["08_tier2_llm"][1]
    ax.add_patch(FancyArrowPatch(
        (x1, y07), (x2, y08), arrowstyle="-|>", mutation_scale=15, lw=2.0,
        color=RED, shrinkA=1, shrinkB=2, zorder=3,
        connectionstyle="arc3,rad=-0.4"))
    ax.text(POS["08_tier2_llm"][0], POS["08_tier2_llm"][1] - 15.5,
            "代码依赖：from build_tex import …", ha="center", va="center",
            fontsize=8.6, color=RED, zorder=6,
            bbox=dict(fc="white", ec="none", alpha=0.95, pad=0.8))

    # ── 标题 / 图例 / 读图说明（顶部空白带）──
    ax.text(1, 156.5, "steps/ 依赖图 —— 节点 = 文件夹（按 5 列分组、每列垂直居中），"
                      "边权 = 文件位置（src 写出、被 dst 直接引用）",
            fontsize=17, fontweight="bold", color="#14304f")
    legend = [
        ("彩色实线：data —— 工作目录 <V>/ 的中间产物（本流程产出）", "#2f66ad", "-"),
        ("绿色：外部输入（用户给的视频）", E_EXT, "-"),
        ("灰色虚线：外部资源（00_env 负责就位）", GRAY, (0, (5, 4))),
        ("红色箭头：代码依赖（跨文件夹 import）", RED, "-"),
        ("09_test 的只读引用按需求不连边，明细见下表", PURPLE, (0, (2, 3))),
    ]
    for k, (text, color, ls) in enumerate(legend):
        y = 149.5 - (k // 3) * 4.6
        x = 1 + (k % 3) * 78
        ax.plot([x, x + 5], [y, y], color=color, lw=1.8, ls=ls, zorder=6)
        ax.text(x + 6, y, text, ha="left", va="center", fontsize=9.2, color="#333",
                zorder=7)
    ax.text(1, 138.5,
            "怎么走：竖线只走列间空档（所以永不压节点）；两端在同一空档的总线画成一根竖干线"
            "（标签折行），跨空档的走顶部/底部横向轨道（标签在轨道上）。"
            "同一条轨道上 x 区间不重叠才共用。\n"
            "<V> = 工作目录（如 data/5/）。逐条明细（含代码出处）见 steps/依赖图.md。",
            ha="left", va="top", fontsize=9.2, color="#333", zorder=7,
            linespacing=1.7)

    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", out)

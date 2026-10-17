#!/usr/bin/env python
"""画出左柜体两块滑动板的身份轨迹，并标注检测到的换位区间。

换位候选来自多条边缘的快速共同位移；板面身份用交换前后稳定态的
粉笔特征匹配确认。图中阴影为从前态末尾到后态开始的过渡区。
"""
import argparse
import json
from pathlib import Path

import numpy as np

AP = argparse.ArgumentParser()
AP.add_argument("--tracks",
                default=str(Path(__file__).parent / "out" / "1mp4_20m" / "tracks.json"))
AP.add_argument("--out", default=None,
                help="输出图片；默认写入 tracks.json 同目录")
AP.add_argument("--cabinet", default="cabinet_0",
                help="分析的柜体 ID（默认 cabinet_0）")
AP.add_argument("--swap-t", type=float, default=None,
                help="手动指定身份轨迹切换时刻；默认取检测到的后态开始时刻")
args = AP.parse_args()

d = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
if args.cabinet not in d["cabinets"]:
    raise SystemExit(f"tracks 中没有柜体 {args.cabinet!r}；可用值：{', '.join(d['cabinets'])}")
cab = d["cabinets"][args.cabinet]
x1, y1, y2v, x2 = cab["box"][0], cab["box"][1], cab["box"][3], cab["box"][2]
samples = cab["samples"]

ts = sorted({p[0] for m in samples.values() for p in m})
tg = np.array(ts, dtype=float)
edges = {}
for idx, m in samples.items():
    arr = np.array(m, dtype=float)
    y = np.interp(tg, arr[:, 0], arr[:, 1])
    y[(tg < arr[0, 0]) | (tg > arr[-1, 0])] = np.nan
    edges[int(idx)] = y
# 自动找同时跳变的板边，再用前后的长稳定段界定完整交换区间。
E = np.vstack(list(edges.values()))
delta = np.abs(np.diff(E, axis=1))
jump_px = 44.0  # 检测阈值（像素），作为算法超参数保留
jump_count = np.sum(np.isfinite(delta) & (delta >= jump_px), axis=0)
analysis_end = float(tg[-1])
candidates = np.flatnonzero((jump_count >= 2) & (tg[1:] >= 30) & (tg[1:] <= analysis_end))
if not len(candidates):
    raise SystemExit("没有找到板边共同跳变，无法生成交换图")
event_i = candidates[np.argmax(jump_count[candidates])]
event_t = float(tg[event_i + 1])
n = len(tg)
moving = np.zeros(n, dtype=bool)
for k in range(n):
    ka, kb = max(0, k - 15), min(n - 1, k + 15)
    changes = np.abs(E[:, kb] - E[:, ka])
    moving[k] = np.isfinite(changes).any() and np.nanmax(changes) > 25
runs = []
k = 0
while k < n:
    if not moving[k]:
        j = k
        while j + 1 < n and not moving[j + 1]:
            j += 1
        if tg[j] - tg[k] >= 30:
            runs.append((float(tg[k]), float(tg[j])))
        k = j + 1
    else:
        k += 1
before = [r for r in runs if r[1] < event_t]
after = [r for r in runs if r[0] > event_t]
if not before or not after:
    raise SystemExit("交换候选前后缺少稳定段")
swap_start, swap_end = before[0][1], after[0][0]
T = args.swap_t if args.swap_t is not None else swap_end

# 只用候选前已存在且贯穿交换区间的轨迹，避免 30 分钟后才出现的新边缘
# 被外推到视频开头，挤掉真正的上板/下板边界。
active = [k for k, y in edges.items()
          if np.isfinite(np.interp(before[0][1] - 8, tg, y))
          and np.isfinite(np.interp(after[0][0] + 8, tg, y))]
pre_window = (tg >= before[0][0]) & (tg <= before[0][1])
level = {k: float(np.nanmedian(edges[k][pre_window])) for k in active}
ordered = sorted(active, key=level.get)
if len(ordered) < 4:
    raise SystemExit("贯穿交换区间的板边轨迹不足，无法绘制两板身份图")
e_top, e_mid = edges[ordered[0]], edges[ordered[1]]
rest = ordered[2:]
low_k = min(rest, key=lambda k: abs(level[k] - (y2v - 13)))
e_low = edges[low_k]
rest.remove(low_k)
p1_k = min(rest, key=lambda k: abs(level[k] - (y2v - 35)))
e_p1 = edges[p1_k]
rest.remove(p1_k)
e_p2 = edges[rest[0]] if rest else e_p1
pre, post = tg <= T, tg > T

# 板A：上沿 = 前段边3 / 后段边2；下沿 = 前段边2 / 后段边1
a_top = np.where(pre, e_top, e_mid)
a_bot = np.where(pre, e_mid, e_low)
# 板B：上沿 = 前段被遮挡(不可见, NaN) / 后段边3；下沿 = 前段边1 / 后段边2
b_top = np.where(pre, np.nan, e_top)
b_bot = np.where(pre, e_low, e_mid)
# 边5：换轨伴线，整条虚线画出供核对
b_alt = e_p1

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
# ⚠️ 单字体方案：中文+数字要全覆盖。UMing 不一定装（如 WSL），
# 按候选找：UMing → Windows 雅黑/黑体（覆盖等价）→ Droid（缺数字，兜底）。
for _fp, _name in (
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
    ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
    ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
):
    if Path(_fp).exists():
        fm.fontManager.addfont(_fp)
        matplotlib.rcParams["font.sans-serif"] = [_name]
        break
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

tm = tg / 60.0
C_A, C_B = "#1f6feb", "#cf222e"

fig, ax = plt.subplots(figsize=(14, 7))
# 板面条带
ax.fill_between(tm, a_top, a_bot, color="#9ecae1", alpha=0.50, zorder=1,
                label="板A（原上板，交换后到下方）")
ok = ~np.isnan(b_top)
ax.fill_between(tm, b_top, b_bot, where=ok, color="#fcae91", alpha=0.50,
                zorder=1, label="板B（原下板，交换后到上方）")
# 边线
ax.plot(tm, a_top, color=C_A, lw=2.2, label="板A上沿")
ax.plot(tm, a_bot, color=C_A, lw=2.2, ls="--", label="板A下沿")
ax.plot(tm, b_top, color=C_B, lw=2.2, label="板B上沿（前段被遮挡不可见）")
ax.plot(tm, b_bot, color=C_B, lw=2.2, ls="--", label="板B下沿")
ax.plot(tm, b_alt, color="#8a5a00", lw=1.2, ls=":",
        label="边5（边1/边4 间换轨伴线，供核对）")
# 检测到的过渡区间与身份轨迹切换点
ax.axvspan(swap_start / 60, swap_end / 60, color="#f2cc60", alpha=0.24,
           label="检测到的换位区间")
ax.axvline(T / 60, color="#333", lw=1.6)
ax.annotate(f"板面身份换位\n区间 {swap_start:.0f}–{swap_end:.0f}s\n"
            f"快速边缘变化 {event_t:.1f}s",
            xy=(T / 60, y1 + 60), xytext=(8, 0), textcoords="offset points",
            fontsize=10, color="#111",
            bbox=dict(fc="#fff", ec="#333", lw=0.8, boxstyle="round,pad=0.3"))
for yy, nm in ((y1, "柜体上沿"), (y2v, "柜体下沿")):
    ax.axhline(yy, color="#888", ls=":", lw=1)

ax.set_xlim(0, tm[-1] * 1.02)
ax.set_ylim(y2v + 24, y1 - 24)
ax.set_xlabel("时间（分钟）")
ax.set_ylabel("位置（帧像素，上=画面上方）")
ax.set_title("左柜体上下两块板的位置变化与自动检测换位区间",
             fontsize=13)
ax.grid(alpha=0.25)
ax.legend(fontsize=9, loc="upper left", ncol=2)
fig.tight_layout()
out_path = Path(args.out) if args.out else Path(args.tracks).with_name("swap_boards_detected.png")
fig.savefig(out_path, dpi=135)
print("→", out_path)
print(f"检测到的换位区间：{swap_start:.1f}~{swap_end:.1f}s；"
      f"边缘快速变化：{event_t:.1f}s；身份轨迹切换：{T:.1f}s")

# ── 每分钟位置表（身份感知） ──
def at(arr, q):
    return float(np.interp(q, tg, arr))

print(f"\n{'t(min)':>6} | {'A上沿':>7} {'A下沿':>7} | {'B上沿':>9} {'B下沿':>7} |  说明")
for q in range(0, int(analysis_end // 60) * 60 + 1, 60):
    a_t, a_b = at(a_top, q), at(a_bot, q)
    b_t, b_b = at(b_top, q), at(b_bot, q)
    note = ""
    if swap_start <= q <= swap_end:
        note = "← 交换过渡区"
    bs = f"{b_t:9.0f}" if not np.isnan(b_t) else "     遮挡"
    print(f"{q/60:6.0f} | {a_t:7.0f} {a_b:7.0f} | {bs} {b_b:7.0f} |  {note}")

#!/usr/bin/env python
"""按遮挡模型归属板面边缘，给出上下两块板的上沿/下沿运动轨迹。

背景（用户关键输入）：两块板大多数时间重叠，有些边缘会被另一块板遮挡。
跟踪器记录的是"可见边界"，边界归属会随遮挡关系切换：
  · 上板（前层）可见性最好：上沿=边3，下沿=边2；
  · 下板（后层）大多被上板挡住：真实上沿不可见（≈藏在上板下沿之后），
    可见上界=边1，下沿=边4（边5 为换轨伴线，虚线供核对）。

输出：
  board_edges.png   两块板的上/下沿轨迹（上板=整板带；下板=可见部分带）
  控制台            每分钟位置表 + 归属说明

用法：python board_edges.py [--tracks out/1mp4_20m/tracks.json]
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
args = AP.parse_args()

d = json.loads(Path(args.tracks).read_text(encoding="utf-8"))
if args.cabinet not in d["cabinets"]:
    raise SystemExit(f"tracks 中没有柜体 {args.cabinet!r}；可用值：{', '.join(d['cabinets'])}")
cab = d["cabinets"][args.cabinet]
x1, y1, x2, y2 = cab["box"]
samples = cab["samples"]

ts = sorted({p[0] for m in samples.values() for p in m})
tg = np.array(ts, dtype=float)
edges = {}
for idx, m in samples.items():
    arr = np.array(m, dtype=float)
    y = np.interp(tg, arr[:, 0], arr[:, 1])
    y[(tg < arr[0, 0]) | (tg > arr[-1, 0])] = np.nan
    edges[int(idx)] = y
# 按平均位置自上而下：e_top=上板上沿, e_mid=上板下沿, e_up=下板可见上界,
# e_p1/e_p2 = 底部换轨对（下板下沿及其伴线）
order = sorted(edges, key=lambda k: np.nanmean(edges[k]))
e_top, e_mid, e_low, e_p1, e_p2 = (edges[order[i]] for i in range(5))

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
C_UP, C_DN = "#1f6feb", "#cf222e"

fig, axes = plt.subplots(2, 1, figsize=(14, 8.6), sharex=True,
                         gridspec_kw=dict(height_ratios=[1.15, 1]))

# ── 上板（前层） ──
ax = axes[0]
ax.fill_between(tm, e_top, e_mid, color="#9ecae1", alpha=0.55, zorder=1,
                label="上板板面（可见部分）")
ax.plot(tm, e_top, color=C_UP, lw=2, label="上板上沿（边3）")
ax.plot(tm, e_mid, color="#08519c", lw=2, label="上板下沿（边2）")
ax.axhline(y1, color="#666", ls="--", lw=1)
ax.axhline(y2, color="#666", ls="--", lw=1)
ax.set_ylim(y2 + 20, y1 - 20)
ax.set_ylabel("位置（帧像素，上=画面上方）")
ax.set_title(f"上板（前层）上/下沿轨迹　柜体 y {y1}~{y2}", fontsize=12, loc="left")
ax.grid(alpha=0.25)
ax.legend(fontsize=9, loc="upper right")

# ── 下板（后层，大多被上板遮挡） ──
ax = axes[1]
ax.fill_between(tm, e_mid, e_low, color="#fcae91", alpha=0.45, zorder=1,
                label="下板可见部分（上界=上板下沿遮挡线）")
ax.plot(tm, e_low, color=C_DN, lw=2, label="下板可见上界（边1）")
ax.plot(tm, e_p2, color="#7f2704", lw=1.6, label="下板下沿（边4）")
ax.plot(tm, e_p1, color="#7f2704", lw=1.2, ls=":",
        label="边5（边4 换轨时的伴线，供核对）")
ax.axhline(y2, color="#666", ls="--", lw=1)
ax.set_ylim(y2 + 20, y1 - 20)
ax.set_xlabel("时间（分钟）")
ax.set_ylabel("位置（帧像素，上=画面上方）")
ax.set_title("下板（后层）上/下沿轨迹　★上板遮挡期间下板上沿不可见，"
             "可见上界随上板下沿移动", fontsize=12, loc="left")
ax.grid(alpha=0.25)
ax.legend(fontsize=9, loc="upper right")

fig.suptitle(f"上下两块板上/下沿运动轨迹（{args.cabinet}）", fontsize=14)
fig.tight_layout()
out_path = Path(args.out) if args.out else Path(args.tracks).with_name("board_edges.png")
fig.savefig(out_path, dpi=135)
print("→", out_path)

# ── 控制台：每分钟位置表 ──
def at(arr, q):
    return float(np.interp(q, tg, arr))

print(f"\n{'t(min)':>6} | {'上板上沿':>9} | {'上板下沿':>9} | {'上板高度':>8} | "
      f"{'下板可见上界':>11} | {'下板下沿(边4)':>11}")
for q in range(0, int(tg[-1] // 120) * 120 + 1, 120):
    top, mid, low, p2 = (at(a, q) for a in (e_top, e_mid, e_low, e_p2))
    print(f"{q/60:6.0f} | {top:9.0f} | {mid:9.0f} | {mid-top:8.0f} | "
          f"{low:11.0f} | {p2:11.0f}")
print("""
归属说明：
  · 上板 = 前层，上下沿全程可见（边3/边2）；
  · 下板 = 后层，真实上沿被上板遮挡（贴着上板下沿），表里"可见上界"=
    下板未被遮挡部分的最高位置；下板被拉出越多，可见上界越高；
  · 边5/边4 交叉换轨时，跟踪器可能跟随相邻可见边界，边4 暂取为下板下沿主轨；
  · 两板高度若明显不等或上板上下沿不同步，说明该时段归属需要人工核对视频。
""")

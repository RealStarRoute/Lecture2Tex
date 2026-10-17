#!/usr/bin/env python
"""画每块黑板面板的移动轨迹。

数据源：boards_diag/track_{tag}.json（逐观测记录，capture.py 落盘）。
  · cx/cy  = 面板四角中心（帧坐标）→ 面板自身的移动路径（2D 平面图）
  · shift  = 相邻观测间的内容纵向位移（行剖面相关，px）→ 内容滚动轨迹
    （滚动黑板的"移动"= 板面内容在固定窗口里上下滚动，累积位移 = 表面
    走过的路程）

输出（outdir/boards_diag/）：
  trajectory_rolling.png      2×2：每面板内容累积滚动位移 vs 时间
  trajectory_panel_path.png   2×2：每面板中心在画面里的运动路径

用法：
  python plot_trajectory.py --outdir data/new_full_pages
"""
import argparse
import json
from pathlib import Path

import numpy as np
import cv2

# 中文字体：系统里有 Droid Sans Fallback，注册给 matplotlib（默认 DejaVu
# Sans 没有中日韩字形，标题会变方框）。
import matplotlib
import matplotlib.font_manager as _fm
for _fp, _name in (
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
    ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
    ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
):
    if Path(_fp).exists():
        _fm.fontManager.addfont(_fp)
        matplotlib.rcParams["font.sans-serif"] = [_name, "DejaVu Sans"]
        break
matplotlib.rcParams["axes.unicode_minus"] = False

AP = argparse.ArgumentParser()
AP.add_argument("--outdir", default="data/new_full_pages")
args = AP.parse_args()

diag = Path(args.outdir) / "boards_diag"
tracks = {}
for f in sorted(diag.glob("track_*.json")):
    tag = f.stem.replace("track_", "")
    tracks[tag] = json.loads(f.read_text(encoding="utf-8"))

# ── 轨迹有数据的面板按画面位置排序（左上→右上→左下→右下）──────────
infos = []
for tag, tr in tracks.items():
    if not tr:
        continue
    cx = float(np.mean([r.get("cx", 0) for r in tr[:50]]))
    cy = float(np.mean([r.get("cy", 0) for r in tr[:50]]))
    infos.append((tag, cx, cy))
infos.sort(key=lambda x: (round(x[2] / 400), x[1]))       # 行=y，列=x


def _axes(fig, sub):
    return fig.add_subplot(sub)


def plot_rolling(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(infos)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(13, 3.2 * rows), squeeze=False)
    for k, (tag, _, _) in enumerate(infos):
        ax = axes[k // cols][k % cols]
        tr = tracks[tag]
        t = np.array([r["t"] for r in tr]) / 60.0            # 分钟
        shift = np.array([r.get("shift", 0) for r in tr], dtype=float)
        cum = np.cumsum(shift)
        ax.plot(t, cum, lw=1.4, color="#1f6feb", label="累积滚动位移")
        mv = shift != 0
        ax.scatter(t[mv], cum[mv], s=12, color="#d29922", zorder=3,
                   label=f"滑动观测 (n={int(mv.sum())})")
        ax.set_title(f"{tag}  内容滚动轨迹", fontsize=11)
        ax.set_xlabel("时间（分钟）")
        ax.set_ylabel("累积位移（px，面板画布）")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle("滚动黑板：每块面板的内容移动轨迹（累积位移=表面走过的路程）",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("→", path)


def plot_panel_path(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(infos)
    cols = 2
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(6.4 * cols, 3.6 * rows),
                             squeeze=False)
    for k, (tag, _, _) in enumerate(infos):
        ax = axes[k // cols][k % cols]
        tr = tracks[tag]
        cx = np.array([r.get("cx", 0) for r in tr])
        cy = np.array([r.get("cy", 0) for r in tr])
        t = np.array([r["t"] for r in tr])
        # 轨迹按时间上色（蓝→红）
        pts = ax.scatter(cx, cy, c=t, s=6, cmap="coolwarm")
        ax.plot(cx, cy, lw=0.5, color="#999", alpha=0.6)
        ax.plot(cx[0], cy[0], marker="o", ms=9, color="#1a7f37")   # 起点
        ax.plot(cx[-1], cy[-1], marker="s", ms=9, color="#cf222e")  # 终点
        ax.set_title(f"{tag}  面板中心运动路径（绿=起点 红=终点）", fontsize=11)
        ax.set_xlabel("画面 x（px）")
        ax.set_ylabel("画面 y（px）")
        ax.invert_yaxis()                       # 图像坐标：y 向下
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        fig.colorbar(pts, ax=ax, shrink=0.8, label="时间（s）")
    for k in range(n, rows * cols):
        axes[k // cols][k % cols].axis("off")
    fig.suptitle("每块黑板面板自身的移动轨迹（四角中心逐观测位置）", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("→", path)


plot_rolling(diag / "trajectory_rolling.png")
plot_panel_path(diag / "trajectory_panel_path.png")

# 顺带输出数值摘要：每面板滚动次数/总路程/面板自身漂移
print("\n面板        滑动观测  总滚动路程   中心漂移(起→终)")
for tag, _, _ in infos:
    tr = tracks[tag]
    shift = np.array([r.get("shift", 0) for r in tr], dtype=float)
    cx = np.array([r.get("cx", 0) for r in tr])
    cy = np.array([r.get("cy", 0) for r in tr])
    drift = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
    print(f"{tag:10s}  {int((shift != 0).sum()):6d}    {abs(shift.sum()):8.0f}px"
          f"    ({cx[0]:.0f},{cy[0]:.0f})→({cx[-1]:.0f},{cy[-1]:.0f}) 漂移 {drift:.0f}px")

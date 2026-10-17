"""诊断图（原型）：每块板一张曲线图 + 全片总览。

板会动的场景里，没有这几条曲线就无法判断「这次多截了一张」到底是阈值不对，
还是跟踪在拖动时飘了——所以诊断图不是可选项，是调参的唯一依据。
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lecture2tex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_CJK_FONTS = (
    ("/usr/share/fonts/truetype/arphic/uming.ttc", "AR PL UMing CN"),
    ("/mnt/c/Windows/Fonts/msyh.ttc", "Microsoft YaHei"),
    ("/mnt/c/Windows/Fonts/simhei.ttf", "SimHei"),
    ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", "Droid Sans Fallback"),
)
_CJK_SET = "DejaVu Sans"
for _fp, _name in _CJK_FONTS:
    if Path(_fp).exists():
        from matplotlib import font_manager
        font_manager.fontManager.addfont(_fp)
        _CJK_SET = _name
        break
plt.rcParams["font.family"] = [_CJK_SET, "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

EV_COLOR = {"start": "#2e7d32", "settle": "#c0392b", "erase": "#8e44ad",
            "suspend": "#7a7a7a", "resume": "#0e7c7b"}


def plot_board(board: dict, out: Path) -> Path:
    tr = board["state"].track
    if not tr:
        return out
    t = [r["t"] for r in tr]
    fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1, 1]})
    axes[0].plot(t, [r["add"] for r in tr], lw=1.0, color="#2f66ad",
                 label="新增笔画率 add_rate")
    axes[0].plot(t, [-r["rm"] for r in tr], lw=0.8, color="#a04000",
                 label="−消失率 rm_rate")
    axes[0].set_ylabel("activity")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(t, [r["ink"] for r in tr], lw=1.2, color="#14304f")
    axes[1].set_ylabel("ink_frac")
    axes[2].plot(t, [r["vis"] for r in tr], lw=1.2, color="#0e7c7b", label="可见率")
    axes[2].plot(t, [r["occ"] for r in tr], lw=1.0, color="#7a7a7a", label="遮挡率")
    axes[2].plot(t, [r["conf"] for r in tr], lw=1.0, color="#b9770e", label="跟踪置信")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_ylabel("vis / occ / conf")
    qt = board.get("quad_track") or []
    if qt:
        axes[3].plot([p[0] for p in qt], [p[1] for p in qt], lw=1.1,
                     color="#c0392b", label="板面中心 x")
        axes[3].plot([p[0] for p in qt], [p[2] for p in qt], lw=1.1,
                     color="#2f66ad", label="板面中心 y")
        axes[3].legend(fontsize=8, loc="upper right")
        axes[3].set_ylabel("quad 中心 (px)")
    axes[3].set_xlabel("t (s)")

    for ev in board["events"]:
        c = EV_COLOR.get(ev["name"], "#333")
        for ax in axes:
            ax.axvline(ev["t"], color=c, lw=0.9, ls="--", alpha=0.6)
        axes[3].annotate(ev["name"], (ev["t"], 0), fontsize=7, color=c,
                         rotation=90, va="bottom")
    axes[0].set_title(f"板 {board['id']} —— 事件与曲线（虚线=事件；"
                      f"settle 红、erase 紫、suspend 灰）")
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)
    return out


def plot_overview(boards: list[dict], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(16, 5))
    for b in boards:
        tr = b["state"].track
        if not tr:
            continue
        ax.plot([r["t"] for r in tr], [r["ink"] for r in tr], lw=1.1,
                label=f"板 {b['id']} 墨迹占比")
        for ev in b["events"]:
            ax.axvline(ev["t"], color=EV_COLOR.get(ev["name"], "#333"),
                       lw=0.8, ls="--", alpha=0.5)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("ink_frac")
    ax.set_title("全片总览：各板墨迹曲线与事件")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)
    return out

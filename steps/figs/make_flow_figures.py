#!/usr/bin/env python3
"""生成 steps/figs 下的两张流程图（纯 matplotlib，不联网、不依赖 graphviz）。

    MPLCONFIGDIR=/tmp/mplconfig ~/miniconda3/envs/20260930/bin/python \
        steps/figs/make_flow_figures.py

产物（直接嵌在 ../数据流图.md 里）：
    图1-步骤递进关系.png   每步的输入 / 输出 / 顺序与依赖
    图2-数据流与拼接键.png  产物级数据流：哪条边靠什么键拼起来

口径来自 run.sh / run_incremental.py:build_steps() 与各步主程序；改流程后重跑本脚本。
字体：Latin 用 DejaVu Sans，中文缺失时回退到 Droid Sans Fallback（font.family 必须给列表）。
"""
from __future__ import annotations

import os
from pathlib import Path

# ⚠️ 本机 ~/.config/matplotlib 不可写，import pyplot 之前把缓存指到 /tmp。
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig-lecture2tex")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

if Path(CJK_FONT).exists():
    font_manager.fontManager.addfont(CJK_FONT)
# ⚠️ 必须把 font.family 设成**列表**才会触发 matplotlib ≥3.6 的逐字回退；
#    只设 font.sans-serif 只会解析出单一字体，中文全变方框。
plt.rcParams["font.family"] = ["DejaVu Sans", "Droid Sans Fallback"]
plt.rcParams["axes.unicode_minus"] = False

# 配色
C_STEP = "#e3edfb"    # 主流程步骤
C_OPT = "#f4f4f4"     # 可选 / 未就位
C_ART = "#fdf0dc"     # 中间产物
C_PDF = "#f3e6fb"     # 最终交付
C_DATA = "#e6f4e6"    # 外部输入（视频）
E_STEP = "#2f66ad"
E_OPT = "#8a8a8a"
E_ART = "#b5761b"
E_PDF = "#6a3fa0"
E_DATA = "#2e7d32"
RED = "#c0392b"

DASH = (0, (5, 4))


def box(ax, x, y, w, h, title, body="", *, fc=C_STEP, ec=E_STEP, ls="-",
        tfs=13, bfs=10.5, tcolor="#14304f", bcolor="#333333", z=2):
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.3,rounding_size=1.0",
        fc=fc, ec=ec, lw=1.7, ls=ls, zorder=z))
    if body:
        ax.text(x, y + h * 0.20, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=tcolor, zorder=z + 1)
        ax.text(x, y - h * 0.26, body, ha="center", va="center",
                fontsize=bfs, color=bcolor, zorder=z + 1, linespacing=1.5)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=tfs,
                fontweight="bold", color=tcolor, zorder=z + 1)


def edge(ax, p1, p2, label=None, *, color="#3a3a3a", ls="-", lw=1.7,
         rad=0.0, lx=None, ly=None, fs=10, lcolor=None, ha="center",
         label_box=True):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=16, lw=lw, color=color,
        ls=ls, shrinkA=1, shrinkB=1, zorder=1,
        connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx = lx if lx is not None else (p1[0] + p2[0]) / 2
        my = ly if ly is not None else (p1[1] + p2[1]) / 2
        kw = dict(fc="white", ec="none", alpha=0.9, pad=1.0) if label_box else None
        ax.text(mx, my, label, ha=ha, va="center", fontsize=fs,
                color=lcolor or color, zorder=4, linespacing=1.45, bbox=kw)


def note(ax, x, y, text, *, fs=10.5, color="#444", ha="left", va="center"):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, zorder=4,
            linespacing=1.7)


# ══════════════════════════════════════════════════════════════════ 图 1
def fig1(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(18.5, 16.5), dpi=115)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 120)
    ax.axis("off")

    ax.text(0.5, 117.6, "图 1  Lecture2Tex /steps —— 每步的递进关系与输入 / 输出",
            fontsize=18, fontweight="bold", color="#14304f")
    note(ax, 0.5, 114.2,
         "顺序 = run.sh 的执行顺序（左侧灰箭头）。实线框 = 主流程；虚线框 = 可选步骤"
         "（入口程序缺失时 run.sh 打印提示并跳过）。输入 = 它读谁，输出 = 它写什么。\n"
         "唯一的外部输入是同一个视频：① 读画面、② 读音轨（两者互不依赖，显存够可并行）。\n"
         "⚠️ ① 的运行目标已改成「整板截图」（不再按行切），本图画的是现状实现——"
         "迁移清单见 01_wholeboard_capture/README.md。",
         fs=11)

    rows = [
        ("00_env  环境自检", "test_env.py / download_models.sh", "pre",
         "读：环境与文件系统（不读任何产物）\n"
         "写：终端报告【不产出任何文件】—— 前置，不过就别往下走"),
        ("① 01_wholeboard_capture  整板捕获", "board_lines_batch → board_timeline", "step",
         "【目标】等一块黑板写完，截一张干净的整板图（不再按行切）\n"
         "【现状】仍按行切：读视频，写 lines.json（id=书写顺序, t_first, bbox_native）+ lines/line_XXXX.png"),
        ("② 02_asr  语音转写", "asr_whisper.py（faster-whisper large-v3-turbo）", "step",
         "读：视频音轨（走 PyAV）+ hotwords-default.txt（或 HOTWORDS 环境变量）\n"
         "写：asr.json（segments[start,end) + text + avg_logprob）+ *.srt 副产物"),
        ("③ 03_ocr  板书行 OCR", "ocr_lines.py → ocr_paddle.py", "step",
         "读：① 的 lines.json + lines/ 行图（有 _fused.png 时优先用它）\n"
         "写：ocr.json —— 逐行文本，按 id 与 lines.json 1:1 对齐；ocr_image 记实际用的图"),
        ("④ 04_pictures  板书手绘图", "extract_pictures.py（未就位）", "opt",
         "读：① 的文字框 + 板面图（board_state_XX.png / board_ink_mask.png，在 _chunks/ 里）、③（可选）\n"
         "写：pictures/fig_XXXX.png + pictures.json；run.sh 跳过"),
        ("⑤ 05_refine  精筛", "水印 / 播放器 UI / 包含式重复", "step",
         "读：① 行表 + ③ ocr.json（必需，算 text_sim ≥ 0.72）+ 原视频（1 fps 扫全片算 present_frac）\n"
         "写：就地改写 lines.json / ocr.json（keep / drop_reason / dropped / kept_ids / refine）"
         "+ 真删被剔除的行图"),
        ("⑥ 06_tuneOcrAsr  OCR×ASR 互证", "tune_ocr_asr.py（未就位）", "opt",
         "读：① lines.json + ② asr.json + ③ ocr.json（两路证据交叉验证）\n"
         "写：校正后的 ocr.json / asr.json + tune_report.txt + tune.json；run.sh 跳过"),
        ("⑦ 07_tier1_tex  档1 素材稿", "build_tex.py（零 LLM，确定性）", "step",
         "读：③ 的文字 + ① 的几何 + ② 的讲解与时长 + 视频（detect_cuts 逐帧扫全片）\n"
         "写：cuts.json（硬切点缓存 · 全链唯一真源）+ notes.tex → build/notes.pdf"),
        ("⑧ 08_tier2_llm  档2 真笔记", "polish_tex.py + prompts/notes.zh.txt", "step",
         "读：⑦ 的 cuts.json，并复用它的 assign_segments() 自己重算片段（不读 notes.tex）\n"
         "     + ①②③ + 本地 llama-server\n"
         "写：notes2.tex → build2/notes2.pdf + llm_raw/seg_NN.prompt.txt + seg_NN.tex"),
        ("09_test  逐步骤评测", "针对 ①–⑧ 各建一份（未就位）", "opt",
         "读：①–⑧ 的产物（只读，绝不改写，也不往工作目录丢文件）\n"
         "写：结果只落 09_test/ 或 eval/ —— 【不在 run.sh 里】"),
    ]

    xs, ws = 18.0, 30.0          # 步骤框
    xi, wi = 67.0, 62.0          # 输入/输出框
    y0, dy = 106.0, 10.6
    ys = [y0 - i * dy for i in range(len(rows))]

    for (title, sub, kind, io), y in zip(rows, ys):
        fc, ec, ls = C_STEP, E_STEP, "-"
        if kind == "opt":
            fc, ec, ls = C_OPT, E_OPT, DASH
        elif kind == "pre":
            fc, ec, ls = "#eef6ff", "#5b8ec9", DASH
        box(ax, xs, y, ws, 8.6, title, sub, fc=fc, ec=ec, ls=ls,
            tfs=12.5, bfs=9.8)
        n = io.count("\n") + 1
        h = 7.4 if n <= 2 else 9.6
        ax.add_patch(FancyBboxPatch(
            (xi - wi / 2, y - h / 2), wi, h,
            boxstyle="round,pad=0.3,rounding_size=1.0",
            fc=C_ART, ec=E_ART, lw=1.5, zorder=2))
        ax.text(xi - wi / 2 + 1.6, y, io, ha="left", va="center", fontsize=10.2,
                color="#4a3410", zorder=3, linespacing=1.55)

    for a, b in zip(ys, ys[1:]):
        edge(ax, (xs - ws / 2 - 2.0, a - 4.3), (xs - ws / 2 - 2.0, b + 4.3),
             color="#a8a8a8", lw=1.4)
    note(ax, 0.5, (ys[0] + ys[-1]) / 2, "run.sh\n顺序", fs=9.5, color="#888",
         ha="center")

    note(ax, 0.5, 4.4,
         "两条线在「片段」上汇合：③ 的文本 + ① 的 bbox 靠 id 拼；板书行按 t_first 落进 "
         "cuts 划出的屏幕片段；片段按 t0 ≤ start < t1 拿到 ② 的讲解。② 直接喂 ⑦ 与 ⑧。\n"
         "位置是硬依赖：③ 必须在 ⑤ 之前（去重要用 OCR 文本）；⑥ 必须在 ⑤ 之后、⑦ 之前"
         "（拼进素材稿后再改就得连跑 ⑦⑧）。",
         fs=11)

    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", out)


# ══════════════════════════════════════════════════════════════════ 图 2
def fig2(out: Path) -> None:
    # 宽高比 ≈1.4（原来 25×13.5 ≈1.85 太扁）；坐标不动，只把画布收窄、加高。
    fig, ax = plt.subplots(figsize=(21.5, 15.2), dpi=110)
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 120)
    ax.axis("off")

    ax.text(1, 117, "图 2  产物级数据流与拼接键 —— 节点 = 文件 / 程序，边上写明靠什么拼",
            fontsize=18, fontweight="bold", color="#14304f")
    note(ax, 1, 113.4,
         "核心三条键：① 文字（ocr.json）与几何（lines.json）靠 id join；"
         "② 板书行靠 t_first 落进 cuts.json 划出的屏幕片段；③ 片段靠 t0 ≤ start < t1 取到讲解。",
         fs=11.5)

    S = 78.0      # 步骤行
    A = 50.0      # 产物行
    B = 32.0      # 次级产物行
    X = dict(v=12.0, s1=44.0, s3=80.0, s5=116.0, s7=154.0, s8=190.0)

    box(ax, X["v"], S, 18, 10, "video", "原视频", fc=C_DATA, ec=E_DATA, tfs=12.5)
    box(ax, X["s1"], S, 26, 10, "① 整板捕获", "board_lines_batch（现状按行切）",
        tfs=12.0)
    box(ax, X["s3"], S, 26, 10, "③ OCR 板书行", "ocr_lines.py", tfs=12.5)
    box(ax, X["s5"], S, 26, 10, "⑤ 互证", "tune_ocr_asr.py", tfs=12.5)
    box(ax, X["s7"], S, 26, 10, "⑦ 档1", "build_tex.py", tfs=12.5)
    box(ax, X["s8"], S, 26, 10, "⑧ 档2", "polish_tex.py", tfs=12.5)

    box(ax, X["s1"], 103, 26, 9, "② ASR 转写", "asr_whisper.py", tfs=12.5)
    box(ax, X["s3"], 103, 30, 8, "asr.json  segments[start,end)", "text + avg_logprob",
        fc=C_ART, ec=E_ART, tfs=10.2, bfs=9.6)

    box(ax, X["s1"], A, 26, 8, "lines.json  id=书写顺序", "t_first · bbox_native",
        fc=C_ART, ec=E_ART, tfs=10.2, bfs=9.6)
    box(ax, X["s1"], B, 26, 7, "lines/line_XXXX.png", "（+ _fused.png）",
        fc=C_ART, ec=E_ART, tfs=10.0, bfs=9.4)
    box(ax, X["s3"], A, 28, 8, "ocr.json  id 与 lines.json 1:1", "text + ocr_image",
        fc=C_ART, ec=E_ART, tfs=10.2, bfs=9.6)
    box(ax, X["s5"], A, 30, 9, "就地改写 ① ③ 的产物",
        "keep / drop_reason / dropped（真删行图）", fc="#fdeaea", ec=RED, tfs=10.6,
        bfs=9.6, ls=DASH)
    box(ax, X["s7"], A, 28, 8, "cuts.json  硬切点", "全链唯一真源",
        fc=C_ART, ec=E_ART, tfs=10.2, bfs=9.6)
    box(ax, X["s7"], B, 28, 8, "notes.tex", "→ build/notes.pdf", fc=C_PDF,
        ec=E_PDF, tfs=10.2, bfs=9.6)
    box(ax, X["s8"], A, 28, 8, "notes2.tex", "→ build2/notes2.pdf", fc=C_PDF,
        ec=E_PDF, tfs=10.2, bfs=9.6)
    box(ax, X["s8"], B, 28, 8, "llm_raw/seg_NN.*", "prompt + 裸输出（调试用）",
        fc=C_ART, ec=E_ART, tfs=10.0, bfs=9.4)

    # ── 边 ──
    edge(ax, (X["v"] + 9, S), (X["s1"] - 13, S), color=E_DATA)
    edge(ax, (X["v"] + 7, S + 5), (X["s1"] - 9, 99), label="音轨",
         lx=20, ly=90, fs=10, color=E_DATA, rad=0.25)

    edge(ax, (X["s1"], S - 5), (X["s1"], A + 4), label="写", lx=X["s1"] + 5,
         ly=(S + A) / 2, fs=10, color=E_ART)
    edge(ax, (X["s1"] - 10, A - 4), (X["s1"] - 10, B + 3.5), label="裁行",
         lx=X["s1"] - 16, ly=(A + B) / 2, fs=10, color=E_ART)

    edge(ax, (X["s1"] + 13, 55), (X["s3"] - 11, 72.5), label="id join",
         lx=58, ly=61.5, fs=11, color=E_STEP)
    edge(ax, (X["s3"], S - 5), (X["s3"], A + 4), label="写", lx=X["s3"] + 5,
         ly=(S + A) / 2, fs=10, color=E_ART)

    edge(ax, (X["s1"] + 13, 58), (X["s5"] - 12, 72.5), label="① 的几何 + t_first",
         lx=76, ly=68, fs=10, color=E_STEP)
    edge(ax, (X["s3"] + 14, 54), (X["s5"] - 12, 68), label="③ 的 text_sim ≥ 0.72",
         lx=100, ly=60, fs=10, color=E_STEP)
    edge(ax, (X["s5"], A - 4.5), (X["s1"], B - 0), color=RED, ls=DASH, lw=1.5,
         label="就地写回 / 真删", lx=X["s5"] - 6, ly=42, fs=10, lcolor=RED)

    edge(ax, (X["s5"] + 13, S), (X["s7"] - 13, S), label="keep=True 的行",
         lx=(X["s5"] + X["s7"]) / 2, ly=S + 7.5, fs=10.5, color=E_STEP)
    edge(ax, (X["s7"], S - 5), (X["s7"], A + 4), label="扫全片后落盘", lx=X["s7"] + 10,
         ly=(S + A) / 2, fs=10, color=E_ART)
    edge(ax, (X["s7"], A - 4), (X["s7"], B + 4), color=E_PDF)

    edge(ax, (X["s7"] + 13, S), (X["s8"] - 13, S),
         label="cuts.json + assign_segments()\n（不读 notes.tex）", lx=X["s7"] + 18,
         ly=S + 9.5, fs=10, color=E_STEP)
    edge(ax, (X["s8"], S - 5), (X["s8"], A + 4), color=E_PDF)
    edge(ax, (X["s8"] - 8, A - 4), (X["s8"] - 8, B + 4), color=E_PDF)

    # ② 的讲解直接配给 ⑦ / ⑧
    edge(ax, (X["s3"] + 15, 101), (X["s7"] - 6, S + 5),
         label="asr.json：t0 ≤ start < t1（② 直接喂 ⑦ 与 ⑧）", lx=124, ly=94,
         fs=10.5, color=RED)
    edge(ax, (X["s3"] + 15, 105), (X["s8"] - 13, S + 3), color=RED, ls=DASH,
         lw=1.3, rad=-0.06)
    edge(ax, (X["s7"] + 14, 47), (X["s8"] - 14, S - 5), color=E_STEP, ls=DASH,
         lw=1.3, label="⑧ 也读 ①②③（load_segments）", lx=170, ly=61, fs=10)

    note(ax, 1, 20,
         "档1 的文档拼接 = preamble + Σ[ \\section*{片段 k} + itemize(ocrmix_to_tex(板书行)) "
         "+ quote(该时段 ASR) ] ；档2 = PREAMBLE + Σ[ LLM(模板 {{board}}, {{asr}}) 的裸输出 ] "
         "→ check_tex → tectonic。", fs=11)
    note(ax, 1, 13,
         "可选步骤：④ 抽手绘图（读 ① 的文字框 + 板面图，注意 _chunks/ 会被 ① 删掉）｜"
         "⑥ OCR×ASR 互证（读 ①②③，校正后就地回写 ocr.json / asr.json，"
         "位置必须在 ⑤ 之后、⑦ 之前）。二者不产出下游必需的文件，程序未就位即跳过。",
         fs=11)
    note(ax, 1, 6,
         "t_first 的真源：① 按 NCC 匹配首次出现，⑤ 再用 1 fps 全片扫描覆盖它 —— "
         "所以 ⑤ 跑没跑过，片段划分会不一样；t_first=None 的行单列「时刻未知」一节，不配任何讲解。",
         fs=11)

    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    # 文件名用 ASCII：中文名在部分 Markdown 渲染器里做图片链接会失效。
    fig1(HERE / "fig1-steps-io.png")
    fig2(HERE / "fig2-dataflow-join.png")

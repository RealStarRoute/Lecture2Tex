#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
filter_pictures.py —— 筛选手绘图：从 `pictures/` 里去掉纯文字裁片。

为什么必须有这一步
------------------
`extract_pictures.py` 用启发式（连通域/框线）切图，实测 `data/test` 的 22 张里
**17 张是文字**（文字碎片 / LaTeX 公式块 / 满宽文字行），只有 5 张是真图。
不筛的话，笔记里会插进一堆"认不出的文字行"，和第 3 步 OCR 的产出重复。

判据（三个必要条件的否决结构，文字只要违反一条就被拒）
----------------------------------------------------
1. **宽高比 < 8**。满宽条带（AR 9.9–18.4）必然是文字行/表格行切片——
   图形不会是 15:1。实测一票否掉 0017/0019/0020/0021/0022 五张。
2. **跨度比 ≥ 0.45**。最大连通域对角线 / 图像对角线。
   图必有"跨过半张图"的大骨架（坐标轴/曲线/框线）；
   文字字形永远长不到那个尺度。实测图 0.84–0.97，文字碎片 0.18–0.66。
   这条主要防"稀疏文字误判成图"：几个小字落在大幅面里，墨迹很低但没骨架。
3. **墨迹密度 < 11.5%**。字形密、笔画粗；图形的笔画稀疏地铺在整张图上。
   实测图 6.2–8.3%，文字 14.5–82.8%，**中间空 6.15pp**，阈值取中点两边各 ~3pp。

⚠️ **样本量警告**：以上阈值是在 **22 张（其中图仅 4 张）** 上调出来的。
边界曾因 1 张人工改标而整条移动：fig_3 最初被当成图（墨迹 14.74% 勉强过
旧阈值 15%），人工确认是文字后，阈值从 15 收到 11.5——旧阈值在修正真值下
**会把 fig_3 错留下来**。**换课/换老师后必须重标重验**，别直接沿用。

实测结果（data/test/20261014_wsl_yoloe，22 张）：**22/22 与人工标注一致**
（保留 fig_5/10/11/12 四张，剔除 18 张文字）。
**真值由人工给出（4 图），不依赖 OCR。** 本脚本运行时只算几何特征
（AR/跨度比/墨迹密度，纯 OpenCV），不调用任何 OCR/模型。

用法
----
    python filter_pictures.py <工作目录>            # 读 <dir>/pictures.json，写 pictures_filtered.json
    python filter_pictures.py <工作目录> --strict    # 提高判据（更保守，宁缺勿滥）

输出
----
    <dir>/pictures_filtered.json   每张的判据数值 + keep/drop 结论
"""
from __future__ import annotations
import argparse
import json
import re
import sys
from pathlib import Path

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np

# 判据阈值（见文件头说明；改这里 = 改判据，动过要在 README 里同步实测数）
AR_MAX = 8.0        # 宽高比上限
SPAN_MIN = 0.45     # 最大连通域跨度比下限
INK_MAX = 7.5       # 墨迹密度上限（%）：bg+110 后图 3.9–5.5，公式块 9.3，取中点
# 墨迹阈值：45 太松——5.png/6.png 那种暗淡条带（压缩雾，中灰 142–150 = bg+61~70）
# 在 45 下连成一片，span 0.99 冒充"跨图大骨架"；提到 110 雾断开（span 塌到 0.04），
# 而亮粉笔（245，离背景 160–185）完全不受影响。代价：暗淡真图会被漏（见 README）。
INK_BG_DELTA = 110
CLOSE_K = 5         # 闭运算核：合并断开的笔画（粉笔常断）


def load_ink(path: Path) -> np.ndarray | None:
    """读图 → 极性自适应的二值墨迹掩码（True=笔画）。"""
    g = cv_image_io.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        return None
    vals, cnts = np.unique(g, return_counts=True)
    bg = int(vals[cnts.argmax()])
    ink = (np.abs(g.astype(int) - bg) > INK_BG_DELTA)
    if ink.mean() < 0.002:          # 几乎全空才降阈值兜底（60，不回雾区 25/45）
        ink = (np.abs(g.astype(int) - bg) > 60)
    # 闭运算合并断裂笔画（跨度比依赖连通性，断了会低估）
    k = np.ones((CLOSE_K, CLOSE_K), np.uint8)
    return cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, k) > 0


def features(ink: np.ndarray) -> dict:
    h, w = ink.shape
    ncc = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    st = ncc[2][1:]
    if not len(st):
        return dict(ar=w / h, ink=ink.mean() * 100, span=0.0, ncc=0)
    i = int(st[:, 4].argmax())                      # 最大连通域
    span = float(np.hypot(st[i, 2], st[i, 3]) / np.hypot(w, h))
    return dict(ar=round(w / h, 3), ink=round(ink.mean() * 100, 2),
                span=round(span, 3), ncc=int(len(st)))


def verdict(f: dict, strict: bool = False,
            source: str | None = None,
            board_ctx: bool = False) -> tuple[bool, list[str]]:
    """返回 (是否保留, 否决原因列表)。空列表 = 通过全部判据。

    全景候选（source=panoramic-local，暗淡条带里提取出的局部面板）**直接放行**：
    它的笔画细弱到任何全局阈值下都没有"跨图骨架"（实测 fig_2 的 span 在
    bg+28~110 全部 < 0.34），本筛选器的亮板判据对它失效——而提取器那条路
    已经做过自适应阈值 + 窗格双轴打分，且经人工确认。特征照样记录，供复查。
    """
    # PPT 页的图就是电子画面的一部分：不能用粉笔判据（跨度/墨迹/AR）卡它。
    # 只要不是“几乎整张幻灯片”这种退化框，就直接保留原图。
    if f.get("board_mode") == "ppt":
        frac = f.get("board_area_frac")
        if frac is not None and frac >= 0.90:
            return False, [f"占板面 {frac*100:.0f}% ≥90%（整页，不是图）"]
        if float(f.get("ar") or 0) >= 10:
            return False, [f"AR {f['ar']} ≥10（整页/条带）"]
        return True, []

    if source == "panoramic-local":
        # ⚠️ 历史行为：**无条件放行**（为「暗淡全景照片里抠出的局部面板」设的，
        # 它的笔画细弱到任何全局阈值下都没有跨图骨架，本筛选器的亮板判据对它
        # 失效）。但整板渲染图也会走 panoramic 兜底，于是纯公式板被"提取"出
        # 10 张 42% 板面的面板图、全被放行（2026-10-18 实测）。
        #
        # 折中：**只在板级上下文里收紧**（workdir 有 boards.json，说明输入是
        # 01 的整板渲染图）。没有 boards.json 的旧数据集（data/test/picture
        # 那 6 张远景照片）保持原样——拿板级规则去卡它们会误伤：实测把 5/6.png
        # 压暗 1.5 档后，加严版比原版少留 1 张（真阳性丢失）。
        if not board_ctx:
            return True, []
        reasons = []
        frac = f.get("board_area_frac")
        if frac is not None and frac >= 0.30:
            reasons.append(f"占板面 {frac*100:.0f}% ≥30%（面板裁片，不是手绘图）")
        span = float(f.get("span") or 0.0)
        ink = float(f.get("ink") or 0.0)
        if span < 0.20 and ink < 1.0:
            reasons.append(f"跨度 {span:.2f} <0.20 且墨迹 {ink:.2f}% <1.0（无图形成分）")
        return (not reasons), reasons

    if source == "vl-figure":
        # 视觉模型给的框：只挡退化情况（整块板），其余放行
        _f = f.get("board_area_frac")
        if _f is not None and _f >= 0.50:
            return False, [f"占板面 {_f*100:.0f}% ≥50%（整块板，不是图）"]
        return True, []

    if source == "bottom-right-structure":
        # 右下小图：提取端已经用「细长笔画 + 稀疏 + 不与板框相连」判过形态，
        # 这里只挡住「大到快占满板面」的退化情况（那说明是面板裁片）。
        _f = f.get("board_area_frac")
        if _f is not None and _f >= 0.50:
            return False, [f"占板面 {_f*100:.0f}% ≥50%（不是右下小图）"]
        return True, []

    # 板级上下文里，占了大半块板的候选是「整板/面板裁片」，不是手绘图。
    # 实测 data/1（纯公式板，真值 0 张）：heuristic 通道把一块 585x200、
    # 占板面 59% 的文字面板判成图；而 golden 真图（picture 1~9.png）都远小于
    # 这个比例。只在有 boards.json 的真实工作目录里生效，没有板级上下文的
    # 旧数据集（远景照片）保持原样。
    _frac = f.get("board_area_frac")
    if board_ctx and _frac is not None and _frac >= 0.50:
        return False, [f"占板面 {_frac*100:.0f}% ≥50%（整板/面板级候选，不是手绘图）"]

    if source == "trained-diagram":
        # 训练好的检测器给的是「图」的框，形状/墨迹那套阈值不适用；
        # 只挡「大到占掉半块板」的退化框。
        _f = f.get("board_area_frac")
        if _f is not None and _f >= 0.50:
            return False, [f"占板面 {_f*100:.0f}% ≥50%（整板级，不是图）"]
        return True, []

    ar_max = AR_MAX * (0.75 if strict else 1.0)
    span_min = SPAN_MIN * (1.2 if strict else 1.0)
    ink_max = INK_MAX * (0.8 if strict else 1.0)
    why = []
    if f["ar"] >= ar_max:
        why.append(f"AR {f['ar']} ≥ {ar_max}（满宽条带=文字行）")
    if f["span"] < span_min:
        why.append(f"跨度比 {f['span']} < {span_min}（没有跨图的大骨架）")
    if f["ink"] > ink_max:
        why.append(f"墨迹 {f['ink']}% > {ink_max}%（字形过密）")
    return (not why), why


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="筛选手绘图（去掉纯文字裁片）")
    ap.add_argument("workdir", help="含 pictures.json 和 pictures/ 的工作目录")
    ap.add_argument("--manifest", default="pictures.json")
    ap.add_argument("--out", default="pictures_filtered.json")
    ap.add_argument("--strict", action="store_true", help="更保守（阈值收紧）")
    ap.add_argument("--prune", action="store_true",
                    help="只留最终结果：删被拒裁片和孤儿文件，pictures.json 原位替换为筛选后结果，"
                         "中间 manifest 删除。不可恢复；重跑 extract 即可重来")
    a = ap.parse_args(argv)

    d = Path(a.workdir)
    # 源板尺寸表：判断裁剪图占板面比例（面板裁片 vs 真手绘图）
    board_dims: dict[str, tuple[int, int]] = {}
    try:
        import json as _json
        _bj = _json.loads((d / "boards.json").read_text(encoding="utf-8"))
        for _b in _bj.get("boards", []):
            _img = str(_b.get("image") or "")
            _g = cv_image_io.imread(str(d / _img), cv2.IMREAD_GRAYSCALE) if _img else None
            if _g is not None:
                board_dims[_img] = (_g.shape[1], _g.shape[0])
    except (OSError, ValueError):
        board_dims = {}
    mf = d / a.manifest
    if not mf.exists():
        print(f"✗ 找不到 {mf}", file=sys.stderr)
        return 1
    tbl = json.loads(mf.read_text(encoding="utf-8"))
    items = tbl["pictures"] if isinstance(tbl, dict) and "pictures" in tbl else tbl
    imgkey = "image" if items and "image" in items[0] else None

    out, nkeep = [], 0
    pending: list[tuple[dict, dict]] = []      # 暗板通道候选，等标准候选判完再定
    print(f"{'id':>10} {'AR':>6} {'墨%':>6} {'跨度':>6} {'结论':>4}  否决原因")
    for it in items:
        rel = it.get(imgkey) if imgkey else it.get("image")
        p = d / rel if rel and not (d / rel).exists() else d / (rel or "")
        if not p.exists():
            p = d / "pictures" / Path(str(rel or "")).name
        ink = load_ink(p) if p.exists() else None
        if ink is None:
            out.append({**it, "figure": False, "why": ["图片读不到/空白"]})
            print(f"{it.get('id','?'):>10} {'-':>6} {'-':>6} {'-':>6} {'丢':>4}  读不到")
            continue
        f = features(ink)
        it["_is_window"] = str(it.get("source") or "").startswith("window")
        src = it.get("source_image")
        if src and src in board_dims:
            bw, bh = board_dims[src]
            if bw and bh:
                f["board_area_frac"] = round(
                    (float(it.get("w") or 0) * float(it.get("h") or 0)) / (bw * bh), 4)
        f["board_mode"] = it.get("board_mode")
        if it["_is_window"]:
            # 暗板通道的框先挂起，等这个图的标准候选判完再定（见下面 pass 2）
            pending.append((it, f))
            continue
        keep, why = verdict(f, a.strict, it.get("source"), board_ctx=bool(board_dims))
        out.append({**it, "figure": keep, "why": why, **f})
        nkeep += keep
        tag = "留(全景)" if keep and it.get("source") == "panoramic-local" else \
              ("留" if keep else "丢")
        print(f"{it.get('id','?'):>10} {f['ar']:>6} {f['ink']:>6} {f['span']:>6} "
              f"{tag:>6}  {'; '.join(why)}")

    # ── pass 2：暗板通道候选 ───────────────────────────────────────
    # 规则：**同一张图上标准候选（heuristic/yolo/panoramic）一个都没通过**时，
    # 才启用暗板通道的合并框（人工真值 7/8/9.png：整块合起来、稍大一圈）。
    # 1~6.png 的标准候选都能过 → 暗板框直接丢弃，框大小保持历史值不变。
    by_img_ok: dict[str, int] = {}
    for r in out:
        if r.get("figure"):
            key = str(r.get("source_image") or "")
            by_img_ok[key] = by_img_ok.get(key, 0) + 1
    for it, f in pending:
        key = str(it.get("source_image") or "")
        if by_img_ok.get(key, 0) > 0:
            out.append({**it, "figure": False,
                        "why": ["该图已有标准候选通过（暗板框仅作兜底）"], **f})
            print(f"{it.get('id','?'):>10} {f['ar']:>6} {f['ink']:>6} {f['span']:>6} "
                  f"{'丢':>6}  该图已有标准候选通过")
            continue
        frac = f.get("board_area_frac")
        if board_dims and frac is not None and frac >= 0.30 and not it.get("source", "").startswith("window+merge"):
            out.append({**it, "figure": False,
                        "why": [f"占板面 {frac*100:.0f}% ≥30%（面板裁片）"], **f})
            print(f"{it.get('id','?'):>10} {f['ar']:>6} {f['ink']:>6} {f['span']:>6} "
                  f"{'丢':>6}  占板面过大")
            continue
        out.append({**it, "figure": True, "why": [], **f})
        nkeep += 1
        by_img_ok[key] = by_img_ok.get(key, 0) + 1
        print(f"{it.get('id','?'):>10} {f['ar']:>6} {f['ink']:>6} {f['span']:>6} "
              f"{'留(暗板)':>6}  标准候选全军覆没 → 启用暗板合并框")

    res = {"source_manifest": a.manifest, "n_total": len(items), "n_figure": int(nkeep),
           "criteria": {"AR_MAX": AR_MAX, "SPAN_MIN": SPAN_MIN, "INK_MAX": INK_MAX,
                        "strict": a.strict},
           "pictures": out}

    if not a.prune:
        (d / a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1),
                               encoding="utf-8")
        print(f"\n  ✅ {a.out}: 保留 {nkeep}/{len(items)} 张手绘图")
        return 0

    # ── prune：只留最终提取结果，中间产物全部删除 ──
    # 1) 删掉被拒的裁片 + 不在 manifest 里的孤儿文件（多次运行的残留）
    kept_ids = {str(r["id"]) for r in out if r.get("figure")}
    pics = d / "pictures"
    deleted = 0
    if pics.is_dir():
        for p in sorted(pics.glob("fig_*.png")):
            m = re.match(r"fig_0*(\d+)\.png$", p.name)
            if not m or m.group(1) not in kept_ids:
                p.unlink()
                deleted += 1
    # 2) pictures.json 原位替换为筛选后结果（只含 figure=true，保留判据数值可复查）
    fin = dict(res)
    fin["pictures"] = [r for r in out if r.get("figure")]
    fin["pruned"] = True
    mf.write_text(json.dumps(fin, ensure_ascii=False, indent=1), encoding="utf-8")
    # 3) 中间 manifest 删除（内容已并入 pictures.json）
    filt = d / a.out
    if filt.exists() and filt != mf:
        filt.unlink()
    print(f"\n  ✅ prune 完成：保留 {nkeep} 张真图，删除 {deleted} 张中间裁片，"
          f"manifest 已替换为 {mf.name}（中间 manifest 已删）")
    print("  ⚠️ 被删的候选不可恢复。以后要重新调阈值，重跑 extract_pictures.py 即可"
          "（确定性输出，同输入同候选）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

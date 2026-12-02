#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方案二消融评测与可视化对照画廊：Single Baseline vs IR+Best-of-K vs Critic 闭环。

只读输入讲次目录（绝不修改 data/ 正式产物），把全部产物输出到独立 --outdir：
  - report.json   每张图各消融模式的完整指标与逐轮轨迹
  - report.md     可直接放进论文 / 挑战杯报告的量化对比表
  - gallery.html  答辩/导师展示用并排对照画廊（原板书图 / 纸面图 / 各模式渲染图 / SVG）

用法示例：
  python eval/eval_tikz_critic.py data/数学分析/4 data/信物/1 \\
      --outdir /tmp/tikz_eval --modes single critic --k 2 --rounds 2
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path
from typing import Any

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "03_ocr"))
sys.path.insert(0, str(ROOT / "steps" / "04_pictures"))

import refine_figures as R  # noqa: E402
import tikz_critic as T  # noqa: E402


def _collect_samples(dirs: list[Path], limit: int = 0) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for d in dirs:
        pj = d / "pictures.json"
        if not pj.is_file():
            continue
        doc = json.loads(pj.read_text(encoding="utf-8"))
        for pic in doc.get("pictures") or []:
            if not isinstance(pic, dict):
                continue
            if pic.get("board_mode") == "ppt":
                continue
            if pic.get("figure") is False:
                continue
            if not (pic.get("image") and pic.get("source_image") and pic.get("bbox_native")):
                continue
            if not (d / pic["source_image"]).is_file():
                continue
            stem = Path(pic["image"]).stem
            label = f"{d.parent.name}_{d.name}_{stem}"
            samples.append({"workdir": d, "pic": pic, "key": label, "stem": stem})
            if limit > 0 and len(samples) >= limit:
                return samples
    return samples


def _summarize_mode(rows: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    entries = [r["modes"][mode] for r in rows if mode in r["modes"]]
    n = len(entries)
    if n == 0:
        return {"mode": mode, "n": 0}
    eligible = [e for e in entries if not e.get("skipped")]
    ne = max(len(eligible), 1)
    c1 = sum(1 for e in eligible if e.get("compile_ok_first_try"))
    cf = sum(1 for e in eligible if e.get("compile_ok_final"))
    acc = sum(1 for e in eligible if e.get("accepted"))
    compiled = [e for e in eligible if e.get("compile_ok_final") and e.get("best")]
    nc = max(len(compiled), 1)
    zero_ov = sum(1 for e in compiled if (e["best"].get("label_overlap_count") or 0) == 0)
    avg_vis = sum(float(e["best"].get("visual_sim") or 0.0) for e in compiled) / nc if compiled else 0.0
    avg_lbl = sum(float(e["best"].get("label_recall") or 0.0) for e in compiled) / nc if compiled else 0.0
    # 综合分按全部可评测样本平均（编译失败记 0.0），避免失败基线虚高
    avg_tot = sum(
        float((e.get("best") or {}).get("total_score") or 0.0) if e.get("compile_ok_final") else 0.0
        for e in eligible
    ) / ne
    avg_calls = sum(int(e.get("api_calls") or 0) for e in entries) / n
    avg_sec = sum(float(e.get("elapsed_s") or 0.0) for e in entries) / n
    return {
        "mode": mode,
        "n_total": n,
        "n_skipped": n - len(eligible),
        "n_eligible": len(eligible),
        "compile_first_rate": round(c1 / ne, 4),
        "compile_final_rate": round(cf / ne, 4),
        "accept_rate": round(acc / ne, 4),
        "zero_overlap_rate": round(zero_ov / nc, 4) if compiled else 0.0,
        "avg_visual_sim": round(avg_vis, 4),
        "avg_label_recall": round(avg_lbl, 4),
        "avg_total_score": round(avg_tot, 4),
        "avg_api_calls": round(avg_calls, 2),
        "avg_elapsed_s": round(avg_sec, 2),
    }


def _build_markdown(summary: list[dict[str, Any]], rows: list[dict[str, Any]], modes: list[str]) -> str:
    lines = [
        "# 方案二（Critic 闭环板书手绘图 → TikZ/SVG）消融评测报告",
        "",
        "## 1. 总体指标对比",
        "",
        "| 模式 | 样本数（跳过） | Compile@1 | Compile@Final | Critic 采纳率 | 零重叠率 | 视觉相似度 | 标签召回 | 综合分 | 均调用 | 均耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| `{s['mode']}` | {s['n_total']} ({s['n_skipped']}) | {s['compile_first_rate']*100:.1f}% "
            f"| {s['compile_final_rate']*100:.1f}% | {s['accept_rate']*100:.1f}% "
            f"| {s['zero_overlap_rate']*100:.1f}% | {s['avg_visual_sim']:.3f} "
            f"| {s['avg_label_recall']:.3f} | {s['avg_total_score']:.3f} "
            f"| {s['avg_api_calls']:.1f} | {s['avg_elapsed_s']:.1f}s |"
        )
    lines += ["", "## 2. 逐图详情", ""]
    for r in rows:
        lines.append(f"### {r['key']}（{r.get('caption') or '无图注'}）")
        for m in modes:
            e = r["modes"].get(m) or {}
            b = e.get("best") or {}
            status = "跳过" if e.get("skipped") else ("✅ 采纳" if e.get("accepted") else "↩ 回退原图")
            lines.append(
                f"- **{m}**：{status} | 类型 `{e.get('diagram_type')}` | 编译 `{e.get('compile_ok_first_try')}→{e.get('compile_ok_final')}` "
                f"| score `{b.get('total_score', 0):.3f}` (topo={b.get('topology_score', 0)}, lbl={b.get('label_score', 0)}, lay={b.get('layout_score', 0)}, vis={b.get('visual_sim', 0):.2f}) "
                f"| 修补 {e.get('rounds_used', 0)} 轮 / {e.get('api_calls', 0)} 次调用"
            )
            if b.get("issues"):
                lines.append(f"  - 缺陷记录：{'；'.join(b['issues'][:3])}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _build_gallery_html(summary: list[dict[str, Any]], rows: list[dict[str, Any]], modes: list[str]) -> str:
    esc = html.escape
    sum_rows = "".join(
        f"<tr><td><b>{esc(s['mode'])}</b></td><td>{s['n_total']}</td>"
        f"<td>{s['compile_first_rate']*100:.1f}%</td><td>{s['compile_final_rate']*100:.1f}%</td>"
        f"<td><b>{s['accept_rate']*100:.1f}%</b></td><td>{s['zero_overlap_rate']*100:.1f}%</td>"
        f"<td>{s['avg_visual_sim']:.3f}</td><td>{s['avg_total_score']:.3f}</td>"
        f"<td>{s['avg_api_calls']:.1f}</td><td>{s['avg_elapsed_s']:.1f}s</td></tr>"
        for s in summary
    )
    cards = []
    for r in rows:
        cols = [
            f"<div class='pane'><div class='pt'>原始板书裁片</div><img src='{esc(r['orig_rel'])}'></div>",
            f"<div class='pane'><div class='pt'>白底纸面图</div><img src='{esc(r['paper_rel'])}'></div>",
        ]
        for m in modes:
            e = r["modes"].get(m) or {}
            b = e.get("best") or {}
            badge = "<span class='b skip'>跳过</span>" if e.get("skipped") else (
                "<span class='b ok'>通过采纳</span>" if e.get("accepted") else "<span class='b rej'>回退原图</span>"
            )
            img_rel = e.get("render_rel") or ""
            svg_rel = e.get("svg_rel") or ""
            img_html = f"<img src='{esc(img_rel)}'>" if img_rel else "<div class='empty'>无编译渲染图</div>"
            svg_link = f" · <a href='{esc(svg_rel)}' target='_blank'>SVG</a>" if svg_rel else ""
            meta = (
                f"score={b.get('total_score', 0):.2f} · topo={b.get('topology_score', 0)} "
                f"lbl={b.get('label_score', 0)} lay={b.get('layout_score', 0)} · "
                f"vis={b.get('visual_sim', 0):.2f} · 轮次 {e.get('rounds_used', 0)}{svg_link}"
            )
            issues = "<br>".join(esc(x) for x in (b.get("issues") or [])[:3])
            cols.append(
                f"<div class='pane'><div class='pt'>{esc(m)} {badge}</div>{img_html}"
                f"<div class='pm'>{meta}</div>"
                f"{('<div class=pi>' + issues + '</div>') if issues else ''}</div>"
            )
        cards.append(
            f"<section class='card'><h3>{esc(r['key'])} <small>{esc(r.get('caption') or '')}</small></h3>"
            f"<div class='grid'>{''.join(cols)}</div></section>"
        )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>方案二 Critic 闭环 TikZ 消融画廊</title>
<style>
body{{font-family:-apple-system,'Microsoft YaHei',sans-serif;background:#faf8f6;color:#222;margin:0;padding:24px 32px}}
h1{{margin:0 0 12px;color:#9e1c20}} table{{border-collapse:collapse;width:100%;background:#fff;margin-bottom:24px;box-shadow:0 2px 10px rgba(0,0,0,.05)}}
th,td{{border:1px solid #e6e0db;padding:8px 10px;text-align:center;font-size:13px}} th{{background:#f5efec}}
.card{{background:#fff;border:1px solid #e6e0db;border-radius:10px;padding:16px;margin-bottom:20px;box-shadow:0 2px 8px rgba(0,0,0,.04)}}
.card h3{{margin:0 0 12px;font-size:16px}} .card small{{color:#666;font-weight:normal;margin-left:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}}
.pane{{border:1px solid #ece6e2;border-radius:8px;padding:10px;background:#fcfbfa;display:flex;flex-direction:column;gap:8px}}
.pt{{font-weight:600;font-size:13px;display:flex;justify-content:space-between;align-items:center}}
.pane img{{width:100%;max-height:240px;object-fit:contain;background:#fff;border:1px solid #eee;border-radius:4px}}
.empty{{height:160px;display:flex;align-items:center;justify-content:center;color:#999;background:#f4f2f0;border-radius:4px;font-size:13px}}
.pm{{font-size:12px;color:#444}} .pi{{font-size:11.5px;color:#a03030;background:#fff3f2;padding:6px 8px;border-radius:6px}}
.b{{padding:2px 7px;border-radius:99px;font-size:11px;font-weight:600}}
.b.ok{{background:#e6f6ec;color:#147a3f}} .b.rej{{background:#fdecec;color:#b42227}} .b.skip{{background:#eef0f3;color:#555}}
</style></head><body>
<h1>方案二：Critic 闭环板书手绘图 → 出版级 TikZ / SVG 消融评测</h1>
<table><thead><tr><th>模式</th><th>样本数</th><th>Compile@1</th><th>Compile@Final</th><th>Critic 采纳率</th><th>零重叠率</th><th>视觉相似度</th><th>综合分</th><th>均调用</th><th>均耗时</th></tr></thead>
<tbody>{sum_rows}</tbody></table>
{''.join(cards)}
</body></html>"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="方案二 Critic 闭环 TikZ/SVG 消融评测与对照画廊")
    ap.add_argument("dirs", nargs="+", help="一个或多个讲次目录（只读，不改原目录）")
    ap.add_argument("--outdir", type=Path, required=True, help="独立输出目录")
    ap.add_argument("--modes", nargs="+", default=["single", "critic"], choices=("single", "ir_bestk", "critic"))
    ap.add_argument("--k", type=int, default=2, help="Best-of-K 候选数（默认 2）")
    ap.add_argument("--rounds", type=int, default=2, help="Critic 最大修补轮数（默认 2）")
    ap.add_argument("--limit", type=int, default=0, help="最多评测前 N 张图（0=全部）")
    ap.add_argument("--api-model", default=None)
    args = ap.parse_args(argv)

    tectonic = T.find_tectonic()
    if not tectonic:
        print("❌ 找不到 tectonic，无法运行编译沙箱评测", file=sys.stderr)
        return 2
    samples = _collect_samples([Path(p).resolve() for p in args.dirs], limit=args.limit)
    if not samples:
        print("❌ 未找到任何可评测的黑板手绘图样本", file=sys.stderr)
        return 2

    from api_base import APIClient, load_api_config
    cfg = load_api_config()
    if args.api_model:
        cfg["model"] = args.api_model
    cfg["extra_body"] = {**(cfg.get("extra_body") or {}), "thinking": {"type": "disabled"}, "enable_thinking": False}
    client = APIClient(cfg)

    out = args.outdir.resolve()
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "tikz").mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for idx, sp in enumerate(samples, 1):
        d: Path = sp["workdir"]
        pic: dict = sp["pic"]
        key: str = sp["key"]
        board = cv2.imread(str(d / pic["source_image"]))
        if board is None:
            continue
        H, W = board.shape[:2]
        box = pic.get("bbox_refined") or R.grow_box(board, pic["bbox_native"])
        fb = [max(0, int(box[0]) - 4), max(0, int(box[1]) - 4), min(W, int(box[2]) + 4), min(H, int(box[3]) + 4)]
        raw_crop = board[fb[1]:fb[3], fb[0]:fb[2]]
        clean_path = d / str(pic.get("image_clean") or "")
        paper = cv2.imread(str(clean_path), cv2.IMREAD_GRAYSCALE) if clean_path.is_file() else R.chalk_to_paper(raw_crop)
        if paper is None:
            paper = R.chalk_to_paper(raw_crop)

        orig_rel = f"images/{key}_orig.png"
        paper_rel = f"images/{key}_paper.png"
        cv2.imwrite(str(out / orig_rel), raw_crop)
        cv2.imwrite(str(out / paper_rel), paper)

        ocr = R.board_ocr_lines(d, pic["source_image"])
        asr_ctx = T.load_asr_context(
            d,
            pic.get("t_start") if pic.get("t_start") is not None else pic.get("t_first"),
            pic.get("t_done") if pic.get("t_done") is not None else pic.get("t_picked"),
        )
        caption = str(pic.get("caption") or "")
        print(f"[{idx}/{len(samples)}] {key}  ({caption or '无图注'})  asr={len(asr_ctx)}字", flush=True)

        row_modes: dict[str, Any] = {}
        for mode in args.modes:
            syn = T.synthesize_tikz(
                client, paper, raw_crop,
                tectonic=tectonic, ocr_lines=ocr, asr_context=asr_ctx, caption=caption,
                k_candidates=args.k, max_rounds=args.rounds, mode=mode,
            )
            audit = syn.to_audit()
            best = syn.best_candidate
            if best and best.render_bgr is not None:
                r_rel = f"images/{key}_{mode}.png"
                cv2.imwrite(str(out / r_rel), best.render_bgr)
                audit["render_rel"] = r_rel
            if best and best.tikz_code:
                t_rel = f"tikz/{key}_{mode}.tikz"
                (out / t_rel).write_text(best.tikz_code + "\n", encoding="utf-8")
                audit["tikz_rel"] = t_rel
            if best and best.svg_text:
                s_rel = f"tikz/{key}_{mode}.svg"
                (out / s_rel).write_text(best.svg_text, encoding="utf-8")
                audit["svg_rel"] = s_rel
            row_modes[mode] = audit
            b = audit.get("best") or {}
            print(
                f"    {mode:<9s} acc={str(audit['accepted']):<5s} comp={audit['compile_ok_first_try']}->{audit['compile_ok_final']} "
                f"score={b.get('total_score', 0):.2f} (topo={b.get('topology_score', 0)},lbl={b.get('label_score', 0)},lay={b.get('layout_score', 0)},vis={b.get('visual_sim', 0):.2f}) "
                f"r={audit['rounds_used']} calls={audit['api_calls']} {audit['elapsed_s']:.1f}s",
                flush=True,
            )
        rows.append({
            "key": key,
            "workdir": str(d),
            "caption": caption,
            "orig_rel": orig_rel,
            "paper_rel": paper_rel,
            "modes": row_modes,
        })

    summary = [_summarize_mode(rows, m) for m in args.modes]
    (out / "report.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_build_markdown(summary, rows, args.modes), encoding="utf-8")
    (out / "gallery.html").write_text(_build_gallery_html(summary, rows, args.modes), encoding="utf-8")
    print(f"\n✅ 完成：report.md / report.json / gallery.html 已输出至 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

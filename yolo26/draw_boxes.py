"""
draw_boxes.py —— 在 board_XX_clean.png 上画出最终的行框，另存为新文件（不改原图）

框来自 m3_lines/lines.json：
    优先用 poly（DBNet 的四点多边形，贴合文字）
    没有 poly 时退回 bbox_local（正矩形）

用法：
    python draw_boxes.py                                   # m3_out + m3_lines/lines.json
    python draw_boxes.py --outdir m3_out_boxes             # 输出到新目录
    python draw_boxes.py --no-label                        # 不标编号
    python draw_boxes.py --shape bbox                      # 用正矩形代替多边形
    python draw_boxes.py --color dup                       # 按去重组上色（灰区橙、确定绿）

产出（默认与 clean.png 同目录，加后缀 _boxes）：
    board_01_clean_boxes.png
    board_02_clean_boxes.png
    ...
    boxes_report.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description="把 lines.json 的行框画到 clean.png 上，另存新文件")
    ap.add_argument("--board-dir", default="m3_out", help="含 board_XX_clean.png 的目录")
    ap.add_argument("--lines-json", default="m3_lines/lines.json")
    ap.add_argument("--outdir", default=None, help="输出目录；默认与 board-dir 相同")
    ap.add_argument("--suffix", default="_boxes", help="输出文件名后缀（插在 .png 前）")
    ap.add_argument("--shape", default="poly", choices=["poly", "bbox"],
                    help="画多边形（贴合文字）还是正矩形")
    ap.add_argument("--color", default="dup", choices=["dup", "single"],
                    help="dup=按去重组上色（确定=绿、灰色地带=橙）；single=统一绿")
    ap.add_argument("--thickness", type=int, default=2)
    ap.add_argument("--label", dest="label", action="store_true", default=True,
                    help="标注行编号（默认标）")
    ap.add_argument("--no-label", dest="label", action="store_false")
    ap.add_argument("--label-scale", type=float, default=0.6)
    args = ap.parse_args()

    board_dir = Path(args.board_dir)
    lines_json = Path(args.lines_json)
    outdir = Path(args.outdir) if args.outdir else board_dir
    outdir.mkdir(parents=True, exist_ok=True)

    if not lines_json.exists():
        print(f"[错误] 找不到 {lines_json}")
        return 2
    try:
        rows = json.loads(lines_json.read_text(encoding="utf-8"))
    except Exception as e:                                        # noqa: BLE001
        print(f"[错误] 解析 {lines_json} 失败：{type(e).__name__}: {e}")
        return 2
    if not isinstance(rows, list) or not rows:
        print(f"[错误] {lines_json} 里没有行记录")
        return 2

    by_board: dict[int, list[dict]] = {}
    for r in rows:
        by_board.setdefault(int(r.get("board", 1)), []).append(r)

    print("=" * 66)
    print(f"板目录 {board_dir}   行表 {lines_json}   共 {len(rows)} 行 / {len(by_board)} 块板")
    print(f"画法 {args.shape}   上色 {args.color}   输出 {outdir}（后缀 {args.suffix}）")
    print("=" * 66)

    report = [f"板目录 {board_dir}", f"行表 {lines_json}（{len(rows)} 行）",
              f"画法 {args.shape}，上色 {args.color}", ""]
    done = 0
    for bi, items in sorted(by_board.items()):
        src = board_dir / f"board_{bi:02d}_clean.png"
        img = cv2.imread(str(src))
        if img is None:
            print(f"  [跳过] 读不到 {src}")
            report.append(f"[板{bi}] 跳过：读不到 {src.name}")
            continue
        canvas = img.copy()
        h, w = canvas.shape[:2]
        n_poly = n_box = n_susp = 0
        for r in items:
            rid = int(r.get("id", 0))
            # 优先级：红色(suspect，框太小基本是笔画碎片/贴边伪行) > 橙色(去重灰区) > 绿色(确定)
            if r.get("suspect"):
                color = (0, 0, 255)            # 红：过小，建议复核（不丢弃，避免丢字）
                n_susp += 1
            elif args.color == "dup" and r.get("dup_group") is not None:
                color = (0, 165, 255)          # 橙：处于灰色地带，建议复核
            else:
                color = (0, 220, 0)            # 绿：确定
            poly = r.get("poly")
            if args.shape == "poly" and poly:
                pts = np.asarray(poly, np.float32).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [pts], True, color, args.thickness)
                x, y = int(pts[:, 0, 0].min()), int(pts[:, 0, 1].min())
                n_poly += 1
            else:
                bb = r.get("bbox_local")
                if not bb:
                    continue
                x1, y1, x2, y2 = [int(v) for v in bb]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, args.thickness)
                x, y = x1, y1
                n_box += 1
            if args.label:
                cv2.putText(canvas, str(rid), (max(0, x), max(12, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, args.label_scale, color,
                    max(1, args.thickness - 1), cv2.LINE_AA)

        dst = outdir / f"board_{bi:02d}_clean{args.suffix}.png"
        cv2.imwrite(str(dst), canvas)
        done += 1
        print(f"  板{bi}: 画了 {n_poly} 个多边形 / {n_box} 个矩形 → {dst.name}")
        report.append(f"[板{bi}] {w}x{h}  多边形 {n_poly} 个，矩形 {n_box} 个"
                      + (f"，**suspect(红) {n_susp} 个**" if n_susp else "")
                      + f" → {dst.name}")
        for r in items:
            if r.get("suspect"):
                bb = r.get("bbox_local") or [0, 0, 0, 0]
                report.append(f"    ⚠ line {int(r.get('id', 0)):04d}: {r.get('suspect_reason', '过小')}"
                              f"  bbox={[int(v) for v in bb]}")


    report.append("")
    report.append("颜色说明：绿=确定；橙=处于灰色地带（视觉相似度介于两阈值之间，建议人工复核）；"
                  "红=suspect（墨迹密度过低或框过小，疑似板框/噪点伪行或笔画碎片）")
    (outdir / "boxes_report.txt").write_text("\n".join(report), encoding="utf-8")

    print(f"\n完成 {done} 块板；报告 {outdir / 'boxes_report.txt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

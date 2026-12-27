r"""collect_board_ocr.py —— 把 board_ocr/ 的每板结果汇成单文件 ocr.json。

为什么要有它
============
01 板级换代后，第③步（board_ocr.py）的自然粒度是**一板一文件**
（`board_ocr/<板名>.board_ocr.json`），改哪块重跑哪块。但「一个步骤一个
汇总文件」的旧约定（asr.json / ocr.json / pictures.json）在三处更顺手：

1. **人工核对**：一个文件从头翻到尾，不用在 7 个文件间跳；
2. **04 提图的文字擦除**：`extract_pictures.load_text_boxes` 读
   `lines[]` 的 `bbox_native`，有汇总文件就能把板书文字先擦掉再找手绘图；
3. **下游/评测**：吃一个文件比 glob 一堆文件简单。

本脚本只做**合并**，不重算、不改字段：区域按（板 t_done、y、x）排序，
板时刻从 boards.json 带上；board_ocr/ 里没有 boards.json 对应的板→跳过并
列出（通常是用户删了图或第③步没跑完）。

用法：
    python steps/03_ocr/collect_board_ocr.py data/1
    # → data/1/ocr.json（run.sh 第③步末尾自动调用）
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="汇总 board_ocr/*.board_ocr.json → ocr.json")
    ap.add_argument("workdir", type=Path, help="工作目录（含 boards.json 与 board_ocr/）")
    ap.add_argument("--out", type=Path, default=None, help="默认 <workdir>/ocr.json")
    ap.add_argument("--ocr-dir", type=Path, default=None,
                    help="逐板结果目录，默认 <workdir>/board_ocr（首轮 OCR 用 board_ocr_pass1）")
    args = ap.parse_args(argv)

    d = args.workdir
    out = args.out or (d / "ocr.json")

    boards = json.loads((d / "boards.json").read_text(encoding="utf-8"))["boards"]
    by_image = {b["image"]: b for b in boards}

    ocr_dir = args.ocr_dir or (d / "board_ocr")
    ocr_files = sorted(ocr_dir.glob("*.board_ocr.json"))
    if not ocr_files:
        print(f"  ⚠️ {ocr_dir}/ 里没有 *.board_ocr.json —— 先跑第③步 board_ocr.py",
              file=sys.stderr)
        return 2
    # 只汇总**当前 boards.json 里还有的板**：重跑 ① 后板数可能变少，
    # 旧板名的 .board_ocr.json 仍留在目录里，不过滤会把上一轮的板也带进来
    # （data/3 实测：48 张新板被汇总成 121 板）。
    stale = [oc for oc in ocr_files
             if "boards/%s.png" % oc.name[: -len(".board_ocr.json")] not in by_image]
    if stale:
        print(f"  ℹ️ 忽略 {len(stale)} 个旧板 OCR 结果（boards.json 里已没有）")
    ocr_files = [oc for oc in ocr_files if oc not in stale]
    if not ocr_files:
        print(f"  ⚠️ {ocr_dir}/ 里没有当前板的 *.board_ocr.json", file=sys.stderr)
        return 2

    lines = []
    skipped_meta = 0
    rid = 0
    model_info = {}
    for oc in ocr_files:
        data = json.loads(oc.read_text(encoding="utf-8"))
        for k in ("model", "mode", "task"):
            if data.get(k) and k not in model_info:
                model_info[k] = data[k]
        # 图片名从文件名反推：board_ocr/b00e00_s02.board_ocr.json → boards/b00e00_s02.png
        image = "boards/%s.png" % oc.name[: -len(".board_ocr.json")]
        b = by_image.get(image)
        regions = [r for r in data.get("regions", [])
                   if r.get("latex") or r.get("text")]
        # 视觉模型对空白/遮挡的板会写“图片中没有黑板…”这类说明，它不是板书。
        # 这类文字进 ocr.json 后会变成章节标题与正文（data/3 实测）。
        meta = re.compile(r"(图片中|画面中).{0,12}(没有|未识别|未检测|无法)|"
                          r"无法进行板书|无法看到板书|被大面积遮挡")
        def _placeholder(r) -> bool:
            t = str(r.get("latex") or r.get("text") or "").strip()
            # 与 05 ingest._region_lines 保持一致。问号可以是题干或待求量，
            # 只有纯占位或含明确 OCR 缺字标记的短残片才过滤。
            compact = re.sub(r"\\(?:text|mathrm)\b|[\s\\$\[\]【】()（）{}<>?？,，。.;；:：]", "", t)
            return not compact or (len(t) <= 12 and bool(re.search(r"\[\s*[?？]\s*\]", t)))
        regions = [r for r in regions if not _placeholder(r)]
        regions = [r for r in regions
                   if not (len(str(r.get("latex") or r.get("text") or "")) < 120
                           and meta.search(str(r.get("latex") or r.get("text") or "")))]
        for r in data.get("regions", []):
            if r not in regions:
                skipped_meta += 1
        regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
        for r in regions:
            rid += 1
            lines.append({
                "id": rid,
                "image": image,
                "region": r.get("id"),
                "bbox_native": r["bbox"],
                "kind": r.get("kind"),
                "needs_review": bool(r.get("needs_review")),
                # latex 字段是完整 LaTeX（自带 \[...\]）；退化到 text 才是裸文本
                "text": r.get("latex") or r.get("text") or "",
                "source": r.get("source"),
                "t_start": (b or {}).get("t_start"),
                "t_done": (b or {}).get("t_done"),
                # 04 的文字擦除读 keep=False 跳过行；这里全保留
                "keep": True,
            })

    have = {str(oc.name[: -len(".board_ocr.json")]) + ".png" for oc in ocr_files}
    want = {Path(b["image"]).name for b in boards}
    missing = sorted(want - have)
    if missing:
        print("  ⚠️ boards.json 里的这些板没有 board_ocr 结果（未汇总）：%s"
              % "、".join(missing))

    vid = next(d.glob("*.mp4"), None)
    doc = {
        "schema": "board_ocr.aggregate/1",
        "video": vid.name if vid else None,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_info.get("model"),
        "mode": model_info.get("mode"),
        "n_boards": len(ocr_files),
        "n_regions": len(lines),
        # 「lines」这个名字是给旧消费者的（extract_pictures.load_text_boxes
        # 读 data["lines"] 的 bbox_native）——板级时代它装的其实是「区域」。
        "lines": lines,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    if skipped_meta:
        print("  ℹ️ 忽略 %d 个「没有板书」说明区域" % skipped_meta)
    print("  ✓ %d 板 %d 区域 -> %s" % (len(ocr_files), len(lines), out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

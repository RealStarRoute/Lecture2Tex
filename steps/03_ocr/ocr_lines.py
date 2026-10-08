"""ocr_lines.py —— 对切好的板书行图批量 OCR，产出与行表对齐的 JSON。

输入：`<lines_dir>/lines.json`（`board_lines_batch.py` 的产出）
输出：`<lines_dir>/ocr.json`

```json
{
  "video": "...", "model": "PaddleOCR-VL-1.6", "task": "ocr",
  "n_lines": 24, "n_ok": 24, "n_empty": 0,
  "lines": [
    {"id": 1, "image": "lines/line_0001.png", "t_first": 0.0, "t_picked": 483.0,
     "w": 412, "h": 48, "quality": 874, "text": "..."}
  ]
}
```

为什么要单独一份 JSON 而不是写回 lines.json：
行表是**视觉侧**的产物（切割/去重/书写顺序），OCR 结果是**文字侧**的产物；
两者分开存，任何一边重跑都不用重跑另一边。下游按 `id` join 即可。

用法：
    python steps/03_ocr/ocr_lines.py data/4
    python steps/03_ocr/ocr_lines.py data/4 --task ocr --limit 5   # 先试 5 张
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ocr_paddle import PaddleOCRVL  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="批量 OCR 板书行图 -> ocr.json")
    ap.add_argument("lines_dir", help="board_lines_batch.py 的输出目录")
    ap.add_argument("--task", default="ocr",
                    help="PaddleOCR-VL 任务：ocr | formula | table | chart | spotting | seal")
    ap.add_argument("--out", default=None, help="输出 JSON（默认 <lines_dir>/ocr.json）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 张（0=全部）")
    ap.add_argument("--upscale", type=float, default=0.0,
                    help="行图再放大多少倍后送 OCR（0=不动）。行图已经 ×2 过了，"
                         "通常不用再放")
    ap.add_argument("--only", default=None, help="只跑这些 id，逗号分隔（调试用）")
    ap.add_argument("--image-source", choices=["original", "fused"],
                    default="fused", help="OCR 优先读取多帧去人物行图；无融合图时回退原始行图")
    args = ap.parse_args(argv)

    lines_dir = Path(args.lines_dir)
    tbl_path = lines_dir / "lines.json"
    if not tbl_path.exists():
        print(f"[错误] 找不到 {tbl_path}")
        return 2
    tbl = json.loads(tbl_path.read_text(encoding="utf-8"))
    rows = tbl["lines"]
    if args.only:
        want = {int(v) for v in args.only.split(",") if v.strip()}
        rows = [r for r in rows if r["id"] in want]
    if args.limit > 0:
        rows = rows[: args.limit]

    print("=" * 66)
    print(f"行目录   : {lines_dir}")
    print(f"待识别   : {len(rows)} 行   task={args.task}")
    print("=" * 66)

    model = PaddleOCRVL()
    out_rows = []
    n_ok = n_empty = 0
    t_start = time.time()
    for i, r in enumerate(rows, 1):
        image_key = (r.get("image_fused") if args.image_source == "fused" else None)
        image_key = image_key or r["image"]
        p = lines_dir / image_key
        img = cv2.imread(str(p))
        if img is None:
            print(f"  [{i}/{len(rows)}] {r['image']}  ✗ 读不到图")
            continue
        if args.upscale and abs(args.upscale - 1.0) > 1e-6:
            img = cv2.resize(img, None, fx=args.upscale, fy=args.upscale,
                             interpolation=cv2.INTER_LANCZOS4)
        t0 = time.time()
        try:
            text = model.recognize(img, task=args.task)
        except Exception as e:                                    # noqa: BLE001
            text = ""
            print(f"  [{i}/{len(rows)}] {r['image']}  ✗ {type(e).__name__}: {e}")
        text = (text or "").strip()
        if text:
            n_ok += 1
        else:
            n_empty += 1
        out_rows.append({
            "id": r["id"], "image": r["image"],
            "ocr_image": image_key,
            "t_first": r.get("t_first"), "t_last": r.get("t_last"),
            "t_picked": r.get("t_picked"),
            "present_frac": r.get("present_frac"),
            "w": r.get("w"), "h": r.get("h"), "quality": r.get("quality"),
            "text": text,
        })
        show = text if len(text) <= 60 else text[:60] + "…"
        print(f"  [{i}/{len(rows)}] {r['image']:16s} {r['w']:5d}x{r['h']:<4d} "
              f"({time.time()-t0:4.1f}s)  {show}")

    out_path = Path(args.out) if args.out else (lines_dir / "ocr.json")
    payload = {
        "video": tbl.get("video"),
        "model": "PaddleOCR-VL-1.6",
        "task": args.task,
        "image_source": args.image_source,
        "n_lines": len(out_rows),
        "n_ok": n_ok,
        "n_empty": n_empty,
        "elapsed_s": round(time.time() - t_start, 1),
        "lines": out_rows,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    total_chars = sum(len(r["text"]) for r in out_rows)
    print()
    print(f"  完成：{n_ok} 行有文字 / {n_empty} 行空，共 {total_chars} 字，"
          f"耗时 {time.time()-t_start:.0f}s")
    print(f"  -> {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

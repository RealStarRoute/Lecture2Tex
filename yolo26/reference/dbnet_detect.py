"""
dbnet_detect.py —— DBNet 检测的独立调用入口（在 .venv_paddle 里跑）

为什么单独拆一个文件：
  m12test.py 需要 ultralytics（在 conda 环境里），PaddleOCR 装在 .venv_paddle 里。
  两个环境分开、互不污染，m12test.py 用 subprocess 调本脚本即可。

用法（由 m12test.py 调用，也可单独用）：
  .venv_paddle/bin/python dbnet_detect.py <图片路径> [--limit-side 1600] [--thresh 0.3]
                                          [--box-thresh 0.6] [--unclip 1.5] [--model NAME]

输出：stdout 打印一行 JSON —— {"ok": true, "polys": [[[x,y],...], ...], "scores": [...]}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# PaddleX 默认往 ~/.paddlex 写缓存（沙箱里只读），必须在 import paddlex 之前改到工作区
_HERE = Path(__file__).resolve().parent
os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(_HERE / ".paddlex_cache"))
os.environ.setdefault("HF_HOME", str(_HERE / ".hf_cache"))
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2          # noqa: E402
import numpy as np  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="PP-OCRv5_mobile_det")
    ap.add_argument("--limit-side", type=int, default=1600)
    ap.add_argument("--thresh", type=float, default=0.3)
    ap.add_argument("--box-thresh", type=float, default=0.6)
    ap.add_argument("--unclip", type=float, default=1.5)
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(json.dumps({"ok": False, "error": f"读不到图片 {args.image}"}, ensure_ascii=False))
        return 1

    try:
        from paddleocr import TextDetection
        # 注意：这些是**构造参数**；且必须 enable_mkldnn=False，
        # 否则 paddle 3.x 的 oneDNN 会抛 ConvertPirAttribute2RuntimeAttribute not support
        model = TextDetection(model_name=args.model, limit_side_len=args.limit_side,
                              thresh=args.thresh, box_thresh=args.box_thresh,
                              unclip_ratio=args.unclip, enable_mkldnn=False)
        res = model.predict(img)
    except Exception as e:                                        # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}, ensure_ascii=False))
        return 2

    polys, scores = [], []
    for r in res:
        d = None
        if isinstance(r, dict) and "res" in r:
            d = r["res"]
        if d is None:
            j = getattr(r, "json", None)
            if callable(j):
                try:
                    j = j()
                except Exception:                                 # noqa: BLE001
                    j = None
            if isinstance(j, dict):
                d = j.get("res")
        if d is None:
            d = getattr(r, "res", None)
        if not isinstance(d, dict):
            continue
        dt = d.get("dt_polys")
        if dt is None:
            continue
        ds = d.get("dt_scores")
        for i, p in enumerate(np.asarray(dt, np.float32)):
            polys.append(np.asarray(p, np.float32).reshape(-1, 2).round(2).tolist())
            scores.append(float(np.asarray(ds, np.float32)[i]) if ds is not None else 1.0)

    print(json.dumps({"ok": True, "polys": polys, "scores": scores}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

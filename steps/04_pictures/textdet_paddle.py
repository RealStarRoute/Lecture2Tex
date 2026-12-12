"""textdet_paddle.py —— 本地 DBNet（PP-OCRv5_mobile_det）文字行检测，给 ④c 美化剔正文用。

在 ``~/venvs/paddle_det`` 里跑（paddle 与主环境隔离，见 steps/00_env/MODELS.md）；
主环境用 subprocess 调本脚本。一次进程处理多张图，模型只加载一次。

    ~/venvs/paddle_det/bin/python steps/04_pictures/textdet_paddle.py OUT.json IMG [IMG ...]
        [--upscale 2] [--device cpu]

输出 ``{"<图路径>": [[[x,y],…4 点], …], …}``，坐标是**原图**像素（已除掉放大倍数）。
板面图只有 ~980 px 宽、字高 ~25 px，放大 2 倍检测框明显更全（data/2 实测）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
# 模型缓存沿用仓库里已下好的那份（yolo26/reference/.paddlex_cache），离线可跑
_CACHE = _REPO / "yolo26" / "reference" / ".paddlex_cache"
if _CACHE.is_dir():
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(_CACHE))
os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "huggingface")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2  # noqa: E402


def _polys(res) -> list:
    out = []
    for r in res:
        d = r.get("res") if isinstance(r, dict) else None
        if d is None:
            j = getattr(r, "json", None)
            j = j() if callable(j) else j
            d = j.get("res") if isinstance(j, dict) else getattr(r, "res", None)
        if isinstance(d, dict) and d.get("dt_polys") is not None:
            out.extend([[float(x), float(y)] for x, y in p] for p in d["dt_polys"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--upscale", type=float, default=2.0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from paddleocr import TextDetection
    # enable_mkldnn=False：paddle 3.x 的 oneDNN 会抛 ConvertPirAttribute2RuntimeAttribute
    model = TextDetection(model_name="PP-OCRv5_mobile_det", device=args.device,
                          limit_side_len=2400, thresh=0.3, box_thresh=0.5,
                          unclip_ratio=1.5, enable_mkldnn=False)
    result = {}
    for p in args.images:
        img = cv_image_io.imread(p)
        if img is None:
            print("读不到 %s" % p, file=sys.stderr)
            continue
        s = args.upscale
        up = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC) if s != 1 else img
        result[p] = [[[x / s, y / s] for x, y in poly] for poly in _polys(model.predict(up))]
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print("文字行检测 %d 张图，%d 个框" % (len(result), sum(len(v) for v in result.values())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

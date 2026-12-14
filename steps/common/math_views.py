"""疑难数学板书的有界复读。复用本地热模型，禁止在这个入口调用外部服务。"""

from pathlib import Path
import hashlib
import json
import os
import time

import cv2
import numpy as np


def mode():
    value = os.getenv("MATH_REVIEW_MODE", "smart").lower()
    return value if value in {"off", "light", "smart", "full"} else "smart"


def load(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except (OSError, ValueError):
        return {}


def candidates(row):
    """只提取识别文本，不把失败信息或请求参数送入互证。"""
    return [
        str(c["text"])[:1500]
        for c in row.get("candidates") or []
        if isinstance(c, dict) and c.get("text") and not c.get("error")
    ]


def ink(image):
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    k = max(9, min(25, int(min(g.shape) / 7))) | 1
    return cv2.morphologyEx(g, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))


def variants(image):
    """原图永远保留。椭圆边缘只在辅助视图中削弱，保留交叉笔画。"""
    top = ink(image)
    enhanced = 255 - np.clip((top.astype("f") - 8) * 3.5, 0, 255).astype(np.uint8)
    result = {"contrast": cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)}
    h, w = top.shape
    stroke = (top > 30).astype(np.uint8)
    ring = np.zeros_like(stroke)
    for contour in cv2.findContours(
        cv2.dilate(stroke, np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE
    )[0]:
        if len(contour) < 30:
            continue
        ellipse = cv2.fitEllipse(contour)
        (cx, cy), (a, b), _ = ellipse
        if not (0.18 * w * h < a * b < 1.4 * w * h and 0.45 < a / b < 2.2):
            continue
        edge = np.zeros_like(stroke)
        cv2.ellipse(edge, ellipse, 1, 5)
        if (edge & stroke).sum() > 0.12 * edge.sum():
            ring |= edge
    if ring.any():
        nearby = cv2.dilate(stroke & (1 - ring), np.ones((7, 7), np.uint8))
        clean = enhanced.copy()
        clean[(ring > 0) & (nearby == 0)] = 255
        result["ring_suppressed"] = cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)
    return result


def rewind(cap, page, image, offsets):
    """比较同一镜头内的目标墨迹。镜头突变、遮挡、坐标错位时退回原图。"""
    if (
        cap is None
        or not cap.isOpened()
        or not page.get("rect")
        or page.get("t_picked") is None
        or page.get("t_start") is None
    ):
        return {}, []
    t = page["t_picked"]
    start = max(page["t_start"], (page.get("change_window") or [0])[0])
    h, w = image.shape[:2]
    ref = ink(image) > 30
    if ref.sum() < 50:
        return {}, []
    trace, good = [], []
    k = np.ones((5, 5), np.uint8)
    base = cv2.dilate(ref.astype(np.uint8), k)
    for delta in offsets:
        sec = t - delta
        if sec < start:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, sec * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        l, y, r, b = [max(0, round(v * frame.shape[1] / 960)) for v in page["rect"]]
        old = frame[y:b, l:r]
        if old.size == 0:
            continue
        old = cv2.resize(old, (w, h))
        if abs(old.mean() - image.mean()) > 32:
            continue
        mask = (ink(old) > 30).astype(np.uint8)
        overlap = float((ref & cv2.dilate(mask, k)).sum() / ref.sum())
        precision = float((base & mask).sum() / max(1, mask.sum()))
        trace.append({"t": sec, "coverage": round(overlap, 3), "precision": round(precision, 3)})
        if overlap >= 0.66 and precision >= 0.78:
            good.append((old, overlap, precision, sec))
    if not good:
        return {}, trace
    earlier = min(good, key=lambda x: x[3])[0]
    # 中位数消除只在一帧出现的噪声，不拼接不相干的局部。
    best = {"earlier": earlier}
    if len(good) >= 2:
        best["median"] = np.median([image] + [x[0] for x in good[:2]], axis=0).astype(np.uint8)
    return best, trace


def priority(row, text, speech, uncertain):
    if row.get("cause") != "mixed_delta":
        return 0
    math = any(c in text for c in "=≠^_∈") or "\\frac" in text
    spoken = any(
        c in speech for c in ("等于", "方程", "分之", "倍的", "乘以", "转置", "证明", "假设")
    )
    conflict = text.count("=") < speech.count("等于") or "\\frac" in text and "分之" not in speech
    if not (math or spoken or uncertain):
        return 0
    return (
        1
        + 4 * spoken
        + 2 * math
        + 3 * conflict
        + 3 * uncertain
        + 2 * any(c in speech for c in ("重要", "重点", "记住", "注意"))
    )


def signature(wd, page):
    """绑定图片内容和采样时间，防止同名局部图在重跑时串课。"""
    path = (wd / page["image"]).resolve()
    if not path.is_relative_to(wd.resolve()) or not path.is_file():
        return None
    h = hashlib.sha256(path.read_bytes())
    for key in ("t_picked", "rect", "change_window"):
        h.update(json.dumps(page.get(key)).encode())
    return h.hexdigest()


def reread(outdir, model, manifest=None, *, seconds=None):
    """由 board_ocr 本地任务在 unload 前调用。只读同一次任务中的原始图片。"""
    start = time.monotonic()
    level = mode()
    if level in ("off", "light"):
        return
    wd = outdir.parent
    manifest = Path(manifest) if manifest else wd / "boards.json"
    wd = manifest.parent
    doc = load(manifest)
    pages = [p for p in doc.get("boards", []) if p.get("cause") == "mixed_delta"]
    if not pages:
        return
    asr = load(wd / "asr.json").get("segments") or []
    jobs = []
    for page in pages:
        path = (wd / page["image"]).resolve()
        if not path.is_relative_to(wd.resolve()) or not path.is_file():
            continue
        regions = load(outdir / (path.stem + ".board_ocr.json")).get("regions", [])
        if not regions:
            continue
        text = " ".join(r.get("latex") or r.get("text") or "" for r in regions)
        speech = "".join(
            str(s.get("text") or "")
            for s in asr
            if s.get("start", 0) <= page["t_done"] + 4 and s.get("end", 0) >= page["t_start"] - 10
        )
        score = priority(page, text, speech, any(r.get("needs_review") for r in regions))
        if score or level == "full":
            jobs.append((score, page, path))
    if not jobs:
        return
    jobs.sort(key=lambda j: -j[0])
    video = (wd / str(doc.get("video") or "")).resolve()
    cap = cv2.VideoCapture(str(video)) if video.is_file() else None
    limit = 10 if level == "smart" else 48
    deadline = start + (seconds if seconds is not None else (42 if level == "smart" else 240))
    calls, records = 0, {}
    try:
        for score, page, path in jobs:
            if calls >= limit or time.monotonic() >= deadline:
                break
            image = cv2.imread(str(path))
            if image is None or min(image.shape[:2]) < 16:
                continue
            views = variants(image)
            earlier, trace = rewind(cap, page, image, [12, 8, 4, 2])
            views.update(earlier)
            order = ["ring_suppressed", "earlier", "contrast", "median"]
            if level == "smart":
                order = [k for k in order if k in views][:1]
            item = records[page["image"]] = {
                "priority": score,
                "frames": trace,
                "reads": [],
                "signature": signature(wd, page),
            }
            for name in order:
                if name not in views or calls >= limit or time.monotonic() >= deadline:
                    continue
                calls += 1
                try:
                    value = model.recognize(views[name], task="formula", max_new_tokens=96)
                    item["reads"].append({"view": name, "text": str(value or "")[:600]})
                except Exception as exc:
                    item["reads"].append({"view": name, "error": type(exc).__name__})
    finally:
        if cap is not None:
            cap.release()
    summary = dict(
        mode=level,
        reads=calls,
        eligible=len(jobs),
        elapsed_s=round(time.monotonic() - start, 3),
        records=records,
        api_calls=0,
    )
    temporary = outdir / "math_views.json.tmp"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(outdir / "math_views.json")
    return summary

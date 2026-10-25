"""状态图去重：SIFT + 墨迹证据，作为最新选图流程的后处理。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _sift_score(a, b):
    if a is None or b is None:
        return 0, 0.0
    ga = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY))
    gb = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
    sift = cv2.SIFT_create(nfeatures=800)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return 0, 0.0
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
            if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0, 0.0
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    inl = int(mask.sum()) if mask is not None else 0
    return inl, inl / max(len(ka), 1)


def _ink(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 90)).mean())


def _diff(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]))
    return float(np.abs(ga - gb).mean())


def dedup(states, base: Path, image_key: str = "image_clean",
          min_inliers: int = 100, min_ratio: float = 0.14,
          strong: int = 150):
    merged = []
    for s in states:
        p = base / s[image_key] if s.get(image_key) else None
        if p is None or not p.exists():
            continue
        im = cv2.imread(str(p))
        if im is None:
            continue
        if not merged:
            merged.append([s, im])
            continue
        old = merged[-1][1]
        if _diff(old, im) < 2.0:
            merged[-1][0].setdefault("merged_states", []).append(s["t"])
            merged[-1][0]["dedup"] = {"method": "identical", "inliers": 0}
            continue
        if _ink(im) < 0.72 * _ink(old):
            merged[-1][0]["dedup_split"] = True
            merged.append([s, im])
            continue
        inl, ratio = _sift_score(old, im)
        if inl >= min_inliers and (ratio >= min_ratio or inl >= strong):
            merged[-1][0].setdefault("merged_states", []).append(s["t"])
            merged[-1][0]["dedup"] = {"method": "sift", "inliers": inl,
                                      "ratio": round(ratio, 4)}
            if _ink(im) > _ink(old):
                merged[-1][1] = im
                merged[-1][0][image_key] = s[image_key]
            continue
        merged.append([s, im])
    out = [m[0] for m in merged]
    for i, s in enumerate(out):
        s["t_end"] = out[i + 1]["t"] if i + 1 < len(out) else None
    return out


def dedup_file(states_path: Path, out_path: Path | None = None,
               image_key: str = "image_clean"):
    base = Path(states_path).parent
    data = json.loads(Path(states_path).read_text(encoding="utf-8"))
    for tag, items in data["boards"].items():
        data["boards"][tag] = dedup(items, base, image_key)
        for i, s in enumerate(data["boards"][tag]):
            s["index"] = i
    dst = Path(out_path) if out_path else base / "states_dedup.json"
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = dedup_file(Path(a.states), Path(a.out) if a.out else None)
    print({k: len(v) for k, v in d["boards"].items()})

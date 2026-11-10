"""状态图去重：SIFT + 墨迹证据，作为最新选图流程的后处理。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _ink(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 90)).mean())


def _diff(a, b):
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if ga.shape != gb.shape:
        gb = cv2.resize(gb, (ga.shape[1], ga.shape[0]))
    return float(np.abs(ga - gb).mean())


def dedup(states, base: Path, image_key: str = "image_clean"):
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
            # 平均灰度差 <2 也包括「空板上只多写了几行」：留墨迹多的那张，不是先来的
            if _ink(im) > _ink(old):
                merged[-1][1] = im
                merged[-1][0][image_key] = s[image_key]
            continue
        # 只有一页被另一页**包含**才并（page_dedup 的逐格判定）。以前 SIFT 内点够就并、
        # 留墨迹多的：同柜推拉板共用一条标题行就能凑够内点，data/2 b01e01 2997 s 之后
        # 那块「聚点（极限点）定理」整板被并进前一板、图被丢掉。
        from page_dedup import same_page
        same, ev = same_page(old, im)
        if same:
            merged[-1][0].setdefault("merged_states", []).append(s["t"])
            merged[-1][0]["dedup"] = {"method": "contain",
                                      **{k: ev[k] for k in ("inliers", "ratio", "lost")}}
            if ev["keep"] == "b":
                merged[-1][1] = im
                merged[-1][0][image_key] = s[image_key]
            continue
        # 包含判定在前：骤降后剩下的若只是旧板的子集（部分擦），没有新内容，并掉不丢字
        if _ink(im) < 0.72 * _ink(old):
            merged[-1][0]["dedup_split"] = True
            merged.append([s, im])
            continue
        merged.append([s, im])
    out = [m[0] for m in merged]
    for i, s in enumerate(out):
        s["t_end"] = out[i + 1]["t"] if i + 1 < len(out) else None
    return out


def global_dedup(boards: dict[str, list], base: Path, image_key: str = "image_clean",
                 max_lost: float | None = None, log=print) -> int:
    """跨板、跨时间去重：一页的字都在另一页里（page_dedup.contained）→ 去掉它。

    推拉板换位后，同一板面会被上下两个板号各拍一次（data/2 b00e00_s02 ≈ b00e01_s01），
    整课没擦的板会被误切成几段同样的图（b00e00_s04/s05/s06）。逐板相邻比较管不到这些。
    从字最多的页开始，每页和已留下的所有页比；被包含就记 ``duplicate_of``、清掉图，
    留下那页的 ``covers`` 记上它的时间段。返回去掉的页数。
    """
    from page_dedup import MAX_LOST_STROKE, contained
    lim = MAX_LOST_STROKE if max_lost is None else max_lost
    pages = []
    for tag, items in boards.items():
        for s in items:
            p = base / s[image_key] if s.get(image_key) else None
            im = cv2.imread(str(p)) if p is not None and p.exists() else None
            if im is not None:
                pages.append((_ink(im), tag, s, im))
    pages.sort(key=lambda x: -x[0])
    kept: list[tuple] = []
    n = 0
    for ink, tag, s, im in pages:
        hit = None
        for _, ktag, ks, kim in kept:
            lost, ev = contained(im, kim)
            if lost <= lim:
                hit = (ktag, ks, ev)
                break
        if hit is None:
            kept.append((ink, tag, s, im))
            continue
        ktag, ks, ev = hit
        log(f"  {tag} {s.get(image_key)} ⊆ {ktag} {ks.get(image_key)}"
            f"（内点 {ev.get('inliers')}，丢格 {ev.get('lost_frac')}）")
        s["duplicate_of"] = f"{ktag}:{ks.get(image_key)}"
        s["dedup"] = {"method": "global_contain", **ev}
        s["image_dup"] = s[image_key]
        s[image_key] = None
        ks.setdefault("covers", []).append([tag, s.get("t"), s.get("t_end")])
        n += 1
    return n


def dedup_file(states_path: Path, out_path: Path | None = None,
               image_key: str = "image_clean"):
    base = Path(states_path).parent
    data = json.loads(Path(states_path).read_text(encoding="utf-8"))
    for tag, items in data["boards"].items():
        data["boards"][tag] = dedup(items, base, image_key)
        for i, s in enumerate(data["boards"][tag]):
            s["index"] = i
    global_dedup(data["boards"], base, image_key)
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

#!/usr/bin/env python
"""给最新选图流程（select_state_images.py）生成目标状态区间 states.json。

选图流程本身不依赖擦板事件，但「每块板分几段」以前只能外部给（标注）或按固定时间窗切。
这里把切点来源做成三选一：

  --boards boards.json   capture.py 的擦板事件（无标注视频也能用；可给多个，取并集）
  --labels clear.txt     人工标注（「HH:MM:SS bXXeYY」一行一次擦板，与 check_wipes 同格式）
  --window 300           固定时间窗

每块板的状态 = 相邻两次擦板之间；区间末端退 ``--margin`` 秒，避开正在擦的帧。

  python states_from_events.py --boards data/2_cap9/boards.json --out data/2_states/ev/states.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def cut_points_from_boards(boards_json: Path) -> tuple[dict[str, list[float]], float]:
    d = json.loads(Path(boards_json).read_text(encoding="utf-8"))
    cuts: dict[str, list[float]] = {}
    for e in d.get("events", []):
        if e.get("name") == "erase" and e.get("tag") and e.get("cause") != "occluded":
            cuts.setdefault(e["tag"], []).append(float(e["t"]))
    for b in d.get("boards", []):                  # 没有擦板的板也要有一段
        tag = str(b.get("stem", "")).split("_s")[0]
        if tag:
            cuts.setdefault(tag, [])
    return cuts, float(d.get("duration_s") or 0.0)


def cut_points_from_labels(path: Path) -> dict[str, list[float]]:
    from check_wipes import parse_annotations
    return {tag: [t for t, _ in rows]
            for tag, rows in parse_annotations(Path(path), None).items()}


def build_states(cuts: dict[str, list[float]], duration: float, *,
                 margin: float = 3.0, min_len: float = 20.0) -> dict:
    boards = {}
    for tag in sorted(cuts):
        pts = sorted(t for t in cuts[tag] if 0.0 < t < duration)
        edges = [0.0] + pts + [duration]
        states = []
        for lo, hi in zip(edges, edges[1:]):
            end = hi - margin if hi < duration else hi
            if end - lo < min_len:                 # 两次擦板贴得太近：同一次擦板的两段
                continue
            states.append({"index": len(states), "t": round(lo, 2), "t_end": round(end, 2)})
        boards[tag] = states
    return {"duration_s": duration, "boards": boards}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--boards", type=Path, nargs="+",
                     help="capture.py 的 boards.json（擦板事件）；给多个取切点并集")
    src.add_argument("--labels", type=Path, help="人工擦板标注（check_wipes 格式）")
    src.add_argument("--window", type=float, help="固定时间窗（秒）")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="视频时长；--boards 时自动读取")
    ap.add_argument("--tags", default="",
                    help="--labels/--window 时补全没有擦板的板，逗号分隔")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    duration = a.duration
    if a.boards:
        # 多个来源取并集：多切的页由选图后的包含去重并掉，漏切会丢整板内容
        cuts = {}
        for path in a.boards:
            c, dur = cut_points_from_boards(path)
            duration = duration or dur
            for tag, pts in c.items():
                cuts.setdefault(tag, []).extend(pts)
    elif a.labels:
        cuts = cut_points_from_labels(a.labels)
    else:
        cuts = {}
    for tag in filter(None, a.tags.split(",")):
        cuts.setdefault(tag, [])
    if a.window:
        if not duration:
            raise SystemExit("--window 需要 --duration")
        n = int(duration // a.window)
        cuts = {tag: [a.window * k for k in range(1, n + 1)] for tag in cuts}
    if not duration:
        raise SystemExit("需要 --duration")
    data = build_states(cuts, duration, margin=a.margin)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in data["boards"].items()}, "->", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

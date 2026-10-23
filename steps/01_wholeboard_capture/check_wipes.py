#!/usr/bin/env python3
"""Compare wipe annotations with capture.py's erase events.

Examples:
  python check_wipes.py data/wzf/test1/123.txt /tmp/test1/boards.json
  python check_wipes.py data/wzf/test2/标注.txt /tmp/test2/boards.json --limit 3000
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


TIME_RE = re.compile(r"(?<!\d)(\d{1,2})\s*[:：]\s*(\d{1,2})(?:\s*[:：]\s*(\d{1,2}))?(?!\d)")
BOARD_RE = re.compile(r"b\s*0*(\d+)\s*e\s*0*(\d+)", re.IGNORECASE)


def parse_annotations(path: Path, limit: float | None) -> dict[str, list[tuple[float, str]]]:
    parsed: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        board = BOARD_RE.search(line)
        clock = TIME_RE.search(line)
        if not board or not clock:
            continue
        a, b, c = clock.groups()
        if c is None:
            seconds = int(a) * 60 + int(b)
        else:
            seconds = int(a) * 3600 + int(b) * 60 + int(c)
        if limit is not None and seconds > limit:
            continue
        tag = f"b{int(board.group(1)):02d}e{int(board.group(2)):02d}"
        parsed[tag].append((float(seconds), f"{path.name}:{line_no}"))
    return parsed


def ordered_match(annotations: list[tuple[float, str]], events: list[dict],
                  pair_window: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Monotone minimum-error matching, allowing unmatched labels/events."""
    n, m = len(annotations), len(events)
    # Lexicographic objective: maximize number of matches, then minimize total error.
    dp: list[list[tuple[int, float, str]]] = [[(0, 0.0, "") for _ in range(m + 1)]
                                               for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (0, 0.0, "A")
    for j in range(1, m + 1):
        dp[0][j] = (0, 0.0, "E")
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            choices = [(dp[i - 1][j][0], dp[i - 1][j][1], "A"),
                       (dp[i][j - 1][0], dp[i][j - 1][1], "E")]
            err = abs(annotations[i - 1][0] - float(events[j - 1]["t"]))
            if err <= pair_window:
                prev = dp[i - 1][j - 1]
                choices.append((prev[0] + 1, prev[1] + err, "M"))
            # max matched count; among ties, min absolute timing error.
            dp[i][j] = max(choices, key=lambda x: (x[0], -x[1], x[2] == "M"))
    pairs: list[tuple[int, int]] = []
    missed: list[int] = []
    extra: list[int] = []
    i, j = n, m
    while i or j:
        step = dp[i][j][2]
        if step == "M":
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif step == "A":
            missed.append(i - 1); i -= 1
        elif step == "E":
            extra.append(j - 1); j -= 1
        else:
            break
    return list(reversed(pairs)), list(reversed(missed)), list(reversed(extra))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("annotations", type=Path)
    ap.add_argument("boards_json", type=Path)
    ap.add_argument("--limit", type=float, default=None,
                    help="只评价 limit 秒之前的标注和擦板事件")
    ap.add_argument("--pair-window", type=float, default=60.0,
                    help="事件与标注最多相差多少秒才算同一次；超出时分别记漏报和误报")
    args = ap.parse_args()

    labels = parse_annotations(args.annotations, args.limit)
    data = json.loads(args.boards_json.read_text(encoding="utf-8"))
    detected: dict[str, list[dict]] = defaultdict(list)
    for event in data.get("events", []):
        if event.get("name") != "erase":
            continue
        tag = event.get("tag")
        if not tag:
            raise SystemExit("boards.json 擦板事件缺少 tag；请用带事件身份字段的代码重跑")
        if args.limit is not None and float(event["t"]) > args.limit:
            continue
        detected[tag].append(event)
    for tag in labels:
        labels[tag].sort(key=lambda x: x[0])
    for tag in detected:
        detected[tag].sort(key=lambda x: float(x["t"]))

    total_labels = sum(map(len, labels.values()))
    total_events = sum(map(len, detected.values()))
    paired = missed_count = extra_count = 0
    errors: list[float] = []
    print(f"annotations={total_labels} detected={total_events} limit_s={args.limit}")
    for tag in sorted(set(labels) | set(detected)):
        ann, evs = labels.get(tag, []), detected.get(tag, [])
        pairs, missed, extra = ordered_match(ann, evs, args.pair_window)
        paired += len(pairs); missed_count += len(missed); extra_count += len(extra)
        print(f"\n{tag}: annotated={len(ann)} detected={len(evs)}")
        for ai, ei in pairs:
            at, source = ann[ai]
            et = float(evs[ei]["t"])
            err = et - at
            errors.append(abs(err))
            confirmed = evs[ei].get("confirmed_at")
            delay = (float(confirmed) - et) if confirmed is not None else None
            print(f"  MATCH label={at:.2f}s event={et:.2f}s delta={err:+.2f}s"
                  f" confirmed_delay={delay if delay is not None else 'n/a'} {source}")
        for ai in missed:
            at, source = ann[ai]
            missed_count += 0
            print(f"  MISS  label={at:.2f}s {source}")
        for ei in extra:
            et = float(evs[ei]["t"])
            extra_count += 0
            print(f"  EXTRA event={et:.2f}s confirmed={evs[ei].get('confirmed_at')}")
    mae = sum(errors) / len(errors) if errors else float("nan")
    print(f"\nsummary matched={paired} missed={missed_count} extra={extra_count}"
          f" pair_window_s={args.pair_window:.1f}"
          f" MAE_s={mae:.2f}")
    return 0 if missed_count == 0 and extra_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

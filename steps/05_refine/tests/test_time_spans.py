# -*- coding: utf-8 -*-
"""验证 05_refine 能消费 boards.json 的多时段 time_spans，避免去重后丢失早先讲解窗口。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import align
import ingest


class MultiTimeSpansAlignTest(unittest.TestCase):
    def test_candidates_for_matches_all_merged_spans(self):
        line = ingest.OcrLine(
            key="B001L01", text="F = ma", latex="F = ma", t=3946.0,
            t_source="board.t_done", board="boards/b00e00_s00.png",
            board_key="B001", bbox=None, kind="formula",
            needs_review=False, raw_path="boards.json",
        )
        board = ingest.BoardInfo(
            key="B001",
            image="boards/b00e00_s00.png",
            t_start=3916.0,
            t_done=3946.0,
            lines=[line],
            time_spans=[(3394.0, 3750.0), (3916.0, 3946.0)],
        )
        secs = ingest.group_sections([board], [line], duration=4200.0, lookahead=5.0)
        self.assertEqual(len(secs), 1)
        self.assertEqual(len(secs[0].time_spans), 2)

        units = [
            ingest.AsrUnit(1, 3410.0, 3425.0, "我们先讲牛顿第二定律", [1]),
            ingest.AsrUnit(2, 3810.0, 3825.0, "中间另一段无关内容", [2]),
            ingest.AsrUnit(3, 3920.0, 3935.0, "最后回顾一下F等于ma", [3]),
        ]
        cands = align.candidates_for(secs[0], units)
        self.assertEqual([u.id for u in cands], [1, 3])


if __name__ == "__main__":
    unittest.main()

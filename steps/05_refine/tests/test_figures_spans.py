"""验证 figures.py 在去重合并多时间窗口（board.time_spans）下能对齐到早先讲解时段。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
if str(STEP) not in sys.path:
    sys.path.insert(0, str(STEP))

import figures as FIG  # noqa: E402


class FigureMultiSpanTest(unittest.TestCase):
    def test_figure_uses_merged_board_time_spans(self):
        board = SimpleNamespace(
            key="B001", image="boards/p01.png",
            t_start=3916.0, t_done=3946.0,
            time_spans=[(3394.0, 3750.0), (3916.0, 3946.0)],
        )
        u_early = SimpleNamespace(id="asr:u1", start=3410.0, end=3425.0, text="看这个图")
        u_late = SimpleNamespace(id="asr:u2", start=3920.0, end=3935.0, text="后面回顾")
        bundle = SimpleNamespace(boards=[board], asr_units=[u_early, u_late])
        pic = {"image": "pictures/fig_0001.png", "source_image": "boards/p01.png", "caption": "示意图"}
        blk = FIG._figure_block(pic, bundle, [])
        self.assertEqual(blk["t"], 3410.0)
        self.assertEqual(blk["t_source"], "asr")


if __name__ == "__main__":
    unittest.main()

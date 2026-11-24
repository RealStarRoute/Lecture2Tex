# -*- coding: utf-8 -*-
"""验证同一 PPT 板上重叠的局部残缺框会自动合并为一张完整大图框。"""
from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np

from extract_pictures import Candidate, merge_overlapping_ppt_candidates


class PptOverlapMergeTest(unittest.TestCase):
    def test_merges_two_overlapping_halves_into_single_union_box(self):
        p = Path("b00e00_s09.png")
        cands = [
            Candidate(box=(331, 396, 739, 809), score=0.90, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(402, 375, 885, 651), score=0.85, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
        ]
        colors = {p: np.zeros((1080, 1440, 3), dtype=np.uint8)}
        out = merge_overlapping_ppt_candidates(cands, {p: "ppt"}, colors)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].box, (331, 375, 885, 809))

    def test_merges_three_chain_overlapping_rocket_boxes(self):
        p = Path("b00e00_s24.png")
        cands = [
            Candidate(box=(230, 471, 1080, 690), score=0.90, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(96, 457, 646, 645), score=0.82, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
            Candidate(box=(766, 454, 1287, 643), score=0.80, board_state=0,
                      source="diagram-yolo", label="diagram", image_path=p),
        ]
        colors = {p: np.zeros((1080, 1440, 3), dtype=np.uint8)}
        out = merge_overlapping_ppt_candidates(cands, {p: "ppt"}, colors)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].box, (96, 454, 1287, 690))


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""验证 boardscan.dedup 会把被去重归并页的时间窗口合并进保留页的 time_spans。"""
from __future__ import annotations

import unittest
import numpy as np

import boardscan


class DedupTimeSpansTest(unittest.TestCase):
    def test_merge_time_spans_merges_overlap_and_preserves_disjoint(self):
        spans = [(3916.0, 3946.0), (3394.0, 3750.0), (3751.0, 3760.0)]
        merged = boardscan._merge_time_spans(spans, gap=2.0)
        self.assertEqual(merged, [[3394.0, 3760.0], [3916.0, 3946.0]])

    def test_dedup_carries_merged_time_spans_to_kept_page(self):
        # 构造两张几乎完全相同的 PPT 页，分别出现在 3394-3750s 和 3916-3946s，后者略全
        g1 = np.zeros((30, 40), dtype=bool)
        g1[5:20, 5:25] = True
        g2 = g1.copy()
        g2[5:22, 5:26] = True

        img = np.full((60, 80, 3), 240, dtype=np.uint8)
        valid = np.ones((60, 80), dtype=np.uint8)
        pages = [
            {"roi": 0, "band": 0, "mode": "ppt", "cause": "slide",
             "t0": 3394.0, "t1": 3750.0, "rect": [0, 0, 80, 60],
             "cells": int(g1.sum()), "grid": g1},
            {"roi": 0, "band": 0, "mode": "ppt", "cause": "slide",
             "t0": 3916.0, "t1": 3946.0, "rect": [0, 0, 80, 60],
             "cells": int(g2.sum()), "grid": g2},
        ]
        kept = boardscan.dedup(pages, [img, img], [valid, valid])
        self.assertEqual(kept, [1])
        self.assertEqual(pages[1]["time_spans"], [[3394.0, 3750.0], [3916.0, 3946.0]])


if __name__ == "__main__":
    unittest.main()

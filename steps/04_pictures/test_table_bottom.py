"""被裁掉的表格行只有与原图和 OCR 同时一致时才恢复。"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppt_edge_clean import ppt_context_box


class TableBottomTest(unittest.TestCase):
    def setUp(self):
        self.page = np.full((600, 900, 3), 248, np.uint8)
        self.box = [80, 90, 500, 344]
        self.caption = "实验记录共 5 行，行尾有标记。"
        self.notes = ["有5行观测值，取两次平均。"]
        for i in range(5):
            self.page[120+i*50:170+i*50, 90:491] = 184 if i%2 else 230
        self.page[120:371:50, 90:491] = 12
        self.page[120:371, (90, 490)] = 12
        self.page[353:373, 455:475] = (202, 49, 0)
        self.page[393:407, 115:275] = 15

    def test_restore_marker_below_cut_but_exclude_next_paragraph(self):
        original = self.page.copy()
        rect = ppt_context_box(self.page, self.box, self.caption, self.notes)
        self.assertEqual(rect, [80, 90, 500, 377])
        np.testing.assert_array_equal(self.page, original)

    def test_ambiguous_count_complete_rows_neighbors_and_photos(self):
        for box, cap, notes, other in (
            (self.box, self.caption, ["15行"], []),
            (self.box, self.caption, ["5行或6行"], []),
            (self.box, self.caption, [], []),
            (self.box, "5行观测照片", self.notes, []),
            (self.box, self.caption, self.notes, [[110,355,450,404]]),
            ([80,90,500,384], self.caption, self.notes, []),
            ([80,90,500,304], self.caption, self.notes, []),
        ):
            with self.subTest(arguments=(box, cap, notes, other)):
                self.assertIsNone(ppt_context_box(self.page, box, cap, notes, other))

    def test_incomplete_or_irregular_grid_and_no_clear_boundary(self):
        for selection, color in (
            ((slice(310, 371), 90), 248),
            ((slice(374, 391), 166), 30),
            ((255, slice(90,491)), 30),
            ((slice(347,359), 87), 30),
            ((270, slice(90,491)), 245),
        ):
            page = self.page.copy()
            page[selection] = color
            self.assertIsNone(ppt_context_box(page, self.box, self.caption, self.notes))


if __name__ == "__main__":
    unittest.main()

"""只补回矢量图边界中被截断的单个带箭头字母。"""
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppt_edge_clean import ppt_context_box


class VectorLabelTest(unittest.TestCase):
    def setUp(self):
        self.page = np.full((600, 800, 3), 240, np.uint8)
        self.box = [220, 90, 520, 390]
        self.label = r"图中标出 $\vec{u}$ 与 $\vec{v}$。"
        self.rows = [r"$\vec{p} = \vec{u} + \vec{v}$"]
        cv2.polylines(self.page, [np.int32([[192,130], [211,165], [231,130]])], False, (12,12,12), 4)
        cv2.arrowedLine(self.page, (202,119), (223,119), (10,10,10), 1, tipLength=.18)
        cv2.arrowedLine(self.page, (380,350), (250,140), (70,80,20), 3)

    def test_each_side_restores_one_letter(self):
        before = self.page.copy()
        left = ppt_context_box(self.page, self.box, self.label, self.rows)
        self.assertEqual(left, [184, 90, 520, 390])
        right = ppt_context_box(self.page[:,::-1], [280,90,580,390], self.label, self.rows)
        self.assertEqual(right, [280,90,616,390])
        np.testing.assert_array_equal(self.page, before)

    def test_needs_an_equation_an_arrow_and_a_clear_margin(self):
        for caption, rows, others in (
                (self.label, [r"$\vec{u}+\vec{v}$"], []),
                (self.label, [r"$\vec{p}=\vec{a}+\vec{b}$"], []),
                (self.label, self.rows, [[168,120,200,200]]),
                (self.label+" 实物照片", self.rows, [])):
            self.assertIsNone(ppt_context_box(self.page, self.box, caption, rows, others))
        for patch, color in [((slice(105,125),slice(190,240)),240),
                             ((slice(240,270),slice(200,207)),30)]:
            page = self.page.copy()
            page[patch] = color
            self.assertIsNone(ppt_context_box(page, self.box, self.label, self.rows))


if __name__ == "__main__":
    unittest.main()

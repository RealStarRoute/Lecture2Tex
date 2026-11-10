import unittest

import cv2
import numpy as np

from frame_locator import FrameLocator


def synthetic_board(quad, size=(480, 800)):
    h, w = size
    img = np.full((h, w, 3), 60, np.uint8)
    q = np.asarray(quad, np.int32)
    cv2.fillPoly(img, [q], (40, 40, 40))
    cv2.polylines(img, [q], True, (235, 235, 235), 5)
    cv2.putText(img, "Lecture 8", (int(q[:, 0].min()) + 30, int(q[:, 1].min()) + 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2)
    return img


class FrameLocatorTest(unittest.TestCase):
    def test_axis_aligned(self):
        quad = np.array([[80, 70], [720, 70], [720, 400], [80, 400]], np.float32)
        img = synthetic_board(quad)
        res = FrameLocator().detect(img, (50, 40, 760, 440))
        self.assertIsNotNone(res)
        err = np.linalg.norm(res.quad - quad, axis=1).max()
        self.assertLess(err, 8.0)

    def test_perspective(self):
        quad = np.array([[90, 80], [700, 100], [680, 390], [110, 380]], np.float32)
        img = synthetic_board(quad)
        res = FrameLocator().detect(img, (60, 50, 750, 430))
        self.assertIsNotNone(res)
        err = np.linalg.norm(res.quad - quad, axis=1).max()
        self.assertLess(err, 12.0)

    def test_missing_top_returns_none(self):
        quad = np.array([[80, 70], [720, 70], [720, 400], [80, 400]], np.float32)
        img = synthetic_board(quad)
        # 柜体 ROI 内只保留下边框，上边框不在 ROI 内
        res = FrameLocator().detect(img, (50, 280, 760, 440))
        self.assertIsNone(res)


class PickPanelRowsTests(unittest.TestCase):
    def _rel(self, rel, hh=390.0):
        from frame_locator import pick_panel_rows
        return [(round(a / hh, 2), round(b / hh, 2))
                for a, b in pick_panel_rows([r * hh for r in rel], hh)]

    def test_two_adjacent_panels(self):
        self.assertEqual(self._rel([0.02, 0.51, 0.98]), [(0.02, 0.51), (0.51, 0.98)])

    def test_inner_line_does_not_hide_upper_panel(self):
        # data/2 右柜：上板里多出一条 0.24 的横线
        self.assertEqual(self._rel([0.03, 0.24, 0.49, 0.94]),
                         [(0.03, 0.49), (0.49, 0.94)])

    def test_skip_pair_may_not_swallow_part_of_other_panel(self):
        # 下板下沿被挡住：只有 (0.2, 0.65) 一块，(0.2, 0.78) 不能顶替
        self.assertEqual(self._rel([0.2, 0.65, 0.78]), [(0.2, 0.65)])


if __name__ == "__main__":
    unittest.main()

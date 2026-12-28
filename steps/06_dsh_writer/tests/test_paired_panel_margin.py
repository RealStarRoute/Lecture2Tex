import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_context import _trim_slide_margin


class PairedPanelMargin(unittest.TestCase):
    rect = (10, 100, 630, 565)
    pic = dict(board_mode="ppt", figure_mode="ppt-direct",
               source="trained-diagram", caption="两种状态对比及推导公式")

    def frame(self, horizontal=False):
        image = np.full((640, 840, 3), 232, np.uint8)
        boxes = [(30, 335, 300, 521), (330, 335, 600, 521)] if horizontal else [
            (30, 115, 305, 290), (30, 307, 305, 550)]
        for x, y, r, b in boxes:
            cv2.rectangle(image, (x, y), (r, b), (5, 5, 5), 2)
        for y in [155, 230] if horizontal else [155, 400]:
            image[y:y+6, 492:784] = 0
        return image

    def test_recovers_entire_band_without_resampling(self):
        for horizontal in [True, False]:
            frame = self.frame(horizontal)
            result = _trim_slide_margin(frame, self.rect, self.pic)
            np.testing.assert_array_equal(result, frame[94:571, 10:790])

    def test_veto_neighbour_or_interrupted_ink(self):
        for area, value in [
                ((slice(99, 105), slice(745, 754)), 0),  # neighbouring row
                ((slice(290, 432), slice(675, 800)), 0),  # separate diagram
                ((slice(301, 504), slice(629, 631)), 232),  # only one cut line
                ((slice(111, 121), slice(20, 310)), 232),  # open frame
                ((slice(134, 140), slice(756, None)), 0)]:  # clipped at source
            frame = self.frame()
            frame[area] = value
            np.testing.assert_array_equal(_trim_slide_margin(frame, self.rect, self.pic),
                                          frame[100:565, 10:630])

    def test_ignore_unrelated_caption_and_camera(self):
        frame = self.frame()
        for changes in [dict(caption="照片"), dict(board_mode="classroom")]:
            np.testing.assert_array_equal(_trim_slide_margin(frame, self.rect, {**self.pic, **changes}),
                                          frame[100:565, 10:630])

"""Behavior checks for brief board writing, erasure, and scene boundaries."""

import unittest

import cv2
import numpy as np

from adaptive_frames import select_frame_indices


class AdaptiveFramesTest(unittest.TestCase):
    def test_static_content_uses_temporal_floor(self):
        frames = [np.full((216, 384), 90, np.uint8) for _ in range(30)]
        picked, _ = select_frame_indices(frames)
        self.assertEqual(len(picked), 12)
        self.assertEqual((picked[0], picked[-1]), (0, 29))

    def test_short_colored_stroke_and_erasure_keep_both_sides(self):
        colors = []
        for i in range(30):
            frame = np.full((216, 384, 3), 90, np.uint8)
            cv2.line(frame, (40, 40), (130, 40), (0, 255, 255), 3)
            if 7 <= i <= 10:
                cv2.line(frame, (40, 70), (130, 70), (0, 255, 255), 3)
            colors.append(frame)
        grays = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in colors]
        picked, _ = select_frame_indices(grays, colors=colors)
        self.assertTrue({6, 7, 10, 11}.issubset(picked), picked)

    def test_large_scene_cut_keeps_boundary(self):
        grays = [np.full((216, 384), 40 if i < 17 else 230, np.uint8)
                 for i in range(30)]
        picked, _ = select_frame_indices(grays)
        self.assertTrue({16, 17}.issubset(picked), picked)

    def test_gray_chalk_keeps_change(self):
        grays = []
        for i in range(30):
            frame = np.full((216, 384), 90, np.uint8)
            if i >= 15:
                cv2.line(frame, (40, 40), (130, 40), 240, 4)
            grays.append(frame)
        picked, _ = select_frame_indices(grays)
        self.assertTrue({14, 15}.issubset(picked), picked)


if __name__ == "__main__":
    unittest.main()

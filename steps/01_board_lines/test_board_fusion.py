"""Verify moving-lecturer removal and recovery of late colored writing."""

import unittest

import cv2
import numpy as np

from board_fusion import fuse_board_frames, split_board_states


class BoardFusionTest(unittest.TestCase):
    def test_moving_person_disappears_and_late_ink_survives(self):
        frames = []
        for i in range(18):
            frame = np.full((120, 240, 3), 100, np.uint8)
            cv2.line(frame, (15, 18), (100, 18), (0, 240, 240), 3)
            if i >= 12:
                cv2.line(frame, (130, 35), (210, 35), (0, 240, 240), 3)
            x = 20 + (i * 12) % 180
            frame[55:110, x:x + 35] = (20, 20, 20)
            frames.append(frame)
        fused = fuse_board_frames(frames)
        self.assertTrue(np.allclose(fused.clean[90, 80], (100, 100, 100), atol=2))
        self.assertGreater(int(fused.clean[35, 170, 1]), 200)

    def test_late_white_chalk_on_gray_board(self):
        frames = []
        for i in range(18):
            frame = np.full((120, 240, 3), 100, np.uint8)
            cv2.line(frame, (15, 18), (100, 18), (240, 240, 240), 3)
            if i >= 12:
                cv2.line(frame, (130, 35), (210, 35), (240, 240, 240), 3)
            x = 20 + (i * 12) % 180
            frame[55:110, x:x + 35] = (20, 20, 20)
            frames.append(frame)
        result = fuse_board_frames(frames)
        self.assertEqual(result.mode, "bright")
        self.assertGreater(int(result.clean[35, 170, 0]), 200)
        self.assertEqual(int(result.ocr[70, 340]), 0)

    def test_late_dark_marker_on_whiteboard(self):
        frames = []
        for i in range(18):
            frame = np.full((120, 240, 3), 230, np.uint8)
            cv2.line(frame, (15, 18), (100, 18), (15, 15, 15), 3)
            if i >= 12:
                cv2.line(frame, (130, 35), (210, 35), (15, 15, 15), 3)
            x = 20 + (i * 12) % 180
            frame[55:110, x:x + 35] = (45, 45, 45)
            frames.append(frame)
        result = fuse_board_frames(frames)
        self.assertEqual(result.mode, "dark")
        self.assertLess(int(result.clean[35, 170, 0]), 50)

    def test_extreme_board_brightness_is_supported(self):
        for background, stroke in [(40, 240), (255, 15)]:
            frames = []
            for _ in range(8):
                frame = np.full((120, 240, 3), background, np.uint8)
                cv2.line(frame, (15, 18), (100, 18), (stroke,) * 3, 3)
                frames.append(frame)
            result = fuse_board_frames(frames)
            self.assertGreater(int(result.ink_mask[18, 50]), 0)

    def test_saturated_board_uses_robust_background_estimate(self):
        frames = []
        for _ in range(8):
            frame = np.full((120, 240, 3), (90, 125, 40), np.uint8)
            cv2.line(frame, (15, 35), (100, 35), (240, 240, 240), 3)
            frames.append(frame)
        result = fuse_board_frames(frames)
        self.assertGreater(int(result.ink_mask[35, 50]), 0)

    def test_two_colored_inks_survive(self):
        frames = []
        for _ in range(12):
            frame = np.full((120, 240, 3), 100, np.uint8)
            cv2.line(frame, (15, 18), (100, 18), (0, 240, 240), 3)
            cv2.line(frame, (130, 35), (210, 35), (240, 180, 20), 3)
            frames.append(frame)
        result = fuse_board_frames(frames)
        self.assertGreater(int(result.ink_mask[18, 50]), 0)
        self.assertGreater(int(result.ink_mask[35, 170]), 0)

    def test_erasure_creates_separate_board_states(self):
        frames = []
        for i in range(20):
            frame = np.full((180, 320, 3), 100, np.uint8)
            if i < 10:
                for y in range(35, 125, 12):
                    cv2.line(frame, (30, y), (250, y), (0, 240, 240), 3)
            else:
                cv2.line(frame, (30, 35), (150, 35), (240, 240, 240), 3)
            frames.append(frame)
        states = split_board_states(frames)
        self.assertEqual(len(states), 2)
        self.assertTrue(8 <= states[0][1] <= 11, states)


if __name__ == "__main__":
    unittest.main()

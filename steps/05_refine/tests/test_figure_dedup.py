"""相邻时间段/同一块板的重复图去重。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figures as F  # noqa: E402


def _img(path: Path, shift: int = 0) -> None:
    a = np.zeros((60, 80, 3), np.uint8)
    cv2.line(a, (5, 30 + shift), (75, 30 - shift), (255, 255, 255), 2)
    cv2.imwrite(str(path), a)


class FigureDedupTest(unittest.TestCase):
    def test_same_board_similar_caption_keeps_first(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.png").parent.mkdir(exist_ok=True)
            _img(d / "a.png")
            _img(d / "b.png", 1)
            pics = [
                {"id": 1, "image": "a.png", "source_image": "boards/s01.png",
                 "caption": "DNA 双螺旋结构模型", "w": 40, "h": 30, "t_picked": 100},
                {"id": 2, "image": "b.png", "source_image": "boards/s01.png",
                 "caption": "DNA 双螺旋结构局部", "w": 80, "h": 60, "t_picked": 101},
            ]
            kept, dropped = F._dedup_pictures(pics, d)
            self.assertEqual(len(kept), 1)
            self.assertEqual(kept[0]["id"], 1)     # 只保留最先出现
            self.assertEqual(len(dropped), 1)

    def test_adjacent_time_identical_image_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _img(d / "a.png")
            _img(d / "b.png")
            pics = [
                {"id": 1, "image": "a.png", "source_image": "boards/s01.png",
                 "caption": "甲", "w": 80, "h": 60, "t_picked": 100},
                {"id": 2, "image": "b.png", "source_image": "boards/s02.png",
                 "caption": "乙", "w": 80, "h": 60, "t_picked": 160},
            ]
            kept, dropped = F._dedup_pictures(pics, d)
            self.assertEqual(len(kept), 1)
            self.assertEqual(len(dropped), 1)


class CaptionSafetyTest(unittest.TestCase):
    def test_same_caption_different_images_are_not_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cv2.imwrite(str(d / "a.png"), np.full((64, 64, 3), 25, np.uint8))
            cv2.imwrite(str(d / "b.png"), np.full((64, 64, 3), 225, np.uint8))
            pics = [{"id": i, "image": name, "source_image": f"boards/b{i}.png",
                     "caption": "同一个图注", "t_picked": i}
                    for i, name in enumerate(("a.png", "b.png"))]
            # Uniform images also share dHash: captions/hash alone are unsafe.
            kept, dropped = F._dedup_pictures(pics, d)
            self.assertEqual(len(kept), 2)
            self.assertFalse(dropped)


if __name__ == "__main__":
    unittest.main()

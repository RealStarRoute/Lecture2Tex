"""相邻时间段/同一块板的重复图去重。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from unittest.mock import patch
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
    def test_one_decode_per_image(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "pictures").mkdir()
            _img(root / "pictures" / "a.png")
            with patch.object(F.cv_image_io, "imread", wraps=F.cv_image_io.imread) as read:
                F._dedup_pictures([{"image": r"pictures\a.png"}], root)
            self.assertEqual(read.call_count, 1)

    def test_orb_matches_full_cross_check_with_ties_and_cutoff(self):
        rng = np.random.default_rng(17)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        for changed_bits in (0, 7, 44, 45, 80):
            a = rng.integers(0, 256, (80, 32), dtype=np.uint8)
            a[1] = a[0]
            b = a[rng.integers(0, len(a), 64)].copy()
            b[0] = b[1] = a[0]
            b ^= np.packbits(np.arange(256) < changed_bits)
            expected = sum(m.distance < 45 for m in matcher.match(a, b))
            self.assertEqual(F._orb_match((len(a), a), (len(b), b)),
                             (expected, expected / min(len(a), len(b))))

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
    def test_slide_matching_requires_more_than_a_shared_label(self):
        rng = np.random.default_rng(29)
        desc = rng.integers(0, 256, (100, 32), dtype=np.uint8)
        other = desc.copy()
        other[50:] ^= 255
        xy = rng.uniform(50, 90, (100, 2)).astype(np.float32)
        xy[50:] += 400
        transformed = xy * 1.5 + [20, 30]
        # 前 50 个共同角点全部集中在小标签内。其余不匹配的区域不能误合并。
        self.assertEqual(F._orb_match((100, desc, xy), (100, other, transformed)), (0, 0.0))
        self.assertEqual(F._orb_match((100, desc, xy), (100, desc, transformed)), (100, 1.0))

    def test_separate_slide_panels_and_sparse_background(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for j in range(3):
                panel = np.full((256, 256), 248, np.uint8)
                cv2.line(panel, (20, 40 if j == 2 else 100), (220, 80 if j == 2 else 160), 0, 1)
                if j == 1:
                    cv2.circle(panel, (100, 124), 6, 0, -1)
                cv2.imwrite(str(d / f"{j}.png"), panel)
            pics = [dict(image=f"{j}.png", source_image=f"board_s{j//2}.png", board_mode="ppt",
                         bbox_native=[j*280,0,j*280+256,256], caption="同一组实验数据曲线")
                    for j in range(3)]
            self.assertEqual(F._dedup_pictures(pics, d), (pics, []))
            # 同一框再次提取或相邻两页沿用完全相同的图片时，仍只保留首图。
            for duplicate in (dict(pics[1], bbox_native=[2,0,258,256]),
                              dict(pics[0], source_image="board_s1.png")):
                self.assertEqual(F._dedup_pictures([pics[0], duplicate], d), ([pics[0]], [duplicate]))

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

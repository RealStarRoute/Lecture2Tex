"""④b 重绘前同板视觉去重与重绘图压缩单元测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import refine_figures as R  # noqa: E402


class RedrawOptimizationTest(unittest.TestCase):
    def test_cross_lecture_exact_cache(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            a = np.full((120, 120, 3), 150, np.uint8)
            def key(lec):
                return R.redraw_cache_path(Path(tmp)/lec, a, None, "hybrid")
            path = key("1")
            sample = SimpleNamespace(accepted=False, backend="image", image_bgr=a)
            R.cached_redraw(path, lambda:sample)
            self.assertFalse(path.exists())
            sample.accepted = True
            R.cached_redraw(path, lambda:sample)
            img, _ = R.cached_redraw(key("2"), lambda:self.fail("重复生图"))
            np.testing.assert_array_equal(img, a)
            a[0,0,0] += 1
            self.assertNotEqual(path, key("2"))

    def test_select_redraw_targets_picks_sharpest_duplicate_on_same_board_group(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "pictures").mkdir()
            # 同一物理板的两帧手绘图：fig_0002 更清晰（锐利边缘），fig_0001 较模糊
            sharp = np.full((160, 200, 3), 255, dtype=np.uint8)
            cv2.line(sharp, (20, 120), (180, 40), (20, 20, 20), 2)
            cv2.circle(sharp, (100, 80), 30, (20, 20, 20), 2)
            blur = cv2.GaussianBlur(sharp, (7, 7), 2.0)

            cv2.imwrite(str(v / "pictures" / "fig_0001.png"), blur)
            cv2.imwrite(str(v / "pictures" / "fig_0002.png"), sharp)
            # 另一幅完全不同的图（不同物理板）
            other = np.full((160, 200, 3), 255, dtype=np.uint8)
            cv2.rectangle(other, (40, 30), (160, 130), (10, 10, 10), 3)
            cv2.imwrite(str(v / "pictures" / "fig_0003.png"), other)

            pics = [
                {"id": 1, "image": "pictures/fig_0001.png", "source_image": "boards/b01e01_s02.png"},
                {"id": 2, "image": "pictures/fig_0002.png", "source_image": "boards/b01e01_s03.png"},
                {"id": 3, "image": "pictures/fig_0003.png", "source_image": "boards/b02e01_s01.png"},
            ]
            selected = R.select_redraw_targets(pics, v)
            self.assertEqual(selected, {1, 2})  # idx=1 (sharp fig_0002) + idx=2 (other board)

    def test_save_compressed_redraw_downscales_and_shrinks_heavy_png(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            # 构造一张 2400x1600 高熵噪声图，无损 PNG 会远超 200KB
            rng = np.random.default_rng(42)
            heavy = rng.integers(0, 256, size=(1600, 2400, 3), dtype=np.uint8)
            rel = R.save_compressed_redraw(v, "fig_0001", heavy, max_side=1400)
            out_p = v / rel
            self.assertTrue(out_p.is_file())
            self.assertTrue(rel.endswith(".jpg"))
            im = cv2.imread(str(out_p))
            self.assertLessEqual(max(im.shape[:2]), 1400)
            # 简单白底线条图仍保持小体积 PNG
            light = np.full((600, 800, 3), 255, dtype=np.uint8)
            cv2.line(light, (50, 500), (750, 100), (0, 0, 0), 3)
            rel2 = R.save_compressed_redraw(v, "fig_0002", light, max_side=1400)
            self.assertTrue(rel2.endswith(".png"))
            self.assertTrue((v / rel2).is_file())


if __name__ == "__main__":
    unittest.main()

import sys
from pathlib import Path
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from board_ocr import slide_request_view, slide_view


class EditorOverflowTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((1064, 1920, 3), 213, dtype=np.uint8)
        frame = self.frame
        frame[:48] = (50, 60, 160)
        frame[161:981, 533:1625] = 190
        frame[162:980, 534:1624] = 235
        # 插图越界，右边缘有只占一个像素的标记。
        frame[335:656, 1440:1653] = 244
        frame[344, 1652] = (80, 45, 20)
        frame[:256, 1440:] = self.window

    def test_keep_entire_overflow_and_original_sampling(self):
        full = self.frame
        self.assertIs(slide_view(full), full)  # 插图流程的坐标系不变
        view = slide_request_view(full)
        self.assertTrue(np.shares_memory(view, full))
        np.testing.assert_array_equal(view, full[144:992, 464:1696])

        def jpg(image):
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.assertTrue(ok)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)

        # 对齐 JPEG 网格，画布和外溢贴图的全部采样点均应逐通道相同。
        np.testing.assert_array_equal(jpg(view)[4:-4, 4:-4], jpg(full)[148:988, 468:1692])

    def test_no_confidence_no_crop(self):
        for y, x, color in (
            (slice(48), slice(None), 122),              # 缺编辑器标题栏
            (slice(240), slice(-2, None), 222),         # 缺投屏边
            (slice(161, 980), 533, 213),                # 缺幻灯片边
            (slice(161, 980), 531, 190),                # 多个候选框
            (520, 1686, (75, 213, 213)),                # 贴图继续延伸
            (983, 800, 15),                             # 底部有图注
        ):
            with self.subTest(y=y, x=x):
                frame = self.frame.copy()
                frame[y, x] = color
                self.assertIs(slide_request_view(frame), frame)

    def test_preserve_open_notes(self):
        frame = self.frame
        frame[150:] = 213
        frame[161:921, 573:1585] = 190
        frame[162:920, 574:1584] = 235
        frame[360:565, 1440:1612] = 237
        frame[945:955, 280:1800] = 60
        frame[:256, 1440:] = self.window
        np.testing.assert_array_equal(slide_request_view(frame), frame[144:])

    @property
    def window(self):
        panel = np.full((256, 480, 3), 25, np.uint8)
        panel[:254, 2:-2] = np.random.default_rng(7).integers(
            0, 256, (254, 476, 3), dtype=np.uint8)
        return panel


if __name__ == "__main__":
    unittest.main()

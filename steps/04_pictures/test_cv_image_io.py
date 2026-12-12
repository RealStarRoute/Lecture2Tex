"""含中文的课程路径应支持板图读写、灰度与压缩参数。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from extract_pictures import cv_image_io, read_color, read_gray


class ImagePathTest(unittest.TestCase):
    def test_chinese_course(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "高等代数（I）-王立中"
            folder.mkdir()
            image = np.full((20, 36, 3), (12, 48, 98), dtype=np.uint8)
            path = folder / "板图 1.png"
            self.assertTrue(cv_image_io.imwrite(path, image, [cv2.IMWRITE_PNG_COMPRESSION, 9]))
            np.testing.assert_array_equal(read_color(path), image)
            np.testing.assert_array_equal(read_gray(path), cv_image_io.imread(path, cv2.IMREAD_GRAYSCALE))
            jpg = path.with_suffix(".jpg")
            self.assertTrue(cv_image_io.imwrite(jpg, image, [cv2.IMWRITE_JPEG_QUALITY, 85]))
            self.assertEqual(read_gray(jpg).shape, image.shape[:2])

    def test_bad_input(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "空图.png"
            self.assertIsNone(cv_image_io.imread(p))
            p.touch()
            self.assertIsNone(cv_image_io.imread(p))
            with self.assertRaises(RuntimeError):
                read_color(p)

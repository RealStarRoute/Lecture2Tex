"""④c 美化：正文框判定、按笔画剔正文、统一笔宽重描、矢量 PDF。

    python -m unittest steps/04_pictures/test_beautify.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import beautify as B  # noqa: E402


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class SplitTextBoxesTest(unittest.TestCase):
    def test_line_running_out_of_figure_is_prose(self):
        prose, inner = B.split_text_boxes(
            [_rect(0, 90, 300, 110),        # 一整行正文横穿图框
             _rect(50, 20, 70, 35),         # 图里的标注
             _rect(84, 40, 104, 50),        # 贴着图框右边、只伸出 20%（ξ 那种）
             _rect(400, 0, 500, 20)],       # 不相干
            [40, 10, 100, 100])
        self.assertEqual(len(prose), 1)
        self.assertEqual(len(inner), 2)


class DropProseTest(unittest.TestCase):
    def test_only_strokes_inside_prose_boxes_are_removed(self):
        ink = np.zeros((100, 200), np.float32)
        ink[50, 10:190] = 1.0                       # 坐标轴：穿过正文框，但大半在外
        ink[80:90, 20:30] = 1.0                     # 正文里的一个字
        ink[20:30, 100:110] = 1.0                   # 图内标注
        prose = [np.array(_rect(0, 70, 60, 95), np.float32)]
        inner = [np.array(_rect(95, 15, 115, 35), np.float32)]
        out, n = B.drop_prose_strokes(ink, (0, 0), prose, inner)
        self.assertEqual(n, 1)
        self.assertEqual(out[80:90, 20:30].max(), 0)
        self.assertEqual(out[50, 10:190].min(), 1.0)
        self.assertEqual(out[20:30, 100:110].min(), 1.0)


class PenTest(unittest.TestCase):
    def test_uneven_chalk_becomes_uniform_stroke(self):
        s = 6
        ink = np.zeros((40 * s, 60 * s), np.float32)
        cv2.line(ink, (5 * s, 10 * s), (55 * s, 10 * s), 1.0, 4 * s)    # 粗
        cv2.line(ink, (5 * s, 30 * s), (55 * s, 30 * s), 0.6, 1 * s)    # 细而暗
        pen = B.smooth_mask(ink, s)
        col = pen[:, 30 * s]
        w_top = int(col[: 20 * s].sum())
        w_bot = int(col[20 * s:].sum())
        self.assertGreater(w_bot, 0)                # 暗的细线没丢
        self.assertLessEqual(abs(w_top - w_bot), 2)  # 粗细统一


class VectorTest(unittest.TestCase):
    def test_writes_vector_pdf_with_holes(self):
        m = np.zeros((120, 120), np.uint8)
        cv2.circle(m, (60, 60), 40, 1, 8)           # 圆环：外轮廓 + 洞
        with tempfile.TemporaryDirectory() as td:
            pdf, png = Path(td) / "f.pdf", Path(td) / "f.png"
            n = B.write_vector(m, 6, pdf, png)
            self.assertEqual(n, 1)
            import pymupdf as fitz
            with fitz.open(str(pdf)) as doc:
                page = doc[0]
                self.assertAlmostEqual(page.rect.width, 20.0)
                self.assertTrue(page.get_drawings())
            img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
            h, w = img.shape
            self.assertGreater(img[h // 2, w // 2], 200)   # 洞是白的（even-odd）


class IslandTest(unittest.TestCase):
    def test_far_speck_dropped_near_label_kept(self):
        m = np.zeros((200, 200), np.uint8)
        cv2.line(m, (40, 100), (190, 100), 1, 5)       # 主体
        cv2.circle(m, (45, 112), 3, 1, -1)             # 轴旁的标签：近
        cv2.circle(m, (5, 10), 2, 1, -1)               # 远处的粉笔点
        out = B.drop_islands(m)
        self.assertEqual(out[112, 45], 1)
        self.assertEqual(out[10, 5], 0)


if __name__ == "__main__":
    unittest.main()

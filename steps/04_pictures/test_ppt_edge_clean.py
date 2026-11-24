# -*- coding: utf-8 -*-
"""验证 PPT 裁片边缘半截孤立文字擦除：只擦贴边半行残字，不伤主图与内部文字。"""
from __future__ import annotations

import unittest
import numpy as np

from ppt_edge_clean import clean_ppt_edge_text


class PptEdgeCleanTest(unittest.TestCase):
    def test_erases_top_truncated_chars_but_preserves_main_shape(self):
        img = np.full((300, 400, 3), 240, dtype=np.uint8)
        # 模拟顶部被截断的 3 个孤立字符块（y=0..18）
        for x in (10, 45, 80):
            img[0:18, x:x + 20] = 30
        # 模拟右侧宽顶板（y=10..28，不贴顶且宽度超 18%）
        img[10:28, 220:360] = 60
        # 模拟主体图形
        img[60:240, 80:320] = 50

        cleaned, n = clean_ppt_edge_text(img)
        self.assertEqual(n, 3)
        # 顶部 3 个残字被背景色填平
        self.assertGreater(int(cleaned[5, 15, 0]), 220)
        # 顶板和主体图形像素完全保留
        self.assertEqual(int(cleaned[18, 280, 0]), 60)
        self.assertEqual(int(cleaned[120, 150, 0]), 50)

    def test_no_change_when_top_touches_large_connected_diagram(self):
        img = np.full((200, 200, 3), 245, dtype=np.uint8)
        # 模拟吊臂接触顶边但本身是大连通域
        img[0:150, 80:130] = 70
        cleaned, n = clean_ppt_edge_text(img)
        self.assertEqual(n, 0)
        self.assertTrue(np.array_equal(cleaned, img))


if __name__ == "__main__":
    unittest.main()

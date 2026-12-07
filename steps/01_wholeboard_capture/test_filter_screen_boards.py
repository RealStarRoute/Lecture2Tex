"""eval/filter_screen_boards.py 荧幕/全景假 ppt 页几何过滤单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

import filter_screen_boards as F  # noqa: E402


class FilterScreenBoardsGeomTest(unittest.TestCase):
    def test_has_main_ppt_requires_full_height_main_slide(self):
        # 仅全景双幕布长条图不算主屏 PPT
        self.assertFalse(F.has_main_ppt([
            {"mode": "ppt", "rect": [0, 0, 912, 252]},
            {"mode": "ppt", "rect": [632, 20, 928, 276]},
        ]))
        # 正常左侧全高主屏 PPT
        self.assertTrue(F.has_main_ppt([
            {"mode": "ppt", "rect": [0, 0, 716, 540]},
        ]))

    def test_is_side_ppt_screen_catches_all_three_camera_patterns(self):
        # 1. 正常主屏 PPT 必须保留
        self.assertFalse(F.is_side_ppt_screen({"mode": "ppt", "rect": [0, 0, 716, 540]}, True))
        # 2. 教室黑板页不受此规则影响
        self.assertFalse(F.is_side_ppt_screen({"mode": "classroom", "rect": [0, 0, 720, 268]}, True))
        # 3. 右侧照片栏翻拍单幕布（含 x0=540）
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [632, 20, 928, 276]}, True))
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [540, 0, 908, 312]}, True))
        # 4. 全景双幕布教室长条图（ar=3.62 / 4.0）
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [0, 0, 912, 252]}, True))
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [12, 40, 924, 268]}, True))
        # 5. 左侧单幕布/半高摄像头裁切（h<=340）
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [0, 0, 440, 248]}, True))
        self.assertTrue(F.is_side_ppt_screen({"mode": "ppt", "rect": [0, 228, 440, 540]}, True))
        # 6. 无主屏 PPT 时保守不删
        self.assertFalse(F.is_side_ppt_screen({"mode": "ppt", "rect": [0, 0, 912, 252]}, False))


if __name__ == "__main__":
    unittest.main()

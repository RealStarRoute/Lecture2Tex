"""PPT 与黑板两种模式的 ④ 行为：PPT 直接贴、板书照旧。

- filter：PPT 图不受粉笔跨度/墨迹判据限制，但“几乎整页”仍拒绝；
- refine/beautify：PPT 图不转白底、不矢量化，保持原裁图。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beautify  # noqa: E402
import filter_pictures  # noqa: E402
import refine_figures  # noqa: E402


class PptFilterTest(unittest.TestCase):
    def test_ppt_box_is_accepted_without_chalk_thresholds(self):
        f = {"board_mode": "ppt", "board_area_frac": 0.62, "ar": 1.8,
             "span": 0.05, "ink": 40.0}
        keep, why = filter_pictures.verdict(f, source="trained-diagram")
        self.assertTrue(keep, why)

    def test_nearly_full_slide_is_rejected(self):
        f = {"board_mode": "ppt", "board_area_frac": 0.96, "ar": 1.7,
             "span": 0.05, "ink": 40.0}
        keep, why = filter_pictures.verdict(f, source="trained-diagram")
        self.assertFalse(keep)
        self.assertTrue(why)

    def test_board_box_still_uses_chalk_thresholds(self):
        f = {"board_mode": "classroom", "board_area_frac": 0.2, "ar": 1.8,
             "span": 0.05, "ink": 40.0}
        keep, _ = filter_pictures.verdict(f, source="heuristic")
        self.assertFalse(keep)      # span/ink 不过，保持板书原有行为


class PptNoBeautifyTest(unittest.TestCase):
    def _workdir(self) -> tuple[tempfile.TemporaryDirectory, Path]:
        td = tempfile.TemporaryDirectory()
        d = Path(td.name)
        cv2.imwrite(str(d / "board.png"), np.full((60, 80, 3), 240, np.uint8))
        (d / "pictures").mkdir()
        cv2.imwrite(str(d / "pictures" / "fig_0001.png"), np.full((30, 40, 3), 200, np.uint8))
        pic = {"id": 1, "image": "pictures/fig_0001.png", "source_image": "board.png",
               "bbox_native": [0, 0, 40, 30], "board_mode": "ppt", "figure": True,
               "w": 40, "h": 30}
        (d / "pictures.json").write_text(json.dumps({"pictures": [pic]}), encoding="utf-8")
        return td, d

    def test_beautify_and_refine_leave_ppt_crop_untouched(self):
        td, d = self._workdir()
        try:
            self.assertEqual(beautify.main([str(d), "--no-textdet"]), 0)
            doc = json.loads((d / "pictures.json").read_text(encoding="utf-8"))
            pic = doc["pictures"][0]
            self.assertNotIn("image_vec", pic)
            self.assertNotIn("bbox_beautified", pic)
            self.assertEqual(pic.get("figure_mode"), "ppt-direct")

            class _FakeClient:
                def __init__(self, _cfg):
                    self.usage = {"requests": 1}

                def chat(self, *args, **kwargs):
                    return ('{"is_figure": true, "caption": "测试示意图", "anchor": "图1"}', {})

            import api_base
            with patch.object(api_base, "load_api_config", return_value={"api_key": "dummy", "model": "dummy"}), \
                 patch.object(api_base, "APIClient", _FakeClient):
                self.assertEqual(refine_figures.main([str(d)]), 0)
            doc = json.loads((d / "pictures.json").read_text(encoding="utf-8"))
            pic = doc["pictures"][0]
            self.assertNotIn("image_clean", pic)
            self.assertEqual(pic.get("figure_mode"), "ppt-direct")
            self.assertEqual(pic.get("caption"), "测试示意图")
        finally:
            td.cleanup()


if __name__ == "__main__":
    unittest.main()

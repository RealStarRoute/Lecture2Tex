from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_context import _trim_slide_margin


class SlideMarginTests(unittest.TestCase):
    def setUp(self):
        self.pic = dict(board_mode="ppt", figure_mode="ppt-direct", source="trained-diagram")
        self.rect = 760, 130, 1070, 410
        self.frame = np.full((720, 1280, 3), 236, np.uint8)
        self.frame[:180, 960:] = 25
        self.frame[:178, 962:-2] = np.random.default_rng(0).integers(
            0, 256, (178, 316, 3), dtype=np.uint8)
        self.frame[133:390, 786:789] = 0
        self.frame[388:391, 786:1065] = 0

    def trim(self):
        return _trim_slide_margin(self.frame, self.rect, self.pic)

    def source(self):
        x, y, r, b = self.rect
        return self.frame[y:b, x:r]

    def test_preserve_axes_and_every_source_pixel(self):
        before = self.frame.copy()
        result = self.trim()
        alpha = np.full((280, 310), 255, np.uint8)
        alpha[:50, 200:] = 0
        np.testing.assert_array_equal(result[:, :, 3], alpha)
        np.testing.assert_array_equal(result[:, :, :3], self.source())
        np.testing.assert_array_equal(self.frame, before)

    def test_legacy_slide_must_match_pixels_and_original_is_never_replaced(self):
        import cv2
        import json
        import tempfile
        from unittest.mock import patch
        import efficient_writer as w
        with tempfile.TemporaryDirectory() as tmp:
            lecture = Path(tmp)
            (lecture / "boards").mkdir()
            (lecture / "pictures").mkdir()
            name = "pictures/fig_0001.png"
            pic = dict(self.pic, image=name, source_image="boards/s.png", bbox_native=self.rect, figure=True)
            (lecture / "pictures.json").write_text(json.dumps({"pictures":[pic]}), "utf8")
            (lecture / "boards/s.png").write_bytes(cv2.imencode(".png", self.frame)[1].tobytes())
            old = lecture / "pictures/fig_0001_slide.png"
            raw = r"\includegraphics{pictures/fig_0001_slide.png}"
            with patch.object(w, "main_diagram_box", return_value=self.rect):
                old.write_bytes(cv2.imencode(".png", 255-self.source())[1].tobytes())
                self.assertEqual(w.ensure_slide_images(lecture, raw), raw)
                saved = cv2.imencode(".png", self.source())[1].tobytes()
                old.write_bytes(saved)
                updated = w.ensure_slide_images(lecture, raw)
                self.assertIn("fig_0001_panel.png", updated)
                self.assertEqual(old.read_bytes(), saved)
                self.assertEqual(w.ensure_slide_images(lecture, updated), updated)

    def test_decline_on_annotations_near_either_edge(self):
        for y, x in ((153, 957), (181, 986)):
            with self.subTest(y=y, x=x):
                self.frame[y, x] = [233, 235, 119]
                np.testing.assert_array_equal(self.trim(), self.source())
                self.frame[y, x] = 236

    def test_reject_plain_box_missing_frame_and_chalkboard(self):
        self.pic["board_mode"] = "classroom"
        np.testing.assert_array_equal(self.trim(), self.source())
        self.pic["board_mode"] = "ppt"
        self.frame[:120, -2:] = 236
        np.testing.assert_array_equal(self.trim(), self.source())
        self.frame[:180, 960:] = 25
        np.testing.assert_array_equal(self.trim(), self.source())

    def test_clipped_neighbor_requires_gap_and_ink_beyond_crop(self):
        self.rect = 250, 320, 620, 620
        self.frame[320:322, 275:295] = 0
        self.frame[340:610, 275:278] = 0
        np.testing.assert_array_equal(self.trim(), self.source())
        self.frame[298:320, 275:295] = 0
        np.testing.assert_array_equal(self.trim(), self.source()[5:])
        self.frame[333, 381] = 0
        np.testing.assert_array_equal(self.trim(), self.source())


if __name__ == "__main__":
    unittest.main()

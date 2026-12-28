"""真实首轮 JSON 约束与原图不变的空绿板本地复查。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ocr as bo  # noqa: E402


def _panel():
    pixels = np.full((240, 610, 3), 55, np.uint8)
    pixels[36:226, 15:595] = (33, 52, 24)
    return pixels


class GreenPanelTest(unittest.TestCase):
    def test_even_small_stains_faded_marks_and_edge_symbols_get_read(self):
        self.assertTrue(bo._plain_green_panel(_panel()))
        wheel = _panel()
        cv2.circle(wheel, (300, 132), 46, (88, 99, 90), 1)
        self.assertFalse(bo._plain_green_panel(wheel))
        for y, x, bgr in [(140, 330, (52, 52, 52)), (119, 232, (44, 63, 35)),
                          (37, 395, (97, 93, 97)), (226, 130, (230, 230, 230))]:
            with self.subTest(position=(x, y)):
                dirty = _panel()
                dirty[y, x] = bgr
                self.assertFalse(bo._plain_green_panel(dirty))
        self.assertFalse(bo._plain_green_panel(_panel()[36:]))
        self.assertFalse(bo._plain_green_panel(np.full_like(_panel(), 15)))

    def test_retries_must_have_no_other_readings(self):
        row = dict(text="[?]", attempts=2, bbox=[0, 0, 610, 240], candidates=[
            dict(task="board", variant="original", text=""),
            dict(task="board", variant="enhanced", text="[?]"),
        ])
        self.assertTrue(bo._unreadable_whole([row], [610, 240]))
        for first in ("z", "?", "[?]", "1"):
            row["candidates"][0]["text"] = first
            self.assertFalse(bo._unreadable_whole([row], [610, 240]))
        row["candidates"][0].update(text="", error="failed")
        self.assertFalse(bo._unreadable_whole([row], [610, 240]))

    def test_identical_image_and_confirmed_classroom_on_both_passes_required(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch("api_base.load_api_config", return_value={"endpoints": {}, "jpeg_quality": 95}), \
                patch("api_base.APIClient.chat_image", return_value=("[?]", {})) as read:
            root = Path(tmp)
            manifest = root / "boards.json"
            panel = root / "board.png"
            bo.cv_image_io.imwrite(str(panel), _panel())
            original = panel.read_bytes()

            def run(dest="board_ocr", mode="classroom"):
                manifest.write_text(json.dumps({"boards": [
                    dict(stem="board", mode=mode, image="boards/board.png")
                ]}), encoding="utf8")
                self.assertEqual(bo.main([str(panel), "--mode", "whole", "--task", "board",
                    "--boards-json", str(manifest), "--ocr-backend", "api",
                    "--outdir", str(root / dest)]), 0)
                return json.loads((root / dest / "board.board_ocr.json").read_bytes())

            first = run("board_ocr_pass1")
            final = run()
            self.assertEqual(read.call_count, 1)
            self.assertEqual(first["regions"][0]["text"], "[?]")
            self.assertEqual(final["regions"], [])
            self.assertEqual(final["local_verification"], "empty_green_panel_v1")
            self.assertEqual(panel.read_bytes(), original)
            self.assertTrue((root / "board_ocr" / final["overlay"]).is_file())
            self.assertNotIn("local_verification", run(mode="ppt"))
            changed = _panel()
            changed[121, 332, 1] += 1
            bo.cv_image_io.imwrite(str(panel), changed)
            self.assertNotIn("local_verification", run())
            run("board_ocr_pass1", "ppt")
            self.assertNotIn("local_verification", run())
            self.assertEqual(read.call_count, 5)


if __name__ == "__main__":
    unittest.main()

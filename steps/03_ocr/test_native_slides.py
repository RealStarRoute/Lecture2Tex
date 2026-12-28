import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import board_ocr


class SlideTest(unittest.TestCase):
    def test_only_explicit_slides_on_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"boards.json"
            p.write_text(json.dumps({"boards": [{"stem":"a","mode":"ppt"},
                                                {"stem":"b","mode":"classroom"},
                                                {"stem":"c"}]}),encoding="utf8")
            with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
                self.assertEqual(board_ocr.native_slides(p),set())
            with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
                self.assertEqual(board_ocr.native_slides(p),{"a"})
                p.write_text("invalid",encoding="utf8")
                self.assertEqual(board_ocr.native_slides(p),set())
                self.assertEqual(board_ocr.native_slides(None),set())

    def test_blank_edge_only_and_jpeg_grid_preserved(self):
        pixels = np.full((1080, 1432, 3), 235, np.uint8)
        pixels[128:952, 128:1304] = (90, 30, 20)
        pixels[62, 721, 2] -= 1  # 单通道仅差 1 的浅色符号也必须保留
        view = board_ocr.slide_request_view(pixels)
        np.testing.assert_array_equal(view, pixels[:984, 96:1336])

        def decoded(image):
            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
            self.assertTrue(ok)
            return cv2.imdecode(data, cv2.IMREAD_COLOR)

        np.testing.assert_array_equal(decoded(view), decoded(pixels)[:984, 96:1336])
        self.assertTrue(np.shares_memory(pixels, view))

    def test_keep_unreliable_or_empty_pages(self):
        for shape, color in [((1080, 1432), 150), ((1080, 1432), (220, 230, 240)),
                             ((720, 1280), 255), ((1350, 2400), 255), ((1080, 1432), 255)]:
            pixels = np.full((*shape, 3), color, np.uint8)
            if shape != (1080, 1432) or color != 255:
                pixels[300:420, 200:850] = 0
            self.assertIs(board_ocr.slide_request_view(pixels), pixels)

    def test_whole_slide_preserves_context_and_independent_passes(self):
        pixels = np.full((1080, 1432, 3), 238, np.uint8)
        pixels[200:850, 200:1300] = 15
        speech = "模糊字形" * 300
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(os.environ, L2T_GPU_ECONOMY="1"), \
                patch("api_base.load_api_config", return_value={"endpoints": {}, "jpeg_quality": 97}), \
                patch("api_base.APIClient.chat_image", return_value=("原文 $x$。", {})) as read:
            root = Path(tmp)
            (root/"boards.json").write_text(json.dumps({"boards": [
                {"stem": "slide", "mode": "ppt", "image": "slide.png", "t_start": 0, "t_done": 5},
                {"stem": "chalk", "mode": "classroom", "image": "chalk.png", "t_start": 0, "t_done": 5},
            ]}), encoding="utf8")
            (root/"asr.json").write_text(json.dumps({"segments": [{"start": 0, "text": speech}]}),
                                         encoding="utf8")
            for name in ("slide", "chalk"):
                board_ocr.cv_image_io.imwrite(str(root/f"{name}.png"), pixels)
            for dest in ("board_ocr_pass1", "board_ocr"):
                extra = ["--asr", str(root/"asr.json")] if dest == "board_ocr" else []
                self.assertEqual(board_ocr.main([tmp, "--mode", "whole", "--task", "board",
                    "--boards-json", str(root/"boards.json"), "--ocr-backend", "api", "--workers", "1",
                    "--outdir", str(root/dest), *extra]), 0)
            self.assertEqual(read.call_count, 4)
            for call, final in zip(read.call_args_list, (False, False, True, True)):
                prompt, image = call.args
                if "jpeg_quality" in call.kwargs:
                    self.assertEqual(call.kwargs["jpeg_quality"], 97)
                    np.testing.assert_array_equal(image, board_ocr.slide_request_view(pixels))
                    expected = board_ocr._SLIDE_PROMPT
                    hint = board_ocr._SLIDE_HINT
                else:
                    np.testing.assert_array_equal(image, pixels)
                    expected = board_ocr._API_PROMPTS["board"]
                    hint = board_ocr._ASR_HINT
                self.assertEqual(prompt, expected + (hint + speech if final else ""))
            self.assertEqual(sum("jpeg_quality" in c.kwargs for c in read.call_args_list), 2)

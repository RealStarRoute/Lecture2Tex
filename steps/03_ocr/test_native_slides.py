import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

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

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refine_figures as rf


class RetryLocatorTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.v = Path(tmp.name)
        for d in ("boards", "board_ocr_pass1", "pictures"):
            (self.v/d).mkdir()
        self.pic = dict(source_image="boards/a.png", image="pictures/f.png",
                        board_mode="classroom", source="window+merge", bbox_native=[0, 34, 600, 220])
        self.board = np.full((220, 600, 3), (32, 56, 24), np.uint8)
        self.first = self.v/"board_ocr_pass1"/"a.board_ocr.json"
        self.save()

    def save(self):
        rf.cv_image_io.imwrite(str(self.v/self.pic["source_image"]), self.board)
        self.first.write_text(json.dumps(dict(classroom_bgr_sha256=hashlib.sha256(self.board).hexdigest(),
                                              regions=[dict(text="[?]")])), encoding="utf8")

    def test_negative_and_rescued_candidates_keep_the_same_full_detail(self):
        for rescued in (True, False):
            with patch.dict(os.environ, L2T_GPU_ECONOMY="1"), patch.object(
                    rf, "ask", side_effect=[{"is_figure": False}, {"is_figure": rescued,
                                             "caption": "线段" if rescued else ""}]) as ask:
                out = rf.refine_one(None, self.v, self.pic, tikz=False, tectonic=None, max_tokens=200)
                self.assertEqual(ask.call_count, 2)
                first, second = [c.args[2] for c in ask.call_args_list]
                self.assertEqual(first[0].shape, (440, 1200, 3))
                self.assertEqual(second[0].shape, self.board.shape)
                self.assertIs(second[1], first[1])
                self.assertEqual(second[1].shape, (660, 1800, 3))
                self.assertEqual(out.get("figure", True), rescued)
                self.assertEqual(out["refine"]["retry_locator"], "native")
                if rescued:
                    self.assertEqual(out["caption"], "线段")

    def test_no_change_with_marks_old_hash_missing_record_or_partial_crop(self):
        ctx = object()
        def retry(ocr="[?]", crop=(0, 0, 600, 220), mode="classroom"):
            return rf._retry_locator(self.board, ctx, self.pic["bbox_native"], crop,
                                     [ocr], dict(self.pic, board_mode=mode), self.v)
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertIs(retry(), ctx)
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            self.assertIs(retry(mode="ppt"), ctx)
            self.assertIs(retry(ocr="x"), ctx)
            self.assertIs(retry(crop=(60, 0, 600, 220)), ctx)
            self.board[88, 67, 0] += 1
            self.assertIs(retry(), ctx)
            self.first.unlink()
            self.assertIs(retry(), ctx)
            cv2.circle(self.board, (101, 112), 40, (90, 92, 89), 1)
            self.save()
            self.assertIs(retry(), ctx)

"""收尾去重：只并真重复，部分擦除重写的页、不同内容的页都不能并。"""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from page_dedup import contained, dedup_boards, same_page

LINES = ["Prop. every bounded sequence", "has a convergent subsequence",
         "Proof: take a_n in [a,b], bisect", "one half has infinitely many",
         "terms; repeat to get nested", "intervals [a_k,b_k] -> xi"]


def _board(lines, shift=(0, 0), noise=0):
    img = np.full((360, 1200, 3), (60, 90, 50), np.uint8)
    for k, text in enumerate(lines):
        cv2.putText(img, text, (30 + shift[0], 50 + 55 * k + shift[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (235, 235, 235), 2, cv2.LINE_AA)
    if noise:
        rng = np.random.default_rng(noise)
        img = np.clip(img.astype(int) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
    return img


class SamePageTest(unittest.TestCase):
    def test_same_content_slightly_shifted_is_duplicate(self):
        ok, ev = same_page(_board(LINES), _board(LINES, shift=(3, 2), noise=1))
        self.assertTrue(ok, ev)

    def test_partial_erase_and_rewrite_is_not_duplicate(self):
        rewritten = LINES[:3] + ["Cauchy criterion: a_n converges", "iff for all eps > 0",
                                 "exists N with |a_m - a_n| < eps"]
        ok, ev = same_page(_board(LINES), _board(rewritten))
        self.assertFalse(ok, ev)

    def test_different_page_is_not_duplicate(self):
        other = ["Def. closed set F", "F contains all its limit points", "closure E' U E",
                 "Q is dense in R", "every open interval meets Q", "Heine-Borel"]
        ok, _ = same_page(_board(LINES), _board(other))
        self.assertFalse(ok)


class ContainedTest(unittest.TestCase):
    def test_continued_page_contains_the_earlier_one(self):
        lost, ev = contained(_board(LINES[:4]), _board(LINES, shift=(3, 2), noise=1))
        self.assertLess(lost, 0.06, ev)

    def test_direction_matters(self):
        lost, ev = contained(_board(LINES), _board(LINES[:3]))
        self.assertGreater(lost, 0.3, ev)

    def test_partial_rewrite_is_not_contained(self):
        rewritten = LINES[:3] + ["Cauchy criterion: a_n converges", "iff for all eps > 0",
                                 "exists N with |a_m - a_n| < eps"]
        lost, ev = contained(_board(LINES), _board(rewritten))
        self.assertGreater(lost, 0.06, ev)

    def test_content_cropped_out_of_the_other_frame_counts_as_lost(self):
        full = _board(LINES)
        cropped = full.copy()
        cropped[250:] = (60, 90, 50)            # 另一张图的裁框只拍到上面几行
        lost, ev = contained(full, cropped)
        self.assertGreater(lost, 0.06, ev)


class DedupBoardsTest(unittest.TestCase):
    def _write(self, v, boards):
        pages = []
        for sid, (img, t0, t1) in enumerate(boards):
            stem = "b01e01_s%02d" % sid
            cv2.imwrite(str(v / "boards" / f"{stem}.png"), img)
            pages.append({"stem": stem, "state_id": sid, "image": f"boards/{stem}.png",
                          "t_start": t0, "t_done": t1})
        (v / "boards.json").write_text(json.dumps({"boards": pages}), encoding="utf-8")

    def test_continuation_merges_into_fuller_page_and_moves_files(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "boards").mkdir()
            # 误判擦板：后一页 = 前一页 + 续写的一行
            self._write(v, [(_board(LINES[:5]), 100.0, 200.0), (_board(LINES), 300.0, 400.0)])
            self.assertEqual(dedup_boards(v, log=lambda m: None), 1)
            doc = json.loads((v / "boards.json").read_text(encoding="utf-8"))
            self.assertEqual([p["stem"] for p in doc["boards"]], ["b01e01_s01"])
            self.assertEqual((doc["boards"][0]["t_start"], doc["boards"][0]["t_done"]),
                             (100.0, 400.0))
            self.assertEqual(doc["dropped_pages"][0]["drop_reason"], "duplicate")
            self.assertTrue((v / "boards_dup" / "b01e01_s00.png").is_file())
            self.assertFalse((v / "boards" / "b01e01_s00.png").is_file())

    def test_rewritten_page_is_kept(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "boards").mkdir()
            rewritten = LINES[:5] + ["Cauchy criterion: a_n converges"]
            self._write(v, [(_board(LINES), 100.0, 200.0), (_board(rewritten), 300.0, 400.0)])
            self.assertEqual(dedup_boards(v, log=lambda m: None), 0)

    def test_duplicate_across_a_fragment_in_between_is_merged(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "boards").mkdir()
            other = ["Def. closed set F", "F contains all its limit points",
                     "closure E' U E", "Q is dense in R"]
            self._write(v, [(_board(LINES), 100.0, 200.0),
                            (_board(other), 300.0, 305.0),
                            (_board(LINES[:4], shift=(2, 1)), 400.0, 500.0)])
            self.assertEqual(dedup_boards(v, log=lambda m: None), 1)
            doc = json.loads((v / "boards.json").read_text(encoding="utf-8"))
            self.assertEqual([p["stem"] for p in doc["boards"]],
                             ["b01e01_s00", "b01e01_s01"])
            self.assertEqual(doc["boards"][0]["t_done"], 500.0)

    def test_sparse_page_contained_in_fuller_page_is_merged(self):
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "boards").mkdir()
            self._write(v, [(_board(LINES[:2]), 100.0, 200.0), (_board(LINES), 300.0, 400.0)])
            self.assertEqual(dedup_boards(v, log=lambda m: None), 1)
            doc = json.loads((v / "boards.json").read_text(encoding="utf-8"))
            self.assertEqual(doc["boards"][0]["stem"], "b01e01_s01")


if __name__ == "__main__":
    unittest.main()

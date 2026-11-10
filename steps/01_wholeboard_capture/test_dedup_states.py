import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dedup_states import dedup, global_dedup


def _page(seed):
    rng = np.random.default_rng(seed)
    img = np.full((260, 1000, 3), 40, np.uint8)
    cv2.putText(img, f"Lecture {seed}", (40, 80), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (235, 235, 235), 2)
    for _ in range(25):
        x, y = rng.integers(30, 950), rng.integers(100, 230)
        cv2.putText(img, chr(rng.integers(65, 90)), (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2)
    return img


class DedupStatesTest(unittest.TestCase):
    def test_identical_merges(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            a = _page(1)
            cv2.imwrite(str(tmp / "a.png"), a)
            cv2.imwrite(str(tmp / "b.png"), a.copy())
            states = [{"t": 0, "image_clean": "a.png"},
                      {"t": 10, "image_clean": "b.png"}]
            out = dedup(states, tmp)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["t"], 0)
        finally:
            shutil.rmtree(tmp)

    def test_different_pages_kept(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            cv2.imwrite(str(tmp / "a.png"), _page(2))
            cv2.imwrite(str(tmp / "b.png"), _page(9))
            out = dedup([{"t": 0, "image_clean": "a.png"},
                         {"t": 10, "image_clean": "b.png"}], tmp)
            self.assertEqual(len(out), 2)
        finally:
            shutil.rmtree(tmp)


    def test_shared_title_but_new_body_is_kept(self):
        # 同一行标题、正文全换（推拉板换上另一块板）：不能并
        tmp = Path(tempfile.mkdtemp())
        try:
            a, b = _page(3), _page(4)
            b[:110] = a[:110]
            cv2.imwrite(str(tmp / "a.png"), a)
            cv2.imwrite(str(tmp / "b.png"), b)
            out = dedup([{"t": 0, "image_clean": "a.png"},
                         {"t": 10, "image_clean": "b.png"}], tmp)
            self.assertEqual(len(out), 2)
        finally:
            shutil.rmtree(tmp)

    def test_continued_page_merges_into_fuller_one(self):
        # 续写：b = a + 新写的几行 → 并成一页，留 b 的图
        tmp = Path(tempfile.mkdtemp())
        try:
            b = _page(5)
            a = b.copy()
            a[150:] = 40
            cv2.imwrite(str(tmp / "a.png"), a)
            cv2.imwrite(str(tmp / "b.png"), b)
            out = dedup([{"t": 0, "image_clean": "a.png"},
                         {"t": 10, "image_clean": "b.png"}], tmp)
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["image_clean"], "b.png")
        finally:
            shutil.rmtree(tmp)

class GlobalDedupTest(unittest.TestCase):
    def test_same_board_seen_under_two_tags_is_kept_once(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            cv2.imwrite(str(tmp / "up.png"), _page(3))
            cv2.imwrite(str(tmp / "down.png"), _page(3))      # 推拉板换位后另一个板号又拍一次
            cv2.imwrite(str(tmp / "other.png"), _page(5))
            boards = {"b00e00": [{"t": 0, "t_end": 900, "image_clean": "up.png"}],
                      "b00e01": [{"t": 1000, "t_end": 2000, "image_clean": "down.png"},
                                 {"t": 2000, "t_end": 3000, "image_clean": "other.png"}]}
            self.assertEqual(global_dedup(boards, tmp, log=lambda *_: None), 1)
            kept = [s for rows in boards.values() for s in rows if s["image_clean"]]
            self.assertEqual(len(kept), 2)
            dup = [s for rows in boards.values() for s in rows if s.get("duplicate_of")]
            self.assertEqual(len(dup), 1)
            self.assertTrue(dup[0]["image_dup"])
        finally:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    unittest.main()

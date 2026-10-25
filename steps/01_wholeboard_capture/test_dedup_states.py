import shutil
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dedup_states import dedup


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


if __name__ == "__main__":
    unittest.main()

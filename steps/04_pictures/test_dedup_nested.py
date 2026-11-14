"""同一块板上的嵌套框去重：大框吞掉完全落在里面的小框。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_pictures import Candidate, deduplicate  # noqa: E402


class NestedCandidateTest(unittest.TestCase):
    def test_nested_boxes_keep_only_outer(self):
        img = Path("/tmp/board.png")
        cands = [
            Candidate((0, 222, 1230, 987), 0.15, 0, "trained-diagram", "diagram", img),
            Candidate((187, 202, 557, 901), 0.67, 0, "trained-diagram", "diagram", img),
            Candidate((110, 677, 542, 863), 0.48, 0, "trained-diagram", "diagram", img),
        ]
        kept = deduplicate(cands)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].box, (0, 222, 1230, 987))


if __name__ == "__main__":
    unittest.main()

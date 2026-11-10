import json
import tempfile
import unittest
from pathlib import Path

from states_from_events import build_states, cut_points_from_boards


class BuildStatesTests(unittest.TestCase):
    def test_states_between_wipes_end_before_wipe(self):
        d = build_states({"b00e00": [1000.0, 2000.0]}, 3000.0, margin=3.0)
        self.assertEqual(d["boards"]["b00e00"], [
            {"index": 0, "t": 0.0, "t_end": 997.0},
            {"index": 1, "t": 1000.0, "t_end": 1997.0},
            {"index": 2, "t": 2000.0, "t_end": 3000.0},   # 最后一段到片尾不退
        ])

    def test_board_without_wipes_gets_one_state(self):
        d = build_states({"b01e01": []}, 3000.0)
        self.assertEqual(d["boards"]["b01e01"],
                         [{"index": 0, "t": 0.0, "t_end": 3000.0}])

    def test_back_to_back_wipes_do_not_make_sliver_states(self):
        d = build_states({"b00e00": [1000.0, 1010.0]}, 3000.0)
        self.assertEqual([s["t"] for s in d["boards"]["b00e00"]], [0.0, 1010.0])
        self.assertEqual([s["index"] for s in d["boards"]["b00e00"]], [0, 1])

    def test_reads_erase_events_and_skips_occlusion_flips(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "boards.json"
            p.write_text(json.dumps({
                "duration_s": 3000.0,
                "events": [
                    {"tag": "b00e00", "name": "start", "t": 10.0},
                    {"tag": "b00e00", "name": "erase", "t": 1500.0},
                    {"tag": "b00e00", "name": "erase", "t": 2500.0, "cause": "occluded"},
                ],
                "boards": [{"stem": "b00e00_s00"}, {"stem": "b01e00_s00"}],
            }), encoding="utf-8")
            cuts, dur = cut_points_from_boards(p)
        self.assertEqual(dur, 3000.0)
        self.assertEqual(cuts, {"b00e00": [1500.0], "b01e00": []})


if __name__ == "__main__":
    unittest.main()

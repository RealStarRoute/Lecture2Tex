"""Regression checks for complete-board confirmation across edge ID changes."""
import json
import tempfile
import unittest
from pathlib import Path

from edge_gate import EdgeGate, confirm_edge_boxes


def box(edge_id, top, bottom):
    return {"id": edge_id, "box": (0, top, 100, bottom)}


class EdgeGateTests(unittest.TestCase):
    def test_skips_internal_false_edges_when_building_board_boxes(self):
        # At y=325 and y=390, false lines split the top board's real 301..493
        # boundaries. The bottom board shares the 493 boundary.
        ys = [301, 325, 390, 493, 714]
        data = {
            "cabinets": {
                "cabinet_0": {
                    "box": [0, 285, 1000, 769],
                    "search_box": [0, 285, 1000, 817],
                    "edges": {str(i): [[0, y], [1, y]]
                              for i, y in enumerate(ys)},
                    "samples": {},
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tracks.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            boxes = EdgeGate(path).complete_boxes("cabinet_0", 0)
        self.assertEqual([(b["box"][1], b["box"][3]) for b in boxes],
                         [(301.0, 493.0), (493.0, 714.0)])

    def test_edge_id_change_preserves_stable_box_age(self):
        candidates = {}
        for t, edge_id in [(0, "a"), (1, "a"), (2, "b"), (3, "b"),
                           (4, "b")]:
            self.assertEqual(confirm_edge_boxes(
                candidates, [box(edge_id, 10, 110)], t,
                gap_s=2, confirm_s=5, geometry_px=18), [])
        confirmed = confirm_edge_boxes(
            candidates, [box("b", 11, 111)], 5,
            gap_s=2, confirm_s=5, geometry_px=18)
        self.assertEqual([item["id"] for item in confirmed], ["b"])

    def test_different_geometry_starts_new_confirmation(self):
        candidates = {}
        confirm_edge_boxes(candidates, [box("a", 10, 110)], 0,
                           gap_s=2, confirm_s=5, geometry_px=18)
        self.assertEqual(confirm_edge_boxes(
            candidates, [box("b", 40, 140)], 5,
            gap_s=2, confirm_s=5, geometry_px=18), [])


if __name__ == "__main__":
    unittest.main()

"""Regression checks for complete-board confirmation across edge ID changes."""
import unittest

from edge_gate import confirm_edge_boxes


def box(edge_id, top, bottom):
    return {"id": edge_id, "box": (0, top, 100, bottom)}


class EdgeGateTests(unittest.TestCase):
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

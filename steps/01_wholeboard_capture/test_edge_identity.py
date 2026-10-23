"""Regression checks for identity reassignment after a sliding-board swap."""
import unittest

from edge_identity import (complete_unique_pair, decide_assignment,
                           geometry_assignment)


class EdgeIdentityTests(unittest.TestCase):
    def test_same_edge_pairs_can_contain_swapped_physical_boards(self):
        # 1.mp4 left 11:55: writing on the lower board moved into the upper box.
        self.assertEqual(
            decide_assignment([[4, 0], [70, 5]], ["top", "bottom"],
                              ["top", "bottom"]),
            [1, 0],
        )

    def test_one_strong_match_determines_the_other_board(self):
        # 1.mp4 right 22:05: the other board has no usable chalk features.
        self.assertEqual(
            decide_assignment([[0, 0], [204, 14]], ["a", "b"], ["c", "d"]),
            [1, 0],
        )

    def test_uncertain_new_edges_remain_unassigned(self):
        self.assertEqual(
            decide_assignment([[2, 3], [1, 2]], ["a", "b"], ["c", "d"]),
            [None, None],
        )

    def test_stable_edge_pairs_survive_weak_content(self):
        self.assertEqual(
            decide_assignment([[2, 1], [1, 2]], ["a", "b"], ["a", "b"]),
            [0, 1],
        )

    def test_confirmed_pair_reconnects_remaining_board(self):
        self.assertEqual(complete_unique_pair([0, None], [[61, 2], [3, 36]]),
                         [0, 1])

    def test_remaining_board_waits_if_first_match_is_ambiguous(self):
        self.assertEqual(complete_unique_pair([0, None], [[12, 4], [10, 4]]),
                         [0, None])

    def test_remaining_board_waits_if_content_contradicts_it(self):
        self.assertEqual(complete_unique_pair([0, None], [[61, 35], [3, 2]]),
                         [0, None])

    def test_geometry_recovers_ids_after_edge_track_churn(self):
        units = [{"edge_center_y": 413}, {"edge_center_y": 650}]
        boxes = [
            {"box": (0, 302, 100, 525)},
            {"box": (0, 525, 100, 775)},
        ]
        assignment, reliable = geometry_assignment(units, boxes, [None, None])
        self.assertEqual(assignment, [0, 1])
        self.assertEqual(reliable, [True, True])

    def test_geometry_does_not_choose_an_ambiguous_board(self):
        units = [{"edge_center_y": 500}, {"edge_center_y": 500}]
        boxes = [
            {"box": (0, 340, 100, 560)},
            {"box": (0, 440, 100, 660)},
        ]
        assignment, reliable = geometry_assignment(units, boxes, [None, None])
        self.assertEqual(assignment, [None, None])
        self.assertEqual(reliable, [False, False])


if __name__ == "__main__":
    unittest.main()

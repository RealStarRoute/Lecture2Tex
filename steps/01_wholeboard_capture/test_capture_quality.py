"""Regression checks for quality scoring and historical occlusion repair."""
import unittest

import numpy as np

from capture import (fill_hidden_from_history, page_frame_score,
                     page_revision_score, remember_repair_sample,
                     select_repaired_view, stitch_surface)


class CaptureQualityTests(unittest.TestCase):
    def test_frame_score_uses_visibility_and_sharpness_only(self):
        self.assertAlmostEqual(page_frame_score(0.9, 250.0), 1.35)

    def test_revision_score_does_not_apply_an_occlusion_penalty(self):
        self.assertAlmostEqual(page_revision_score(0.1, 0.9, 1.0), 0.09)

    def test_hidden_pixels_are_filled_from_history_only(self):
        current = np.zeros((2, 3, 3), np.uint8)
        current[:] = (10, 20, 30)
        past = np.zeros_like(current)
        past[:] = (100, 110, 120)
        visible = np.array([[True, False, True], [True, False, True]])

        filled = fill_hidden_from_history(current, visible, past)

        np.testing.assert_array_equal(filled[:, 0], current[:, 0])
        np.testing.assert_array_equal(filled[:, 1], past[:, 1])
        np.testing.assert_array_equal(filled[:, 2], current[:, 2])

    def test_later_page_view_is_kept_when_it_reveals_hidden_pixels(self):
        hidden = np.array([[True, False, True], [True, False, True]])
        revealed = np.array([[True, True, True], [True, True, True]])
        history = [{"t": 1.0, "q": 0.1, "vis": hidden}]

        remember_repair_sample(history,
                               {"t": 2.0, "q": 0.08, "vis": revealed})

        self.assertEqual([sample["t"] for sample in history], [1.0, 2.0])

    def test_redundant_lower_quality_view_is_not_retained(self):
        visible = np.ones((2, 3), bool)
        history = [{"t": 1.0, "q": 0.1, "vis": visible}]

        remember_repair_sample(history,
                               {"t": 2.0, "q": 0.08, "vis": visible.copy()})

        self.assertEqual(len(history), 1)

    def test_clear_view_can_replace_full_cache_without_losing_coverage(self):
        history = []
        for i in range(12):
            vis = np.zeros((12, 12), bool)
            vis.flat[i] = True
            remember_repair_sample(
                history, {"t": float(i), "q": 0.1 + i * 0.001,
                          "vis": vis}, max_samples=12)

        clear = np.ones((12, 12), bool)
        remember_repair_sample(
            history, {"t": 20.0, "q": 0.9, "vis": clear}, max_samples=12)

        self.assertEqual(len(history), 12)
        self.assertIn(20.0, [sample["t"] for sample in history])
        self.assertTrue(np.logical_or.reduce(
            [sample["vis"] for sample in history]).all())

    def test_later_photo_fills_only_the_earlier_hidden_region(self):
        h, w = 40, 60
        ink = np.zeros((h, w), bool)
        ink[5:10, 7:20] = True
        ink[25:30, 40:53] = True
        earlier = np.full((h, w, 3), 20, np.uint8)
        later = np.full((h, w, 3), 80, np.uint8)
        earlier_vis = np.ones((h, w), bool)
        earlier_vis[12:24, 15:35] = False
        samples = [
            {"img": earlier, "ink": ink, "vis": earlier_vis,
             "q": 0.1, "t": 1.0},
            {"img": later, "ink": ink, "vis": np.ones((h, w), bool),
             "q": 0.08, "t": 2.0},
        ]

        result, _ = stitch_surface(samples)

        np.testing.assert_array_equal(result[16, 20], later[16, 20])
        np.testing.assert_array_equal(result[5, 8], earlier[5, 8])

    def test_future_page_view_repairs_single_capture_without_overwriting(self):
        h, w = 24, 32
        ink = np.zeros((h, w), bool)
        earlier = np.full((h, w, 3), 20, np.uint8)
        later = np.full((h, w, 3), 90, np.uint8)
        visible = np.ones((h, w), bool)
        visible[7:18, 9:23] = False
        samples = [{"img": earlier, "ink": ink, "vis": visible,
                    "q": 0.9, "t": 5.0}]
        supplements = [{"img": later, "vis": np.ones((h, w), bool),
                        "t": 8.0}]

        result, _ = stitch_surface(samples, supplements=supplements)

        np.testing.assert_array_equal(result[10, 15], later[10, 15])
        np.testing.assert_array_equal(result[2, 2], earlier[2, 2])

    def test_periodic_samples_repair_each_candidate_before_selection(self):
        h, w = 24, 32
        earlier = np.full((h, w, 3), 20, np.uint8)
        earlier[2:8, 2:8] = np.indices((6, 6)).sum(axis=0)[..., None] % 2 * 220
        later = np.full((h, w, 3), 90, np.uint8)
        earlier_vis = np.ones((h, w), bool)
        earlier_vis[7:18, 9:23] = False
        samples = [
            {"img": earlier, "vis": earlier_vis, "q": 1.0, "t": 5.0},
            {"img": later, "vis": np.ones((h, w), bool),
             "q": 1.0, "t": 8.0},
        ]

        result = select_repaired_view(samples)

        self.assertIsNotNone(result)
        _, repaired, source, picked_t, coverage, _, _ = result
        self.assertEqual(picked_t, 5.0)  # the sharper repaired result wins
        self.assertEqual(coverage, 1.0)
        np.testing.assert_array_equal(repaired[10, 15], later[10, 15])
        np.testing.assert_array_equal(source[2, 2], earlier[2, 2])

    def test_periodic_repair_never_overwrites_visible_pixels(self):
        a = np.full((12, 12, 3), 25, np.uint8)
        b = np.full((12, 12, 3), 180, np.uint8)
        vis_a = np.ones((12, 12), bool)
        vis_a[4:8, 4:8] = False
        result = select_repaired_view([
            {"img": a, "vis": vis_a, "q": 1.0, "t": 1.0},
            {"img": b, "vis": np.ones((12, 12), bool), "q": 1.0, "t": 2.0},
        ])

        repaired = result[1]
        # Latest sample wins the tie; its visible region remains exactly intact.
        np.testing.assert_array_equal(repaired[1, 1], b[1, 1])


if __name__ == "__main__":
    unittest.main()

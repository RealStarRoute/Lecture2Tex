"""Regression checks for quality scoring and historical occlusion repair."""
import unittest

import numpy as np

from capture import (edge_track_swap_offset, single_edge_jitter, fill_hidden_from_history,
                     page_frame_score, page_selection_samples,
                     page_revision_score, remember_repair_sample,
                     newer_revision_wins, person_mask_from,
                     select_repaired_view, stitch_surface)


class CaptureQualityTests(unittest.TestCase):
    def test_frame_score_uses_visibility_and_sharpness_only(self):
        self.assertAlmostEqual(page_frame_score(0.9, 250.0), 1.35)

    def test_revision_score_does_not_apply_an_occlusion_penalty(self):
        self.assertAlmostEqual(page_revision_score(0.1, 0.9, 1.0), 0.09)

    def test_newer_clear_revision_replaces_older_page(self):
        # data/1 板 0#0：rev7（vis 0.99，内容更全）分数低于 rev5，也必须覆盖
        self.assertTrue(newer_revision_wins(7, 5, 0.99, 1.0, False, 0.5))

    def test_newer_revision_needs_clear_view_and_no_degradation(self):
        self.assertFalse(newer_revision_wins(7, 5, 0.88, 1.0, False, 0.5))   # 被挡
        self.assertFalse(newer_revision_wins(7, 5, 0.99, 1.0, True, 0.5))    # 退化
        self.assertFalse(newer_revision_wins(7, 5, 0.99, 0.3, False, 0.5))   # 不完整
        self.assertFalse(newer_revision_wins(5, 5, 0.99, 1.0, False, 0.5))   # 同一版
        self.assertFalse(newer_revision_wins(7, None, 0.99, 1.0, False, 0.5))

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



class EdgeTrackSwapTests(unittest.TestCase):
    """data/2 第 50 分钟后：下边在板沿/柜框两条平行线间来回认，每次都冻结 4 秒。"""

    def test_one_edge_swapped_to_nearby_line_is_not_motion(self):
        off = edge_track_swap_offset((524.0, 755.5, "cabinet_0:e33-e5"),
                                     "cabinet_0:e33-e4", 524.0, 765.8, tol_px=20)
        self.assertEqual(off[0], 0.0)
        self.assertAlmostEqual(off[1], 10.3)

    def test_real_slide_or_new_rectangle_is_not_a_swap(self):
        prev = (524.0, 755.5, "cabinet_0:e33-e5")
        self.assertIsNone(edge_track_swap_offset(prev, "cabinet_0:e33-e4", 524, 820, 20))
        self.assertIsNone(edge_track_swap_offset(prev, "cabinet_0:e47-e49", 300, 520, 20))
        self.assertIsNone(edge_track_swap_offset(prev, "cabinet_1:e33-e4", 524, 760, 20))
        self.assertIsNone(edge_track_swap_offset(prev, "cabinet_0:e33-e5", 524, 760, 20))


class SingleEdgeJitterTests(unittest.TestCase):
    def test_bottom_edge_hopping_between_parallel_lines_is_jitter(self):
        # data/2 b00e01：上沿 525 不动，下沿 755 ↔ 745
        self.assertTrue(single_edge_jitter((525.0, 755.0, "x"), 525, 745, tol_px=20))
        self.assertTrue(single_edge_jitter((525.0, 745.0, "x"), 526, 755, tol_px=20))

    def test_rigid_slide_and_large_jumps_are_not_jitter(self):
        self.assertFalse(single_edge_jitter((525.0, 755.0, "x"), 515, 745, tol_px=20))
        self.assertFalse(single_edge_jitter((525.0, 755.0, "x"), 300, 530, tol_px=20))
        self.assertFalse(single_edge_jitter((525.0, 755.0, "x"), 525, 700, tol_px=20))


class PageSelectionWindowTests(unittest.TestCase):
    def _s(self, t):
        return {"t": t, "img": None, "vis": None}

    def test_frames_after_erase_start_are_excluded(self):
        got = page_selection_samples([self._s(t) for t in (500, 530, 2205.5, 2206.6)],
                                     t_done=530, t_erase=2207.0)
        self.assertEqual([s["t"] for s in got], [500, 530])

    def test_early_frames_far_before_last_revision_are_excluded(self):
        # b00e00_s01：1746s（页刚开始、留着上一页残字）不能再赢过 2218s 的完整内容
        got = page_selection_samples([self._s(t) for t in (1746.7, 2204.2, 2218.6)],
                                     t_done=2198.9 + 600 - 1, t_erase=None)
        self.assertEqual([s["t"] for s in got], [2204.2, 2218.6])

    def test_empty_window_falls_back_to_all(self):
        got = page_selection_samples([self._s(100.0)], t_done=5000.0, t_erase=None)
        self.assertEqual(len(got), 1)


class PersonMaskTests(unittest.TestCase):
    class _Det:
        def __init__(self, label, mask):
            self.label, self.mask = label, mask

    def test_uses_this_frames_person_boxes_padded(self):
        person = np.zeros((100, 200), bool)
        person[40:60, 90:110] = True
        board = np.ones((100, 200), bool)
        m = person_mask_from([self._Det("blackboard", board),
                              self._Det("person", person)], (100, 200))
        self.assertTrue(m[40:60, 90:110].all())
        self.assertTrue(m[35, 100])           # 外扩一圈
        self.assertFalse(m[5, 5])             # 板面不算人

    def test_no_person_is_empty(self):
        self.assertFalse(person_mask_from([], (10, 10)).any())


class SpeedupEquivalenceTests(unittest.TestCase):
    """① 主循环提速（2026-11-11）的几处改写必须与原算法逐像素相同。"""

    def test_person_mask_roi_dilation_matches_full_frame(self):
        import cv2
        from types import SimpleNamespace as NS
        from capture import PERSON_MASK_PAD_PX
        rng = np.random.default_rng(0)
        pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * PERSON_MASK_PAD_PX + 1,) * 2)
        for k in range(40):
            m = np.zeros((240, 320), bool)
            for _ in range(int(rng.integers(1, 4))):
                y0, x0 = int(rng.integers(0, 240)), int(rng.integers(0, 320))
                y1, x1 = min(240, y0 + int(rng.integers(1, 90))), min(320, x0 + int(rng.integers(1, 90)))
                m[y0:y1, x0:x1] = rng.random((y1 - y0, x1 - x0)) > 0.3
            if k % 5 == 0:
                m[0, 0] = m[-1, -1] = True            # 贴边
            ref = cv2.dilate(m.astype(np.uint8), pad) > 0
            got = person_mask_from([NS(label="person", mask=m)], m.shape)
            self.assertTrue(np.array_equal(got, ref))

    def test_lazy_plate_matches_eager_warp_and_nanmedian(self):
        import warnings
        from collections import deque
        from boardloc import board_homography, warp_to_local
        from capture import LazyPlate, median_plate
        rng = np.random.default_rng(1)
        quad = np.array([[20, 30], [300, 25], [305, 200], [15, 205]], np.float32)
        size = (160, 96)
        H = board_homography(quad, size)
        lazy, eager = deque(), deque()
        for i in range(7):
            frame = rng.integers(0, 255, (240, 320, 3), np.uint8)
            valid = rng.random((size[1], size[0])) > 0.3
            lazy.append((float(i), LazyPlate(frame, H, size), valid))
            eager.append((float(i), warp_to_local(frame, H, size), valid))
        got = median_plate(lazy, (120, 72))
        # 原实现：预先变换 + np.nanmedian
        frames = []
        for _t, img, m in eager:
            im = cv2_resize(img, (120, 72), area=True)
            mm = cv2_resize(m.astype(np.uint8), (120, 72)).astype(bool)
            if mm.sum() < 0.2 * 120 * 72:
                continue
            frames.append(np.where(mm[..., None], im.astype(np.float32), np.nan))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = np.nanmedian(np.stack(frames), axis=0)
        if np.isnan(ref).any():
            last = cv2_resize(eager[-1][1], (120, 72), area=True).astype(np.float32)
            ref = np.where(np.isnan(ref), last, ref)
        ref = np.clip(ref, 0, 255).astype(np.uint8)
        self.assertTrue(np.array_equal(got, ref))


def cv2_resize(img, size, area=False):
    import cv2
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if area else cv2.INTER_NEAREST)


if __name__ == "__main__":
    unittest.main()

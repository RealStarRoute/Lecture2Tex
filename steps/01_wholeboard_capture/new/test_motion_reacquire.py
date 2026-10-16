"""Regression checks for motion re-acquisition and erase event gating."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from accum import BoardAccum, Obs
from events import BoardState


class MotionReacquireTests(unittest.TestCase):
    def test_failed_alignment_rebases_only_after_stable_verified_view(self):
        accum = BoardAccum((480, 120), vote_window=3, occ_enable=False,
                           transition_timeout_s=1.0, transition_guard_s=0.5,
                           rebase_min_ink=0.005)
        accum.bg = np.full((120, 480), 80, np.float32)
        accum.bg_small = np.full((accum.bh, accum.bw), 80, np.float32)
        blank = np.full((120, 480), 80, np.uint8)
        written = blank.copy()
        cv2.putText(written, "Existing chalk text on board", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, 220, 1)
        vis = np.ones(blank.shape, bool)
        accum.observe(blank, vis, 0)
        accum.observe(blank, vis, 0.5, freeze_background=True,
                      freeze_ink_mask=True)
        with patch.object(BoardAccum, "_estimate_transition", return_value=None):
            pending = accum.observe(written, vis, 1.0,
                                    fallback_allowed=False)
            self.assertEqual(pending.transition_status, "alignment_pending")
            still_pending = accum.observe(written, vis, 2.5,
                                          fallback_allowed=False)
            self.assertTrue(still_pending.edge_motion)
            rebased = accum.observe(written, vis, 3.0,
                                    fallback_allowed=True)
        self.assertEqual(rebased.transition_status, "rebased_guard")
        self.assertFalse(rebased.edge_motion)
        self.assertTrue(rebased.preexisting_ink)
        self.assertLess(rebased.add_rate, 1e-4)
        self.assertGreater(accum.ink_frac_stroke(), 0.005)
        state = BoardState(calib_obs=0)
        starts = state.feed(rebased)
        self.assertEqual([e.name for e in starts], ["start"])
        self.assertEqual(starts[0].info["cause"], "rebase_existing_ink")

    def test_blank_rebase_does_not_open_page(self):
        accum = BoardAccum((480, 120), vote_window=3, occ_enable=False,
                           transition_timeout_s=0)
        blank = np.full((120, 480), 80, np.uint8)
        vis = np.ones(blank.shape, bool)
        accum.observe(blank, vis, 0)
        accum.observe(blank, vis, 0.5, freeze_background=True,
                      freeze_ink_mask=True)
        with patch.object(BoardAccum, "_estimate_transition", return_value=None):
            rebased = accum.observe(blank, vis, 1.0, fallback_allowed=True)
        self.assertEqual(rebased.transition_status, "rebased_guard")
        self.assertFalse(rebased.preexisting_ink)
        self.assertFalse(BoardState(calib_obs=0).feed(rebased))

    def test_frame_lines_and_hanging_mic_do_not_open_rebased_page(self):
        accum = BoardAccum((480, 120), vote_window=3, occ_enable=False,
                           transition_timeout_s=0)
        blank = np.full((120, 480), 80, np.uint8)
        cv2.line(blank, (8, 7), (470, 7), 220, 2)
        cv2.line(blank, (8, 113), (470, 113), 220, 2)
        cv2.line(blank, (10, 7), (10, 113), 220, 2)
        cv2.line(blank, (465, 7), (465, 113), 220, 2)
        cv2.line(blank, (360, 7), (380, 32), 220, 3)
        vis = np.ones(blank.shape, bool)
        accum.observe(np.full_like(blank, 80), vis, 0)
        accum.observe(blank, vis, 0.5, freeze_background=True,
                      freeze_ink_mask=True)
        with patch.object(BoardAccum, "_estimate_transition", return_value=None):
            rebased = accum.observe(blank, vis, 1.0,
                                    fallback_allowed=True)
        self.assertFalse(rebased.preexisting_ink)
        self.assertLess(accum.ink_frac_stroke(), 0.005)

    def test_masked_strokes_use_last_visible_ink_until_revealed(self):
        accum = BoardAccum((100, 60), vote_window=3, occ_enable=False,
                           reveal_guard_s=1.2)
        accum.bg = np.full((60, 100), 80, np.float32)
        accum.bg_small = np.full((accum.bh, accum.bw), 80, np.float32)
        frame = np.full((60, 100), 80, np.uint8)
        frame[20:30, 20:50] = 210
        all_vis = np.ones((60, 100), bool)
        masked = all_vis.copy()
        masked[:, :40] = False

        before = accum.observe(frame, all_vis, 0)
        for t in (0.5, 1.0, 1.5, 2.0):
            hidden = accum.observe(frame, masked, t)
        self.assertAlmostEqual(hidden.held_ink_frac, before.held_ink_frac,
                               places=4)
        self.assertTrue(accum.ink_mask[20:30, 20:40].all())

        revealed = accum.observe(frame, all_vis, 2.5)
        self.assertAlmostEqual(revealed.held_ink_frac, before.held_ink_frac,
                               places=4)
        self.assertEqual(revealed.transition_status, "visibility_guard")
        self.assertTrue(revealed.suppress_start)

        erased = frame.copy()
        erased[20:30, 20:50] = 80
        for t in (3.0, 3.5, 4.0, 4.5):
            after = accum.observe(erased, all_vis, t)
        self.assertLess(after.held_ink_frac, before.held_ink_frac * 0.1)

    def test_visibility_loss_cannot_be_counted_as_wipe(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2)

        def feed(t, add, rm, ink, vis=0.98, guard=False):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=vis, occ_frac=0,
                                  conf=1, suppress_start=guard,
                                  transition_status=("visibility_guard"
                                                     if guard else "stable")))

        feed(0, 0.01, 0, 0.10)
        feed(0.5, 0.01, 0, 0.12)
        feed(1.0, 0, 0, 0.12)
        self.assertFalse(any(e.name == "erase" for e in
                             feed(1.5, 0, 0.03, 0.08, 0.89, True)))
        self.assertFalse(any(e.name == "erase" for e in
                             feed(2.0, 0, 0.02, 0.08, 0.89, True)))
        self.assertFalse(any(e.name == "erase" for e in
                             feed(3.0, 0, 0, 0.08, 0.89)))

    def test_affine_reacquisition_recovers_board_translation(self):
        rng = np.random.default_rng(9)
        before = np.zeros((120, 480), np.uint8)
        for _ in range(90):
            x, y = int(rng.integers(10, 470)), int(rng.integers(8, 112))
            cv2.circle(before, (x, y), int(rng.integers(1, 4)),
                       int(rng.integers(120, 256)), -1)
        cv2.putText(before, "board motion test", (25, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
        expected = np.float32([[1, 0, 5], [0, 1, 3]])
        after = cv2.warpAffine(before, expected, (480, 120))
        visible = np.ones(before.shape, dtype=bool)

        affine = BoardAccum._estimate_transition(before, after, visible, visible)

        self.assertIsNotNone(affine)
        np.testing.assert_allclose(affine, expected, atol=0.6)

    def test_unmatched_relocation_is_not_accepted_as_alignment(self):
        before = np.zeros((120, 480), np.uint8)
        after = np.zeros_like(before)
        cv2.putText(before, "old page", (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, 255, 3)
        cv2.putText(after, "new page", (220, 90), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, 200, 2)
        visible = np.ones(before.shape, dtype=bool)

        self.assertIsNone(BoardAccum._estimate_transition(
            before, after, visible, visible))

    def test_start_is_suppressed_during_reacquire_guard(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2)

        def feed(t, suppress):
            return state.feed(Obs(t=t, add_rate=0.01, rm_rate=0,
                                  ink_frac=0.05, vis_frac=1, occ_frac=0,
                                  conf=1, suppress_start=suppress))

        self.assertFalse(any(e.name == "start" for e in feed(0.0, True)))
        self.assertFalse(any(e.name == "start" for e in feed(0.5, True)))
        self.assertFalse(any(e.name == "start" for e in feed(1.0, False)))
        self.assertTrue(any(e.name == "start" for e in feed(1.5, False)))

    def test_small_persistent_occlusion_does_not_block_real_wipe(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           erase_occlusion_threshold=0.08,
                           wipe_min_rm=0.10, wipe_min_abs=0.02,
                           wipe_max_keep=0.90)

        def feed(t, add, rm, ink):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0.036,
                                  conf=1))

        feed(0.0, 0.01, 0, 0.05)
        self.assertTrue(any(e.name == "start" for e in
                            feed(0.5, 0.01, 0, 0.06)))
        feed(1.0, 0, 0, 0.20)
        events = feed(1.5, 0, 0.03, 0.17)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_rm_burst_survives_vote_window_gaps(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_rm=0.15, wipe_min_abs=0.02,
                           wipe_max_keep=0.85, wipe_window_s=5.0)

        def feed(t, add, rm, ink):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1))

        feed(0.0, 0.01, 0, 0.05)
        feed(0.5, 0.01, 0, 0.06)
        feed(1.0, 0, 0, 0.20)
        feed(1.5, 0, 0.015, 0.18)
        feed(2.0, 0, 0, 0.17)
        events = feed(2.5, 0, 0.015, 0.15)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_reacquire_guard_rebases_before_counting_real_wipe(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_rm=0.15, wipe_min_abs=0.02,
                           wipe_max_keep=0.85, wipe_window_s=5.0)

        def feed(t, add, rm, ink, suppress=False, status="stable"):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1, suppress_start=suppress,
                                  transition_status=status))

        feed(0.0, 0.01, 0, 0.05)
        feed(0.5, 0.01, 0, 0.06)
        feed(1.0, 0, 0, 0.20)
        feed(1.5, 0, 0.02, 0.15, suppress=True,
             status="aligned_guard")
        feed(2.0, 0, 0.02, 0.13, suppress=True)
        self.assertFalse(any(e.name == "erase" for e in
                             feed(2.5, 0, 0, 0.13)))
        events = []
        events += feed(3.0, 0, 0.012, 0.12)
        events += feed(3.5, 0, 0.012, 0.10)
        events += feed(4.0, 0, 0.008, 0.08)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_wipe_is_not_allowed_while_start_guard_is_active(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_rm=0.15, wipe_min_abs=0.02,
                           wipe_max_keep=0.85, wipe_window_s=5.0)

        def feed(t, add, rm, ink, suppress=False):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1, suppress_start=suppress))

        feed(0.0, 0.01, 0, 0.05)
        feed(0.5, 0.01, 0, 0.06)
        feed(1.0, 0, 0, 0.20)
        feed(1.5, 0, 0.012, 0.18, suppress=True)
        feed(2.0, 0, 0.012, 0.16, suppress=True)
        events = feed(2.5, 0, 0.025, 0.12, suppress=True)
        self.assertFalse(any(e.name == "erase" for e in events))

    def test_illumination_spike_cannot_skip_reacquire_rebase(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2)

        def feed(t, add, ink, *, suppress=False, status="stable", illum=0):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=0,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1, suppress_start=suppress,
                                  transition_status=status,
                                  illum_delta=illum))

        feed(0, 0.01, 0.05)
        feed(0.5, 0.01, 0.06)
        feed(1, 0, 0.27)
        feed(2, 0, 0.19, suppress=True, status="aligned_guard", illum=21)
        self.assertTrue(state.reacquire_guard_active)
        feed(3, 0, 0.28, suppress=True)
        feed(4, 0, 0.09, suppress=True)
        events = feed(5, 0, 0.088)
        self.assertFalse(any(e.name == "erase" for e in events))
        self.assertAlmostEqual(state.peak_page, 0.088)
        events = feed(5.5, 0, 0.077)
        self.assertFalse(any(e.name == "erase" for e in events))
        # 掩膜突然归零却没有对应的像素移除，不能凭低墨迹比例翻页。
        for t in (6, 6.5, 7):
            self.assertFalse(any(e.name == "erase" for e in
                                 feed(t, 0, 0.0)))


if __name__ == "__main__":
    unittest.main()

"""Regression checks for motion re-acquisition and erase event gating."""
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from accum import BoardAccum, Obs
from events import BoardState


class MotionReacquireTests(unittest.TestCase):
    def test_partial_wipe_is_confirmed_by_prompt_new_writing(self):
        state = BoardState(
            calib_obs=0, quiet=100.0, wipe_min_abs=0.03,
            erase_writing_min_window_rm=0.03,
            erase_writing_min_peak=0.006, wipe_min_peak=0.008,
            wipe_min_hits=3, wipe_min_span_s=0.75,
            wipe_confirm_s=0.75, erase_refractory=0.0,
            erase_max_window_rm=0.12,
            erase_min_rm_add_ratio=1.4, erase_max_rm_add_ratio=5.0,
            erase_partial_min_peak=0.006,
            erase_partial_min_cell_support=3)
        state.t_start = 0.0
        state.state = "WRITING"
        distributed = (0.0065 / 8,) * 8
        small_add = (0.002 / 8,) * 8
        for i in range(5):
            events = state.feed(Obs(
                t=i * 0.5, add_rate=0.002, rm_rate=0.0065,
                ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                conf=1.0, rm_cells=distributed, add_cells=small_add))
            self.assertFalse(any(e.name == "erase" for e in events))
        self.assertTrue(state.track[-1]["partial_wipe_candidate"])

        add_cells = (0.01,) + (0.0,) * 7
        events = state.feed(Obs(
            t=2.5, add_rate=0.01, rm_rate=0.0,
            ink_frac=0.11, vis_frac=1.0, occ_frac=0.0,
            conf=1.0, add_cells=add_cells))
        erase = next(e for e in events if e.name == "erase")
        self.assertEqual(erase.info["cause"], "partial_rm_then_add")
        self.assertEqual(erase.t, 0.0)
        self.assertGreaterEqual(erase.info["rm_window"], 0.03)

    def test_reacquire_wipe_requires_a_real_removal_peak(self):
        def run(rates):
            state = BoardState(
                calib_obs=0, wipe_min_abs=0.02, wipe_confirm_s=0.0,
                wipe_min_hits=3, wipe_min_span_s=0.75,
                erase_refractory=0.0, erase_max_window_rm=0.2,
                erase_reacquire_min_window_rm=0.105,
                erase_reacquire_min_peak=0.04,
                erase_reacquire_min_cell_support=7,
                erase_reacquire_max_rm_add_ratio=4.0,
                erase_reacquire_writing_max_rm_add_ratio=4.0)
            state.t_start = 0.0
            state.state = "COOLDOWN"
            events = []
            for i, rm in enumerate(rates):
                cells = (rm / 8,) * 8
                events.extend(state.feed(Obs(
                t=i * 0.5, add_rate=rm / 1.5, rm_rate=rm,
                    ink_frac=0.15, vis_frac=1.0, occ_frac=0.0,
                    conf=1.0, rm_cells=cells, suppress_erase=True)))
            return state, events

        distributed_drift, drift_events = run([0.03, 0.03, 0.03, 0.02])
        self.assertFalse(any(e.name == "erase" for e in drift_events))
        self.assertLess(distributed_drift.track[-1]["reacquire_rm_peak"], 0.04)

        broad_wipe, wipe_events = run([0.05, 0.04, 0.03])
        self.assertTrue(any(e.name == "erase" for e in wipe_events))
        erase = next(e for e in wipe_events if e.name == "erase")
        self.assertGreaterEqual(erase.info["rm_peak"], 0.04)

    def test_fast_reacquire_accepts_broad_moderate_rm_but_caps_spikes(self):
        def run(rates, *, rebind=False):
            state = BoardState(
                calib_obs=0, quiet=100.0, wipe_confirm_s=0.75,
                wipe_min_hits=3, wipe_min_span_s=0.75,
                erase_refractory=0.0,
                erase_reacquire_min_peak=0.023,
                erase_reacquire_max_peak=0.13,
                erase_reacquire_min_cell_support=7,
                erase_reacquire_max_cell_share=0.35,
                erase_reacquire_max_window_rm=0.20,
                erase_reacquire_rebind_max_window_rm=0.14,
                erase_reacquire_rebind_max_peak=0.06,
                erase_reacquire_fast_min_window_rm=0.055,
                erase_reacquire_fast_min_hits=2,
                erase_reacquire_fast_min_span_s=0.4,
                erase_reacquire_fast_min_ratio=0.5,
                erase_reacquire_fast_max_ratio=8.0,
                erase_rebind_add_spike=0.0225,
                erase_rebind_settle_s=3.0)
            state.t_start = 0.0
            state.state = "WRITING"
            events = []
            for i, rm in enumerate(rates):
                events.extend(state.feed(Obs(
                    t=i * 0.5, add_rate=rm / 1.5, rm_rate=rm,
                    ink_frac=0.15, vis_frac=1.0, occ_frac=0.0,
                    conf=1.0, rm_cells=(rm / 8,) * 8,
                    suppress_erase=True,
                    transition_status=("aligned_guard"
                                       if rebind and i == 0 else "stable"))))
            return state, events

        moderate, moderate_events = run([0.03, 0.03])
        self.assertTrue(any(e.name == "erase" for e in moderate_events))
        self.assertTrue(moderate.track[-1]["reacquire_fast_wipe"])

        spike, spike_events = run([0.09, 0.09], rebind=True)
        self.assertFalse(any(e.name == "erase" for e in spike_events))
        self.assertGreater(spike.track[-1]["reacquire_rm_window"], 0.14)

    def test_writing_state_requires_larger_rm_window_than_idle_page(self):
        def run(rm):
            state = BoardState(
                calib_obs=0, start_confirm_hits=100, wipe_min_abs=0.02,
                erase_writing_min_window_rm=0.05,
                erase_writing_min_peak=0.023, wipe_window_s=5.0,
                erase_writing_min_cell_support=2,
                wipe_confirm_s=0.0, wipe_min_hits=3,
                wipe_min_span_s=0.75, erase_refractory=0.0,
                erase_max_window_rm=0.2,
                erase_max_rm_add_ratio=1e9,
                erase_stable_max_cell_share=1.0)
            state.t_start = 0.0
            state.state = "WRITING"
            events = []
            for t in (0.5, 1.0, 1.5):
                events.extend(state.feed(Obs(
                    t=t, add_rate=0.0, rm_rate=rm, ink_frac=0.1,
                    vis_frac=1.0, occ_frac=0.0, conf=1.0,
                    rm_cells=(rm / 2, rm / 2) + (0.0,) * 6)))
            return state, events

        weak, weak_events = run(0.012)
        self.assertFalse(any(e.name == "erase" for e in weak_events))
        self.assertLess(weak.track[-1]["rm_window"], 0.05)
        strong, strong_events = run(0.03)
        self.assertTrue(any(e.name == "erase" for e in strong_events))
        self.assertGreaterEqual(strong.track[-1]["rm_window"], 0.05)

    def test_writing_erase_needs_rm_spread_across_multiple_cells(self):
        def run(cells):
            state = BoardState(
                calib_obs=0, wipe_min_abs=0.02,
                erase_writing_min_window_rm=0.03,
                erase_writing_min_peak=0.006,
                erase_writing_min_cell_support=2,
                erase_writing_cell_min_rm=0.004,
                wipe_confirm_s=0.0, wipe_min_hits=3,
                wipe_min_span_s=0.75, erase_refractory=0.0,
                erase_max_window_rm=0.2,
                erase_max_rm_add_ratio=1e9,
                erase_stable_max_cell_share=1.0)
            state.t_start = 0.0
            state.state = "WRITING"
            events = []
            for t in (0.5, 1.0, 1.5):
                events.extend(state.feed(Obs(
                    t=t, add_rate=0.0, rm_rate=0.03, ink_frac=0.2,
                    vis_frac=1.0, occ_frac=0.0, conf=1.0,
                    rm_cells=cells)))
            return state, events

        local, local_events = run((0.03,) + (0.0,) * 7)
        self.assertFalse(any(e.name == "erase" for e in local_events))
        self.assertEqual(local.track[-1]["rm_cell_support"], 1)
        spread, spread_events = run((0.015, 0.015) + (0.0,) * 6)
        self.assertTrue(any(e.name == "erase" for e in spread_events))
        self.assertGreaterEqual(spread.track[-1]["rm_cell_support"], 2)

    def test_stable_wipe_rejects_removal_concentrated_in_one_cell(self):
        def run(cells):
            state = BoardState(
                calib_obs=0, wipe_min_abs=0.02, wipe_confirm_s=0.0,
                wipe_min_hits=3, wipe_min_span_s=0.75,
                erase_refractory=0.0, erase_max_window_rm=0.2,
                erase_max_rm_add_ratio=1e12,
                erase_stable_max_cell_share=0.4)
            state.t_start = 0.0
            state.state = "COOLDOWN"
            events = []
            for t in (0.5, 1.0, 1.5):
                events.extend(state.feed(Obs(
                    t=t, add_rate=0.0, rm_rate=0.03, ink_frac=0.2,
                    vis_frac=1.0, occ_frac=0.0, conf=1.0,
                    rm_cells=cells)))
            return state, events

        local, local_events = run((0.03,) + (0.0,) * 7)
        self.assertFalse(any(e.name == "erase" for e in local_events))
        broad, broad_events = run((0.0075,) * 4 + (0.0,) * 4)
        self.assertTrue(any(e.name == "erase" for e in broad_events))
        self.assertLessEqual(broad.track[-1]["rm_cell_share"], 0.4)

    def test_reacquire_rm_add_ratio_is_stricter_while_writing(self):
        state = BoardState(
            calib_obs=0, add_hi=1.0, wipe_confirm_s=0.0,
            erase_refractory=0.0, erase_max_window_rm=0.2,
            erase_reacquire_min_window_rm=0.05,
            erase_reacquire_min_peak=0.04,
            erase_reacquire_min_cell_support=4,
            erase_reacquire_writing_max_rm_add_ratio=1.6,
            erase_reacquire_fast_min_window_rm=0.2)
        state.t_start = 0.0
        state.state = "WRITING"
        events = []
        for t, rm in ((0.5, 0.06), (1.0, 0.06), (1.5, 0.06)):
            events.extend(state.feed(Obs(
                t=t, add_rate=0.02, rm_rate=rm, ink_frac=0.2,
                vis_frac=1.0, occ_frac=0.0, conf=1.0,
                rm_cells=(rm / 8,) * 8, suppress_erase=True)))
        self.assertFalse(any(e.name == "erase" for e in events))
        self.assertGreater(state.track[-1]["reacquire_rm_add_ratio"], 1.6)

    def test_confirmed_wipe_keeps_onset_across_short_reacquisition(self):
        state = BoardState(calib_obs=0, quiet=100.0,
                           start_confirm_hits=1, wipe_min_abs=0.03,
                           wipe_window_s=5.0, wipe_confirm_s=0.75,
                           wipe_min_hits=3, wipe_min_span_s=0.75,
                           erase_refractory=0.0,
                           erase_max_rm_add_ratio=1e9,
                           erase_max_window_rm=0.2)

        def feed(t, add=0.0, rm=0.0, edge=False, transition="stable"):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                                  conf=1.0, edge_motion=edge,
                                  transition_status=transition))

        feed(0.0, add=0.01)
        feed(0.5, edge=True)
        feed(1.0, edge=True)
        feed(1.5)
        feed(2.0, rm=0.04)
        feed(2.5, rm=0.04)
        # A brief reacquisition interrupts the current rm window but should
        # retain its onset as a timestamp hint, not trigger an early wipe.
        feed(3.0, transition="aligned_guard")
        for t in (3.5, 4.0, 4.5):
            events = feed(t, rm=0.02)
            self.assertFalse(any(e.name == "erase" for e in events))
        events = feed(5.5, rm=0.02)
        erase = next(e for e in events if e.name == "erase")
        self.assertEqual(erase.t, 1.5)
        self.assertEqual(erase.info["confirmed_at"], 5.5)

    def test_spatial_activity_vectors_are_preserved_in_each_track_sample(self):
        state = BoardState(calib_obs=0)
        rm_cells = tuple(i / 1000 for i in range(8))
        add_cells = tuple((7 - i) / 1000 for i in range(8))
        state.feed(Obs(t=0.5, add_rate=0.01, rm_rate=0.02,
                       ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                       conf=1.0, rm_cells=rm_cells, add_cells=add_cells))
        self.assertEqual(state.track[-1]["rm_cells"], list(rm_cells))
        self.assertEqual(state.track[-1]["add_cells"], list(add_cells))

    def test_rebind_add_spike_temporarily_blocks_false_erase_then_reopens(self):
        state = BoardState(calib_obs=0, quiet=100.0, start_confirm_hits=2,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           wipe_confirm_s=0.75, erase_refractory=0.0,
                           erase_rebind_add_spike=0.0225,
                           erase_rebind_settle_s=10.0,
                           erase_max_rm_add_ratio=1e9,
                           erase_max_window_rm=0.2)

        def feed(t, add=0.0, rm=0.0, transition="stable"):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1, occ_frac=0,
                                  conf=1, transition_status=transition))

        feed(0.0, add=0.01)
        feed(0.5, add=0.01)
        feed(1.0)
        feed(1.5, transition="aligned_guard")
        feed(2.0, add=0.05)
        for t in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
            events = feed(t, rm=0.02)
            self.assertFalse(any(e.name == "erase" for e in events))
            self.assertTrue(state.track[-1]["erase_rebind_guard"])
        for t in (15.5, 16.0, 16.5):
            events = feed(t)
            self.assertFalse(any(e.name == "erase" for e in events))
            self.assertFalse(state.track[-1]["window_wipe"])
        events = []
        for t in (17.0, 17.5, 18.0, 18.5, 19.0):
            events += feed(t, rm=0.02)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_rebased_add_spike_does_not_start_alignment_rebind_guard(self):
        state = BoardState(calib_obs=0, erase_rebind_add_spike=0.0225,
                           erase_rebind_settle_s=10.0,
                           erase_max_rm_add_ratio=1e9)
        state.feed(Obs(t=5.0, add_rate=0.06, rm_rate=0.0,
                       ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                       conf=1.0, transition_status="rebased_guard"))
        self.assertFalse(state.track[-1]["erase_rebind_guard"])

    def test_strong_add_during_writing_clears_prior_erase_votes(self):
        state = BoardState(calib_obs=0, quiet=100.0, start_confirm_hits=1,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           wipe_confirm_s=0.0, erase_refractory=0.0)

        def feed(t, add=0.0, rm=0.0, add_cell=0):
            cells = [0.0] * 8
            cells[add_cell] = add
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                                  conf=1.0,
                                  rm_cells=((rm / 2, rm / 2) + (0.0,) * 6),
                                  add_cells=tuple(cells)))

        feed(0.0, add=0.01)
        feed(0.5, rm=0.02)
        feed(1.0, rm=0.02)
        self.assertGreaterEqual(len(state.rm_history), 2)
        feed(1.5, add=0.01, add_cell=1)
        self.assertEqual(list(state.rm_history), [(1.5, 0.0)])
        self.assertTrue(state.track[-1]["writing_add_reset"])
        events = []
        for t in (2.0, 2.5):
            events.extend(feed(t, rm=0.01))
        self.assertFalse(any(e.name == "erase" for e in events))

    def test_moderate_overlapping_add_does_not_cancel_confirmed_wipe_candidate(self):
        state = BoardState(calib_obs=0, quiet=100.0, start_confirm_hits=1,
                           wipe_min_abs=0.03, wipe_window_s=5.0,
                           wipe_confirm_s=0.75, erase_refractory=0.0,
                           erase_stable_max_cell_share=1.0,
                           erase_writing_min_cell_support=2)

        def feed(t, add=0.0, rm=0.0):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                                  conf=1.0,
                                  rm_cells=((rm / 2, rm / 2) + (0.0,) * 6),
                                  add_cells=((add,) + (0.0,) * 7)))

        feed(0.0, add=0.01)
        feed(0.5, add=0.003, rm=0.03)
        feed(1.0, add=0.003, rm=0.03)
        feed(1.5, add=0.003, rm=0.02)
        self.assertTrue(state.track[-1]["window_wipe"])
        feed(2.0, add=0.003)
        events = feed(2.5)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_high_removal_to_add_ratio_rejects_mixed_change_window(self):
        state = BoardState(calib_obs=0, start_confirm_hits=100,
                           wipe_min_abs=0.01, wipe_window_s=5.0,
                           wipe_confirm_s=0.0, wipe_min_hits=2,
                           wipe_min_span_s=0.5, erase_refractory=0.0,
                           erase_max_rm_add_ratio=2.0)
        state.t_start = 0.0
        state.state = "COOLDOWN"
        events = []
        for t in (0.5, 1.0, 1.5):
            events.extend(state.feed(Obs(
                t=t, add_rate=0.001, rm_rate=0.01, ink_frac=0.1,
                vis_frac=1.0, occ_frac=0.0, conf=1.0,
                rm_cells=(0.01,) + (0.0,) * 7,
                add_cells=(0.001,) + (0.0,) * 7)))
        self.assertFalse(any(e.name == "erase" for e in events))
        self.assertFalse(state.track[-1]["window_wipe"])
        self.assertGreater(state.track[-1]["rm_add_window_ratio"], 2.0)

    def test_low_removal_to_add_ratio_blocks_erase_confirmation(self):
        state = BoardState(calib_obs=0, start_confirm_hits=100,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           wipe_confirm_s=0.0, wipe_min_hits=2,
                           wipe_min_span_s=0.5, erase_refractory=0.0,
                           erase_min_rm_add_ratio=1.4,
                           erase_writing_min_rm_add_ratio=1.4,
                           erase_stable_max_cell_share=1.0)
        state.t_start = 0.0
        state.state = "COOLDOWN"
        events = []
        for t in (0.5, 1.0, 1.5):
            events.extend(state.feed(Obs(
                t=t, add_rate=0.01, rm_rate=0.01, ink_frac=0.1,
                vis_frac=1.0, occ_frac=0.0, conf=1.0,
                rm_cells=(0.01,) + (0.0,) * 7,
                add_cells=(0.01,) + (0.0,) * 7)))
        self.assertFalse(any(e.name == "erase" for e in events))
        self.assertTrue(state.track[-1]["window_wipe"])
        self.assertLess(state.track[-1]["rm_add_window_ratio"], 1.4)

    def test_rebind_guard_expires_before_later_real_wipe(self):
        state = BoardState(calib_obs=0, quiet=100.0,
                           start_confirm_hits=1, wipe_min_abs=0.03,
                           wipe_window_s=5.0, wipe_confirm_s=0.75,
                           wipe_min_hits=3, wipe_min_peak=0.008,
                           wipe_min_span_s=0.75, erase_refractory=0.0,
                           erase_min_rm_add_ratio=1.4,
                           erase_writing_min_rm_add_ratio=1.4,
                           erase_rebind_add_spike=0.0225,
                           erase_rebind_settle_s=3.0)

        def feed(t, add=0.0, rm=0.0, transition="stable"):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1.0, occ_frac=0.0,
                                  conf=1.0, transition_status=transition))

        feed(0.0, add=0.01)
        feed(0.5, add=0.01)
        feed(1.0, transition="aligned_guard")
        feed(1.5)
        feed(4.5, add=0.023)
        self.assertFalse(state.track[-1]["erase_rebind_guard"])
        feed(5.0, rm=0.022)
        feed(5.5, rm=0.022)
        feed(6.0, rm=0.022)
        events = feed(6.8)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_extreme_removal_window_is_rejected_as_registration_jump(self):
        state = BoardState(calib_obs=0, start_confirm_hits=100,
                           wipe_min_abs=0.01, wipe_window_s=5.0,
                           wipe_confirm_s=0.0, wipe_min_hits=2,
                           wipe_min_span_s=0.5, erase_refractory=0.0,
                           erase_max_window_rm=0.05)
        state.t_start = 0.0
        state.state = "COOLDOWN"
        events = []
        for t in (0.5, 1.0, 1.5):
            events.extend(state.feed(Obs(
                t=t, add_rate=0.0, rm_rate=0.03, ink_frac=0.1,
                vis_frac=1.0, occ_frac=0.0, conf=1.0)))
        self.assertFalse(any(e.name == "erase" for e in events))
        self.assertFalse(state.track[-1]["window_wipe"])
        self.assertGreater(state.track[-1]["rm_window"], 0.05)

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
        # 只防假开页，不再清空擦除证据（逐帧人形掩码下老师走动就会触发）
        self.assertEqual(revealed.transition_status, "stable")
        self.assertTrue(revealed.suppress_start)
        self.assertFalse(revealed.suppress_erase)

        erased = frame.copy()
        erased[20:30, 20:50] = 80
        for t in (3.0, 3.5, 4.0, 4.5):
            after = accum.observe(erased, all_vis, t)
        self.assertLess(after.held_ink_frac, before.held_ink_frac * 0.1)

    def test_ink_erased_while_hidden_counts_as_removed_on_reveal(self):
        accum = BoardAccum((100, 60), vote_window=3, occ_enable=False)
        accum.bg = np.full((60, 100), 80, np.float32)
        accum.bg_small = np.full((accum.bh, accum.bw), 80, np.float32)
        frame = np.full((60, 100), 80, np.uint8)
        frame[20:30, 20:50] = 210
        all_vis = np.ones((60, 100), bool)
        masked = all_vis.copy()
        masked[:, :60] = False                       # 人挡住整段字
        for t in (0.0, 0.5, 1.0):
            accum.observe(frame, all_vis, t)
        erased = np.full_like(frame, 80)
        for t in (1.5, 2.0, 2.5):                     # 挡着的时候擦掉
            accum.observe(erased, masked, t)
        rms = [accum.observe(erased, all_vis, t).rm_rate for t in (3.0, 3.5, 4.0, 4.5)]
        # 300 px 的字，重新可见后以「移除」计入（只计一次）
        self.assertGreater(sum(rms) * 100 * 60, 250)
        self.assertLess(sum(rms) * 100 * 60, 350)

    def test_erase_then_rewrite_is_measured_by_erased_fraction(self):
        # 边擦边写：擦掉左半段、马上在右边写同样多的字 —— held 墨迹几乎不变，
        # 「已成形墨迹被擦掉的比例」应 ≈ 一半，并给出开始擦的时刻
        accum = BoardAccum((100, 60), vote_window=3, occ_enable=False)
        accum.bg = np.full((60, 100), 80, np.float32)
        accum.bg_small = np.full((accum.bh, accum.bw), 80, np.float32)
        vis = np.ones((60, 100), bool)
        page = np.full((60, 100), 80, np.uint8)
        page[20:30, 20:60] = 210
        for k in range(30):
            obs = accum.observe(page, vis, 0.5 * k)
        self.assertEqual(obs.erased_frac, 0.0)
        rewritten = np.full((60, 100), 80, np.uint8)
        rewritten[20:30, 40:60] = 210                 # 右半段留着
        rewritten[40:50, 30:50] = 210                 # 新写的一样多
        for k in range(30, 40):
            obs = accum.observe(rewritten, vis, 0.5 * k)
        self.assertAlmostEqual(obs.held_ink_frac, 400 / 6000, delta=0.01)
        self.assertGreater(obs.erased_frac, 0.4)
        self.assertLess(obs.erased_frac, 0.6)
        self.assertGreaterEqual(obs.erased_t0, 15.0)
        self.assertLess(obs.erased_t0, 17.0)
        # 窗口过了就不再算
        for k in range(40, 300):
            obs = accum.observe(rewritten, vis, 0.5 * k)
        self.assertEqual(obs.erased_frac, 0.0)

    def test_shadow_over_ink_is_not_counted_as_erased(self):
        # 人边写边挡：掩码外的阴影让一半字暂时测不出来，过一会儿字原样回来
        accum = BoardAccum((100, 60), vote_window=3, occ_enable=False)
        accum.bg = np.full((60, 100), 80, np.float32)
        accum.bg_small = np.full((accum.bh, accum.bw), 80, np.float32)
        vis = np.ones((60, 100), bool)
        page = np.full((60, 100), 80, np.uint8)
        page[20:30, 20:60] = 210
        for k in range(30):
            accum.observe(page, vis, 0.5 * k)
        shadow = page.copy()
        shadow[20:30, 20:40] = 80
        for k in range(30, 32):                       # 一两帧空白：不算擦
            obs = accum.observe(shadow, vis, 0.5 * k)
        self.assertEqual(obs.erased_frac, 0.0)
        for k in range(32, 50):                       # 挡得久：先记成擦了
            obs = accum.observe(shadow, vis, 0.5 * k)
        self.assertGreater(obs.erased_frac, 0.3)
        for k in range(50, 60):                       # 人走开，字原样在 → 撤销
            obs = accum.observe(page, vis, 0.5 * k)
        self.assertEqual(obs.erased_frac, 0.0)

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
                           wipe_min_abs=0.02)

        def feed(t, add, rm, ink):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0.036,
                                  conf=1))

        feed(0.0, 0.01, 0, 0.05)
        self.assertTrue(any(e.name == "start" for e in
                            feed(0.5, 0.01, 0, 0.06)))
        feed(1.0, 0, 0, 0.20)
        events = feed(1.5, 0, 0.03, 0.17)
        events += feed(2.0, 0, 0.03, 0.16)
        events += feed(2.5, 0, 0.03, 0.15)
        events += feed(3.0, 0, 0, 0.14)
        events += feed(3.5, 0, 0, 0.14)
        events += feed(4.0, 0, 0, 0.14)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_rm_burst_survives_vote_window_gaps(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           wipe_confirm_s=0.75, wipe_min_hits=3,
                           wipe_min_peak=0.008, erase_refractory=0.0,
                           erase_writing_min_rm_add_ratio=1.4)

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
        events += feed(3.0, 0, 0, 0.14)
        events += feed(3.5, 0, 0.015, 0.13)
        events += feed(4.0, 0, 0, 0.12)
        events += feed(4.5, 0, 0, 0.12)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_reacquire_guard_rebases_before_counting_real_wipe(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           erase_writing_min_rm_add_ratio=1.4)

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
        events += feed(4.5, 0, 0, 0.07)
        events += feed(5.0, 0, 0, 0.06)
        events += feed(5.5, 0, 0, 0.05)
        # 整板空白先挂起 5 秒：滑板/遮挡造成的空白会在这期间恢复，
        # 真擦板才在保护期结束后落账。
        for k in range(6, 12):
            events += feed(float(k), 0, 0, 0.05)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_start_guard_does_not_hide_stable_wipe_evidence(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_abs=0.02, wipe_window_s=5.0,
                           erase_refractory=0.0,
                           erase_writing_min_rm_add_ratio=1.4)

        def feed(t, add, rm, ink, suppress=False):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1, suppress_start=suppress))

        feed(0.0, 0.01, 0, 0.05)
        feed(0.5, 0.01, 0, 0.06)
        feed(1.0, 0, 0, 0.20)
        feed(1.5, 0, 0.020, 0.18, suppress=True)
        feed(2.0, 0, 0.020, 0.16, suppress=True)
        feed(2.5, 0, 0.010, 0.14, suppress=True)
        events = feed(3.5, 0, 0.0, 0.12, suppress=True)
        events += feed(4.0, 0, 0.0, 0.12, suppress=True)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_rm_hits_need_temporal_spread_to_start_window_wipe(self):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           wipe_min_abs=0.03, wipe_window_s=5.0,
                           wipe_confirm_s=0.0, erase_refractory=0.0,
                           erase_writing_min_rm_add_ratio=1.4)

        def feed(t, add=0.0, rm=0.0, ink=0.1):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=ink, vis_frac=1, occ_frac=0,
                                  conf=1))

        feed(0.0, add=0.01)
        feed(0.5, add=0.01)
        feed(1.0)
        feed(1.5, rm=0.020)
        feed(1.74, rm=0.0)
        events = feed(1.98, rm=0.014)
        self.assertFalse(any(e.name == "erase" for e in events))
        events = feed(2.26, rm=0.006)
        self.assertTrue(any(e.name == "erase" for e in events))

    def test_weak_or_sparse_rm_noise_is_rejected_but_target_pattern_passes(self):
        def make_state():
            return BoardState(calib_obs=0, start_confirm_hits=2,
                              wipe_min_abs=0.03, wipe_window_s=5.0,
                              wipe_confirm_s=0.75, wipe_min_hits=3,
                              wipe_min_peak=0.008, wipe_min_span_s=0.75,
                              erase_refractory=0.0,
                              erase_writing_min_rm_add_ratio=1.4)

        def feed(state, t, add=0.0, rm=0.0):
            return state.feed(Obs(t=t, add_rate=add, rm_rate=rm,
                                  ink_frac=0.1, vis_frac=1, occ_frac=0,
                                  conf=1))

        weak = make_state()
        feed(weak, 0.0, add=0.01)
        feed(weak, 0.5, add=0.01)
        feed(weak, 1.0)
        for t, rm in ((1.5, 0.0054), (2.5, 0.0072), (3.0, 0.0050),
                      (3.3, 0.0040), (3.6, 0.0040), (3.9, 0.0045)):
            events = feed(weak, t, rm=rm)
            self.assertFalse(any(e.name == "erase" for e in events))
        self.assertFalse(weak.track[-1]["window_wipe"])

        sparse = make_state()
        feed(sparse, 0.0, add=0.01)
        feed(sparse, 0.5, add=0.01)
        feed(sparse, 1.0)
        for t, rm in ((1.5, 0.0076), (2.5, 0.0252), (2.8, 0.004),
                      (3.1, 0.004), (3.4, 0.004)):
            events = feed(sparse, t, rm=rm)
            self.assertFalse(any(e.name == "erase" for e in events))
        self.assertFalse(sparse.track[-1]["window_wipe"])

        target = make_state()
        feed(target, 0.0, add=0.01)
        feed(target, 0.5, add=0.01)
        feed(target, 1.0)
        feed(target, 1.5, rm=0.014)
        feed(target, 2.0, rm=0.0085)
        feed(target, 2.5, rm=0.003)
        feed(target, 3.42, rm=0.0062)
        feed(target, 3.9, rm=0.001)
        events = feed(target, 4.2, rm=0.0)
        self.assertTrue(any(e.name == "erase" for e in events))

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
        self.assertFalse(state.reacquire_guard_active)
        self.assertFalse(state.erase_candidate_since is not None)
        events = feed(5.5, 0, 0.077)
        self.assertFalse(any(e.name == "erase" for e in events))
        # 掩膜突然归零却没有对应的像素移除，不能凭低墨迹比例翻页。
        for t in (6, 6.5, 7):
            self.assertFalse(any(e.name == "erase" for e in
                                 feed(t, 0, 0.0)))


class SlowWipeTests(unittest.TestCase):
    @staticmethod
    def _hist(points, dt=0.5):
        return [(i * dt, v) for i, v in enumerate(points)]

    def test_gradual_erase_fires_and_is_backdated(self):
        from events import slow_wipe
        # 写满 0.15 → 35 s 内一点点擦到 0.05，之后停在低位
        pts = [0.15] * 60 + [0.15 - 0.10 * k / 70 for k in range(70)] + [0.05] * 14
        h = self._hist(pts)
        t0 = slow_wipe(h, h[-1][0])
        self.assertIsNotNone(t0)
        self.assertAlmostEqual(t0, 30.0, delta=4.0)      # 下降开始在 30 s

    def test_small_or_short_dips_do_not_fire(self):
        from events import slow_wipe
        small = self._hist([0.15] * 60 + [0.12] * 20)                  # 只降 20%
        self.assertIsNone(slow_wipe(small, small[-1][0]))
        brief = self._hist([0.15] * 60 + [0.05] * 6)                   # 低位只 3 s
        self.assertIsNone(slow_wipe(brief, brief[-1][0]))
        spike = self._hist([0.05] * 30 + [0.20] + [0.05] * 30)         # 单帧尖峰不算峰
        self.assertIsNone(slow_wipe(spike, spike[-1][0]))
        sparse = self._hist([0.04] * 60 + [0.015] * 20)                # 绝对量太小
        self.assertIsNone(slow_wipe(sparse, sparse[-1][0]))


class ErasedWipeTests(unittest.TestCase):
    def _run(self, enable, frac, hold_obs):
        state = BoardState(calib_obs=0, start_confirm_hits=2,
                           erased_wipe_enable=enable)
        evs = []

        def feed(t, add, ink, ef=0.0, ea=0.0, t0=None):
            evs.extend(state.feed(Obs(t=t, add_rate=add, rm_rate=0.0, ink_frac=ink,
                                      vis_frac=0.98, occ_frac=0, conf=1,
                                      held_ink_frac=ink, erased_frac=ef,
                                      erased_abs=ea, erased_t0=t0)))
        for k in range(20):                       # 写字：开页
            feed(0.5 * k, 0.01, 0.02 + 0.004 * k)
        for k in range(20, 60):                   # 写完，静止
            feed(0.5 * k, 0.0, 0.10)
        # 边擦边写：净墨迹量不变，但一半已成形的字被擦了（擦除开始于 30 s）
        for k in range(60, 60 + hold_obs):
            feed(0.5 * k, 0.0, 0.10, frac, 0.05, 30.0)
        return [e for e in evs if e.name == "erase"]

    def test_fires_backdated_when_enabled(self):
        er = self._run(True, 0.6, 24)
        self.assertEqual(len(er), 1)
        self.assertEqual(er[0].info["cause"], "erased_frac")
        self.assertAlmostEqual(er[0].t, 30.0)

    def test_needs_flag_fraction_and_hold(self):
        self.assertEqual(self._run(False, 0.6, 24), [])
        self.assertEqual(self._run(True, 0.3, 24), [])     # 比例不够
        self.assertEqual(self._run(True, 0.6, 16), [])     # 只持续 7.5 s


if __name__ == "__main__":
    unittest.main()

"""图片视觉时钟（figure_clock.py）与 figures.py 集成单元测试。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REFINE_DIR = Path(__file__).resolve().parent.parent
if str(REFINE_DIR) not in sys.path:
    sys.path.insert(0, str(REFINE_DIR))

from figure_clock import INK_STRONG, OCC_ON, ScanClockCache  # noqa: E402
import figures as F  # noqa: E402


def _make_cache(n=600, gh=135, gw=240, *, dt=1.0):
    t = np.arange(n, dtype=np.float64) * dt
    ink = np.zeros((n, gh, gw), dtype=np.uint8)
    dark = np.zeros((n, gh, gw), dtype=np.uint8)
    occ = np.zeros((n, gh, gw), dtype=np.uint8)
    gray = np.full((n, gh, gw), 60, dtype=np.uint8)
    cal = {"size": [1920, 1080], "rois": [[0, 0, 1920, 1080]]}
    return ScanClockCache(t=t, ink=ink, dark=dark, occ=occ, gray=gray, cal=cal)


class FigureClockTest(unittest.TestCase):
    def test_mode_specific_load_matches_full_scan(self):
        base = _make_cache(30, 50, 50)
        base.ink[12:, 10:30, 20:40] = INK_STRONG
        base.dark[20:, 10:30, 20:40] = INK_STRONG
        base.gray[20:, 10:30, 20:40] = 210
        with tempfile.TemporaryDirectory() as td:
            np.savez(Path(td) / "scan.npz", cal=json.dumps(base.cal), t=base.t, ink=base.ink,
                     dark=base.dark, occ=base.occ, gray=base.gray)
            full = ScanClockCache.from_workdir(td)
            for mode, unused in (("ppt", ("ink", "occ")), ("classroom", ("dark", "gray"))):
                part = ScanClockCache.from_workdir(td, mode=mode)
                for key in unused:
                    self.assertIsNone(getattr(part, key))
                args = dict(board_image="board.png", board_rect=[0, 0, 960, 540],
                            bbox_native=[160, 80, 320, 240], time_spans=[[0, 29]],
                            t_picked=28, board_mode=mode)
                self.assertEqual(part.locate(**args), full.locate(**args))

    def test_1_blank_board_then_draw_at_320s(self):
        cache = _make_cache(600)
        # 区域对应 grid [20:40, 10:30]（rect=[0,0,960,540], bbox_native=[160,80,320,240]）
        cache.ink[320:, 10:30, 20:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 599.0]],
            t_picked=599.0,
            board_mode="classroom",
        )
        self.assertEqual(res.source, "visual_draw")
        self.assertIsNotNone(res.t_draw)
        self.assertAlmostEqual(res.t_draw, 320.0, delta=3.0)
        self.assertGreaterEqual(res.confidence, 0.70)

    def test_2_preexisting_text_in_box_does_not_return_zero(self):
        cache = _make_cache(600)
        # 左半边从 0s 就已有旧文字，右半边图在 320s 才画出来
        cache.ink[:, 10:30, 20:28] = INK_STRONG
        cache.ink[320:, 10:30, 28:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 599.0]],
            t_picked=599.0,
            board_mode="classroom",
        )
        self.assertEqual(res.source, "visual_draw")
        self.assertIsNotNone(res.t_draw)
        self.assertAlmostEqual(res.t_draw, 320.0, delta=3.0)

    def test_3_already_present_degenerate_rmax_eq_r0_low_confidence(self):
        cache = _make_cache(200)
        # 从头到尾完全不变（r_max == r_0）
        cache.ink[:, 10:30, 20:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 199.0]],
            t_picked=199.0,
            board_mode="classroom",
        )
        self.assertLessEqual(res.confidence, 0.40)
        self.assertIn("already_present", res.detail)

    def test_4_occlusion_during_drawing_recorded_as_missing_with_range(self):
        cache = _make_cache(400)
        # 315..335s 老师身体完全遮挡该区域；离开后 335s 看到图已画好
        cache.occ[315:335, 10:30, 20:40] = OCC_ON
        cache.ink[320:, 10:30, 20:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 399.0]],
            t_picked=399.0,
            board_mode="classroom",
        )
        self.assertEqual(res.source, "visual_draw")
        self.assertIsNotNone(res.t_range)
        self.assertLessEqual(res.t_range[0], 315.0)
        self.assertGreaterEqual(res.t_range[1], 335.0)
        # 存在 20s 遮挡间隔，置信度应下降（不再虚报 0.9+）
        self.assertLess(res.confidence, 0.70)

    def test_5_erase_and_redraw_picks_last_rising_edge(self):
        cache = _make_cache(500)
        # 100..200s 画过一次，200..350s 擦掉，350s 重画并保留到结尾
        cache.ink[100:200, 10:30, 20:40] = INK_STRONG
        cache.ink[350:, 10:30, 20:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 499.0]],
            t_picked=499.0,
            board_mode="classroom",
        )
        self.assertEqual(res.source, "visual_draw")
        self.assertAlmostEqual(res.t_draw, 350.0, delta=3.0)

    def test_6_two_figures_on_same_board_get_distinct_times(self):
        cache = _make_cache(500)
        cache.ink[120:, 10:30, 20:40] = INK_STRONG    # 图 1：120s
        cache.ink[340:, 10:30, 100:120] = INK_STRONG  # 图 2：340s
        r1 = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 499.0]],
            t_picked=499.0,
            board_mode="classroom",
        )
        r2 = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[800, 80, 960, 240],
            time_spans=[[0.0, 499.0]],
            t_picked=499.0,
            board_mode="classroom",
        )
        self.assertAlmostEqual(r1.t_draw, 120.0, delta=3.0)
        self.assertAlmostEqual(r2.t_draw, 340.0, delta=3.0)

    def test_7_ppt_two_slides_similar_ink_detects_exact_transition(self):
        cache = _make_cache(200)
        # 0..79s 是上一页 PPT（同样有很多 dark 墨迹但位置与灰度不同）；80..199s 切到目标 PPT 页
        cache.gray[:80, 20:50, 20:60] = 230
        cache.dark[:80, 22:32, 22:55] = INK_STRONG
        cache.gray[80:, 20:50, 20:60] = 190
        cache.dark[80:, 36:46, 22:55] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s01.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 160, 480, 400],
            time_spans=[[0.0, 199.0]],
            t_picked=150.0,
            board_mode="ppt",
        )
        self.assertEqual(res.source, "ppt_transition")
        self.assertAlmostEqual(res.t_draw, 80.0, delta=2.0)

    def test_8_discontinuous_time_spans_ignores_middle_gap(self):
        cache = _make_cache(450)
        # 合并板书两段 [0, 99] 与 [300, 420]；中间 150..250s 无关画面有墨迹不应被扫描到
        cache.ink[150:250, 10:30, 20:40] = INK_STRONG
        cache.ink[340:421, 10:30, 20:40] = INK_STRONG
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[160, 80, 320, 240],
            time_spans=[[0.0, 99.0], [300.0, 420.0]],
            t_picked=410.0,
            board_mode="classroom",
        )
        self.assertEqual(res.source, "visual_draw")
        self.assertAlmostEqual(res.t_draw, 340.0, delta=3.0)

    def test_9_tiny_grid_box_and_missing_scan_npz_degrade_safely(self):
        cache = _make_cache(100)
        res = cache.locate(
            board_image="boards/b00e00_s00.png",
            board_rect=[0, 0, 960, 540],
            bbox_native=[10, 10, 14, 14],  # < 4 格
            time_spans=[[0.0, 99.0]],
            board_mode="classroom",
        )
        self.assertEqual(res.source, "none")
        self.assertIsNone(res.t_draw)

        with tempfile.TemporaryDirectory() as td:
            self.assertIsNone(ScanClockCache.from_workdir(td))

    def test_10_low_conf_asr_does_not_override_reliable_visual_t_draw(self):
        cache = _make_cache(400)
        cache.ink[260:, 10:30, 20:40] = INK_STRONG
        board = SimpleNamespace(
            image="boards/b00e00_s00.png",
            rect=[0, 0, 960, 540],
            t_start=0.0,
            t_done=399.0,
            t_picked=399.0,
            time_spans=[[0.0, 399.0]],
            mode="classroom",
        )
        # 只有毫不相干的 ASR（低置信），不能把 260s 的视觉定位覆盖成 5s 的 cand[0]
        units = [
            SimpleNamespace(id="u0", start=5.0, end=15.0, text="今天天气不错大家早点交作业"),
            SimpleNamespace(id="u1", start=265.0, end=280.0, text="这里我们看下一步推导"),
        ]
        bundle = SimpleNamespace(boards=[board], asr_units=units)
        pic = {
            "id": 1,
            "image": "pictures/fig_0001.png",
            "source_image": "boards/b00e00_s00.png",
            "bbox_native": [160, 80, 320, 240],
            "board_mode": "classroom",
            "caption": "凸函数割线斜率示意图",
        }
        tm = F._load_text_match()
        asr_idx = tm.ASRWindowIndex([{"start": u.start, "end": u.end, "text": u.text} for u in units])
        blk = F._figure_block(pic, bundle, [], scan_cache=cache, asr_index=asr_idx)
        self.assertAlmostEqual(blk["t_draw"], 260.0, delta=3.0)
        self.assertIsNone(blk["t_explain"])
        self.assertAlmostEqual(blk["t"], 260.0, delta=3.0)
        self.assertEqual(blk["t_source"], "visual_draw")


if __name__ == "__main__":
    unittest.main()

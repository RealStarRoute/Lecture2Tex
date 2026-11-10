import unittest

import numpy as np

from cell_composite import pages_for, plan_frames
from cell_segment import Params, observations, segment

R, C = 10, 40


def timeline(T):
    return (np.arange(T, dtype=float), np.zeros((T, R, C), np.float32),
            np.ones((T, R, C), np.float32), np.ones(T, np.int8), np.full(T, 400.0))


def run(t, ink, vis, src, cy, p=None):
    p = p or Params()
    oi, ob, _, _ = observations(ink, vis, src, cy, p)
    return segment(t, oi, ob, p)[0]


class SegmentTests(unittest.TestCase):
    def test_full_wipe_is_found(self):
        t, ink, vis, src, cy = timeline(400)
        ink[20:200, :6] = 0.2                     # 写满上 6 行
        evs = run(t, ink, vis, src, cy)
        self.assertEqual(len(evs), 1)
        self.assertAlmostEqual(evs[0]["t"], 200, delta=3)

    def test_teacher_standing_in_front_is_not_a_wipe(self):
        t, ink, vis, src, cy = timeline(400)
        ink[20:, :6] = 0.2
        ink[150:260, :, :25] = 0.0                # 挡住的格子里看不到字……
        vis[150:260, :, :25] = 0.1                # ……但它们被标成看不见
        self.assertEqual(run(t, ink, vis, src, cy), [])

    def test_erase_while_writing_elsewhere_is_found(self):
        # 擦掉上半、同时在下半写：总墨迹量不变（累积器的「净墨迹量」规则就漏在这里）
        t, ink, vis, src, cy = timeline(400)
        ink[20:200, :5] = 0.2
        ink[200:, 5:] = 0.2
        self.assertEqual(len(run(t, ink, vis, src, cy)), 1)

    def test_small_correction_is_not_a_wipe(self):
        t, ink, vis, src, cy = timeline(400)
        ink[20:, :6] = 0.2
        ink[200:, 0, :8] = 0.0                    # 擦掉 8 格改一处
        self.assertEqual(run(t, ink, vis, src, cy), [])

    def test_sliding_board_is_not_observed(self):
        t, ink, vis, src, cy = timeline(400)
        ink[20:, :6] = 0.2
        ink[200:230] = 0.0                        # 推拉板换位时画布里是别的东西
        cy[200:230] = 400 + 10 * np.arange(30)
        cy[230:] = cy[229]
        ink[230:, :6] = 0.2
        self.assertEqual(run(t, ink, vis, src, cy), [])

    def test_static_clutter_cells_are_ignored(self):
        t, ink, vis, src, cy = timeline(400)
        ink[:, 9, :] = 0.3                        # 下沿边框线整课都「有字」
        ink[100:110, 9, :] = 0.0                  # 短暂反光变暗
        self.assertEqual(run(t, ink, vis, src, cy), [])


class CompositeTests(unittest.TestCase):
    def test_pages_end_before_first_erased_cell(self):
        pages = pages_for([{"name": "erase", "t": 1000.0, "t_first": 950.0}], 3000.0)
        self.assertEqual(pages, [(0.0, 947.0), (1000.0, 3000.0)])

    def test_each_cell_takes_its_last_visible_frame(self):
        ts = np.arange(100, dtype=float)
        valid = np.ones((100, R, C), bool)
        valid[80:, :, :20] = False                # 左半最后 20 s 被挡
        pick, frames = plan_frames(valid, ts, 0.0, 99.0)
        self.assertEqual(pick[0, 0], 79)
        self.assertEqual(pick[0, 30], 99)
        self.assertEqual(frames, [79, 99])


if __name__ == "__main__":
    unittest.main()

"""boardscan（① v2）的纯函数：布局分段、子集判断、去重。全部用合成数据，不读视频。

    cd steps/01_wholeboard_capture && python -m unittest test_boardscan
"""
import unittest

import numpy as np

import boardscan as B


def edge_track(n, lines, H=240, val=60):
    """n 个时刻、每个时刻给定分隔线行号的横边剖面。lines: 函数 i -> [行号...]。"""
    e = np.zeros((n, H), np.uint8)
    for i in range(n):
        for y in lines(i):
            e[i, max(0, y - 1):y + 2] = val
    return e


class LayoutTest(unittest.TestCase):
    def setUp(self):
        self.n = 400
        self.t = np.arange(self.n, dtype=np.float32)
        self.rowp = np.zeros((self.n, 240), np.float32)      # 全是板面

    def bands(self, lines):
        return B.layout_epochs(edge_track(self.n, lines), self.rowp, self.t)

    def test_static_two_boards(self):
        ep = self.bands(lambda i: [20, 120, 220])
        self.assertEqual(len(ep), 1)
        self.assertEqual(len(ep[0]["bands"]), 2)

    def test_push_changes_layout(self):
        ep = self.bands(lambda i: [20, 120, 220] if i < 200 else [50, 150, 235])
        self.assertEqual(len(ep), 2)
        self.assertLess(ep[0]["t1"], 200)
        self.assertGreater(ep[1]["t0"], 190)

    def test_chalk_line_is_not_a_board_edge(self):
        # 老师在 100~300 s 画了一条贯穿的横线（只多一条、别的线都在）
        ep = self.bands(lambda i: [20, 120, 220] + ([70] if 100 <= i < 300 else []))
        self.assertEqual(len(ep), 1)

    def test_occluded_edge_keeps_layout(self):
        # 中间那条线被人挡住 100 s（只少一条）
        ep = self.bands(lambda i: [20, 220] if 150 <= i < 250 else [20, 120, 220])
        self.assertEqual(len(ep), 1)

    def test_wall_band_is_not_a_board(self):
        rowp = self.rowp.copy()
        rowp[:, 125:215] = 0.9                               # 下面一块其实是墙
        ep = B.layout_epochs(edge_track(self.n, lambda i: [20, 120, 220]), rowp, self.t)
        self.assertEqual(len(ep[0]["bands"]), 1)


def page(rng, h=120, w=480, n=40):
    m = np.zeros((h, w), bool)
    for _ in range(n):
        y, x = rng.integers(10, h - 10), rng.integers(10, w - 30)
        m[y:y + 2, x:x + rng.integers(5, 25)] = True
    return m


class LostFracTest(unittest.TestCase):
    def test_subset_and_superset(self):
        rng = np.random.default_rng(0)
        a = page(rng)
        b = a | page(rng)                                    # b 比 a 多写了一些
        self.assertLess(B.lost_frac(a, b), 0.02)
        self.assertGreater(B.lost_frac(b, a), 0.2)

    def test_vertical_shift(self):
        rng = np.random.default_rng(1)
        a = page(rng)
        b = np.zeros((160, 480), bool)
        b[30:150] = a                                        # 同一页推到了别的高度
        self.assertLess(B.lost_frac(a, b), 0.02)

    def test_different_pages(self):
        rng = np.random.default_rng(2)
        self.assertGreater(B.lost_frac(page(rng), page(rng)), 0.5)

    def test_empty(self):
        self.assertEqual(B.lost_frac(np.zeros((50, 50), bool), np.ones((50, 50), bool)), 0.0)


class DedupTest(unittest.TestCase):
    def _img(self, m):
        img = np.full(m.shape + (3,), (60, 90, 40), np.uint8)
        img[m] = (230, 230, 230)
        return img

    def _pages(self, specs):
        pages, imgs, valids = [], [], []
        for k, (m, t1) in enumerate(specs):
            pages.append({"roi": 0, "band": 0, "rect": [0, 0, m.shape[1] // 2, m.shape[0] // 2],
                          "t0": 0.0, "t1": float(t1), "cells": int(m.sum())})
            imgs.append(self._img(m))
            valids.append(np.ones(m.shape, bool))
        return pages, imgs, valids

    def test_keeps_the_fuller_page(self):
        rng = np.random.default_rng(3)
        a = page(rng, 200, 900, 120)
        full = a | page(rng, 200, 900, 60)
        kept = B.dedup(*self._pages([(a, 100), (full, 200)]))
        self.assertEqual(kept, [1])

    def test_earlier_page_cannot_swallow_later_one_without_clear_margin(self):
        rng = np.random.default_rng(4)
        a = page(rng, 200, 900, 120)
        later = a.copy()
        later[150:160, 600:640] = True                       # 后来又补了一点
        kept = B.dedup(*self._pages([(a, 100), (later, 200)]))
        self.assertIn(1, kept)

    def test_different_pages_both_kept(self):
        rng = np.random.default_rng(5)
        kept = B.dedup(*self._pages([(page(rng, 200, 900, 120), 100),
                                     (page(rng, 200, 900, 120), 200)]))
        self.assertEqual(kept, [0, 1])

    def test_empty_board_dropped(self):
        rng = np.random.default_rng(6)
        kept = B.dedup(*self._pages([(np.zeros((200, 900), bool), 100),
                                     (page(rng, 200, 900, 120), 200)]))
        self.assertEqual(kept, [1])


class PaginateTest(unittest.TestCase):
    """快照式分页：每次明显的擦除（整板或一半）之前都要有一张快照。"""

    def _run(self, frames, occ=None):
        n = len(frames)
        h, w = frames[0].shape
        sc = {"t": np.arange(n, dtype=np.float32),
              "ink": np.stack(frames).astype(np.uint8),
              "occ": np.zeros((n, h, w), np.uint8) if occ is None else occ}
        slot = {"roi": 0, "band": 0, "i0": 0, "i1": n, "rect": [0, 0, w * B.GRID, h * B.GRID]}
        return B.paginate_slot(slot, sc)

    def test_write_erase_write(self):
        h, w = 20, 60
        frames = []
        for i in range(300):
            m = np.zeros((h, w), np.uint8)
            if i < 140:
                m[2:12, :min(w, i // 2)] = 8          # 第一页慢慢写满
            elif i >= 160:
                m[8:18, :min(w, (i - 160) // 2)] = 8  # 擦掉后写第二页
            frames.append(m)
        pages = self._run(frames)
        self.assertEqual(len(pages), 2)
        self.assertGreater(pages[0]["cells"], 500)     # 擦之前字最多的那一刻
        self.assertLess(pages[0]["t1"], 141)

    def test_half_erase_keeps_the_erased_half(self):
        h, w = 20, 60
        frames = []
        for i in range(300):
            m = np.zeros((h, w), np.uint8)
            m[2:18, :30] = 8                            # 左半一直在
            if i < 150:
                m[2:18, 30:] = 8                        # 右半写着
            elif i >= 170:
                m[2:6, 30:50] = 8                       # 右半擦了，又写一点
            frames.append(m)
        pages = self._run(frames)
        self.assertGreaterEqual(len(pages), 2)
        self.assertTrue(pages[0]["grid"][:, 30:].any())  # 擦掉的那一半在第一张快照里

    def test_occlusion_is_not_erasure(self):
        h, w = 20, 60
        frames, occ = [], []
        for i in range(300):
            m = np.zeros((h, w), np.uint8)
            m[2:18, :] = 8
            o = np.zeros((h, w), np.uint8)
            if 100 <= i < 200:
                m[:, 10:40] = 0                         # 人挡住：看不见字
                o[:, 10:40] = 10
            frames.append(m)
            occ.append(o)
        pages = self._run(frames, np.stack(occ))
        self.assertEqual(len(pages), 1)


if __name__ == "__main__":
    unittest.main()

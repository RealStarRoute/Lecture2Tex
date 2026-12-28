"""boardscan（① v2）的纯函数：布局分段、子集判断、去重。全部用合成数据，不读视频。

    cd steps/01_wholeboard_capture && python -m unittest test_boardscan
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

import boardscan as B


def edge_track(n, lines, H=240, val=60):
    """n 个时刻、每个时刻给定分隔线行号的横边剖面。lines: 函数 i -> [行号...]。"""
    e = np.zeros((n, H), np.uint8)
    for i in range(n):
        for y in lines(i):
            e[i, max(0, y - 1):y + 2] = val
    return e


class BeforeBlackoutTest(unittest.TestCase):
    def test_sidebar_exit_only_recovers_unseen_stable_slide(self):
        import render
        clip = dict(t=np.arange(7.),gray=np.full((7,90,160),230,np.uint8))
        clip["gray"][:4,:,120:] = 50
        old = np.full((360,480,3),240,np.uint8)
        old[120:160,200:245] = 0
        frame = np.full((360,640,3),240,np.uint8)
        frame[28:44,200:255] = frame[105:121,55:120] = 0
        row = dict(mode="ppt",cause="slide",stem="b00e00_s00",t_picked=0.,t_done=0.,
                   rect=[0,0,480,360])
        buf = render._encode_png_fast(old)
        with patch.object(render,"read_frames",return_value={0:frame,1:frame}) as read:
            rows, _ = render._before_blackout("test",{},clip,[row],[buf])
            self.assertEqual([r["t_picked"] for r in rows],[0.,3.48])
            self.assertFalse(render._before_editor("test",{},clip,rows,[buf,buf]))
            read.assert_called_once()
            read.return_value={0:frame,1:np.full_like(frame,240)}
            self.assertFalse(render._before_editor("test",{},clip,[row],[buf]))
            repeated = render._encode_png_fast(frame[:,:480])
            read.return_value={0:frame,1:frame}
            self.assertFalse(render._before_editor("test",{},clip,[row],[repeated]))

    def test_require_two_stable_samples_of_distinct_text(self):
        import render
        old = np.full((360,640,3), 245, np.uint8)
        old[150:240,50:300] = 0
        new = np.full_like(old, 245)
        new[24:41,300:375] = 0
        new[84:100,42:120] = 0
        black = np.zeros_like(old)
        self.assertTrue(render._short_slide(old, new, new))
        for a,b in [(new,old),(old,old),(black,black),(new,black)]:
            self.assertFalse(render._short_slide(old,a,b))
        clip = dict(t=np.arange(4.),gray=np.full((4,90,160), 12,np.uint8))
        clip['gray'][0] = 224
        row = dict(mode='ppt',cause='slide',stem="b00e00_s00",t_picked=0.,t_done=0.,
                   rect=[0,0,640,360])
        buffers = [render._encode_png_fast(old)]
        with patch.object(render,'read_frames',return_value={0:new,1:new}) as read:
            rows, bufs = render._before_blackout("test",{},clip,[row],buffers)
            self.assertEqual([r["stem"] for r in rows],["b00e00_s00","b00e00_s01"])
            self.assertEqual(rows[-1]["t_picked"],1.)
            self.assertEqual(len(bufs),2)
            clip["gray"][2]=200
            self.assertEqual(render._before_blackout("test",{},clip,[row],buffers)[0],[row])
            read.assert_called_once()


    def test_recheck_narrow_band_requires_distinct_stable_slides(self):
        import paginate as pg
        page=dict(cause="slide",rect=[0,0,220,110],roi=0,band=1,i0=0,i1=60)
        box=[0,0,264,240]
        a=np.zeros((60,66),bool)
        a[3:14,5:30]=True
        b=np.flipud(a).copy()
        views=[dict(grid=a,i0=0,i1=29,t0=0.,t1=29.),
               dict(grid=b,i0=30,i1=60,t0=30.,t1=60.)]
        sc=dict(gray=np.full((61,60,90),235,np.uint8),dark=a)
        with patch.object(pg,"slide_pages",return_value=views):
            self.assertEqual(len(pg._full_slide_sections(page,box,sc)),2)
            b |= a
            self.assertFalse(pg._full_slide_sections(page,box,sc))
            b[:] = np.flipud(a)
            sc["gray"][27] = 0
            self.assertFalse(pg._full_slide_sections(page,box,sc))

class SidebarCaptureTest(unittest.TestCase):
    def test_classroom_roi_does_not_crop_recorded_slides(self):
        import paginate as pg
        gray = np.full((80, 54, 96), 80, np.uint8)
        gray[:40, :, :72] = 240
        cal = dict(size=[1920,1080], med=[87,112,129], ppt_layout="sidebar",
                   sidebar_width=1440, rois=[], has_blackboard=True)
        sc = dict(t=np.arange(80), gray=gray, dark=np.zeros_like(gray),
                  occ=np.zeros_like(gray))
        def slides(slot, scan):
            self.assertLessEqual(slot["i1"], 41)
            self.assertEqual(slot["rect"][2], round(pg.WS * 0.75))
            return [dict(slot, t1=39, cells=pg.MIN_PAGE_CELLS)]
        with patch.object(pg, "slide_pages", side_effect=slides):
            self.assertEqual(pg.paginate(cal, sc)[0]["mode"], "ppt")


class ScanCacheTest(unittest.TestCase):
    def test_fast_npz_roundtrip_and_interrupted_replacement(self):
        import scanner
        data = np.arange(16, dtype=np.uint8).reshape(4, 4)[:, ::2]
        sc = dict.fromkeys(("t", "ink", "dark", "gmean", "gray", "occ", "nb"), data)
        sc.update(rowp=[data], colp=[data], edge=[data])
        cal = {"rois": ["板书"]}
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder)/"scan.npz"
            scanner.save_scan(file, cal, sc)
            with patch.object(np.lib.format, "write_array", side_effect=OSError("full")):
                with self.assertRaises(OSError):
                    scanner.save_scan(file, cal, sc)
            self.assertEqual(list(file.parent.iterdir()), [file])
            actual, fields = scanner.load_scan(file)
            self.assertEqual(actual, cal)
            for key, val in sc.items():
                np.testing.assert_array_equal(val, fields[key])


class SlideTitleTransitionTest(unittest.TestCase):
    def pages(self, title, new):
        masks = np.zeros((24, 20, 24), np.uint8)
        masks[:11, :, :10] = 8
        masks[11, :, title] = 8
        masks[12:, :, new] = 8
        sc = dict(t=np.arange(len(masks)), dark=masks, occ=np.zeros_like(masks),
                  gray=np.full_like(masks, 220))
        return B.slide_pages(dict(rect=[0,0,96,80], i0=0,i1=len(masks),roi=0,band=0),sc)

    def test_title_belongs_to_next_slide(self):
        pages = self.pages(slice(12,15),slice(12,24))
        self.assertEqual([(p["t0"],p["t1"]) for p in pages],[(0,10),(11,23)])
        self.assertEqual(pages[0]["cells"],200)

    def test_same_slide_blink_does_not_split(self):
        self.assertEqual(len(self.pages(slice(0,3),slice(0,10))),1)

    def test_unrelated_intermediate_frame_not_assumed_to_be_title(self):
        pages = self.pages(slice(9,12),slice(12,24))
        self.assertEqual(pages[-1]["t0"],12)


class GpuBatchesTest(unittest.TestCase):
    def test_preserves_order_and_returns_short_tail(self):
        import scanner
        import threading
        det = Mock()
        det.detect_person_masks_batch.side_effect = lambda frames, batch_size: [v * 2 for v in frames]
        batches = scanner._GpuBatches(det, threading.Lock(), 4)
        try:
            pending = [batches.submit(i) for i in range(9)]
            self.assertEqual([f.result(timeout=3) for f in pending], [i * 2 for i in range(9)])
            for args, kwargs in det.detect_person_masks_batch.call_args_list:
                self.assertEqual(len(args[0]), kwargs["batch_size"])
                self.assertLessEqual(len(args[0]), 4)
        finally:
            batches.close()
        self.assertFalse(batches.thread.is_alive())

    def test_missing_masks_wake_all_waiters_on_shutdown(self):
        import scanner
        import threading
        det = Mock()
        det.detect_person_masks_batch.return_value = []
        batches = scanner._GpuBatches(det, threading.Lock(), 8)
        pending = [batches.submit(i) for i in range(6)]
        batches.close()
        for f in pending:
            with self.assertRaisesRegex(RuntimeError, "帧数"):
                f.result(timeout=2)


class NvidiaDecodeTest(unittest.TestCase):
    def test_download_only_sampled_frames_and_fallback(self):
        import scanner
        first = [(0., {})] * 7
        complete = [(0., {})] * 20
        with patch.dict(scanner.os.environ, BOARDSCAN_NVDEC="1"), \
                patch("shutil.which", return_value="ffmpeg"), \
                patch.object(scanner, "_read_segment", side_effect=[first, complete]) as read:
            self.assertIs(scanner._ffmpeg_decode_segment("video", 5, 25, 1., 960, 540, None), complete)
        a, b = [call.args[0] for call in read.call_args_list]
        self.assertIn("fps=1,hwdownload,format=nv12,scale=960:540", a)
        self.assertIn("fps=1,scale=960:540", b)
        self.assertNotIn("-hwaccel", b)
        self.assertEqual(a[a.index("-ss"):a.index("-vf")], b[b.index("-ss"):b.index("-vf")])


class MacDecodeTest(unittest.TestCase):
    def test_mac_retries_same_ffmpeg_clock_after_hardware_failure(self):
        import scanner
        for incomplete in (None, [(0., {})]):
            software = [(10., {"fresh": 1})] * 300
            with patch.object(scanner.sys, "platform", "darwin"), \
                    patch.dict(scanner.os.environ, JIXUE_MAC_PREFETCH="1", BOARDSCAN_NVDEC="0"), \
                    patch("shutil.which", return_value="ffmpeg"), \
                    patch.object(scanner, "_faster_mac_decoder", side_effect=lambda cmd,*a: ["hardware"]+cmd), \
                    patch.object(scanner, "_read_segment", side_effect=[incomplete, software]) as read:
                actual = scanner._ffmpeg_decode_segment("video",10,310,1.,8,8,None)
                self.assertIs(actual, software)
                first, second = [c.args for c in read.call_args_list]
                self.assertEqual(first[0][1:],second[0])
                self.assertEqual(first[1:],second[1:])

    def test_speed_and_exact_frames_required(self):
        import scanner
        import subprocess
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-t", "900", "-i", "file", "-"]
        for data, elapsed, use in [(b"a"*8, .1, True), (b"a"*8, 1.1, False),
                                  (b"b"*8, .1, False), (b"a"*7, .1, False)]:
            with patch("subprocess.run", side_effect=[Mock(stdout=data),Mock(stdout=b"a"*8)]) as run, \
                    patch("time.monotonic", side_effect=[0, elapsed, 2, 3]):
                selected = scanner._faster_mac_decoder(cmd, 1, 1.)
                self.assertEqual("videotoolbox" in selected, use)
                self.assertIn("900", selected)
                self.assertIn("8.0", run.call_args_list[0].args[0])
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 6)):
            self.assertIs(scanner._faster_mac_decoder(cmd, 1, 1.), cmd)


class DistinctSlidesTest(unittest.TestCase):
    def test_same_pixels_require_identical_capture_and_intervals(self):
        from render import distinct_slides
        base = dict(mode="ppt", t_start=1, t_done=10, t_picked=9,
                    time_spans=[[1, 10]], rect=[0, 0, 640, 480])
        rows = [base, dict(base, stem="duplicate"), dict(base, t_picked=8),
                dict(base, time_spans=[[1, 3], [8, 10]]), dict(base, mode="classroom"),
                dict(base, rect=None), dict(base, stem="changed")]
        kept, imgs = distinct_slides(rows, [b"a"] * 6 + [b"b"])
        self.assertEqual(kept, [base] + rows[2:])
        self.assertEqual(imgs, [b"a"] * 5 + [b"b"])


class CalibrationTest(unittest.TestCase):
    def test_video_without_boards_produces_empty_manifest(self):
        cap = Mock()
        cap.get.side_effect = lambda prop: 30 if prop == B.cv2.CAP_PROP_FRAME_COUNT else 10
        cap.read.return_value = (True, np.zeros((32, 48, 3), np.uint8))
        detector = Mock(spec=["detect"])
        detector.detect.return_value = []
        with tempfile.TemporaryDirectory() as tmp, \
                patch("detect_board.load_detector", return_value=detector), \
                patch.object(B.cv2, "VideoCapture", return_value=cap):
            self.assertEqual(B.main([str(Path(tmp) / "oral.mp4"), "--outdir", tmp]), 0)
            manifest = json.loads((Path(tmp) / "boards.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest, {"video": "oral.mp4", "boards": []})

    def test_unreadable_video_fails_calibration(self):
        cap = Mock()
        cap.get.return_value = 0
        cap.read.return_value = (False, None)
        with patch.object(B.cv2, "VideoCapture", return_value=cap):
            with self.assertRaisesRegex(SystemExit, "无法读取视频帧"):
                B.calibrate("broken.mp4", Mock())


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
    def test_all_offsets_match_exact_intersections_and_first_tie(self):
        from render import _vertical_offset, _vertical_offsets
        rng = np.random.default_rng(317)
        for ha, hb in [(1,5), (16,32), (15,21), (267,190)]:
            a = rng.random((ha, 275)) > .78
            b = rng.random((hb, 279)) > .74
            for dx in (0, -8, 27, 274, -299):
                x = max(0,dx)
                end = min(a.shape[1],dx+b.shape[1])
                expected = np.zeros(ha+hb-1)
                for col in range(x,end):
                    expected += np.correlate(a[:,col].astype(int),b[:,col-dx].astype(int),"full")
                first = int(np.argmax(expected))+1-hb
                reverse = int(np.argmax(expected[::-1]))+1-ha
                self.assertEqual(_vertical_offset(a,b,dx), first)
                self.assertEqual(_vertical_offsets(a,b,dx), (first, reverse))
                self.assertEqual(_vertical_offset(b,a,-dx), reverse)
            self.assertEqual(_vertical_offset(a, np.zeros_like(b),0), 1-hb)
            self.assertEqual(_vertical_offsets(a, np.zeros_like(b),0), (1-hb, 1-ha))

    def test_repeated_peak_has_distinct_first_offsets(self):
        from render import _vertical_offsets
        a, b = np.zeros((15, 8), bool), np.zeros((9, 8), bool)
        a[[1,10], 2] = True
        b[3, 2] = True
        self.assertEqual(_vertical_offsets(a, b, 0), (-2, -7))
        for invalid in (np.nan, np.inf, -1., .50001, 1000.):
            with patch.object(B.cv2, "idft", return_value=np.full((1, 24), invalid)):
                self.assertEqual(_vertical_offsets(a, b, 0), (-2, -7))

    def test_early_reject_never_hides_a_possible_match(self):
        rng = np.random.default_rng(570)
        for dy, dx in [(0,0), (5,-10), (-46,36), (30,4)]:
            a = rng.random((92,120)) > .994
            b = np.roll(a, (-dy,-dx), axis=(0,1))
            exact = B.lost_frac(a,b,dx)
            self.assertEqual(B.lost_frac(a,b,dx,reject_above=exact),exact)
            for limit in (0.05,0.2):
                checked = B.lost_frac(a,b,dx,reject_above=limit)
                if checked is None:
                    self.assertGreater(exact, limit)
                else:
                    self.assertEqual(checked,exact)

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
    def test_shared_alignment_preserves_exact_scores_at_rejection_boundary(self):
        import render
        a = np.zeros((512, 512), bool)
        for i in range(400):
            y, x = (i//20)*24+12, (i%20)*24+12
            a[y:y+2, x:x+2] = True
        original = render.lost_frac
        for removed in (19, 20, 21):
            b = a.copy()
            for i in range(removed):
                y, x = (i//20)*24+12, (i%20)*24+12
                b[y:y+2, x:x+2] = False
            pages = [dict(roi=0, rect=[0, 0, 512, 512], t0=t, t1=t+1) for t in (1, 10)]
            expected = 1.0 - (400-removed)/400
            self.assertEqual(original(a, b), expected)
            self.assertEqual(original(b, a), 0.)

            def check_score(src, dst, dx, **kwargs):
                shared = original(src, dst, dx, **kwargs)
                kwargs.pop("_offset")
                self.assertEqual(shared, original(src, dst, dx, **kwargs))
                return shared

            with patch.object(render, "lost_frac", side_effect=check_score):
                kept = render._dedup_core(pages, [a, b], [.99, 1.], [512, 512])
            # 保留历史浮点比较语义，包括恰好删去 20/400 时的舍入。
            self.assertEqual(kept, [1] if expected <= render.MAX_LOST else [0])

    def test_reverse_offset_reuse_requires_matching_coarse_shift(self):
        import render
        rng = np.random.default_rng(103)
        masks = [rng.random((512, 512)) < .01 for _ in range(2)]
        for shift, expected in ((0, 1), (2, 1), (1, 2), (-1, 2)):
            with self.subTest(shift=shift):
                pages = [dict(roi=0, rect=[x, 0, x+512, 512], t0=t, t1=t+1)
                         for t, x in enumerate((0, shift))]
                with patch.object(render, "_vertical_offsets", wraps=render._vertical_offsets) as search:
                    kept = render._dedup_core(pages, masks, [1., 1.], [512, 512])
                self.assertEqual(kept, [0, 1])
                self.assertEqual(search.call_count, expected)

    def test_deleting_a_page_does_not_retry_rejected_survivors(self):
        import render
        masks = [np.ones((20, 20), bool) for _ in range(3)]
        masks[0][:4] = masks[1][:4] = masks[2][-4:] = False
        pages = [dict(roi=0, rect=[0, 0, 20, 20], t0=t, t1=t+1) for t in (0, 10, 20)]

        def compare(a, b, *args, **kwargs):
            return 0. if np.array_equal(a, b) else None

        with patch.object(render, "lost_frac", side_effect=compare) as search:
            kept = render._dedup_core(pages, masks, [1.]*3, [20]*3)
        self.assertEqual(search.call_count, 4)
        self.assertEqual(kept, [1, 2])
        self.assertEqual((pages[0]["dup_of"], pages[0]["dup_lost"]), (1, 0.0))
        self.assertEqual(pages[1]["time_spans"], [[0., 1.], [10., 11.]])
        self.assertEqual(pages[2]["time_spans"], [[20., 21.]])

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
              # 板书：暗底 → gmean 低于 SLIDE_BRIGHT，走原来的擦除分页
              "dark": np.zeros((n, h, w), np.uint8),
              "gmean": np.full((n, 1), 60.0, np.float32),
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

class SlidePaginateTest(unittest.TestCase):
    """投影课（PPT）：只认「整页静止够久」，动画中间态与翻页残影都不该出页。"""

    def _run(self, frames, bright=210.0, sample_s=1.0):
        n = len(frames)
        h, w = frames[0].shape
        t = np.arange(n, dtype=np.float32) * sample_s
        sc = {"t": t,
              "ink": np.zeros((n, h, w), np.uint8),
              "dark": np.stack(frames).astype(np.uint8),
              "gmean": np.full((n, 1), bright, np.float32),
              "occ": np.zeros((n, h, w), np.uint8)}
        slot = {"roi": 0, "band": 0, "i0": 0, "i1": n, "rect": [0, 0, w * B.GRID, h * B.GRID]}
        return B.paginate_slot(slot, sc)

    @staticmethod
    def slide(a=0, b=None):
        m = np.zeros((20, 60), np.uint8)
        m[3:9, 2:8 + a] = 8          # a = 动画已出现几块
        if b is not None:
            m[12:16, 30:50] = 8 if b else 0
        return m

    def test_slide_mode_is_detected_by_brightness(self):
        frames = [self.slide() for _ in range(10)]
        n = len(frames)
        h, w = frames[0].shape
        slot = {"roi": 0, "band": 0, "i0": 0, "i1": n, "rect": [0, 0, w * B.GRID, h * B.GRID]}
        bright = {"gmean": np.full((n, 1), 210.0, np.float32)}
        dark_board = {"gmean": np.full((n, 1), 60.0, np.float32)}
        self.assertTrue(B.is_slide_slot(slot, bright))
        self.assertFalse(B.is_slide_slot(slot, dark_board))

    def test_animation_steps_do_not_create_pages(self):
        # 一页动画：每 2 秒多一块内容，最后静止 6 秒 → 只该出 1 页
        frames = []
        for step in range(3):
            frames += [self.slide(a=step * 10) for _ in range(2)]
        frames += [self.slide(a=20) for _ in range(12)]
        pages = self._run(frames)
        self.assertEqual(len(pages), 1, [p["cause"] for p in pages])
        self.assertEqual(pages[0]["cause"], "slide")

    def test_two_slides_give_two_pages(self):
        # 两页内容不同，不能是包含关系（后者不能覆盖前者）
        frames = [self.slide(a=20) for _ in range(12)] + [self.slide(a=0, b=True) for _ in range(12)]
        pages = self._run(frames)
        self.assertEqual(len(pages), 2)
        self.assertLess(pages[0]["t1"], pages[1]["t0"] + 1e-6)

    def test_transient_change_does_not_make_a_page(self):
        # 翻页过程中的短暂中间态（只出现 1 秒）不算一页
        frames = ([self.slide(a=20) for _ in range(12)]
                  + [self.slide(a=25) for _ in range(1)]
                  + [self.slide(a=0, b=True) for _ in range(12)])
        pages = self._run(frames)
        self.assertEqual(len(pages), 2, [p["cause"] for p in pages])

    def test_histogram_cut_keeps_full_slide_only(self):
        h, w = 20, 60
        a = np.zeros((h, w), np.uint8); a[2:10, 2:35] = 8
        b = np.zeros((h, w), np.uint8); b[8:16, 25:55] = 8
        dark_frames = [a] * 12 + [b] * 12
        # 灰度直方图不变时，即使暗色内容有动画增量，也只是一页；
        # 整页灰度明显改变时才换页。
        gray_frames = [np.full((h, w), 220, np.uint8)] * 12 + [np.full((h, w), 40, np.uint8)] * 12
        n = len(dark_frames)
        sc = {"t": np.arange(n, dtype=np.float32),
              "ink": np.zeros((n, h, w), np.uint8),
              "dark": np.stack(dark_frames),
              "gray": np.stack(gray_frames),
              "gmean": np.full((n, 1), 210.0, np.float32),
              "occ": np.zeros((n, h, w), np.uint8)}
        slot = {"roi": 0, "band": 0, "i0": 0, "i1": n, "rect": [0, 0, w * B.GRID, h * B.GRID]}
        pages = B.slide_pages(slot, sc)
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0]["t1"], 11.0)
        self.assertEqual(pages[1]["t1"], 23.0)


class LayoutModeTest(unittest.TestCase):
    """PPT 布局与全教室录像的判定、以及 PPT 只裁左侧投影区。"""

    def _sc(self, left=210, right=50, n=8):
        g = np.full((n, 135, 240), right, np.uint8)
        g[:, :, :160] = left
        z = np.zeros((n, 135, 240), np.uint8)
        return {"t": np.arange(n, dtype=np.float32), "gray": g, "dark": z,
                "ink": z, "occ": z, "nb": z, "gmean": np.full((n, 1), float(left), np.float32)}

    def test_detects_ppt_layout_and_classroom(self):
        cal = {"size": [960, 540], "rois": [[0, 0, 640, 540], [650, 0, 960, 540]]}
        A = B.layout_modes(cal, self._sc(left=210, right=50))
        self.assertGreater(float(A.mean()), 0.9)
        C = B.layout_modes(cal, self._sc(left=80, right=80))
        self.assertLess(float(C.mean()), 0.1)

    def test_dark_chart_in_editor_keeps_full_frame(self):
        from paginate import _dark_editor_slide
        sc = self._sc(n=12)
        editor = sc["gray"][6:]
        editor[:] = 212
        editor[:, :8, :] = 100
        editor[:, 10:18, ::4] = 162
        editor[:, 35:121, 80:204] = 18
        sc["dark"][6:, 35:121, 80:204] = 255
        p = dict(i0=6, i1=11, roi=0, band=0, cause="slide", rect=[292,80,720,509])
        result = B.apply_layout_modes({"size": [960,540]},sc,[dict(p)])
        self.assertEqual([(q["mode"],q["rect"]) for q in result], [("ppt",[0,0,960,540])])
        self.assertFalse(_dark_editor_slide(dict(p,cause="erase"),sc))
        self.assertFalse(_dark_editor_slide(dict(p,roi=1),sc))
        editor[0,:,216:] = 110
        self.assertFalse(_dark_editor_slide(p,sc))
        editor[0,:,216:] = 212
        editor[:, :8] = 212
        self.assertFalse(_dark_editor_slide(p,sc))

    def test_ppt_crop_stops_before_right_column(self):
        cal = {"size": [960, 540], "rois": [[0, 0, 640, 540], [650, 0, 960, 540]]}
        sc = self._sc(left=210, right=50)
        page = {"roi": 0, "i0": 0, "i1": 0, "rect": [0, 0, 960, 540], "cause": "slide",
                "grid": np.zeros((135, 240), bool)}
        box = B.slide_bbox(page, sc, cal)
        self.assertIsNotNone(box)
        # 合成图右列从 160 格（640）开始，允许 2 格外扩边
        self.assertLessEqual(box[2], 660)       # 右侧一列不进 PPT 裁剪
        self.assertGreater(box[2] - box[0], 500)

class SplitPanelBlankTest(unittest.TestCase):
    def panel(self, value=40):
        return np.full((24, 60), value, np.uint8)

    def blank(self, image, **extra):
        p = {"i1": 0, "rect": [0, 0, image.shape[1] * B.GRID, image.shape[0] * B.GRID]}
        return B.is_blank_split_panel(p, dict(gray=image[None], **extra))

    def test_uniform_blank_at_different_exposures(self):
        for value in (20, 50, 80, 120):
            with self.subTest(value=value):
                self.assertTrue(self.blank(self.panel(value)))

    def test_smooth_lighting_and_bright_frame_are_blank(self):
        image = np.tile(np.linspace(20, 100, 60).astype(np.uint8), (24, 1))
        image[:2] = image[-2:] = 240
        image[:, :2] = image[:, -2:] = 240
        self.assertTrue(self.blank(image))

    def test_wide_frame_is_not_chalk_but_interior_writing_survives(self):
        image = self.panel(30)
        # Cached classroom crops include a bright rail up to five cells deep.
        image[2:5] = 100
        image[-5:-2] = 100
        image[:, 2:5] = image[:, -5:-2] = 100
        self.assertTrue(self.blank(image))
        image[10, 20:24] = 40
        self.assertFalse(self.blank(image))

    def test_sparse_faint_chalk_survives_old_mean_std_cut(self):
        image = self.panel(30)
        image[10, 20:24] = 40
        self.assertLess(image.mean(), 52)
        self.assertLess(image.std(), 22)
        self.assertFalse(self.blank(image))

    def test_chalk_survives_on_brighter_board(self):
        image = self.panel(90)
        image[8:14, 20] = 115
        self.assertFalse(self.blank(image))

    def test_isolated_compression_speck_is_blank(self):
        image = self.panel()
        image[10, 20] = 70
        self.assertTrue(self.blank(image))

    def test_insufficient_observation_kept(self):
        p = {"i1": 0, "rect": [0, 0, 240, 96]}
        self.assertFalse(B.is_blank_split_panel(p, {}))
        self.assertFalse(B.is_blank_split_panel(dict(p, i1=2), {"gray": self.panel()[None]}))
        self.assertTrue(self.blank(self.panel()))
        self.assertFalse(self.blank(np.zeros((6, 6), np.uint8)))
        # With five cells removed per edge, fewer than five interior rows is
        # insufficient evidence to discard a small panel.
        self.assertFalse(self.blank(np.zeros((14, 60), np.uint8)))
        self.assertTrue(self.blank(np.zeros((15, 60), np.uint8)))
        self.assertFalse(self.blank(self.panel(), occ=np.full((1, 24, 60), 8, np.uint8)))
        self.assertFalse(B.is_blank_split_panel(dict(p, rect=[-4, 0, 240, 96]),
                                               {"gray": self.panel()[None]}))

    def test_layout_filter_drops_only_blank_half(self):
        gray = np.full((4, 60, 80), 80, np.uint8)
        gray[3, 10, 20:24] = 95
        p = {"roi": 0, "band": 0, "i0": 2, "i1": 3,
             "rect": [0, 0, 320, 240], "t0": 2, "t1": 3}
        # Isolate split filtering from the unrelated layout/bbox detectors.
        with patch("paginate.layout_modes", return_value=np.array([True, True, False, False])), \
             patch("paginate.classroom_board_bbox", return_value=p["rect"]):
            out = B.apply_layout_modes({}, {"gray": gray}, [p])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["rect"], [0, 0, 320, 118])
        self.assertEqual(out[0]["roi"], 0)


class ClassroomFusionTest(unittest.TestCase):
    def test_dilation_halo_recovers_real_pixels_without_paint(self):
        class FakeFeat:
            def __init__(self, cal):
                pass
            s = 1.0
            med = np.array([50, 128, 128])
            def masks(self, frame):
                z = np.zeros(frame.shape[:2], np.uint8)
                return frame, z, z, z, z, z
        frame = np.full((80, 100, 3), 73, np.uint8)
        frame[38:43, 48:53] = 190
        mask = np.zeros((80, 100), bool)
        mask[38:43, 48:53] = True
        page = {"rect": [10, 10, 90, 70], "mode": "classroom"}
        with patch("render.Feat", FakeFeat):
            out, valid = B.render_page(page, [0], {0: frame}, {}, {0: mask})
        expected = frame[4:76, 4:96]
        np.testing.assert_array_equal(out, expected)
        self.assertTrue(valid[20, 20])  # former dilation halo is observed
        self.assertFalse(valid[36, 46])  # actual person remains unresolved

    def test_regular_blackboard_also_avoids_solid_paint_and_matches_exposure(self):
        class FakeFeat:
            def __init__(self, cal):
                pass
            s = 1.0
            med = np.array([50, 128, 128])
            def masks(self, frame):
                z = np.zeros(frame.shape[:2], np.uint8)
                return frame, z, z, z, z, z
        # 1) 单帧时普通黑板（mode=None）也不得涂抹纯色人影块
        f0 = np.full((120, 160, 3), 80, np.uint8)
        f0[40:80, 60:100] = 200
        m0 = np.zeros((120, 160), bool)
        m0[40:80, 60:100] = True
        page = {"rect": [10, 10, 150, 110], "mode": None}
        with patch("render.Feat", FakeFeat):
            out1, valid1 = B.render_page(page, [0], {0: f0}, {}, {0: m0})
        self.assertFalse(valid1[55, 75])
        # 保留观测原像素，而不是填成 feat.med 底色（~50）
        self.assertEqual(int(out1[55, 75, 0]), 200)

        # 2) 多帧补洞时，若补洞帧整体偏暗（自动曝光波动），融合后亮度应对齐底帧
        f1 = np.full((120, 160, 3), 60, np.uint8)
        m1 = np.zeros((120, 160), bool)
        with patch("render.Feat", FakeFeat):
            out2, valid2 = B.render_page(page, [0, 1], {0: f0, 1: f1}, {}, {0: m0, 1: m1})
        self.assertTrue(valid2[55, 75])
        # 补洞区亮度已匹配底帧（80），不应停留在未对齐的 60
        self.assertGreaterEqual(int(out2[55, 75, 0]), 72)

    def test_pick_views_prefers_clean_recent_base_and_borrows_neighbor(self):
        # 构造 40 帧粗扫：第 30 帧（i1）有大块遮挡，第 25 帧字迹相同且几乎无遮挡
        n, gh, gw = 40, 20, 30
        ink = np.zeros((n, gh, gw), np.uint8)
        ink[:, 4:16, 4:26] = B.INK_STRONG
        occ = np.zeros((n, gh, gw), np.uint8)
        occ[30, 4:16, 12:22] = B.OCC_ON
        nb = np.zeros((n, gh, gw), np.uint8)
        nb[:, :2, :] = B.STATIC_NB  # 顶部静态白墙
        sc = {"t": np.arange(n, dtype=float), "ink": ink, "occ": occ, "nb": nb}
        page = {"rect": [0, 0, gw * B.GRID, gh * B.GRID], "i0": 10, "i1": 30}
        views = B.pick_views(page, sc)
        # 应优先挑选更干净的近期帧作为底帧，而非被大块遮挡的 30
        self.assertNotEqual(views[0], 30)
        self.assertEqual(int((occ[views[0], 4:16, 12:22] >= B.OCC_ON).sum()), 0)

        # 单帧页（i0==i1）被遮挡时，应能向紧邻未擦除帧借景补洞
        page_short = {"rect": [0, 0, gw * B.GRID, gh * B.GRID], "i0": 30, "i1": 30}
        views_short = B.pick_views(page_short, sc)
        self.assertGreaterEqual(len(views_short), 2)

    def test_slots_of_keeps_dual_side_by_side_blackboards(self):
        # 左右两块并排黑板中间有墙缝，slots_of 应同时保留左板和右板
        n, w, h = 40, 200, 60
        colp = np.zeros((n, w), np.float32)
        colp[:, 96:104] = 0.95  # 中间墙缝
        rowp = np.zeros((n, h), np.float32)
        edge = np.zeros((n, h), np.float32)
        cal = {"rois": [[0, 0, w, h]], "size": [w, h], "med": [80, 128, 128], "mad": [10, 5, 5]}
        sc = {"t": np.arange(n, dtype=float), "colp": [colp], "rowp": [rowp], "edge": [edge]}
        slots = B.slots_of(cal, sc)
        self.assertEqual(len(slots), 2)
        self.assertEqual(slots[0]["band"], 0)
        self.assertEqual(slots[1]["band"], 1)
        self.assertLessEqual(slots[0]["rect"][2], slots[1]["rect"][0])


class ClassroomSplitTest(unittest.TestCase):
    """data/3 的教室黑板是上下两块：拆成两个板页，各自独立 OCR/提图。"""

    def test_split_top_and_bottom(self):
        p = {"rect": [336, 44, 628, 248], "roi": 0, "band": 0,
             "mode": "classroom", "t0": 10, "t1": 20}
        out = B.split_classroom_page(p)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["rect"], [336, 44, 628, 144])
        self.assertEqual(out[1]["rect"], [336, 148, 628, 248])
        self.assertEqual([x["roi"] for x in out], [0, 1])


class PipAndHybridLayoutTest(unittest.TestCase):
    """画中画 PiP PPT 检测/抹除、PPT/教室逐帧分流、双黑板拆分与降下银幕剔除。"""

    def test_detect_pip_corner_and_erase_preserves_below_content(self):
        H, W = 540, 960
        img = np.full((H, W, 3), 240, np.uint8)
        # 右上角悬浮现场小窗 [720, 0, 960, 136]
        img[:136, 720:] = (45, 70, 50)
        # 小窗正下方的 PPT 公式像素（绝不能被裁掉）
        img[180:210, 760:860] = (20, 20, 20)
        pip = B.detect_pip_corner([img, img.copy()])
        self.assertIsNotNone(pip)
        self.assertAlmostEqual(pip[0], 720, delta=3)
        self.assertEqual(pip[1], 0)
        self.assertEqual(pip[2], W)
        self.assertAlmostEqual(pip[3], 136, delta=3)

        cleaned = B.erase_pip_region(img, pip)
        # 小窗区域已被周围浅色 PPT 背景色抹除
        self.assertGreater(float(cleaned[50:100, 760:900].mean()), 220.0)
        # 小窗正下方的公式内容完整保留
        self.assertLess(float(cleaned[185:205, 770:850].mean()), 40.0)

        # 全高右侧分栏（如信物）不应被误判为角落画中画 PiP
        sidebar = np.full((H, W, 3), 240, np.uint8)
        sidebar[:, 720:] = (30, 30, 30)
        sidebar[:136, 720:] = (80, 90, 80)
        self.assertIsNone(B.detect_pip_corner([sidebar, sidebar.copy()]))

    def test_paginate_pip_video_separates_ppt_and_excludes_screen_down(self):
        # 构造 90 帧合成课：
        # 0..29s: 教室银幕降下（左半亮白银幕 g=210，右半绿黑板 g=75 有字）
        # 30..59s: PPT 直接展示（主画面 g=230 有暗字，右上角 PiP g=80 闪烁）
        # 60..89s: 教室银幕升起（左半绿黑板 g=75 有字，右半绿黑板 g=75 有字）
        n, gh, gw = 90, 135, 240
        W, H = 1920, 1080
        gray = np.full((n, gh, gw), 120, np.uint8)
        ink = np.zeros((n, gh, gw), np.uint8)
        dark = np.zeros((n, gh, gw), np.uint8)
        occ = np.zeros((n, gh, gw), np.uint8)
        nb = np.full((n, gh, gw), 16, np.uint8)

        # 教室黑板带 y in [20..65]，左板 x in [2..118]，中缝 [118..122]，右板 [122..238]
        # 0..29s: 左银幕亮白，右黑板露出
        gray[:30, 20:65, 2:118] = 210
        gray[:30, 20:65, 122:238] = 75
        nb[:30, 20:65, 122:238] = 0
        ink[:30, 30:55, 135:210] = B.INK_STRONG

        # 30..59s: 全屏 PPT + 右上角 PiP [180..240, 0..34]
        gray[30:60, :, :] = 230
        gray[30:60, :34, 180:] = 70
        dark[30:60, 40:100, 30:170] = B.INK_STRONG
        # PiP 内人走动（不应干扰 PPT 稳定分页）
        for i in range(30, 60):
            dark[i, 5:30, 185 + (i % 10):230] = B.INK_STRONG

        # 60..89s: 银幕升起，左右双绿黑板都露出
        gray[60:, 20:65, 2:118] = 75
        gray[60:, 20:65, 122:238] = 75
        nb[60:, 20:65, 2:118] = 0
        nb[60:, 20:65, 122:238] = 0
        ink[60:, 30:55, 20:100] = B.INK_STRONG
        ink[60:, 30:55, 140:220] = B.INK_STRONG

        # colp 覆盖整宽黑板 ROI [8, 80, 952, 260] (960 坐标宽 944)，中缝在 472..488
        colp = np.zeros((n, 944), np.float32)
        colp[:, 464:480] = 0.95
        colp[:30, :464] = 0.95  # 银幕降下时左半也是非黑板

        cal = {
            "size": [W, H],
            "rois": [[16, 160, 1904, 520]],
            "med": [80.0, 115.0, 130.0],
            "mad": [10.0, 5.0, 5.0],
            "has_ppt": True,
            "ppt_layout": "pip",
            "pip_box": [1440, 0, 1920, 272],
            "has_blackboard": True,
        }
        sc = {
            "t": np.arange(n, dtype=np.float32),
            "gray": gray, "ink": ink, "dark": dark, "occ": occ, "nb": nb,
            "gmean": np.full((n, 1), 100.0, np.float32),
            "colp": [colp],
        }
        pages = B.paginate(cal, sc)
        ppt_pages = [p for p in pages if p.get("mode") == "ppt"]
        cls_pages = [p for p in pages if p.get("mode") == "classroom"]
        self.assertEqual(len(ppt_pages), 1)
        self.assertEqual(ppt_pages[0]["pip_box"], [1440, 0, 1920, 272])
        # 0..29s 时左银幕被排除，只出右黑板（x0 >= 460）；60..89s 左/右双板都出
        early_cls = [p for p in cls_pages if p["t1"] < 35]
        self.assertEqual(len(early_cls), 1)
        self.assertGreaterEqual(early_cls[0]["rect"][0], 460)
        late_cls = [p for p in cls_pages if p["t0"] >= 55]
        self.assertEqual(len(late_cls), 2)
        # 宽扁横板不应被纵向腰斩
        for p in late_cls:
            self.assertGreaterEqual(p["rect"][3] - p["rect"][1], 140)


class SpeedupTest(unittest.TestCase):
    def _sample_cal(self, ppt_layout=None):
        return {
            "size": [1920, 1080],
            "rois": [[0, 0, 1920, 1080]],
            "med": [60.0, 128.0, 128.0],
            "mad": [10.0, 5.0, 5.0],
            "fps": 10.0,
            "n_frames": 40,
            "has_ppt": ppt_layout is not None,
            "ppt_layout": ppt_layout,
            "pip_box": ([1440, 0, 1920, 272] if ppt_layout == "pip" else None),
            "has_blackboard": True,
        }

    def test_scan_uses_ffmpeg_with_cal_size_and_scaled_dims(self):
        cal = self._sample_cal()
        feat_ref = B.Feat(cal)
        dummy_feat = feat_ref(np.zeros((feat_ref.hs, B.WS, 3), np.uint8))
        calls = []

        def fake_ffmpeg(video, t0, t1, sample_s, w, h, feat, *, batch_size=16):
            calls.append((w, h, batch_size))
            return [(t0, dummy_feat)]

        with patch("scanner._ffmpeg_decode_segment", side_effect=fake_ffmpeg), \
                patch.object(B.cv2, "VideoCapture", side_effect=AssertionError("不应回退 OpenCV")):
            sc = B.scan("dummy.mp4", cal, sample_s=1.0, workers=1, det=None)

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][:2], (B.WS, feat_ref.hs))
        self.assertEqual(len(sc["t"]), 1)

    def test_scan_tail_timing_does_not_change_frames_or_progress(self):
        cal = self._sample_cal()
        feat = B.Feat(cal)
        dummy = feat(np.zeros((feat.hs, B.WS, 3), np.uint8))
        updates = []

        def decode(*args, **kwargs):
            kwargs["progress"](4)
            return [(i, dummy) for i in range(4)]

        with patch("scanner._ffmpeg_decode_segment", side_effect=decode), \
                patch("scanner._resolve_batch_size", return_value=4), \
                patch("scanner.perf_counter", side_effect=(1, 2, 5, 6, 8, 12)), \
                patch("builtins.print") as log:
            sc = B.scan("dummy.mp4", cal, workers=1, progress=lambda *args: updates.append(args))
        self.assertEqual(updates, [(0, 4), (4, 4)])
        np.testing.assert_array_equal(sc["t"], np.arange(4, dtype=np.float32))
        np.testing.assert_array_equal(sc["gray"], np.stack([dummy["gray"]]*4))
        log.assert_called_once_with("[粗扫收尾] 末次进度回调 1.000s，分段结束 3.000s，"
                                    "引擎关闭 1.000s，合并 2.000s，释放 4.000s", flush=True)

    def test_cpu_async_keeps_static_frame_across_batches_and_recovers(self):
        from concurrent.futures import Future
        cal = self._sample_cal()
        frame = np.zeros((540, 960, 3), np.uint8)
        mask = np.zeros((540, 960), bool)
        mask[:20] = True
        det = Mock()
        det.detect_person_masks_batch.return_value = [mask]
        for failure in (False, True):
            feat = B.Feat(cal, det)
            state = {}
            engine = feat.accelerator = Mock()
            job = engine.submit.return_value = Future()
            with patch.dict(B.os.environ, {"BOARDSCAN_STATIC_THR": "1.5"}):
                first = feat.prepare_batch([frame], state)
                second = feat.prepare_batch([frame], state)
            engine.submit.assert_called_once()
            if failure:
                job.set_exception(RuntimeError("test"))
            else:
                job.set_result(mask)
            feat.finish_batch(first, state)
            np.testing.assert_array_equal(state["mask"], B.cv2.dilate(mask.astype(np.uint8), feat.k_pad) > 0)
            previous = state["mask"]
            feat.finish_batch(second, state)
            self.assertIs(state["mask"], previous)
            self.assertEqual(feat.accelerator is None, failure)
        det.detect_person_masks_batch.assert_called_once()

    def test_fast_features_match_integer_and_float_reference(self):
        cal = self._sample_cal()
        cal.update(med=[60.25, 128.0, 123.5], mad=[10, 4.5, 6])
        feat = B.Feat(cal)
        rng = np.random.default_rng(432)
        frame = rng.integers(0, 256, (feat.hs, B.WS, 3), dtype=np.uint8)
        _, board, ink, blob, g, dark = feat.masks(frame)
        lab = B.cv2.cvtColor(frame, B.cv2.COLOR_BGR2LAB).astype(np.int16)
        expected = (np.abs(lab - feat.med) < feat.mad * [3, 3.5, 3.5]).all(axis=2)
        np.testing.assert_array_equal(board, expected)
        for binary in (board, np.zeros_like(board), np.ones_like(board)):
            row = feat._finalize(board, ink, binary, g, dark, np.zeros_like(board))
            arena = np.empty((5, feat.gh, feat.gw), np.uint8)
            packed = feat._finalize(board, ink, binary, g, dark, np.zeros_like(board), arena)
            for index, key in enumerate(("ink", "dark", "occ", "nb", "gray")):
                self.assertTrue(np.shares_memory(arena[index], packed[key]))
                np.testing.assert_array_equal(row[key], packed[key])
            cells = (feat.gh, B.GRID, feat.gw, B.GRID)
            for name, m in (("ink", ink & ~binary), ("dark", dark & ~binary),
                            ("occ", binary), ("nb", ~board)):
                np.testing.assert_array_equal(row[name], m.reshape(cells).sum((1, 3)))
            np.testing.assert_array_equal(row["gray"], g.reshape(cells).mean((1, 3)).astype(np.uint8))

    def test_cropped_dilation_matches_whole_frame(self):
        from render import _dilate_crop
        rng = np.random.default_rng(234)
        for size in (5, 71, 101):
            kernel = B.cv2.getStructuringElement(B.cv2.MORPH_ELLIPSE, (size, size))
            for density in (0, .0005, .5):
                mask = (rng.random((241, 407)) < density).astype(np.uint8)
                mask[80, 65] = 1
                expected = B.cv2.dilate(mask, kernel) != 0
                for rect in ((0, 0, 103, 102), (67, 62, 209, 190), (200, 130, 407, 241)):
                    x0, y0, x1, y1 = rect
                    np.testing.assert_array_equal(_dilate_crop(mask, kernel, rect), expected[y0:y1, x0:x1])

    def test_parallel_readers_split_only_at_existing_seek_and_retry_missing(self):
        import os
        from render import _frame_batches
        times = np.array([0, 1, 2, 3, 14, 15, 16, 29, 30, 31])
        ids = list(range(len(times)))
        args = ("v", {"fps": 25}, times, [[0]], [ids], False)
        def reader(v, cal, t, part, **kw):
            return dict.fromkeys(part, 1)
        with patch.dict(os.environ, BOARDSCAN_READERS="3"), patch("render.read_frames", side_effect=reader) as read:
            result = list(_frame_batches(*args))[0][1]
            self.assertEqual(list(result), ids)
            self.assertEqual(sorted(c.args[3][0] for c in read.call_args_list), [0, 4, 7])
            read.side_effect = lambda *a, **kw: {} if kw else reader(*a)
            self.assertEqual(list(_frame_batches(*args))[0][1], result)

    def test_prefetch_preserves_chunk_order_and_unique_ids(self):
        from render import _frame_batches
        with patch("render.read_frames", side_effect=lambda v, c, t, ids: ids):
            args = ("video", {}, None, [[0, 1], [2], [3]], [[3, 2], [2, 1], [0], [4, 4]])
            self.assertEqual(list(_frame_batches(*args, True)), list(_frame_batches(*args, False)))

    def test_feat_masks_skips_resize_for_prescaled_frame(self):
        cal = self._sample_cal()
        feat = B.Feat(cal)
        prescaled = np.full((feat.hs, B.WS, 3), 80, np.uint8)
        with patch.object(B.cv2, "resize", side_effect=AssertionError("预缩放帧不应再次 resize")):
            small, board, ink, blob, g, dark = feat.masks(prescaled)
        self.assertIs(small, prescaled)
        self.assertEqual(board.shape, (feat.hs, B.WS))
        self.assertEqual(g.shape, (feat.hs, B.WS))
        self.assertEqual(ink.shape, (feat.hs, B.WS))
        self.assertEqual(blob.shape, (feat.hs, B.WS))
        self.assertEqual(dark.shape, (feat.hs, B.WS))

    def test_process_batch_skips_ppt_and_static_frames_and_batches_classroom(self):
        cal = self._sample_cal(ppt_layout="pip")
        det = Mock()

        def fake_batch(imgs, batch_size=16):
            return [np.zeros(im.shape[:2], bool) for im in imgs]

        det.detect_person_masks_batch.side_effect = fake_batch
        feat = B.Feat(cal, det=det)

        ppt_fr = np.full((feat.hs, B.WS, 3), 230, np.uint8)
        cls_a = np.full((feat.hs, B.WS, 3), 50, np.uint8)
        cls_b = np.full((feat.hs, B.WS, 3), 90, np.uint8)
        # 1 张 PPT + 7 张相同教室帧（第 1 张检、2~6 复用 5 次、第 7 张强制复检）+ 1 张变化教室帧
        frames = [ppt_fr] + [cls_a] * 7 + [cls_b]
        state = {}
        res = feat.process_batch(frames, state)
        self.assertEqual(len(res), len(frames))
        det.detect_person_masks_batch.assert_called_once()
        passed_imgs = det.detect_person_masks_batch.call_args.args[0]
        self.assertEqual(len(passed_imgs), 3)

        # 检测器仅实现逐帧 detect() 时自动回退
        legacy_det = Mock(spec=["detect"])
        legacy_det.detect.return_value = []
        feat_legacy = B.Feat(cal, det=legacy_det)
        feat_legacy.process_batch([ppt_fr, cls_a, cls_b], {})
        self.assertEqual(legacy_det.detect.call_count, 2)

    def test_deliver_skips_person_detection_for_ppt_pages(self):
        cal = self._sample_cal(ppt_layout="sidebar")
        sc = {"t": np.array([0.0, 1.0, 2.0], np.float32)}
        pages = [
            {"mode": "ppt", "i0": 0, "i1": 1, "t0": 0.0, "t1": 1.0,
             "rect": [0, 0, 400, 300], "roi": 0, "band": 0, "cause": "slide", "cells": 100},
            {"mode": "classroom", "i0": 1, "i1": 2, "t0": 1.0, "t1": 2.0,
             "rect": [0, 0, 400, 300], "roi": 0, "band": 0, "cause": "erase", "cells": 100},
        ]
        fr1 = np.full((1080, 1920, 3), 220, np.uint8)
        fr2 = np.full((1080, 1920, 3), 60, np.uint8)
        det = Mock()
        det.detect_person_masks_batch.side_effect = (
            lambda imgs, batch_size=16: [np.zeros(im.shape[:2], bool) for im in imgs]
        )

        with tempfile.TemporaryDirectory() as tmp, \
                patch("render.paginate", return_value=pages), \
                patch("render.pick_views", return_value=[2]), \
                patch("render.read_frames", return_value={1: fr1, 2: fr2}), \
                patch("render.render_page", return_value=(fr2[:100, :100], np.ones((100, 100), bool))), \
                patch("render.dedup", return_value=[0, 1]), \
                patch("render.write_board_manifest"), \
                patch.object(B.cv2, "imwrite", return_value=True):
            B.deliver("dummy.mp4", cal, sc, Path(tmp), det=det, filter_screen=False)

        det.detect_person_masks_batch.assert_called_once()
        passed = det.detect_person_masks_batch.call_args.args[0]
        self.assertEqual(len(passed), 1)
        self.assertIs(passed[0], fr2)

        # 纯 PPT 页时不触发任何人形检测
        det_ppt = Mock()
        with tempfile.TemporaryDirectory() as tmp, \
                patch("render.paginate", return_value=[pages[0]]), \
                patch("render.read_frames", return_value={1: fr1}), \
                patch("render.dedup", return_value=[0]), \
                patch("render.write_board_manifest"), \
                patch.object(B.cv2, "imwrite", return_value=True):
            B.deliver("dummy.mp4", cal, sc, Path(tmp), det=det_ppt, filter_screen=False)
        det_ppt.detect_person_masks_batch.assert_not_called()

    def test_read_frames_uses_grab_for_nearby_and_set_for_far(self):
        cap = Mock()
        cap.grab.return_value = True
        dummy_frame = np.zeros((16, 16, 3), np.uint8)
        cap.read.return_value = (True, dummy_frame)
        cal = {"fps": 10.0}
        t = np.arange(200, dtype=np.float32)

        with patch.object(B.cv2, "VideoCapture", return_value=cap):
            out = B.read_frames("dummy.mp4", cal, t, [0, 3, 5, 100])

        self.assertEqual(sorted(out.keys()), [0, 3, 5, 100])
        self.assertEqual(cap.set.call_count, 2)
        self.assertEqual(cap.set.call_args_list[0].args, (B.cv2.CAP_PROP_POS_FRAMES, 0))
        self.assertEqual(cap.set.call_args_list[1].args, (B.cv2.CAP_PROP_POS_FRAMES, 1000))
        self.assertEqual(cap.grab.call_count, 29 + 19)
        cap.release.assert_called_once()

    def test_resolve_batch_size_adapts_cpu_vs_env(self):
        det_cpu = Mock(device="cpu")
        with patch.dict(B.os.environ, {}, clear=False):
            B.os.environ.pop("BOARDSCAN_BATCH_SIZE", None)
            self.assertEqual(B._resolve_batch_size(det_cpu), 4)
        with patch.dict(B.os.environ, {"BOARDSCAN_BATCH_SIZE": "12"}, clear=False):
            self.assertEqual(B._resolve_batch_size(det_cpu), 12)

    def test_calibrate_downscales_and_maps_rois_back_to_original_coords(self):
        cap = Mock()
        cap.get.side_effect = lambda prop: 1000 if prop == B.cv2.CAP_PROP_FRAME_COUNT else 25.0
        # 1920x1080 绿色黑板测试帧
        frame = np.full((1080, 1920, 3), (60, 100, 55), np.uint8)
        cap.read.return_value = (True, frame)

        seen_shapes = []

        def fake_detect_batch(imgs, batch_size=16, compute_occlusion=False):
            seen_shapes.extend([im.shape[:2] for im in imgs])
            out = []
            for im in imgs:
                h, w = im.shape[:2]
                m = np.zeros((h, w), bool)
                m[100:400, 100:800] = True
                board = Mock(is_board=True, label="blackboard", mask=m, bbox=(100, 100, 800, 400))
                out.append([board])
            return out

        det = Mock()
        det.detect_batch.side_effect = fake_detect_batch
        with patch.object(B.cv2, "VideoCapture", return_value=cap):
            cal = B.calibrate("dummy.mp4", det, k=4)

        self.assertIsNotNone(cal)
        self.assertEqual(cal["size"], [1920, 1080])
        self.assertEqual(len(seen_shapes), 4)
        self.assertTrue(all(sh == (540, 960) for sh in seen_shapes))
        self.assertEqual(cal["rois"], [[200, 200, 1600, 800]])

    def test_deliver_filters_screen_boards_in_memory_before_writing(self):
        cal = self._sample_cal(ppt_layout="sidebar")
        sc = {"t": np.array([0.0, 1.0, 2.0], np.float32)}
        pages = [
            # 主屏全高 PPT 页
            {"mode": "ppt", "i0": 0, "i1": 1, "t0": 0.0, "t1": 1.0,
             "rect": [0, 0, 720, 540], "roi": 0, "band": 0, "cause": "slide", "cells": 200},
            # 右栏翻拍假 PPT 页（应被内存态幕布过滤剔除，不写盘）
            {"mode": "ppt", "i0": 1, "i1": 2, "t0": 1.0, "t1": 2.0,
             "rect": [600, 20, 940, 260], "roi": 1, "band": 0, "cause": "slide", "cells": 120},
        ]
        fr = np.full((1080, 1920, 3), 220, np.uint8)
        with tempfile.TemporaryDirectory() as tmp, \
                patch("render.paginate", return_value=pages), \
                patch("render.read_frames", return_value={1: fr, 2: fr}), \
                patch("render.dedup", return_value=[0, 1]):
            rows = B.deliver("dummy.mp4", cal, sc, Path(tmp), det=None, filter_screen=True)
            written_pngs = list((Path(tmp) / "boards").glob("*.png"))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["board_id"], 0)
        self.assertEqual(len(written_pngs), 1)

    def test_render_page_aligns_vertically_shifted_sliding_blackboard(self):
        class FakeFeat:
            def __init__(self, cal):
                pass
            s = 1.0
            med = np.array([50, 128, 128])
            def masks(self, frame):
                z = np.zeros(frame.shape[:2], np.uint8)
                return frame, z, z, z, z, z

        H, W = 180, 260
        # 构造带清晰粉笔横/竖线的黑板
        clean = np.full((H, W, 3), 50, np.uint8)
        for y in (45, 90, 135):
            clean[y:y + 3, 25:235] = 220
        for x in (60, 120, 180):
            clean[35:145, x:x + 3] = 220

        # 底帧：中间一块被人挡住
        f0 = clean.copy()
        f0[75:115, 105:155] = 20
        m0 = np.zeros((H, W), bool)
        m0[75:115, 105:155] = True

        # 补洞帧：黑板整体向上微移 10px（即内容在 y-10 处，需下移 +10px 对齐底帧）
        f1 = np.full((H, W, 3), 50, np.uint8)
        f1[:-10, :] = clean[10:, :]
        m1 = np.zeros((H, W), bool)

        page = {"rect": [6, 6, W - 6, H - 6], "mode": "classroom"}
        with patch("render.Feat", FakeFeat):
            out, valid = B.render_page(page, [0, 1], {0: f0, 1: f1}, {}, {0: m0, 1: m1})

        # 被补洞区域中原来的 y=90 粉笔横线应对齐在原位置，无 10px 重影
        self.assertTrue(valid[90, 130])
        self.assertGreater(int(out[91, 130, 0]), 180)
        self.assertLess(int(out[81, 130, 0]), 80)

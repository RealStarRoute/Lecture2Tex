"""高速档的 CPU 排程、分栏临界值和逐帧一致性。无需模型或视频。"""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import boardscan
import calibrate
import mixed_capture
import render
import scanner


FAST = dict(BOARDSCAN_READERS="3", BOARDSCAN_PANEL_READERS="6", BOARDSCAN_RENDER_MAX_FRAMES="24",
            MIXED_BOARD_CAPTURE="1", L2T_CAPTURE_PREVIEW_DIR="")


class ScanOverlap(unittest.TestCase):
    def test_audio_preload_marker_only_once_on_long_scans(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, L2T_CAPTURE_PREVIEW_DIR=tmp):
            marker = Path(tmp) / "asr.prepare"
            progress = boardscan.CaptureProgress()
            progress.emit = Mock()
            for done, total in [(600, 1000), (12000, 18000), (3599, 6000)]:
                progress.scanning(done, total)
                self.assertFalse(marker.exists())
            progress.scanning(3600, 6000)
            self.assertTrue(marker.is_file())
            marker.unlink()
            progress.scanning(3700, 6000)
            self.assertFalse(marker.exists())
            with patch.object(Path, "touch", side_effect=PermissionError):
                boardscan.CaptureProgress().scanning(3800, 6000)

    def test_calibration_prefetch_preserves_slots_and_failed_seeks(self):
        rng = np.random.default_rng(70)
        frames = [rng.integers(0, 256, (40, 1920, 3), np.uint8) for _ in range(3)]
        cap = Mock()
        cap.get.side_effect = lambda prop: 900 if prop == cv2.CAP_PROP_FRAME_COUNT else 25
        cap.read.side_effect = [(False,None)]+[(True,f) for f in frames]
        progress = Mock()
        with patch.object(cv2, "VideoCapture", return_value=cap):
            n, fps, h, w, scale, sampled = calibrate.calibration_samples("mock", 4, progress=progress)
        self.assertEqual((n, fps, h, w, scale), (900, 25, 40, 1920, .5))
        self.assertEqual([c.args[1] for c in cap.set.call_args_list], [112,337,562,787])
        self.assertEqual([c.args for c in progress.call_args_list], [(1,4),(2,4),(3,4),(4,4)])
        cap.release.assert_called_once()
        for src, result in zip(frames, sampled, strict=True):
            np.testing.assert_array_equal(result, cv2.resize(src,(960,20),interpolation=cv2.INTER_AREA))

    def test_samples_overlap_loading_without_moving_model_thread(self):
        barrier = threading.Barrier(2, timeout=4)
        samples = object()
        def sample(*args, **kwargs):
            barrier.wait()
            return samples
        def load(*args, **kwargs):
            self.assertIs(threading.current_thread(), threading.main_thread())
            barrier.wait()
            return "detector"
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, FAST), \
                patch.object(boardscan, "calibration_samples", side_effect=sample), \
                patch("detect_board.load_detector", side_effect=load), \
                patch.object(boardscan, "calibrate", return_value=None) as check:
            boardscan.main(["mock", "--outdir", out])
            check.assert_called_once_with("mock", "detector", samples=samples)

    def test_sidebar_fast_path_and_thresholds_agree_with_first_winner(self):
        rng = np.random.default_rng(42)
        frames = [rng.integers(0, 256, (35, 960), np.uint8) for _ in range(5)]
        for light,dark in ((255,15),(190,120),(189,119),(190,119),(210,120),(211,121)):
            for adjustment in (-1,0,1):
                g = np.full((47,960), dark, np.uint8)
                g[:,:690] = light
                g[0,689:691] = np.clip(g[0,689:691].astype(int) + adjustment, 0, 255)
                frames.append(g)
        frames.append(np.full((23,730), 125, np.uint8))
        for frame in frames:
            self.assertEqual(scanner._sidebar_present(frame), calibrate._is_sidebar_ppt_frame(frame)[0])

    def test_layout_checked_once_even_when_person_detection_is_forced(self):
        cal = dict(size=[960,80], rois=[[0,0,960,80]], med=[60]*3, mad=[10]*3, ppt_layout="sidebar")
        feat = scanner.Feat(cal, Mock())
        frame = np.full((80,960,3), 80, np.uint8)
        frame[:,:660] = 210
        frame[40:44,100:200] = 50
        with patch.dict(os.environ, BOARDSCAN_SKIP_PPT_PERSON="0"), \
                patch.object(feat, "person_batch", return_value=[np.ones((80,960), bool)]), \
                patch.object(feat, "_is_ppt_frame", wraps=feat._is_ppt_frame) as check:
            row, = feat.process_batch([frame], {})
        self.assertEqual(check.call_count, 1)
        self.assertTrue(row["dark"].any())  # 强制人形遮挡仍须保留 PPT 暗笔画。

    def test_mix_overlaps_and_uses_filtered_slides(self):
        sc = dict(gray=np.zeros((1,20,48),np.uint8), t=np.array([3.]))
        image = np.zeros((24,30,3),np.uint8)
        started = threading.Event()
        def collect(*args):
            started.set()
            yield dict(t_start=1.,t_picked=3.,t_done=3.,mode="classroom"), image
        def panels(video, sc, cal, pages):
            yield from mixed_capture.extra_pages(sc, cal, Mock(side_effect=AssertionError()), pages)
        def primary(*args):
            self.assertTrue(started.wait(timeout=3))
            return [dict(mode="ppt", image="boards/slide.png", t_start=1., t_done=4.)], [b"slide"]
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, FAST), \
                patch.object(render, "_render_primary", side_effect=primary), \
                patch.object(mixed_capture, "collect", side_effect=collect), \
                patch.object(mixed_capture, "video_pages", side_effect=panels):
            rows = render.deliver("mock", dict(size=[1920,1080]), sc, Path(out))
            self.assertEqual(rows[0]["slide"], rows[1]["image"])
            self.assertEqual((Path(out)/rows[0]["image"]).read_bytes(), render._encode_png_fast(image))
            with patch.dict(os.environ, BOARDSCAN_RENDER_MAX_FRAMES="16"):
                self.assertEqual(render.deliver("mock", dict(size=[1920,1080]), sc, Path(out)), rows)

    def test_mix_releases_waiter_on_failure_and_propagates_both_errors(self):
        from concurrent.futures import CancelledError
        cancelled = threading.Event()
        def pending(video, sc, cal, ready):
            try:
                ready.result(timeout=3)
            except CancelledError:
                cancelled.set()
            return []
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, FAST), \
                patch.object(render, "_render_primary") as primary, \
                patch.object(render, "_render_panels", side_effect=pending) as panels:
            args = ("mock", dict(size=[1920,1080]), dict(gray=[1]), Path(out))
            primary.side_effect = RuntimeError("primary failure")
            with self.assertRaisesRegex(RuntimeError, "primary failure"):
                render.deliver(*args)
            self.assertTrue(cancelled.is_set())
            primary.side_effect = None
            primary.return_value = ([],[])
            panels.side_effect = RuntimeError("mix failure")
            with self.assertRaisesRegex(RuntimeError, "mix failure"):
                render.deliver(*args)
            self.assertFalse((Path(out)/"boards.json").exists())

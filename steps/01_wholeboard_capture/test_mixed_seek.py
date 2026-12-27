"""同屏 CPU 取帧的顺序、采样时刻与定位回退。无需视频或 GPU。"""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import mixed_capture as mc


class Decoder:
    def __init__(self, fail="", fps=25):
        self.fps = fps
        self.fail = fail
        self.pos = 0
        self.seeks = []
        self.grabs = 0
        self.released = False
        self.advanced = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self.pos + (self.advanced and self.fail == "position")
        if prop == cv2.CAP_PROP_POS_MSEC:
            return 1000*(self.pos-1)/self.fps + (90 if self.fail == "timestamp" else 0)
        raise AssertionError(prop)

    def set(self, prop, ms):
        assert prop == cv2.CAP_PROP_POS_MSEC
        self.seeks.append(ms)
        self.pos = int(ms*self.fps/1000 + .5)
        self.advanced = False
        return True

    def grab(self):
        self.grabs += 1
        if self.fail == "error":
            raise cv2.error("bad frame")
        self.pos += 1
        self.advanced = True
        return self.fail != "grab"

    def read(self):
        self.pos += 1
        if self.fail == "all" or self.advanced and self.fail == "read":
            return False, None
        return True, self.pos-1

    def release(self):
        self.released = True


class PanelSeekTests(unittest.TestCase):
    def test_sniff_actual_stream_without_trusting_suffix(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "lecture.mp4")
            self.assertFalse(mc._transport_stream(path))
            for header in (b"", b"G"+bytes(187), b"ftyp"+bytes(188*5)):
                path.write_bytes(header)
                self.assertFalse(mc._transport_stream(path))
            path.write_bytes((b"G"+bytes(187))*5)
            self.assertTrue(mc._transport_stream(path))

    def simulate(self, *, count=53, fail="", transport=True, size=(1920, 1080), fps=25):
        decoders = [Decoder()] + [Decoder(fail, fps) for _ in range(6)]
        sc = dict(gray=[0], t=np.arange(count)*4.0)
        def collect(sc, cal, read, pages, read_many):
            yield from read_many(list(range(count)))

        with (patch.dict(os.environ, BOARDSCAN_READERS="3", BOARDSCAN_PANEL_READERS="6"),
              patch.object(cv2, "CAP_PROP_N_THREADS", 70, create=True),
              patch.object(cv2, "VideoCapture", side_effect=decoders),
              patch.object(mc, "_transport_stream", return_value=transport),
              patch.object(mc, "layouts", return_value=[True]),
              patch.object(mc, "extra_pages", side_effect=collect)):
            result = list(mc.video_pages("lecture", sc, dict(size=size, fps=fps), []))
        self.assertEqual(result, [i*4*fps for i in range(count)])
        self.assertTrue(all(d.released for d in decoders if d.seeks))
        return decoders

    def test_six_readers_keep_original_order_across_multiple_groups_and_tail(self):
        readers = self.simulate()
        self.assertEqual(sum(len(d.seeks) for d in readers), 14)
        self.assertEqual(sum(d.grabs for d in readers), (53-14)*99)
        self.assertEqual(readers[0].seeks, [])

    def test_frame_or_time_drift_and_decoder_failures_repeat_original_seek(self):
        for error in ("timestamp", "position", "grab", "read", "error", "all"):
            with self.subTest(error=error):
                readers = self.simulate(count=24, fail=error)
                self.assertEqual(sum(len(d.seeks) for d in readers[1:]), 24)
                self.assertEqual(len(readers[0].seeks), 24 if error == "all" else 0)

    def test_mp4_large_high_fps_and_short_sequences_keep_single_seeks(self):
        for opts in (dict(transport=False), dict(size=(3840,2160)), dict(fps=50), dict(count=8)):
            with self.subTest(options=opts):
                readers = self.simulate(**opts)
                self.assertEqual(sum(d.grabs for d in readers), 0)

    def test_unsafe_jump_does_not_walk_a_long_distance(self):
        decoder = Decoder()
        decoder.pos = 100
        self.assertIsNone(mc._advance_panel(decoder, 12, 25))
        self.assertIsNone(mc._advance_panel(decoder, 1, 25))
        self.assertEqual(decoder.grabs, 0)


if __name__ == "__main__":
    unittest.main()

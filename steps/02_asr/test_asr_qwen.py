"""Qwen3-ASR 与独立音频/VAD 模块（asr_audio.py）单元测试（零 Whisper 依赖）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import asr_audio  # noqa: E402
import asr_qwen  # noqa: E402


class AsrAudioTest(unittest.TestCase):
    def test_silero_vad_asset_exists(self):
        self.assertTrue(asr_audio.SILERO_VAD_PATH.is_file())
        self.assertGreater(asr_audio.SILERO_VAD_PATH.stat().st_size, 500_000)

    def test_normalize_loudness_preserves_float32_and_prevents_clipping(self):
        t = np.linspace(0, 1.0, 16000, dtype=np.float32)
        quiet = (0.01 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        out, gain_db = asr_audio._normalize_loudness(quiet)
        self.assertEqual(out.dtype, np.float32)
        self.assertGreater(gain_db, 0.0)
        self.assertLessEqual(float(np.abs(out).max()), 1.0)

    def test_normalize_loudness_silence_noop(self):
        zeros = np.zeros(16000, dtype=np.float32)
        out, gain_db = asr_audio._normalize_loudness(zeros)
        self.assertEqual(gain_db, 0.0)
        self.assertEqual(float(np.abs(out).max()), 0.0)

    def test_segment_repeat_detection_and_transcript_srt(self):
        s_bad = asr_audio.Segment(0.0, 2.0, "双射,双射,双射")
        s_ok = asr_audio.Segment(2.0, 4.5, "Eigenvalues and eigenvectors.")
        self.assertEqual(s_bad.suspect_reason(), "repeat2")
        self.assertEqual(s_ok.suspect_reason(), "")
        tr = asr_audio.Transcript(text="...", segments=[s_ok], language="en", duration=4.5)
        srt = tr.to_srt()
        self.assertIn("00:00:02,000 --> 00:00:04,500", srt)
        self.assertIn("Eigenvalues and eigenvectors.", srt)


class AsrQwenHelpersTest(unittest.TestCase):
    def test_normalize_req_language(self):
        self.assertIsNone(asr_qwen._normalize_req_language("auto"))
        self.assertIsNone(asr_qwen._normalize_req_language(""))
        self.assertEqual(asr_qwen._normalize_req_language("en"), "English")
        self.assertEqual(asr_qwen._normalize_req_language("zh"), "Chinese")
        self.assertEqual(asr_qwen._normalize_req_language("English"), "English")

    def test_split_sentences_chinese_and_english(self):
        zh = asr_qwen.split_sentences("第一句讲域。第二句讲数域！")
        self.assertEqual(zh, ["第一句讲域。", "第二句讲数域！"])
        en = asr_qwen.split_sentences("Pi is about 3.14 today. Next we prove linearity.")
        self.assertEqual(en, ["Pi is about 3.14 today.", "Next we prove linearity."])


if __name__ == "__main__":
    unittest.main()

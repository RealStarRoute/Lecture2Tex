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
    def test_boundary_repair_preserves_text_and_valid_segments(self):
        segments = [asr_qwen.Segment(a,b,str(i)) for i,(a,b) in enumerate(
            [(0.0101,.4),(.45,.45),(.5,1.2),(1,1.5),(1.5,1.5),(1.5,1.5)])]
        asr_qwen.repair_boundaries(segments,1.5)
        self.assertEqual(segments[0].start,.0101)
        self.assertEqual("".join(s.text for s in segments),"012345")
        self.assertTrue(all(s.start < s.end <= 1.5 for s in segments))
        self.assertTrue(all(a.end <= b.start for a,b in zip(segments,segments[1:])))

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

    def test_speech_chunks_reuses_precomputed_spans_without_second_vad(self):
        from unittest.mock import patch

        audio = np.zeros(16000 * 10, dtype=np.float32)
        spans = [{"start": 0, "end": 16000 * 3}, {"start": 16000 * 6, "end": 16000 * 9}]
        with patch.object(asr_qwen, "_speech_spans", side_effect=AssertionError("不应重复调用 VAD")):
            chunks = asr_qwen.speech_chunks(audio, spans=spans)
        self.assertEqual(len(chunks), 2)
        self.assertAlmostEqual(chunks[0].start, 0.0)
        self.assertAlmostEqual(chunks[0].end, 3.0)
        self.assertAlmostEqual(chunks[1].start, 6.0)
        self.assertAlmostEqual(chunks[1].end, 9.0)

    def test_transcribe_runs_vad_once_and_aligns_sorted_preserving_chronology(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        audio = np.full(16000 * 20, 0.05, dtype=np.float32)
        # 故意构造「先长后短」两段，验证对齐按时长排序，但最终输出仍按时间顺序
        spans = [
            {"start": 0, "end": 16000 * 10},       # chunk 0: 10s
            {"start": 16000 * 14, "end": 16000 * 16},  # chunk 1: 2s
        ]
        align_order_texts: list[list[str]] = []

        class FakeAligner:
            class aligner_processor:
                @staticmethod
                def encode_timestamp(s, lang):
                    return (list(s), None)

            def align(self, audio, text, language):
                align_order_texts.append(list(text))
                out = []
                for t in text:
                    items = [SimpleNamespace(start_time=0.0, end_time=1.0) for _ in t]
                    out.append(SimpleNamespace(items=items))
                return out

        fake_model = Mock()
        fake_model.forced_aligner = FakeAligner()
        # transcribe 按时长排序：先短(chunk 1)后长(chunk 0)
        fake_model.transcribe.side_effect = lambda audio, context, language: [
            SimpleNamespace(text="短句。" if len(w[0]) < 16000 * 5 else "长句。", language="Chinese")
            for w in audio
        ]

        asr = asr_qwen.QwenASR(batch_size=8)
        asr._model = fake_model

        with patch.object(asr_qwen, "_decode_audio", return_value=audio), \
                patch.object(asr_qwen, "_speech_spans", return_value=spans) as mock_vad:
            tr = asr.transcribe("dummy.mp4", normalize=True)

        # 只跑一次 VAD
        mock_vad.assert_called_once()
        # 对齐时按时长升序（先短句、后长句）合并为一批
        self.assertEqual(align_order_texts, [["短句。", "长句。"]])
        # 最终 segments 保持时间先后顺序（chunk 0 在前，chunk 1 在后）
        self.assertEqual([s.text for s in tr.segments], ["长句。", "短句。"])
        self.assertLess(tr.segments[0].start, tr.segments[1].start)

    def test_effective_batch_size_caps_on_8gb_gpu_only(self):
        # 8–10 GiB 卡：长上下文或超长块降为 8，短上下文/短块可跑 16
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, max_dur=28.0, max_ctx_chars=800), 8)
        self.assertEqual(asr_qwen._effective_batch_size(16, 10.0, max_dur=10.0, max_ctx_chars=500), 8)
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, max_dur=15.0, max_ctx_chars=120), 16)
        self.assertEqual(asr_qwen._effective_batch_size(4, 7.93, max_dur=28.0, max_ctx_chars=800), 4)
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, strict=True), 16)
        self.assertEqual(asr_qwen._effective_batch_size(16, 16.0), 16)
        self.assertEqual(asr_qwen._effective_batch_size(16, None), 16)

    def test_pack_batches_adapts_to_chunk_weight_on_8gb_gpu(self):
        # 前 16 块轻负载（10s, 50字）→ 1 批 16；后 10 块重负载（28s, 800字）→ 8 + 2
        chunks = [asr_qwen.Chunk(0.0, 10.0)] * 16 + [asr_qwen.Chunk(0.0, 28.0)] * 10
        ctxs = ["短上下文"] * 16 + ["长" * 800] * 10
        batches = asr_qwen._pack_batches(list(range(26)), chunks, lambda i: ctxs[i], 16, 7.93)
        self.assertEqual([len(b) for b in batches], [16, 8, 2])

    def test_staged_aligner_unloads_asr_before_loading_aligner(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        audio = np.full(16000 * 12, 0.05, dtype=np.float32)
        spans = [
            {"start": 0, "end": 16000 * 4},
            {"start": 16000 * 6, "end": 16000 * 9},
        ]
        events: list[str] = []

        class FakeAligner:
            class aligner_processor:
                @staticmethod
                def encode_timestamp(s, lang):
                    return (list(s), None)

            def align(self, audio, text, language):
                events.append(f"align:{len(text)}")
                return [
                    SimpleNamespace(items=[SimpleNamespace(start_time=0.0, end_time=1.0) for _ in t])
                    for t in text
                ]

        fake_model = Mock()
        fake_model.forced_aligner = None
        fake_model.transcribe.side_effect = lambda audio, context, language: (
            events.append(f"asr:{len(audio)}") or [
                SimpleNamespace(text=f"句{i}。", language="Chinese") for i in range(len(audio))
            ]
        )

        asr = asr_qwen.QwenASR(batch_size=8, staged_aligner=True)
        asr._model = fake_model
        asr._total_gib = 7.93

        def fake_load_aligner():
            # 验证加载对齐器时 ASR 主模型已先卸载释放显存
            self.assertIsNone(asr._model)
            events.append("load_aligner")
            return FakeAligner()

        with patch.object(asr_qwen, "_decode_audio", return_value=audio), \
                patch.object(asr_qwen, "_speech_spans", return_value=spans), \
                patch.object(asr_qwen, "_release_cuda_memory", side_effect=lambda: events.append("release")), \
                patch.object(asr, "_load_aligner", side_effect=fake_load_aligner):
            tr = asr.transcribe("dummy.mp4", normalize=False)

        self.assertEqual(events, ["asr:2", "release", "load_aligner", "align:2", "release"])
        self.assertEqual(len(tr.segments), 2)
        self.assertLess(tr.segments[0].start, tr.segments[1].start)


if __name__ == "__main__":
    unittest.main()

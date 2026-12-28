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
    def test_vad_batch_preserves_context_and_state(self):
        class Encoder:
            def run(self, names, feed):
                np.testing.assert_array_equal(feed["h"], np.full_like(feed["h"], len(chunks)))
                np.testing.assert_array_equal(feed["c"], np.full_like(feed["c"], -len(chunks)))
                chunks.append(feed["input"].copy())
                return feed["input"][:, -1], feed["h"] + 1, feed["c"] - 1

        model = object.__new__(asr_audio.SileroVADModel)
        model.session = Encoder()
        chunks = []
        frames = np.arange(20001 * 8, dtype=np.float32).reshape(-1, 8)
        result = model(frames.ravel(), num_samples=8, context_size_samples=2)
        self.assertEqual([len(c) for c in chunks], [10000, 10000, 1])
        prefixes = np.roll(frames[:, -2:], 1, axis=0)
        prefixes[0] = 0
        np.testing.assert_array_equal(np.concatenate(chunks), np.column_stack((prefixes,frames)))
        np.testing.assert_array_equal(result, frames[:, -1])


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

    def test_audio_preparation_waits_for_board_gpu_release(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import os
        with TemporaryDirectory() as folder, patch.dict(os.environ, JIXUE_ASR_OCR_BARRIER=folder):
            pending = Path(folder, "capture_pending")
            pending.touch()
            with patch.object(asr_qwen.time, "sleep", side_effect=lambda _: pending.unlink()) as sleep:
                asr_qwen._wait_for_capture()
            sleep.assert_called_once()
            pending.touch()
            Path(folder, "failed").touch()
            with self.assertRaises(RuntimeError):
                asr_qwen._wait_for_capture()

    def test_preload_requires_current_ocr_and_rejects_old_copy(self):
        from types import SimpleNamespace
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import os
        with TemporaryDirectory() as folder, patch.dict(os.environ, JIXUE_ASR_OCR_BARRIER=folder):
            root = Path(folder)
            data = root / "first.json"
            args = SimpleNamespace(ocr=str(data), ocr_scope="local", hotwords_file=None, hotwords=None,
                                   no_terms_with_ocr=True, no_lecture_terms=True, context="")
            data.write_text('{"lines":[]}', encoding="utf8")
            (root/"failed").touch()
            with self.assertRaises(RuntimeError):
                asr_qwen._prepare_context(args)
            (root/"failed").unlink()
            data.write_text('{"lines":[{"image":"a","t_done":5,"text":"德拜模型"}]}', encoding="utf8")
            (root/"ready").touch()
            callback, info = asr_qwen._prepare_context(args)
            self.assertEqual(info["ocr_context"], "local")
            self.assertIn("德拜模型", callback(asr_qwen.Chunk(0, 3)))
            data.unlink()
            with self.assertRaises(RuntimeError):
                asr_qwen._prepare_context(args)

    def test_inference_scope_preserves_context_alignment_and_progress(self):
        from contextlib import contextmanager, redirect_stdout
        from io import StringIO
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        active = False

        @contextmanager
        def inference_mode():
            nonlocal active
            self.assertFalse(active)
            active = True
            try:
                yield
            finally:
                active = False

        def run(device, gpu, failure=""):
            attempts = []
            def align(audio, text, language):
                self.assertFalse(active)
                self.assertEqual(text, ["声速。", "声速。"])
                return [SimpleNamespace(items=[SimpleNamespace(start_time=0.1, end_time=0.9)
                                              for _ in phrase]) for phrase in text]

            processor = SimpleNamespace(encode_timestamp=lambda text, lang: (list(text), None))
            model = Mock(forced_aligner=SimpleNamespace(align=align, aligner_processor=processor))
            engine = asr_qwen.QwenASR(device=device, batch_size=1, aligner=None)
            engine._model = model

            def recognize(audio, context, language):
                attempts.append((active, context[0], len(audio[0][0]), language, model.max_new_tokens))
                if failure and active:
                    raise RuntimeError(failure)
                return [SimpleNamespace(text="声速。", language="Chinese")]

            model.transcribe.side_effect = recognize
            stream = StringIO()
            spans = [{"start": 0, "end": 3*16000}, {"start": 6*16000, "end": 7*16000}]
            with (patch.dict(asr_qwen.os.environ, L2T_GPU_ECONOMY=gpu, ASR_MEMLOG=""),
                  patch.object(asr_qwen, "_torch", SimpleNamespace(inference_mode=inference_mode)),
                  patch.object(asr_qwen, "_decode_audio", return_value=np.zeros(8*16000, np.float32)),
                  patch.object(asr_qwen, "_speech_spans", return_value=spans), redirect_stdout(stream)):
                transcript = engine.transcribe("dummy", normalize=False,
                                               context=lambda chunk: f"本题 {chunk.start} " + "波" * 340)
            self.assertFalse(active)
            self.assertIn("  转写 2/2 块", stream.getvalue().splitlines())
            pieces = [(s.text, s.start, s.end) for s in transcript.segments]
            return pieces, attempts

        baseline, original = run("cuda:0", "0")
        self.assertEqual([x[0] for x in original], [False, False])
        self.assertEqual(run("cpu", "1"), (baseline, original))
        fast, attempts = run("cuda:0", "1")
        self.assertEqual(fast, baseline)
        self.assertEqual(attempts, [(True, *x[1:]) for x in original])
        restored, calls = run("cuda:0", "1", "Inference tensors do not track version counter.")
        self.assertEqual(restored, baseline)
        self.assertEqual(calls, [attempts[0], *original])
        with self.assertRaisesRegex(RuntimeError, "unexpected"):
            run("cuda:0", "1", "unexpected")

    def test_batch_oom_only_retries_unfinished_chunks_and_keeps_order(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        chunks = [asr_qwen.Chunk(i * 3, i * 3 + 2) for i in range(6)]
        audio = np.zeros(19 * 16000, dtype=np.float32)
        engine = asr_qwen.QwenASR(aligner=None, batch_size=2)
        engine._model = Mock(forced_aligner=None)
        calls = []
        def fake(audio, context, language):
            calls.append(context)
            if len(calls) == 2:
                raise RuntimeError("CUDA out of memory.")
            return [SimpleNamespace(text="测试"+word+"。", language="Chinese") for word in context]
        engine._model.transcribe.side_effect = fake
        with patch.object(asr_qwen,"_decode_audio",return_value=audio), \
             patch.object(asr_qwen,"_speech_spans",return_value=[]), \
             patch.object(asr_qwen,"speech_chunks",return_value=chunks), \
             patch.object(asr_qwen,"_release_cuda_memory"):
            tr = engine.transcribe("dummy", normalize=False,
                                   prepare_context=lambda: lambda c: str(c.start))
        self.assertEqual(calls, [["0","3"],["6","9"],["6"],["9"],["12"],["15"]])
        self.assertEqual(len(tr.segments), 6)

    def test_partial_batch_and_alignment_oom_preserve_every_chunk(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        engine = asr_qwen.QwenASR(batch_size=2)
        engine._model = Mock()
        chunks = [asr_qwen.Chunk(i*3,i*3+2) for i in range(4)]
        def transcribe(audio, context, language):
            return [SimpleNamespace(text=f"句子{context[-1]}。", language="Chinese")]
        engine._model.transcribe.side_effect = transcribe
        align = engine._model.forced_aligner.align
        align.side_effect = [RuntimeError("CUDA out of memory.")] + [[] for _ in range(6)]
        with (patch.object(asr_qwen, "_decode_audio", return_value=np.zeros(13*16000, dtype=np.float32)),
              patch.object(asr_qwen, "_speech_spans", return_value=[]),
              patch.object(asr_qwen, "speech_chunks", return_value=chunks),
              patch.object(asr_qwen, "_release_cuda_memory") as release,
              patch.dict(asr_qwen.os.environ, ASR_ALIGN_BATCH="4", ASR_BATCH_STRICT="0")):
            tr = engine.transcribe("dummy", normalize=False, context=lambda c: str(c.start))
        release.assert_called_once()
        self.assertEqual([len(c.kwargs["audio"]) for c in align.call_args_list], [4, 2, 1, 1, 2, 1, 1])
        self.assertEqual([(s.start,s.end,s.text) for s in tr.segments],
                         [(c.start,c.end,f"句子{c.start}。") for c in chunks])

    def test_focused_context_prioritizes_current_and_preserves_long_pages(self):
        old = asr_qwen.BoardText(0, 50, "过往课件" * 90)
        now = asr_qwen.BoardText(302, 350, "等容热容量")
        future = asr_qwen.BoardText(352, 366, "定压热容")
        boards = [old, now, now, future]
        self.assertEqual(asr_qwen.local_ocr_text(boards, 320, 340, focused=True), "等容热容量；定压热容")
        self.assertTrue(asr_qwen.local_ocr_text(boards, 10, 20, focused=True).startswith(old.text))
        self.assertIn(old.text, asr_qwen.local_ocr_text(boards, 320, 340))
        self.assertEqual(asr_qwen.local_ocr_text([], 1, 2, focused=True), "")

    def test_memory_before_loading_preserves_headroom(self):
        for gib, limit in [(4.8, 4), (6.0, 8), (6.4, 12), (6.8, 16), (8, 16)]:
            self.assertEqual(asr_qwen._available_batch_size(16, int(gib*2**30)), limit)
            self.assertEqual(asr_qwen._available_batch_size(3, int(gib*2**30)), 3)

    def test_effective_batch_size_caps_on_8gb_gpu_only(self):
        # 8–10 GiB 卡：单项中长降至 12，长提示或两项均高降至 8。
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, max_dur=28, max_ctx_chars=280), 12)
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, max_dur=21, max_ctx_chars=400), 12)
        self.assertEqual(asr_qwen._effective_batch_size(16, 7.93, max_dur=28, max_ctx_chars=400), 8)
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

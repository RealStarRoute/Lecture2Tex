"""云端转写回归，使用合成语音块，不访问模型服务。"""
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import asr_api as api


class CloudAsrTest(unittest.TestCase):
    def test_empty_choices_retry_and_record(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "calls.jsonl"
            responses = [io.BytesIO(b'{"choices":[]}'),
                         io.BytesIO(b'{"choices":[{"message":{"content":"test"}}],"usage":{"prompt_tokens":8}}')]
            with patch.dict(os.environ, LECTURE_API_USAGE_LOG=str(log)), \
                    patch.object(api.gateway_access, "open_request", side_effect=responses) as call, \
                    patch.object(api.time, "sleep"):
                text, usage = api._call_asr_chunk(b"audio", url="https://example.invalid",
                                                  model="mock", api_key="", context="")
            self.assertEqual((text, usage["prompt_tokens"], call.call_count), ("test", 8, 2))
            self.assertEqual(len(log.read_text().splitlines()), 2)

    def test_empty_chunk_never_replaces_cache(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "asr.json"
            target.write_bytes(b"previous")
            with patch.object(api, "decode_audio_16k", return_value=np.ones(16000)), \
                    patch.object(api, "build_speech_chunks", return_value=[(0, 16000)]), \
                    patch.object(api, "_call_asr_chunk", return_value=("", {})), \
                    self.assertRaises(ValueError):
                api.transcribe_file(Path("test.wav"), json_out=target)
            self.assertEqual(target.read_bytes(), b"previous")

    def test_sentence_boundary_tracks_real_pause(self):
        audio = np.repeat([0.1, 0.0, 0.0, 0.1, 0.1, 0.1], api.SR)
        a, b = api._chunk_to_segments("第一句。第二句。", 10, 16, audio)
        self.assertAlmostEqual(a.end, 12.0, places=1)
        self.assertEqual(a.end, b.start)
        self.assertEqual(b.end, 16)

    def test_pause_is_not_counted_as_speech(self):
        spans = [dict(start=0, end=16000), dict(start=64000, end=80000)]
        with patch.object(api, "_bundled_speech_timestamps", return_value=spans):
            self.assertEqual(api.build_speech_chunks(np.ones(80000)), [(0, 16000), (64000, 80000)])

    def test_mac_local_first_with_filetrans_fallback(self):
        import mac_sense
        import filetrans
        result = dict(usage=dict(seconds=1), sentences=[
            dict(begin_time=130, end_time=914, text="云端。")])
        with patch.dict(os.environ, ASR_MODE="filetrans", JIXUE_SENSE_DIR="test",
                        JIXUE_MAC_AUDIO_STREAM="0"), \
                patch.object(api.sys, "platform", "darwin"), \
                patch.object(api, "decode_audio_16k", return_value=np.ones(api.SR)), \
                patch.object(api.subprocess, "check_output", return_value=b"sample"), \
                patch.object(filetrans, "recognize", return_value=result) as cloud, \
                patch.object(mac_sense, "recognize", return_value=[(.1, .9, "本地。")]) as local:
            self.assertEqual(api.transcribe_file(Path("test.mp4")).text, "本地。")
            cloud.assert_not_called()
            local.side_effect = ValueError("bad timestamps")
            self.assertEqual(api.transcribe_file(Path("test.mp4")).text, "云端。")
            cloud.assert_called_once()

    def test_sense_terms(self):
        import mac_sense
        self.assertFalse(mac_sense.usable_text("。！"))
        text = "".join(chr(0x4e00+i) for i in range(40))
        ocr = {"lines": [{"text": text}]*4}
        self.assertTrue(mac_sense.weak_vocabulary(ocr, "无关"))
        self.assertFalse(mac_sense.weak_vocabulary(ocr, text*2))
        self.assertFalse(mac_sense.weak_vocabulary({"lines": []}, ""))

    def test_sense_watermark_and_short_terms(self):
        import mac_sense as ms
        notice = "课堂教学视频受知识产权保护,未经北京大学授权,不得翻录转载,违者追究法律责任"
        self.assertFalse(ms.weak_vocabulary({"lines": [{"text": notice}]*6}, ""))
        self.assertTrue(ms.weak_vocabulary({"lines": [{"text": notice+"熵"}]*6}, "混合商"*14))
        self.assertEqual(ms.correct("卡洛循环的等商过程与热熔胶"), "卡诺循环的等熵过程与热熔胶")

    def test_sense_term_alignment_requires_board_evidence_and_preserves_times(self):
        import json
        import mac_sense as ms
        ocr = {"lines": [{"text": "热力学 熵变 熵增 二阶导数"}]*6}
        text = "热温商、商品、信息商、商变、二阶倒数。"
        tr = dict(text=text, asr={"model":"sensevoice-small-int8"},
                  segments=[dict(start=5.,end=8.5,text=text)])
        self.assertEqual(ms.align_terms({"lines":[]},tr),0)
        self.assertEqual(ms.align_terms(ocr,tr),1)
        self.assertEqual(ms.align_terms(ocr,tr),0)
        self.assertEqual(tr["text"], "热温商、商品、信息商、熵变、二阶导数。")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"asr.json"
            sub = Path(folder)/"lecture.srt"
            ms.save_aligned(tr,path,sub)
            self.assertEqual(json.loads(path.read_text("utf8")),tr)
            self.assertIn("00:00:05,000 --> 00:00:08,500\n"+tr["text"],sub.read_text("utf8"))
        self.assertTrue(ms.weak_vocabulary(ocr, "熵"*36+"商"*81))
        self.assertFalse(ms.weak_vocabulary(ocr, "热温商"*20+"熵变"*2))

    def test_sense_boundaries(self):
        import mac_sense
        from types import SimpleNamespace
        audio = np.ones(api.SR * 59 + 71, dtype=np.float32)
        windows = list(mac_sense.windows(audio))
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], len(audio))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(windows, windows[1:])))
        r = SimpleNamespace(text="甲。乙。", tokens=list("甲。乙。"), timestamps=[.1, .2, .8, .9])
        a, b = mac_sense.sentences(r, 12, 13)
        self.assertEqual(a[0], 12.1)
        self.assertLessEqual(a[1], b[0])
        self.assertEqual(b, (12.8, 13, "乙。"))
        r.timestamps[1] = 1.3
        with self.assertRaises(ValueError):
            mac_sense.sentences(r, 12, 13)

    def test_filetrans_uses_real_timestamps(self):
        result = dict(usage=dict(seconds=1), sentences=[
            dict(begin_time=0, end_time=0, text="嗯。"),
            dict(begin_time=130, end_time=914, text="测试。")])
        with patch.dict(os.environ, ASR_MODE="filetrans"), \
                patch.object(api, "decode_audio_16k", return_value=np.ones(api.SR)), \
                patch.object(api.subprocess, "check_output", return_value=b"mp3"), \
                patch("filetrans.recognize", return_value=result):
            tr = api.transcribe_file(Path("test.mp3"))
            self.assertEqual([(s.start, s.end) for s in tr.segments], [(0.13, 0.914)])
            result["sentences"][1]["end_time"] = 120
            with self.assertRaises(ValueError):
                api.transcribe_file(Path("test.mp3"))

    def test_filetrans_point_reply(self):
        result = dict(usage=dict(seconds=1), sentences=[
            dict(begin_time=321, end_time=321, text="是吧？")])
        with patch.dict(os.environ, ASR_MODE="filetrans"), patch.object(
                api, "decode_audio_16k", return_value=np.ones(api.SR)), patch.object(
                api.subprocess, "check_output", return_value=b"mp3"), patch(
                "filetrans.recognize", return_value=result):
            seg = api.transcribe_file(Path("test.mp3")).segments[0]
            self.assertEqual((seg.start, seg.end, seg.text), (0.321, 0.322, "是吧？"))

    def test_upload_retry_submits_only_once(self):
        import filetrans
        events = []
        def invoke(mode, key):
            events.append(mode)
            return {} if mode == "policy" else {"url": "https://example.invalid"}
        with patch.object(filetrans, "upload", side_effect=[filetrans.requests.Timeout(), "key"]), patch.object(
                filetrans.time, "sleep"), patch.object(filetrans.http, "get") as fetch:
            fetch.return_value.json.return_value = {"transcripts": [{"sentences": []}]}
            filetrans.recognize(b"audio", invoke)
        self.assertEqual(events, ["policy", "policy", "submit"])

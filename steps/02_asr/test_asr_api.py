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
    def test_filetrans_metered_once_even_when_download_fails(self):
        import filetrans, json
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"usage.jsonl"
            with patch.dict(os.environ, dict(LECTURE_API_USAGE_LOG=str(path),
                    LECTURE_USAGE_SKIP_SQLITE="1",L2T_GATEWAY_URL="https://example.invalid")), \
                    patch.object(filetrans, "gateway", side_effect=[{}, {"task":"id"}, {"pending":True},
                        {"url":"https://example.invalid/private", "usage":{"seconds":78}}]), \
                    patch.object(filetrans, "upload", return_value="audio"), \
                    patch.object(filetrans.time, "sleep"), \
                    patch.object(filetrans.http,"get",side_effect=filetrans.requests.Timeout()):
                with self.assertRaises(filetrans.requests.Timeout):
                    filetrans.recognize(b"audio",filetrans.gateway)
            row = json.loads(path.read_text("utf8"))
            self.assertAlmostEqual(row["usage"]["estimated_cost_cny"],0.01716)
            self.assertNotIn("private",str(row))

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

    def test_streaming_sense_same_samples_and_boundaries(self):
        import mac_sense as ms
        class ShortReads(io.BytesIO):
            def read(self, n):
                return super().read(min(n, 8013))
        rng = np.random.default_rng(13)
        for n in (0, 1, 20*api.SR, 20*api.SR+1, 70*api.SR+135):
            pcm = rng.integers(-32768,32768,n,dtype="<i2")
            samples = pcm.astype(np.float32)/32768.0
            chunks = list(ms.pcm_windows(ShortReads(pcm.tobytes())))
            self.assertEqual([(a,b) for a,b,_ in chunks],list(ms.windows(samples)))
            for a,b,chunk in chunks:
                np.testing.assert_array_equal(chunk,samples[a:b])
        with self.assertRaises(OSError):
            list(ms.pcm_windows(io.BytesIO(b"x")))

    def test_mac_stream_does_not_use_filetrans_on_local_decode_retry(self):
        import mac_sense as ms
        import filetrans
        with patch.dict(os.environ, ASR_MODE="filetrans", JIXUE_SENSE_DIR="test",
                        JIXUE_MAC_AUDIO_STREAM="1"), \
                patch.object(api.sys, "platform", "darwin"), \
                patch.object(api, "decode_audio_16k", return_value=np.ones(api.SR)) as decode, \
                patch.object(ms, "recognize_file", return_value=([(.1,.9,"流式。")],1.2)) as stream, \
                patch.object(ms, "recognize", return_value=[(.1,.9,"本地。")]), \
                patch.object(filetrans, "recognize") as cloud:
            result = api.transcribe_file(Path("test.mp4"))
            self.assertEqual(result.text, "流式。")
            self.assertEqual(result.duration, 1.2)
            decode.assert_not_called()
            stream.side_effect = OSError()
            self.assertEqual(api.transcribe_file(Path("test.mp4")).text,"本地。")
            cloud.assert_not_called()

    def test_sense_terms(self):
        import mac_sense
        self.assertFalse(mac_sense.usable_text("。！"))
        text = "".join(chr(0x4e00+i) for i in range(40))
        ocr = {"lines": [{"text": text}]*4}
        self.assertTrue(mac_sense.weak_vocabulary(ocr, "无关"))
        self.assertFalse(mac_sense.weak_vocabulary(ocr, text*2))
        self.assertFalse(mac_sense.weak_vocabulary({"lines": []}, ""))

    def test_sense_distinct_boards_only(self):
        import mac_sense as ms
        text = "平衡常数" + "".join(chr(0x4e00+i) for i in range(40))
        ocr = {"lines": [{"image":"same", "text":text}]*4 +
                        [{"image":str(i), "text":text, "keep":False} for i in range(4)]}
        tr = dict(asr={"model":"sensevoice-small-int8"}, segments=[dict(text="平衡常熟")])
        self.assertFalse(ms.weak_vocabulary(ocr,"无关"))
        self.assertEqual(ms.align_terms(ocr,tr),0)
        ocr["lines"] += [{"image":str(i), "text":text} for i in range(3)]
        self.assertTrue(ms.weak_vocabulary(ocr,"无关"))
        self.assertEqual(ms.align_terms(ocr,tr),1)
        self.assertEqual(tr["text"],"平衡常数")

    def test_calculus_terms_need_ocr_and_speech(self):
        import mac_sense as ms
        ocr = {"lines": [{"text": "可导 导数 等价"}]*3}
        text = "零处刻到，核导性等亚于什么？把字刻到板上"
        tr = dict(asr={"model":"sensevoice-small-int8"}, segments=[dict(text=text)])
        self.assertEqual(ms.align_terms(ocr,tr),0)
        tr["segments"].append(dict(text="左右导数"))
        self.assertEqual(ms.align_terms(ocr,tr),1)
        self.assertEqual(tr["segments"][0]["text"],"零处可导，可导性等价于什么？把字刻到板上")
        self.assertEqual(ms.align_terms(ocr,tr),0)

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

    def test_sense_startup_cost_is_not_extrapolated(self):
        from unittest.mock import MagicMock
        import mac_sense as ms
        model = MagicMock()
        chunks = [(i*ms.SR,(i+1)*ms.SR,np.ones(ms.SR)) for i in range(8)]
        with patch.dict("sys.modules", {"sherpa_onnx":model}), \
                patch.object(ms,"sentences",return_value=[(0,1,"有效")]):
            with patch.object(ms.time,"monotonic",side_effect=[0,36,36.1,36.2,36.3,36.4,36.5,36.6,36.7]):
                self.assertEqual(len(ms._recognize(chunks,".",480,3600*ms.SR)[0]),8)
            for times in ([0,36,45,54,63,72,81], [0,481]):
                with patch.object(ms.time,"monotonic",side_effect=times), self.assertRaises(TimeoutError):
                    ms._recognize(chunks,".",480,3600*ms.SR)

    def test_sense_punctuation_only_is_not_speech_coverage(self):
        from unittest.mock import MagicMock
        import mac_sense as ms
        chunks = [(i*ms.SR,(i+1)*ms.SR,np.ones(ms.SR)) for i in range(6)]
        with patch.dict("sys.modules",{"sherpa_onnx":MagicMock()}), \
                patch.object(ms,"sentences",side_effect=[[(0,1,"。")]]+[[(0,1,"有效")]]*5), \
                self.assertRaisesRegex(ValueError,"覆盖不足"):
            ms._recognize(chunks,".",480)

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

    def test_filetrans_overlapping_sentences(self):
        result = dict(usage=dict(seconds=3), sentences=[
            dict(begin_time=10, end_time=1900, text="第一句"),
            dict(begin_time=820, end_time=2100, text="第二句"),
            dict(begin_time=820, end_time=2000, text="补充")])
        with patch.dict(os.environ, ASR_MODE="filetrans"), \
                patch.object(api, "decode_audio_16k", return_value=np.ones(3*api.SR)), \
                patch.object(api.subprocess, "check_output", return_value=b"mp3"), \
                patch("filetrans.recognize", return_value=result):
            tr = api.transcribe_file(Path("test.mp3"))
            self.assertEqual([(s.start,s.end,s.text) for s in tr.segments],
                             [(0.01,0.82,"第一句"), (0.82,2.1,"第二句 补充")])
            self.assertEqual(result["sentences"][0]["end_time"],1900)

    def test_filetrans_point_reply(self):
        result = dict(usage=dict(seconds=1), sentences=[
            dict(begin_time=321, end_time=321, text="是吧？")])
        with patch.dict(os.environ, ASR_MODE="filetrans"), patch.object(
                api, "decode_audio_16k", return_value=np.ones(api.SR)), patch.object(
                api.subprocess, "check_output", return_value=b"mp3"), patch(
                "filetrans.recognize", return_value=result):
            seg = api.transcribe_file(Path("test.mp3")).segments[0]
            self.assertEqual((seg.start, seg.end, seg.text), (0.321, 0.322, "是吧？"))

    def test_filetrans_retries_only_status_and_result(self):
        import filetrans
        from unittest.mock import Mock
        calls = Mock(side_effect=[{}, {"task":"existing"}, TimeoutError(),
                                 {"url":"https://example.invalid/result"}])
        result = Mock()
        result.json.return_value = {"transcripts":[{"sentences":["ok"]}]}
        with patch.object(filetrans, "upload", return_value="key"), patch.object(
                filetrans.time, "sleep"), patch.object(filetrans.http, "get",
                side_effect=[filetrans.requests.Timeout(), result]) as get:
            self.assertEqual(filetrans.recognize(b"audio",calls)["sentences"],["ok"])
            self.assertEqual(get.call_count,2)
            self.assertEqual([c.args[0] for c in calls.call_args_list],
                             ["policy","submit","status","status"])
            calls = Mock(side_effect=[{}, TimeoutError()])
            with self.assertRaises(TimeoutError):
                filetrans.recognize(b"audio",calls)
            self.assertEqual(calls.call_count,2)
            denied = Mock(side_effect=filetrans.urllib.error.HTTPError("",403,"",{},None))
            with self.assertRaises(filetrans.urllib.error.HTTPError):
                filetrans._read_with_retry(denied)
            self.assertEqual(denied.call_count,1)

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

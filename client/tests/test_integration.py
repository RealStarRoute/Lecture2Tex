"""webui ↔ Lecture2Tex 流水线的接缝：阶段解析、转写复用、结果白名单、跨站防护。

    cd client && python -m unittest discover -s tests
"""
import http.client
import json
import os
import shutil
import subprocess
import wave
from unittest.mock import patch
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from app import config as cfgmod  # noqa: E402
from app import jobs as jobsmod  # noqa: E402
from app import pipeline, summarize, summary_pdf, transcribe  # noqa: E402


@unittest.skipUnless(Path(transcribe._find_ffmpeg()).is_file() or shutil.which("ffmpeg"), "FFmpeg 未安装")
class AudioOnlyTest(unittest.TestCase):
    def make_video(self, path, with_audio):
        args = [transcribe._find_ffmpeg(), "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                "color=c=blue:s=32x32:r=5:d=1"]
        if with_audio:
            args += ["-f", "lavfi", "-i", "sine=f=600:sample_rate=44100:d=1", "-c:a", "aac"]
        subprocess.run([*args, "-c:v", "mpeg4", str(path)], check=True, capture_output=True)

    def test_video_extracts_only_pcm_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video.mp4"
            audio = Path(tmp) / "audio.wav"
            self.make_video(video, with_audio=True)
            transcribe.extract_audio(str(video), audio)
            with wave.open(str(audio), "rb") as wav:
                self.assertEqual((wav.getnchannels(), wav.getframerate(), wav.getsampwidth()), (1, 16000, 2))
                self.assertGreater(wav.getnframes(), 0)

    def test_video_without_audio_leaves_no_cached_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "video.mp4"
            audio = Path(tmp) / "audio.wav"
            self.make_video(video, with_audio=False)
            with self.assertRaisesRegex(RuntimeError, "没有音轨"):
                transcribe.extract_audio(str(video), audio)
            self.assertFalse(audio.exists())

    def test_transcript_requires_speech(self):
        with self.assertRaisesRegex(RuntimeError, "未识别到语音"):
            transcribe.require_speech({"segments": [{"text": " "}]})
        transcribe.require_speech({"segments": [{"text": "示例语音"}]})


class MediaToolFallbackTest(unittest.TestCase):
    def test_windows_retries_linux_binary_format_error_through_wsl(self):

        error = OSError("invalid executable format")
        error.winerror = 193
        prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"]
        source = Path("video.mp4")
        target = Path("audio.wav")
        result = subprocess.CompletedProcess([], 0, "", "")
        with patch.object(transcribe, "os", SimpleNamespace(name="nt", environ={"L2T_RUNTIME": "wsl"})), \
                patch.object(pipeline, "_wsl_prefix", return_value=prefix), \
                patch.object(pipeline, "_wsl_path", side_effect=["/data/中文.mp4", "/tmp/audio.wav"]) as convert, \
                patch.object(transcribe.subprocess, "run", side_effect=[error, result]) as run:
            actual = transcribe._run_media_tool("ffmpeg", "ffmpeg.exe",
                                               ["-i", str(source), str(target)], {1: source, 2: target})

        self.assertIs(actual, result)
        self.assertEqual(run.call_args.args[0], [*prefix, "ffmpeg", "-i", "/data/中文.mp4", "/tmp/audio.wav"])
        self.assertEqual([call.args[0] for call in convert.call_args_list],
                         [source.resolve(), target.resolve()])

    def test_windows_native_does_not_fallback_to_wsl(self):
        error = OSError("invalid executable format")
        error.winerror = 193
        source = Path("video.mp4")
        target = Path("audio.wav")
        with patch.object(transcribe, "os", SimpleNamespace(name="nt", environ={})), \
                patch.object(transcribe.subprocess, "run", side_effect=error) as run:
            with self.assertRaises(OSError):
                transcribe._run_media_tool("ffmpeg", "ffmpeg.exe",
                                           ["-i", str(source), str(target)], {1: source, 2: target})
        self.assertEqual(run.call_count, 1)


class PipelineHelpersTest(unittest.TestCase):
    def test_wsl_unc_paths_preserve_distro_and_unicode_filename(self):
        repo = PureWindowsPath("//wsl.localhost/Ubuntu/home/test/Lecture2TeX")
        prefix = pipeline._wsl_prefix(repo)
        self.assertEqual(prefix, ["wsl.exe", "-d", "Ubuntu", "--exec"])
        media = PureWindowsPath("//wsl$/ubuntu/home/test/讲课 视频 (2).ts")
        self.assertEqual(pipeline._wsl_path(media, prefix), "/home/test/讲课 视频 (2).ts")
        other_distro = PureWindowsPath("//wsl.localhost/Debian/home/test/video.ts")
        with self.assertRaisesRegex(pipeline.PipelineError, "同一个 WSL"):
            pipeline._wsl_path(other_distro, prefix)

    def test_wsl_connection_probe_detects_host_failure(self):
        prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"]
        with patch.object(pipeline.subprocess, "run") as run:
            run.return_value.returncode = 1
            self.assertTrue(pipeline._wsl_unavailable(prefix))
            self.assertEqual(run.call_args.args[0], [*prefix, "/bin/true"])
            run.return_value.returncode = 0
            self.assertFalse(pipeline._wsl_unavailable(prefix))
            run.side_effect = pipeline.subprocess.TimeoutExpired(prefix, 4)
            self.assertTrue(pipeline._wsl_unavailable(prefix))

    def test_wsl_environment_exports_retry_and_model_options(self):
        env = {"WSLENV": "X/p:SKIP/w", "SKIP": "1,2", "ASR_BATCH": "8", "DEEPSEEK_MODEL": "fixture"}
        pipeline._wsl_environment(env)
        self.assertEqual(env["WSLENV"], "X/p:SKIP/u:ASR_BATCH/u:DEEPSEEK_MODEL/u")

    def test_stage_line_from_run_sh(self):
        # run.sh 的 say()：printf '\n\033[1m═══ %s ═══\033[0m\n'
        line = pipeline._ANSI_RE.sub("", "\x1b[1m═══ 3/7 板级 OCR · 首轮（给 ASR 当上下文） ═══\x1b[0m")
        m = pipeline._STAGE_RE.search(line)
        self.assertEqual(m.group(1), "3")
        self.assertTrue(m.group(2).startswith("板级 OCR"))

    def test_stage_progress_is_monotonic(self):
        ps = [pipeline.stage_progress(k) for k in range(1, 8)]
        self.assertEqual(ps, sorted(ps))
        self.assertEqual(pipeline.stage_progress(1), 0.0)
        self.assertLess(ps[-1], 1.0)

    def test_two_pass_ocr_progress_is_strictly_monotonic(self):
        seq = [
            (1, "整板采集"),
            (3, "板级 OCR · 首轮（给 ASR 当上下文）"),
            (2, "ASR 转写（Qwen3-ASR，板书上下文）"),
            (3, "板级 OCR · 终稿（讲话上下文）"),
            (4, "板书手绘图提取"),
            (5, "OCR × ASR 互证 + 嵌图"),
            (6, "JSON to TeX"),
            (7, "TeX to PDF"),
        ]
        ps = [pipeline.stage_progress(s, label=lbl) for s, lbl in seq]
        for a, b in zip(ps, ps[1:]):
            self.assertLess(a, b, f"两轮 OCR 进度不能倒退：{ps}")

    def test_transcript_reuses_pipeline_asr(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "asr.json").write_text(json.dumps({
                "language": "zh", "duration": 12.0,
                "segments": [{"start": 0.0, "end": 3.5, "text": " 今天讲紧集 ", "avg_logprob": -0.2},
                             {"start": 3.5, "end": 4.0, "text": "  "}]}), encoding="utf-8")
            t = pipeline.transcript_from_asr(work)
        self.assertEqual(t["segments"], [{"start": 0.0, "end": 3.5, "text": "今天讲紧集"}])
        self.assertEqual(t["duration"], 12.0)

    def test_local_url(self):
        self.assertTrue(pipeline.is_local_url("http://127.0.0.1:8080/v1"))
        self.assertFalse(pipeline.is_local_url("https://open.bigmodel.cn/api/paas/v4"))


class LocalLLMShareTest(unittest.TestCase):
    def test_server_started_once_and_stopped_after_last_user(self):
        stops = []
        orig = (pipeline._llm_healthy, pipeline._start_local_llm)
        pipeline._llm_healthy = lambda url: False
        pipeline._start_local_llm = lambda url, d, log: (lambda: stops.append(1))
        try:
            r1 = pipeline.ensure_local_llm(pipeline.LOCAL_LLM_URL, Path("/tmp"), print)
            pipeline._start_local_llm = lambda *a: self.fail("不该再拉起第二个")
            r2 = pipeline.ensure_local_llm(pipeline.LOCAL_LLM_URL, Path("/tmp"), print)
            r1()
            self.assertEqual(stops, [])          # 还有人在用
            r2()
            self.assertEqual(stops, [1])
        finally:
            pipeline._llm_healthy, pipeline._start_local_llm = orig

    def test_someone_elses_server_is_never_stopped(self):
        orig = pipeline._llm_healthy
        pipeline._llm_healthy = lambda url: True
        try:
            pipeline.ensure_local_llm(pipeline.LOCAL_LLM_URL, Path("/tmp"), print)()
            self.assertIsNone(pipeline._llm_stop)
        finally:
            pipeline._llm_healthy = orig


class AdoptedLLMTest(unittest.TestCase):
    def test_adopted_server_stopped_once_idle(self):
        killed = []
        orig = pipeline._kill_pid
        pipeline._kill_pid = killed.append
        try:
            pipeline.adopt_llm(4242)
            orig_h = pipeline._llm_healthy
            pipeline._llm_healthy = lambda url: True
            try:
                release = pipeline.ensure_local_llm(pipeline.LOCAL_LLM_URL, Path("/tmp"), print)
                pipeline.release_idle()          # 还在用：不关
                self.assertEqual(killed, [])
                release()                        # 最后一个用户结束 → 关
                self.assertEqual(killed, [4242])
                pipeline.release_idle()          # 幂等
                self.assertEqual(killed, [4242])
            finally:
                pipeline._llm_healthy = orig_h
        finally:
            pipeline._kill_pid = orig

    def test_run_sh_pid_line(self):
        m = pipeline._LLM_PID_RE.search("  等 llama-server 就绪（PID 5163）…")
        self.assertEqual(int(m.group(1)), 5163)


class ResultPathTest(unittest.TestCase):
    def test_whitelist(self):
        j = jobsmod.Job("x", "/v.mp4", {"mode": "notes"}, Path("/out/x"))
        self.assertEqual(j.result_path("notes.pdf"), Path("/out/x/work/build/notes.pdf"))
        self.assertEqual(j.result_path("summary.md"), Path("/out/x/summary.md"))
        self.assertIsNone(j.result_path("../../etc/passwd"))
        self.assertIsNone(j.result_path("work/asr.json"))


class CrossSiteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.original_auth_db = server.auth.DB
        server.auth.DB = Path(cls.tmp.name) / "auth.sqlite3"
        server.auth.register("integration", "Integration123!")
        cls.cookie = "vidsum_session=" + server.auth.login("integration", "Integration123!")
        server.MGR = jobsmod.JobManager({"outputs_dir": cls.tmp.name})
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        server.auth.DB = cls.original_auth_db
        cls.tmp.cleanup()

    def _req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request(method, path, body=body, headers={"Cookie": self.cookie, **(headers or {})})
        r = c.getresponse()
        try:
            return r.status, r.read()
        finally:
            c.close()

    def test_same_origin_get_ok(self):
        st, _ = self._req("GET", "/api/jobs", headers={"Origin": f"http://127.0.0.1:{self.port}"})
        self.assertEqual(st, 200)

    def test_private_ip_host_and_origin_ok(self):
        host = f"192.168.1.10:{self.port}"
        st, _ = self._req("GET", "/api/jobs", headers={
            "Host": host, "Origin": f"http://{host}"})
        self.assertEqual(st, 200)

    def test_public_origin_requires_exact_allowlist(self):
        with patch.dict(os.environ, {"VIDSUM_PUBLIC_ORIGIN": "https://team.example.com"}):
            st, _ = self._req("GET", "/api/jobs", headers={"Origin": "https://team.example.com"})
            self.assertEqual(st, 200)
            st, _ = self._req("GET", "/api/jobs", headers={"Origin": "https://other.example.com"})
            self.assertEqual(st, 403)

    def test_foreign_origin_rejected(self):
        st, _ = self._req("POST", "/api/config", body=b'{"llm":{"base_url":"http://evil"}}',
                          headers={"Origin": "http://evil.example",
                                   "Content-Type": "application/json"})
        self.assertEqual(st, 403)

    def test_text_plain_post_rejected(self):
        st, _ = self._req("POST", "/api/config", body=b'{"llm":{}}',
                          headers={"Content-Type": "text/plain"})
        self.assertEqual(st, 415)

    def test_dns_rebinding_host_rejected(self):
        st, _ = self._req("GET", "/api/jobs", headers={"Host": "evil.example"})
        self.assertEqual(st, 403)

    def test_cross_site_fetch_without_origin_rejected(self):
        st, _ = self._req("GET", "/api/config", headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)


class DefaultToAPITest(unittest.TestCase):
    def test_invalid_http_api_key_gets_friendly_error(self):
        settings = {"base_url": "https://provider.invalid/v1", "api_key": "这里填写密钥"}
        with patch.object(summarize, "requests") as requests:
            with self.assertRaisesRegex(summarize.LLMAuthError, "API Key 格式无效"):
                summarize._chat(settings, [])
            requests.post.assert_not_called()

    """能连 API 就默认走 API。"""

    def _cfg(self, provider, key):
        cfg = cfgmod.load()
        cfg["llm"] = dict(cfg["llm"], provider=provider, api_key=key)
        return cfg

    def test_auto_provider_uses_cloud_when_key_present(self):
        s = cfgmod.llm_settings(self._cfg("auto", "sk-test"))
        self.assertEqual(s["provider"], "api")
        # 兼容历史配置里的 provider="glm" 自动归一化为 "api"
        self.assertEqual(cfgmod.effective_provider({"llm": {"provider": "glm"}}), "api")
        self.assertFalse(pipeline.is_local_url(s["base_url"]))

    def test_auto_provider_falls_back_to_local_without_key(self):
        s = cfgmod.llm_settings(self._cfg("auto", ""))
        self.assertEqual(s["provider"], "local")
        self.assertTrue(pipeline.is_local_url(s["base_url"]))

    def test_explicit_choice_is_respected(self):
        self.assertEqual(cfgmod.llm_settings(self._cfg("local", "sk-test"))["provider"], "local")

    def test_default_is_auto(self):
        self.assertEqual(cfgmod.DEFAULTS["llm"]["provider"], "auto")

    def test_notes_api_prefers_dedicated_config_then_client_settings(self):
        cfg = self._cfg("api", "fixture-key")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "api_config.json"
            with patch.object(cfgmod, "NOTES_API_CONFIG", p), \
                    patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}):
                self.assertEqual(cfgmod.notes_api_source(cfg), "settings")
                self.assertEqual(cfgmod.default_backend(cfg), "api")
                self.assertIsNone(cfgmod.notes_api_source(self._cfg("local", "fixture-key")))
                self.assertIsNone(cfgmod.notes_api_source(self._cfg("auto", "")))
                p.write_text(json.dumps({"api_key": ""}), encoding="utf-8")
                self.assertEqual(cfgmod.notes_api_source(cfg), "settings")
                p.write_text(json.dumps({"api_key": "dedicated-key"}), encoding="utf-8")
                self.assertEqual(cfgmod.notes_api_source(cfg), "pipeline")
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "dedicated-key"}):
                self.assertEqual(cfgmod.notes_api_source(cfg), "pipeline")

    def test_system_info_never_leaks_notes_key(self):
        info = server.api_system(cfgmod.load()) if hasattr(server, "api_system") else None
        if info is None:
            self.skipTest("api_system 不可直接调用")
        self.assertIn("notes_api", info)
        self.assertNotIn("api_key", json.dumps(info))


class PureAudioSummaryFallbackTest(unittest.TestCase):
    def test_transcribe_uses_qwen_even_with_an_old_saved_model(self):
        expected = {"language": "Chinese", "duration": 3.0,
                    "segments": [{"start": 0.0, "end": 3.0, "text": "直连千问"}]}
        with patch.dict(os.environ, {"ASR_BACKEND": "auto"}), \
                patch.object(transcribe, "has_cuda_gpu", return_value=True), \
                patch.object(transcribe, "qwen_asr_available", return_value=True), \
                patch.object(transcribe, "transcribe_cloud") as cloud, \
                patch.object(transcribe, "transcribe_qwen", return_value=expected) as qwen:
            config = {"model": "faster-whisper-large-v3", "initial_prompt": "同构"}
            got = transcribe.transcribe(Path("/tmp/a.wav"), config, "auto")
        cloud.assert_not_called()
        self.assertEqual(got, expected)
        self.assertEqual(qwen.call_args.kwargs["context"], "同构")

    def test_transcribe_without_gpu_or_local_model_uses_cloud(self):
        for gpu, installed in ((False, True), (True, False), (False, False)):
            with self.subTest(gpu=gpu, installed=installed), \
                    patch.dict(os.environ, {"ASR_BACKEND": "auto"}), \
                    patch.object(transcribe, "has_cuda_gpu", return_value=gpu), \
                    patch.object(transcribe, "qwen_asr_available", return_value=installed), \
                    patch.object(transcribe, "transcribe_qwen") as qwen, \
                    patch.object(transcribe, "transcribe_cloud") as cloud:
                result = transcribe.transcribe(Path("/tmp/a.wav"), {}, "zh")
                cloud.assert_called_once()
                self.assertIs(result, cloud.return_value)
                qwen.assert_not_called()

    def test_wsl_qwen_keeps_prompt_in_a_positional_argument(self):
        prompt = '--context=欢迎 "$HOME" 使用讲义'
        prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"]
        command = transcribe._qwen_wsl_command(prefix, ["/tmp/audio file.wav", prompt])
        self.assertTrue(command[6].endswith('"$@"'))
        self.assertNotIn(prompt, command[6])
        self.assertEqual(command[-2:], ["/tmp/audio file.wav", prompt])

    def test_chat_fails_over_to_repo_api_config_on_401(self):
        class FakeResp:
            def __init__(self, code, data, text=""):
                self.status_code = code
                self._data = data
                self.text = text

            def json(self):
                return self._data

        calls = []

        def fake_post(url, headers=None, json=None, timeout=60):
            calls.append((url, json["model"], headers.get("Authorization")))
            if json["model"] == "blocked-model":
                return FakeResp(401, {}, '{"error":{"message":"Key is blocked"}}')
            return FakeResp(200, {"choices": [{"message": {"content": "总结完成"}}]})

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "api_config.json"
            usage_db = Path(td) / "usage.sqlite3"
            p.write_text(json.dumps({
                "base_url": "https://fallback.example/v1",
                "text_model": "DeepSeek-V4.1-Flash",
                "api_key": "sk-fallback-valid-key-1234",
            }), encoding="utf-8")
            with patch.dict(os.environ, {"LECTURE_USAGE_DB": str(usage_db)}, clear=False), \
                    patch.object(cfgmod, "NOTES_API_CONFIG", p), \
                    patch.object(summarize.requests, "post", side_effect=fake_post):
                out = summarize._chat({
                    "provider": "api",
                    "base_url": "https://primary.example/v1",
                    "model": "blocked-model",
                    "api_key": "sk-blocked-primary-1234",
                    "max_retries": 1,
                }, [{"role": "user", "content": "hi"}])
        self.assertEqual(out, "总结完成")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1][1], "DeepSeek-V4.1-Flash")

    def test_resolve_summary_llm_uses_repo_config_when_auto_unconfigured(self):
        cfg = cfgmod.load()
        cfg["llm"] = dict(cfg["llm"], provider="auto", api_key="")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "api_config.json"
            p.write_text(json.dumps({
                "base_url": "https://fallback.example/v1",
                "text_model": "DeepSeek-V4.1-Flash",
                "api_key": "sk-fallback-valid-key-1234",
            }), encoding="utf-8")
            with patch.object(cfgmod, "NOTES_API_CONFIG", p), \
                    patch.object(pipeline, "_llm_healthy", return_value=False):
                resolved = summarize.resolve_summary_llm(cfg)
                self.assertEqual(resolved["provider"], "api")
                self.assertEqual(resolved["model"], "DeepSeek-V4.1-Flash")
                # 显式选择 local 时不覆盖
                cfg_local = dict(cfg, llm=dict(cfg["llm"], provider="local"))
                self.assertEqual(summarize.resolve_summary_llm(cfg_local)["provider"], "local")

    def test_markdown_to_lecture_tex_preserves_style_math_and_timestamps(self):
        md = (
            "## 一句话总结\n"
            "本讲系统引入域与数域概念，并讨论有理数域 $\\mathbb{Q}$ 的最小性。\n\n"
            "## 内容脉络\n"
            "### 1. 域的定义（05:30-12:10）\n"
            "- 加法与乘法满足交换律与结合律（06:47-09:21）。\n"
            "- [10:43] 分配律 $a(b+c)=ab+ac$ 且 ∀a∈F 存在负元。\n\n"
            "$$\n"
            "\\mathbb{Q} \\subseteq F \\subseteq \\mathbb{C}\n"
            "$$\n\n"
            "## 关键要点\n"
            "1. 任何数域都包含有理数域 $\\mathbb{Q}$（41:10）。\n\n"
            "## 值得记住的话\n"
            "- “数域对加减乘除封闭，且至少含一个非零元。”（35:20）\n"
        )
        tex = summary_pdf.markdown_to_lecture_tex(
            md, title="高等代数 · 第 1 讲", model="DeepSeek-V4.1-Flash",
            duration_text="1小时32分", style_label="课程笔记",
        )
        self.assertIn(r"\documentclass[11pt]{ctexart}", tex)
        self.assertIn(r"\newcommand{\tsmarkcopy}[2]", tex)
        self.assertIn(r"\tableofcontents", tex)
        self.assertIn(r"\subsection{域的定义\texorpdfstring{\tsbadge{05:30-12:10}}{ [05:30-12:10]}}", tex)
        self.assertIn(r"\tsmarkcopy{06:47-09:21}{加法与乘法满足交换律与结合律。}", tex)
        self.assertIn(r"\tsmarkcopy{10:43}{分配律 $a(b+c)=ab+ac$ 且 $\forall$a$\in$F 存在负元。}", tex)
        self.assertIn(r"\adjustbox{max width=\linewidth}{$\displaystyle", tex)
        self.assertIn(r"\section{值得记住的话}", tex)
        self.assertIn("DeepSeek-V4.1-Flash", tex)
        # 内容脉络中的平铺无序条应去点成连续自然段，而值得记住的话仍保留分条
        body_sec = tex.split(r"\section{内容脉络}")[1].split(r"\section{关键要点}")[0]
        self.assertNotIn(r"\begin{itemize}", body_sec)
        quotes_sec = tex.split(r"\section{值得记住的话}")[1]
        self.assertIn(r"\begin{itemize}", quotes_sec)

    def test_markdown_to_lecture_tex_flowing_prose_and_theorem_envs(self):
        md = (
            "## 内容脉络\n"
            "### 域的公理化（38:12-46:50）\n"
            "从复数的不同实现出发可以抽象出一般集合上的运算（33:12-34:13）。"
            "进一步地，运算不必局限于数集（37:36-38:12）。\n\n"
            "**定义（域）**：设 $F$ 是至少含两个元素的集合，定义加法与乘法满足域公理（38:12-46:50）。\n\n"
            "**定理（非零特征为素数）**：若域的特征 $m>0$，则 $m$ 必为素数（1:14:38-1:15:50）。\n"
        )
        tex = summary_pdf.markdown_to_lecture_tex(md, title="域论")
        self.assertIn(
            r"\tsmarkcopy{33:12-34:13}{从复数的不同实现出发可以抽象出一般集合上的运算。} "
            r"\tsmarkcopy{37:36-38:12}{进一步地，运算不必局限于数集。}",
            tex,
        )
        self.assertIn(r"\begin{definition}[域]", tex)
        self.assertIn(r"\begin{theorem}[非零特征为素数]", tex)
        # 回归：孤立时间戳行不能触发无限递归
        lone = summary_pdf.markdown_to_lecture_tex("## 内容脉络\n（12:03）\n", title="孤立时间戳")
        self.assertIn(r"\tsbadge{12:03}", lone)

    @unittest.skipUnless(summary_pdf._find_tectonic(), "tectonic 未安装")
    def test_build_summary_pdf_compiles_real_pdf(self):
        md = (
            "## 一句话总结\n本讲讲解域与数域的基本公理。\n\n"
            "## 内容脉络\n### 1. 域公理（00:10-05:00）\n"
            "- 满足 $a+b=b+a$（01:20）。\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tex_p, pdf_p = summary_pdf.build_summary_pdf(
                md, Path(td), title="单元测试讲义", model="DeepSeek-V4.1-Flash"
            )
            self.assertTrue(tex_p.is_file())
            self.assertIsNotNone(pdf_p)
            self.assertTrue(pdf_p.is_file())
            self.assertGreater(pdf_p.stat().st_size, 5000)


if __name__ == "__main__":
    unittest.main()

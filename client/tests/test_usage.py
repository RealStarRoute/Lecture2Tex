# -*- coding: utf-8 -*-
"""本地 API 实际开销记账与用量看板单测。

运行：
    cd client && python -m unittest tests.test_usage
"""
from __future__ import annotations

import calendar
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from app import auth, config as cfgmod, usage  # noqa: E402


def _mktime(y, m, d, h=0, mi=0):
    """UTC 时间戳（北京时间 = UTC + 8h）。"""
    return float(calendar.timegm((y, m, d, h, mi, 0, 0, 0, 0)))


SAMPLE_USAGE = {
    "prompt_tokens": 1_000_000,
    "completion_tokens": 500_000,
    "prompt_cache_hit_tokens": 400_000,
}


class PricingTest(unittest.TestCase):
    def test_qiniu_glm54_flat_rates_and_exact_model_identity(self):
        counts = dict(prompt_tokens=1000, completion_tokens=100,
                      prompt_tokens_details={"cached_tokens": 400})
        for model in ("z-ai/glm-5.4", "glm-5.4", "GLM-5.4"):
            for hour in (2, 13):
                ts = _mktime(2026, 12, 14, hour)
                self.assertEqual(usage.gateway_estimate(model, counts, ts), .0084)
                direct = usage.estimate(model, counts, ts, cfg={})
                self.assertEqual((direct["tier"], direct["cost_cny"], direct["cached_tokens"]),
                                 ("flat", .0084, 400))
            self.assertIsNone(usage.gateway_estimate(model, {}))
            self.assertIsNone(usage.estimate(model, {}, cfg={})["cost_cny"])
        for other in ("z-ai/glm-5.4-flash", "glm-5.4-turbo", "other/glm-5.4"):
            self.assertIsNone(usage.gateway_estimate(other, counts))
            self.assertIsNone(usage.estimate(other, counts, cfg={})["cost_cny"])
        model = "z-ai/glm-5.4"
        cfg = {"llm": dict(model=model, price_prompt=4, price_cached_prompt=1, price_completion=14)}
        self.assertEqual(usage.estimate(model, counts, cfg=cfg)["cost_cny"], .0042)
        self.assertEqual(usage.estimate(model, dict(counts, cost_cny=.003), cfg=cfg)["cost_cny"], .003)
        self.assertEqual(usage.gateway_estimate(model, dict(prompt_tokens=400000, completion_tokens=10000,
                                                            prompt_cache_hit_tokens=50000)), 3.18)

    def test_peak_hours_beijing(self):
        self.assertTrue(usage.is_peak(_mktime(2026, 11, 26, 2, 0)))     # 周四 10:00 北京
        self.assertTrue(usage.is_peak(_mktime(2026, 11, 26, 7, 59)))    # 15:59 北京
        self.assertFalse(usage.is_peak(_mktime(2026, 11, 26, 10, 0)))   # 18:00 北京
        self.assertFalse(usage.is_peak(_mktime(2026, 11, 26, 4, 0)))    # 12:00 北京
        self.assertFalse(usage.is_peak(_mktime(2026, 11, 28, 2, 0)))    # 周六

    def test_provider_reported_cost_wins(self):
        est = usage.estimate(
            "DeepSeek-V4.1-Flash",
            {"prompt_tokens": 1000, "completion_tokens": 500, "cost_cny": 0.1234},
            _mktime(2026, 11, 26, 2, 0),
            cfg={"llm": {"model": "DeepSeek-V4.1-Flash", "price_prompt": 99.0, "price_completion": 99.0}},
        )
        self.assertEqual(est["price_source"], "api")
        self.assertAlmostEqual(est["cost_cny"], 0.1234, places=6)

    def test_custom_settings_price_overrides_active_model(self):
        cfg = {"llm": {"model": "glm-5.3-flash", "price_prompt": 1.5, "price_completion": 6.0}}
        est = usage.estimate(
            "glm-5.3-flash",
            {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
            cfg=cfg,
        )
        self.assertEqual(est["price_source"], "custom")
        self.assertAlmostEqual(est["cost_cny"], 1.5 + 3.0, places=6)

    def test_builtin_pricing_for_deepseek_and_vision(self):
        peak = usage.estimate("DeepSeek-V4.1-Flash", SAMPLE_USAGE, _mktime(2026, 11, 26, 2, 0), cfg={})
        off = usage.estimate("deepseek-flash", SAMPLE_USAGE, _mktime(2026, 11, 26, 12, 0), cfg={})
        self.assertEqual(peak["tier"], "peak")
        self.assertEqual(off["tier"], "offpeak")
        self.assertAlmostEqual(peak["cost_cny"], 0.6 * 2.0 + 0.4 * 0.04 + 0.5 * 8.0, places=6)
        self.assertAlmostEqual(off["cost_cny"], peak["cost_cny"] / 2, places=6)

        vlm = usage.estimate("GLM-4.6V", {"prompt_tokens": 500_000, "completion_tokens": 100_000}, cfg={})
        self.assertEqual(vlm["price_source"], "builtin")
        self.assertAlmostEqual(vlm["cost_cny"], 0.5 * 2.0 + 0.1 * 6.0, places=6)

    def test_unknown_model_without_custom_price(self):
        est = usage.estimate("my-private-model", {"prompt_tokens": 2000, "completion_tokens": 500}, cfg={})
        self.assertEqual(est["price_source"], "unknown")
        self.assertIsNone(est["cost_cny"])
        self.assertEqual(est["prompt_tokens"], 2000)

    def test_unknown_model_falls_back_to_custom_price(self):
        cfg = {"llm": {"model": "other-model", "price_prompt": 2.0, "price_completion": 4.0}}
        est = usage.estimate("my-private-model", {"prompt_tokens": 500_000, "completion_tokens": 250_000}, cfg=cfg)
        self.assertEqual(est["price_source"], "custom")
        self.assertAlmostEqual(est["cost_cny"], 2.0, places=6)

    def test_tokens_extraction_variants(self):
        self.assertEqual(
            usage.tokens_of({"prompt_tokens": 100, "completion_tokens": 20, "prompt_cache_hit_tokens": 30}),
            (100, 20, 30),
        )
        self.assertEqual(
            usage.tokens_of({"prompt_tokens": 100, "completion_tokens": 20, "prompt_tokens_details": {"cached_tokens": 40}}),
            (100, 20, 40),
        )
        self.assertEqual(usage.tokens_of({"prompt_tokens": 100, "prompt_cache_hit_tokens": 500}), (100, 0, 100))
        alternate = {"input_tokens": 100, "output_tokens": 20, "input_tokens_details": {"cached_tokens": 40}}
        self.assertEqual(usage.tokens_of(alternate), (100, 20, 40))
        self.assertEqual(usage.tokens_of(dict(alternate, prompt_cache_hit_tokens=0)), (100, 20, 0))
        self.assertEqual(usage.tokens_of(dict(alternate, prompt_tokens_details={"cached_tokens": 0})), (100, 20, 0))
        self.assertEqual(usage.tokens_of(dict(alternate, prompt_tokens=25)), (25, 20, 25))
        self.assertEqual(usage.tokens_of(None), (0, 0, 0))


class AggregationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "usage.sqlite3"
        self.patcher = mock.patch.object(usage, "db_path", lambda: self.db)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.tmp.cleanup()

    def test_dsh_aggregate_round_trip(self):
        from app import pipeline
        log = self.db.with_suffix(".jsonl")
        log.write_text(json.dumps(dict(source="dsh_remote", model="deepseek-dsh",
            ts=1766700000, calls=3, prompt_tokens=1000, completion_tokens=200,
            cached_tokens=53, cost_cny=0.15)) + "\n")
        pipeline._drain_usage_log(log)
        stats = usage.overview()
        self.assertEqual(stats["totals"], dict(requests=3, ok=3, errors=0, unpriced_ok=0,
            prompt_tokens=1000, completion_tokens=200, cached_tokens=53, cost_cny=0.15))
        self.assertEqual(stats["by_day"][0]["requests"], 3)

    def test_price_1214(self):
        m = "deepseek/deepseek-v4.1-flash-1214"
        for hour, cost in [(2, 2), (13, 1)]:
            self.assertEqual(usage.gateway_estimate(m, {"prompt_tokens":1000000}, _mktime(2026,12,14,hour)), cost)

    def test_qwen37_flash_gateway_tiers_use_total_input(self):
        for model in ("qwen/qwen3.7-flash", "qwen3.7-flash"):
            self.assertIsNone(usage.gateway_estimate(model, {}))
            for prompt, factor in [(32000, 1), (32001, 3), (256000, 3), (256001, 6)]:
                counts = dict(prompt_tokens=prompt, completion_tokens=1000, prompt_cache_hit_tokens=1000)
                self.assertEqual(usage.gateway_estimate(model, counts),
                                 round(((prompt - 1000)*.2 + 40 + 800)*factor / 1e6, 6))
        self.assertIsNone(usage.gateway_estimate("qwen/unknown", counts))
        self.assertEqual(usage.gateway_estimate("qwen/qwen3.5-plus", dict(prompt_tokens=1000)), .0008)

    def test_gateway_usage_and_read_only_legacy_pricing(self):
        ts = _mktime(2026, 12, 13, 2)
        url = "https://test.invalid/api/model/v1"
        usage.record(base_url=url, model="lecture", stage="考前速查卡",
                     usage=SAMPLE_USAGE, created_at=ts)
        usage.record(base_url=url, model="lecture-redraw",
                     usage={"estimated_cost_cny": 0.2}, created_at=ts)
        usage.record(base_url=url, model="lecture", stage="未知",
                     usage=SAMPLE_USAGE, created_at=ts)
        for _ in range(2):
            ov = usage.overview(days=1, now_ts=ts+1)
            self.assertAlmostEqual(ov["summary_cards"]["today"]["cost_cny"], 2.808)
            self.assertEqual(ov["totals"]["unpriced_ok"], 1)
            self.assertEqual(ov["recent"][-1]["price_source"], "gateway_estimate")
        with usage._db() as conn:
            self.assertIsNone(conn.execute("SELECT cost_cny FROM api_usage WHERE stage='考前速查卡'").fetchone()[0])
        self.assertEqual(usage.gateway_estimate("qwen/qwen3.5-plus", {"prompt_tokens": 1000}), 0.0008)
        self.assertEqual(usage.estimate("lecture", {"estimated_cost_cny": 2, "cost_cny": 1})["cost_cny"], 1)

    def test_local_url_skipped_by_default(self):
        res = usage.record(
            base_url="http://127.0.0.1:8080/v1",
            model="qwen3-8b",
            usage={"prompt_tokens": 1000, "completion_tokens": 200},
            job="本地任务",
            stage="本地",
        )
        self.assertIsNone(res)
        self.assertEqual(usage.overview()["totals"]["requests"], 0)

    def test_daily_weekly_monthly_and_cards(self):
        # 基准时间：2026-12-01 15:00 北京（周二，W49；周一 11-30，周日 12-06）
        now_ts = _mktime(2026, 12, 1, 7, 0)
        # 1) 上月：2026-11-15 10:00 北京
        usage.record(
            base_url="https://llmapi.paratera.com/v1",
            model="GLM-4.6V",
            usage={"prompt_tokens": 1_000_000, "completion_tokens": 0},  # ¥2.00
            job="高等代数 · 第 1 讲",
            stage="3/7 板级 OCR · 首轮（给 ASR 当上下文）",
            created_at=_mktime(2026, 11, 15, 2, 0),
        )
        # 2) 本周跨月（周一 2026-11-30 10:00 北京，属于 W49 但不属于 12 月）
        usage.record(
            base_url="https://llmapi.paratera.com/v1",
            model="GLM-4.6V",
            usage={"prompt_tokens": 500_000, "completion_tokens": 0},  # ¥1.00
            job="高等代数 · 第 1 讲",
            stage="3/7 板级 OCR · 终稿",
            created_at=_mktime(2026, 11, 30, 2, 0),
        )
        # 3) 今日（2026-12-01 10:00 北京）
        usage.record(
            base_url="https://llmapi.paratera.com/v1",
            model="GLM-5.3-Flash",
            usage={"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},  # ¥2.50
            job="高等代数 · 第 2 讲",
            stage="纯语音总结 · 分块摘要",
            created_at=_mktime(2026, 12, 1, 2, 0),
        )
        # 4) 失败调用不计入金额但进入最近调用
        usage.record(
            base_url="https://llmapi.paratera.com/v1",
            model="GLM-5.3-Flash",
            job="问答 · 高等代数",
            stage="有问必答",
            status="error",
            http_status=429,
            error="rate limited",
            created_at=_mktime(2026, 12, 1, 3, 0),
        )

        ov = usage.overview(days="all", now_ts=now_ts)
        self.assertAlmostEqual(ov["totals"]["cost_cny"], 5.5, places=4)
        self.assertEqual(ov["totals"]["ok"], 3)
        self.assertEqual(ov["totals"]["errors"], 1)

        # 汇总卡：累计 5.5、本月 2.5、本周 3.5（含 11-30 + 12-01）、今日 2.5
        cards = ov["summary_cards"]
        self.assertAlmostEqual(cards["all_time"]["cost_cny"], 5.5, places=4)
        self.assertAlmostEqual(cards["month"]["cost_cny"], 2.5, places=4)
        self.assertAlmostEqual(cards["week"]["cost_cny"], 3.5, places=4)
        self.assertAlmostEqual(cards["today"]["cost_cny"], 2.5, places=4)

        # 每天 / 每周 / 每月
        self.assertEqual([d["key"] for d in ov["by_day"]], ["2026-11-15", "2026-11-30", "2026-12-01"])
        self.assertEqual([w["key"] for w in ov["by_week"]], ["2026-W46", "2026-W49"])
        self.assertAlmostEqual(ov["by_week"][1]["cost_cny"], 3.5, places=4)
        self.assertEqual([m["key"] for m in ov["by_month"]], ["2026-11", "2026-12"])
        self.assertAlmostEqual(ov["by_month"][0]["cost_cny"], 3.0, places=4)
        self.assertAlmostEqual(ov["by_month"][1]["cost_cny"], 2.5, places=4)

        # 各阶段归并
        stages = {s["stage"]: s for s in ov["by_stage"]}
        self.assertIn("3/7 板级 OCR", stages)
        self.assertAlmostEqual(stages["3/7 板级 OCR"]["cost_cny"], 3.0, places=4)
        self.assertIn("纯语音总结", stages)
        self.assertAlmostEqual(stages["纯语音总结"]["cost_cny"], 2.5, places=4)

        # 各视频
        videos = {v["job"]: v for v in ov["videos"]}
        self.assertAlmostEqual(videos["高等代数 · 第 1 讲"]["cost_cny"], 3.0, places=4)
        self.assertAlmostEqual(videos["高等代数 · 第 2 讲"]["cost_cny"], 2.5, places=4)

        # 最近调用（含失败条）
        self.assertEqual(len(ov["recent"]), 4)
        self.assertEqual(ov["recent"][0]["status"], "error")
        self.assertEqual(ov["recent"][0]["http_status"], 429)


class PersonalUsageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(mock.patch.dict(os.environ, {
            "LECTURE_USAGE_DB": str(self.root / "usage.sqlite3"),
            "LECTURE_VAULT_DIR": str(self.root), "LECTURE_API_JOB": "",
            "LECTURE_USAGE_SYNC_WSL": "0", "L2T_GATEWAY_URL": "",
        }))
        self.cfg = dict(base_url="https://test.invalid/v1", api_key="no-key", model="lecture",
                        _no_fallback=True, max_retries=2)
        self.enterContext(mock.patch.object(cfgmod, "load", return_value={"llm": self.cfg}))
        self.enterContext(mock.patch.object(cfgmod, "llm_settings", return_value=self.cfg))

    @staticmethod
    def response(code, cost, content=""):
        r = mock.Mock(status_code=code, text="模拟响应")
        r.json.return_value = dict(usage={"cost_cny": cost}, choices=[{"message": {"content": content}}])
        return r

    def test_windows_worker_counts_editions_and_billed_retry_once(self):
        self._check_worker("win32")

    def test_mac_worker_counts_editions_and_billed_retry_once(self):
        self._check_worker("darwin")

    def _check_worker(self, platform):
        import worker
        from app import editions, pdf_tools, pipeline, summarize

        work = self.root / "数学" / "1"
        job = dict(id="j1", title="数学第一讲", media_path=str(work / "sample.mp4"))
        params = dict(work_dir=str(work), backend="api", edition="brief-blue")
        ex = mock.Mock(cancel_event=threading.Event())
        tex = (r"\begin{document}\section{导数}" + "\n" +
               # 旧版讲稿只有独立闲话会触发精简请求，保留计费与缓存覆盖。
               "我们先闲聊几句。\n" +
               "变化率可以帮助我们描述曲线的局部性质。\n" * 60 + r"\end{document}")

        def launch(*args, env, **kwargs):
            self.assertEqual(env["LECTURE_API_JOB"], job["title"])
            self.assertEqual(env["L2T_CLIENT_COST_RECEIPT"], "1")
            log = Path(env["LECTURE_API_USAGE_LOG"])
            log.write_text(json.dumps(dict(stage="写稿", usage=dict(estimated_cost_cny=.1, prompt_tokens=400,
                                completion_tokens=25, prompt_cache_hit_tokens=88))) + "\n")
            (work / "build").mkdir()
            (work / "build/notes.pdf").touch()
            proc = mock.Mock(stdout=io.StringIO())
            proc.wait.return_value = proc.poll.return_value = 0
            return proc

        def render(lid, edition):
            editions.render(tex, edition)
            raise ValueError("模拟编译失败")

        with (
            mock.patch.object(worker, "_maybe_auto_publish_cloud"),
            mock.patch.object(pipeline, "sys", platform=platform, executable=sys.executable),
            mock.patch.object(pipeline, "os", wraps=os) as host,
            mock.patch.object(pipeline, "available", return_value=(True, "")),
            mock.patch.object(cfgmod, "notes_api_source", return_value="pipeline"),
            mock.patch.object(pipeline.ondemand, "ensure", return_value={}),
            mock.patch.object(pipeline.ondemand, "mac_enabled", return_value=False),
            mock.patch.object(pipeline, "native_windows_python", return_value=Path("python.exe")),
            mock.patch.object(pipeline, "_native_tools_env", return_value={"LECTURE_API_JOB": "旧任务"}),
            mock.patch.object(pipeline.subprocess, "Popen", side_effect=launch) as spawn,
            mock.patch.object(pipeline, "record_stage"),
            mock.patch.object(pdf_tools, "build_styled_pdf", side_effect=render) as build,
            mock.patch.object(summarize.time, "sleep"),
            mock.patch.object(summarize.requests, "post", side_effect=[
                self.response(503, .01), self.response(200, .02, '{"points":[]}'),
                self.response(200, .03, '{"drop":[]}'),
            ]) as post,
        ):
            host.name = "nt" if platform == "win32" else "posix"
            host.environ = dict(os.environ)
            for _ in range(2):  # 续跑复用主稿与导读、精简缓存。
                self.assertEqual(worker._exec_notes(ex, job, params), ("succeeded", ""))
            self.assertEqual((spawn.call_count, build.call_count, post.call_count), (1, 2, 3))
        receipt = json.loads((work / "logs/generation_usage.json").read_text("utf8"))
        self.assertEqual((receipt["job_id"], receipt["calls"], receipt["estimated_cny"]), ("j1", 4, .16))
        lead = receipt["stages"]["讲义重点导读"]
        self.assertEqual((lead["calls"], lead["errors"], lead["unpriced"], lead["estimated_cny"]), (2, 1, 0, .03))
        self.assertEqual(receipt["stages"]["精简讲义"]["calls"], 1)
        report = json.loads((work / "cost_report.json").read_text("utf8"))
        self.assertEqual((report["source"], report["job_id"]), ("generation_usage", "j1"))
        self.assertEqual(report["totals"], dict(calls=4, errors=1, estimated_cost_cny=.16, unpriced=0,
            prompt_tokens=400, completion_tokens=25, total_tokens=425, cached_tokens=88, missing_token_calls=3))
        for name in ("cost_report.md", "logs/cost_report.log"):
            summary = (work / name).read_text("utf8")
            self.assertIn("累计 4 次调用", summary)
            self.assertIn("¥0.160000", summary)
            self.assertIn("425 tokens", summary)
        self.assertIn("精简讲义", (work / "cost_report.md").read_text("utf8"))
        self.assertTrue(any("累计 4 次调用" in c.args[0] and "0.1600" in c.args[0]
                            for c in ex.log.call_args_list))
        dashboard = usage.overview(days="all")
        self.assertEqual(dashboard["totals"]["errors"], 1)
        self.assertEqual([(v["job"], v["requests"], v["cost_cny"]) for v in dashboard["videos"]],
                         [(job["title"], 4, .16)])

    def test_summary_counts_parallel_blocks_and_only_new_calls_on_resume(self):
        import worker
        from app import pipeline, summarize
        work = self.root / "course" / "1"
        work.mkdir(parents=True)
        pdf = work / "notes.pdf"
        pdf.touch()
        job = dict(id="j2", title="本讲", media_path=str(work / "sample.mp4"))
        params = dict(work_dir=str(work), summarize=True)
        ex = mock.Mock(cancel_event=threading.Event())
        segments = [dict(start=i, end=i + 1, text="lecture") for i in range(2)]
        response = self.response(200, .02, "摘要")
        response.json.return_value["usage"].update(prompt_tokens=120, completion_tokens=30)
        self.cfg.update(chunk_chars=5, max_workers=2)
        usage.connect().close()
        with (
            mock.patch.object(worker, "sys", platform="darwin"),
            mock.patch.object(worker, "_maybe_auto_publish_cloud"),
            mock.patch.object(cfgmod, "load", return_value={"llm": self.cfg, "asr": {}}),
            mock.patch.object(pipeline, "resolve_result_file", return_value=pdf),
            mock.patch.object(pipeline, "transcript_from_asr", return_value=dict(segments=segments, duration=2)),
            mock.patch.object(worker.transcribe, "require_speech"),
            mock.patch.object(summarize.requests, "post", return_value=response) as post,
            mock.patch.object(worker.summary_pdf, "build_summary_pdf", side_effect=[ValueError("排版失败"), None]),
        ):
            with self.assertRaisesRegex(ValueError, "排版失败"):
                worker._exec_notes(ex, job, params)
            path = work / "logs/generation_usage.json"
            receipt = json.loads(path.read_text("utf8"))
            self.assertEqual((receipt["calls"], receipt["prompt_tokens"]), (3, 360))
            self.assertEqual(worker._exec_notes(ex, job, params), ("succeeded", ""))
            self.assertEqual(post.call_count, 4)
        receipt = json.loads(path.read_text("utf8"))
        self.assertEqual(receipt["stages"]["纯语音总结 · 分块摘要"]["calls"], 2)
        self.assertEqual(receipt["stages"]["纯语音总结 · 汇总成稿"]["calls"], 2)
        self.assertEqual((receipt["calls"], receipt["estimated_cny"]), (4, .08))
        totals = json.loads((work / "cost_report.json").read_text("utf8"))["totals"]
        self.assertEqual((totals["calls"], totals["total_tokens"]), (4, 600))
        self.assertEqual([(v["job"], v["requests"]) for v in usage.overview(days="all")["videos"]],
                         [(job["title"], 4)])

    def test_shared_download_preserves_earlier_costs_and_never_bills_for_reuse(self):
        import worker
        from app import generation_lease, pipeline
        path = self.root / "logs/generation_usage.json"
        job = dict(id="new", params_json=json.dumps(dict(work_dir=str(self.root))))
        ex = mock.Mock(cancel_event=threading.Event(), current_stage=None)
        with (
            mock.patch.object(worker, "sys", platform="win32"),
            mock.patch.object(worker, "Execution", return_value=ex),
            mock.patch.object(generation_lease, "coordinate", side_effect=lambda *_: nullcontext(True)),
            mock.patch.object(worker, "_exec_notes") as generate,
        ):
            self.assertEqual(worker.execute(None, job), ("succeeded", ""))
            receipt = json.loads(path.read_text("utf8"))
            self.assertEqual((receipt["job_id"], receipt["calls"]), ("new", 0))
            pipeline.report_usage(self.root, "new", [dict(stage="写稿", cost_cny=.12, call_count=3)], ex.log)
            self.assertEqual(worker.execute(None, job), ("succeeded", ""))
            receipt = json.loads(path.read_text("utf8"))
            self.assertEqual((receipt["calls"], receipt["estimated_cny"]), (3, .12))
            previous = path.read_bytes()
            self.assertEqual(worker.execute(None, dict(job, id="next")), ("succeeded", ""))
            self.assertEqual(path.read_bytes(), previous)
            self.assertIn("新增 0 次调用", ex.log.call_args.args[0])
            with mock.patch.object(Path, "read_text", side_effect=PermissionError()):
                self.assertEqual(worker.execute(None, dict(job, id="read-only")), ("succeeded", ""))
            generate.assert_not_called()
        self.assertEqual(path.read_bytes(), previous)

    def test_cached_audio_does_not_trigger_summary_or_replace_paid_receipt(self):
        import worker
        from app import pipeline
        pdf = self.root / "notes.pdf"
        pdf.touch()
        job = dict(id="cached", media_path=str(self.root / "audio.mp3"))
        params = dict(work_dir=str(self.root), input_source="audio", summarize=True)
        ex = mock.Mock(cancel_event=threading.Event())
        pipeline.report_usage(self.root, "original", [dict(stage="写稿", cost_cny=.12)], ex.log)
        with (
            mock.patch.object(worker, "sys", platform="win32"),
            mock.patch.object(worker, "_maybe_auto_publish_cloud"),
            mock.patch.object(pipeline, "resolve_result_file", return_value=pdf),
            mock.patch.object(pipeline, "export_transcript") as export,
            mock.patch.object(worker, "_exec_summary") as summary,
        ):
            self.assertEqual(worker._exec_notes(ex, job, params), ("succeeded", ""))
            export.assert_called_once_with(self.root)
            summary.assert_not_called()
        receipt = json.loads((self.root / "logs/generation_usage.json").read_text("utf8"))
        self.assertEqual((receipt["job_id"], receipt["estimated_cny"]), ("original", .12))

    def test_exhausted_retries_and_standalone_call(self):
        from app import summarize
        with (mock.patch.object(summarize.time, "sleep"),
              mock.patch.object(summarize.requests, "post", side_effect=summarize.requests.Timeout()),
              self.assertRaises(RuntimeError), usage.capture_job("第一讲") as rows):
            summarize._chat_once(self.cfg, [])
        self.assertEqual([(r["status"], r["cost_cny"]) for r in rows], [("error", None)] * 2)
        row = usage.record(stage="讲义重点导读", usage={"cost_cny": .02})
        self.assertEqual(row["job"], usage._UNLABELED_JOB)
        self.assertEqual(len(rows), 2)
        self.assertEqual(usage.overview()["totals"]["requests"], 3)

    def test_skipped_local_calls_stay_out_of_receipts(self):
        from app import pipeline
        with mock.patch.dict(os.environ, LECTURE_USAGE_RECORD_LOCAL="0"):
            path = self.root / "usage.jsonl"
            path.write_text(json.dumps(dict(base_url="http://127.0.0.1:8080/v1")) + "\n")
            rows = []
            pipeline._drain_usage_log(path, rows=rows)
            self.assertEqual(rows, [])

    def test_parallel_jobs_do_not_share_receipt_rows(self):
        ready = threading.Barrier(2, timeout=5)

        def render(title, cost):
            with usage.capture_job(title) as rows:
                ready.wait()
                usage.record(stage="讲义重点导读", usage={"cost_cny": cost})
                ready.wait()
            return [(r["job"], r["cost_cny"]) for r in rows]

        usage.connect().close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            result = list(pool.map(render, ["甲", "乙"], [.01, .02]))
        self.assertEqual(result, [[("甲", .01)], [("乙", .02)]])
        self.assertEqual(usage.overview()["totals"]["requests"], 2)

    def test_cheatsheet_pool_inherits_job(self):
        from app import cheatsheet, card_extract
        (self.root / "notes.tex").touch()

        def extract(*args):
            usage.record(stage="考前速查卡", usage={"cost_cny": .04})
            raise ValueError("模拟提炼失败")

        with (mock.patch.dict(sys.modules, {"pymupdf": mock.Mock()}),
              mock.patch.object(cheatsheet, "CHEATSHEET_DIR", self.root),
              mock.patch.object(cheatsheet.vault, "resolve_lecture_dir", return_value=self.root),
              mock.patch.object(card_extract, "extract", side_effect=extract),
              self.assertRaisesRegex(ValueError, "模拟提炼失败"), usage.capture_job("第一讲") as rows):
            cheatsheet._smart_sheet("数学", [{"id": "a"}], 1, False, True, False, False, 1)
        self.assertEqual([(r["job"], r["stage"]) for r in rows], [("第一讲", "考前速查卡")])


class UsageHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "usage.sqlite3"
        cls.cfg_path = Path(cls.tmp.name) / "config.json"
        cls.cfg_path.write_text(json.dumps(cfgmod.DEFAULTS, ensure_ascii=False), encoding="utf-8")
        cls.patches = [
            mock.patch.object(usage, "db_path", lambda: cls.db),
            mock.patch.object(usage, "_CONFIG_PATH", cls.cfg_path),
            mock.patch.object(cfgmod, "CONFIG_PATH", cls.cfg_path),
            mock.patch.object(auth, "DB", Path(cls.tmp.name) / "auth.sqlite3"),
        ]
        for p in cls.patches:
            p.start()
        auth.register("tester", "secret123")
        cls.cookie = f"vidsum_session={auth.login('tester', 'secret123')}"
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def _req(self, method: str, path: str, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, data

    def test_usage_endpoints_and_no_relay_routes(self):
        usage.record(
            base_url="https://llmapi.paratera.com/v1",
            model="DeepSeek-V4.1-Flash",
            usage={"prompt_tokens": 100_000, "completion_tokens": 50_000},
            job="信物 · 第 1 讲",
            stage="6/7 JSON→TeX",
        )
        # 未登录 401
        st, _ = self._req("GET", "/api/usage/overview")
        self.assertEqual(st, 401)

        # 看板接口
        st, raw = self._req("GET", "/api/usage/overview?days=30", headers={"Cookie": self.cookie})
        self.assertEqual(st, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertEqual(doc["source"], "direct")
        self.assertIn("summary_cards", doc)
        self.assertIn("by_day", doc)
        self.assertIn("by_week", doc)
        self.assertIn("by_month", doc)
        self.assertEqual(len(doc["videos"]), 1)
        self.assertEqual(doc["videos"][0]["job"], "信物 · 第 1 讲")

        # CSV 导出不含积分列
        st, raw = self._req("GET", "/api/usage/export.csv?days=30", headers={"Cookie": self.cookie})
        self.assertEqual(st, 200)
        text = raw.decode("utf-8-sig")
        self.assertIn("信物 · 第 1 讲", text)
        self.assertNotIn("积分", text)

        # 旧中转路由已移除
        st, _ = self._req("GET", "/api/relay/key", headers={"Cookie": self.cookie})
        self.assertEqual(st, 404)
        st, _ = self._req("POST", "/v1/chat/completions", {"model": "x", "messages": []}, headers={"Cookie": self.cookie})
        self.assertEqual(st, 404)

    def test_settings_custom_price_save_and_clear(self):
        st, _ = self._req(
            "POST",
            "/api/config",
            {"llm": {"price_prompt": 1.25, "price_completion": 5.5}},
            headers={"Cookie": self.cookie},
        )
        self.assertEqual(st, 200)
        cfg = cfgmod.load()
        self.assertAlmostEqual(cfg["llm"]["price_prompt"], 1.25)
        self.assertAlmostEqual(cfg["llm"]["price_completion"], 5.5)

        st, _ = self._req(
            "POST",
            "/api/config",
            {"llm": {"price_prompt": None, "price_completion": ""}},
            headers={"Cookie": self.cookie},
        )
        self.assertEqual(st, 200)
        cfg = cfgmod.load()
        self.assertIsNone(cfg["llm"]["price_prompt"])
        self.assertIsNone(cfg["llm"]["price_completion"])

    def test_frontend_usage_js_clean(self):
        code = (ROOT / "web" / "js" / "usage.js").read_text(encoding="utf-8")
        self.assertNotIn("/api/relay/", code)
        self.assertIn("/api/usage/overview", code)
        self.assertIn("by_week", code)
        self.assertIn("by_month", code)

        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('class="brand-ji">记</span><span class="brand-xue">学</span>', html)
        self.assertIn('brand-logo-lg', html)
        self.assertIn('id="sidebarQuote"', html)
        self.assertIn('/assets/img/pku_seal.svg', html)
        self.assertIn('<option value="notes">讲义 PDF</option>', html)
        self.assertNotIn("（Lecture2Tex 流水线）", html)
        self.assertNotIn('<a href="#/usage" data-route="usage">用量看板</a>', html)
        self.assertIn('id="navUsageBtn"', html)

        st, body = self._req("GET", "/assets/img/pku_seal.svg", headers={"Cookie": self.cookie})
        self.assertEqual(st, 200)
        self.assertIn(b"<svg", body)

        sess = (ROOT / "web" / "js" / "session.js").read_text(encoding="utf-8")
        self.assertNotIn("本地模式", sess)


class WslUsageBridgeTest(unittest.TestCase):
    """验证 Windows 客户端通过 JSONL 桥接同步 WSL 仅语音/完整流水线费用。"""

    def test_sync_checks_cursor_again_after_fetch_and_preserves_batch_counts(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {
                "LECTURE_USAGE_DB": str(Path(tmp) / "usage.sqlite3"), "LECTURE_USAGE_SYNC_WSL": "1"}):
            def fetch(after_id, **kw):
                self.assertEqual(after_id, 0)
                # 另一个进程在拉取尚未结束时已经入库了前一条。
                with usage._db() as conn:
                    conn.execute("INSERT INTO sync_meta VALUES ('wsl_last_id','42')")
                    conn.execute("INSERT INTO api_usage (created_at,cost_cny,call_count) VALUES(1,.02,4)")
                return [dict(id=42, cost_cny=.02), dict(id=43, cost_cny=.03, call_count=3),
                        dict(id=43, cost_cny=.03, call_count=3), dict(id=44, cost_cny=.01)]
            with mock.patch.object(usage, "_fetch_wsl_usage_rows", side_effect=fetch):
                self.assertEqual(usage.sync_from_wsl(force=True), 2)
            totals = usage.overview(days="all")["totals"]
            self.assertEqual((totals["requests"], totals["cost_cny"]), (8, .06))
            with usage._db() as conn:
                self.assertEqual(conn.execute("SELECT value FROM sync_meta WHERE key='wsl_last_id'").fetchone()[0], "44")

    def test_wsl_reader_works_with_both_database_versions(self):
        import sqlite3
        import subprocess
        run = subprocess.run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "lecture2tex-webui"
            root.mkdir()
            source = sqlite3.connect(root / "usage.sqlite3")
            try:
                source.executescript(usage._SCHEMA)
                source.execute("INSERT INTO api_usage (created_at,cost_cny) VALUES(1,.02)")
                source.commit()
                def read_locally(command, **kwargs):
                    args = command[command.index("-c"):]
                    return run([sys.executable, "-B", "-X", "utf8", *args],
                               env=dict(os.environ, HOME=tmp, USERPROFILE=tmp), **kwargs)
                with mock.patch.object(usage.shutil, "which", return_value="wsl.exe"), \
                        mock.patch.object(usage.subprocess, "run", side_effect=read_locally):
                    self.assertEqual(usage._fetch_wsl_usage_rows(0)[0]["call_count"], 1)
                    source.execute("ALTER TABLE api_usage ADD COLUMN call_count INTEGER DEFAULT 3")
                    source.commit()
                    self.assertEqual(usage._fetch_wsl_usage_rows(0)[0]["call_count"], 3)
            finally:
                source.close()

    def test_wsl_environment_forwards_usage_bridge_vars(self):
        from app import pipeline

        env = {
            "LECTURE_API_JOB": "高等代数 · 第 1 讲（仅语音）",
            "LECTURE_API_USAGE_LOG": "/mnt/d/work/logs/.usage.jsonl",
            "LECTURE_USAGE_SKIP_SQLITE": "1",
        }
        pipeline._wsl_environment(env)
        entries = set(env["WSLENV"].split(":"))
        self.assertIn("LECTURE_API_JOB/u", entries)
        self.assertIn("LECTURE_API_USAGE_LOG/u", entries)
        self.assertIn("LECTURE_USAGE_SKIP_SQLITE/u", entries)

    def test_drain_usage_log_incremental_audio_only(self):
        from app import pipeline

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.sqlite3"
            log = Path(tmp) / "usage.jsonl"
            with mock.patch.dict(os.environ, {"LECTURE_USAGE_DB": str(db)}, clear=False):
                rec1 = {
                    "created_at": 1_764_580_000.0,
                    "base_url": "https://llmapi.paratera.com/v1",
                    "model": "DeepSeek-V4.1-Flash",
                    "job": "高等代数 · 第 1 讲（仅语音）",
                    "stage": "5/7 语音分节",
                    "usage": {"prompt_tokens": 50_000, "completion_tokens": 10_000},
                    "latency_ms": 900,
                    "status": "ok",
                    "http_status": 200,
                    "error": "",
                }
                rec2 = {
                    "created_at": 1_764_580_060.0,
                    "base_url": "https://llmapi.paratera.com/v1",
                    "model": "DeepSeek-V4.1-Flash",
                    "job": "高等代数 · 第 1 讲（仅语音）",
                    "stage": "6/7 JSON to TeX（api：通读分节 → 逐节写稿）",
                    "usage": {"prompt_tokens": 80_000, "completion_tokens": 20_000},
                    "latency_ms": 1400,
                    "status": "ok",
                    "http_status": 200,
                    "error": "",
                }
                # 模拟第一条完整 + 第二条尚未写完换行符
                line1 = json.dumps(rec1, ensure_ascii=False) + "\n"
                line2 = json.dumps(rec2, ensure_ascii=False) + "\n"
                log.write_bytes((line1 + line2[:20]).encode("utf-8"))

                off = pipeline._drain_usage_log(log, 0)
                ov1 = usage.overview(days="all")
                self.assertEqual(ov1["totals"]["ok"], 1)
                self.assertGreater(ov1["totals"]["cost_cny"], 0)

                # 补齐第二条并追加一条失败记录
                rec3 = {
                    "created_at": 1_764_580_090.0,
                    "base_url": "https://llmapi.paratera.com/v1",
                    "model": "DeepSeek-V4.1-Flash",
                    "job": "",
                    "stage": "6/7 JSON to TeX（api：通读分节 → 逐节写稿）",
                    "usage": {},
                    "latency_ms": 300,
                    "status": "error",
                    "http_status": 500,
                    "error": "upstream error",
                }
                with log.open("ab") as fh:
                    fh.write((line2[20:] + json.dumps(rec3, ensure_ascii=False) + "\n").encode("utf-8"))

                off2 = pipeline._drain_usage_log(log, off, default_job="高等代数 · 第 1 讲（仅语音）")
                self.assertGreater(off2, off)
                # 重复调用不重复入库
                self.assertEqual(pipeline._drain_usage_log(log, off2), off2)

                ov2 = usage.overview(days="all")
                self.assertEqual(ov2["totals"]["ok"], 2)
                self.assertEqual(ov2["totals"]["errors"], 1)
                self.assertEqual(ov2["totals"]["prompt_tokens"], 130_000)
                self.assertEqual(ov2["totals"]["completion_tokens"], 30_000)
                self.assertGreater(ov2["totals"]["cost_cny"], ov1["totals"]["cost_cny"])
                stages = {s["stage"]: s for s in ov2["by_stage"]}
                self.assertIn("5/7 语音分节", stages)
                self.assertIn("6/7 JSON to TeX", stages)
                self.assertEqual(len(ov2["videos"]), 1)
                self.assertEqual(ov2["videos"][0]["job"], "高等代数 · 第 1 讲（仅语音）")

    def test_local_proxy_billed_errors_and_wsl_sync(self):
        from app import summarize

        self.assertFalse(usage.is_real_api_key(""))
        self.assertFalse(usage.is_real_api_key("ollama"))
        self.assertFalse(usage.is_real_api_key("sk-no-key-required"))
        self.assertTrue(usage.is_real_api_key("sk-real-proxy-key-9999"))

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.sqlite3"
            with mock.patch.dict(os.environ, {"LECTURE_USAGE_DB": str(db)}, clear=False):
                # 1) 本地免费模型（无 key）跳过；带真实 key 的本地反代记账
                self.assertIsNone(usage.record(
                    base_url="http://127.0.0.1:8080/v1",
                    model="qwen3-8b",
                    usage={"prompt_tokens": 1000, "completion_tokens": 500},
                    has_api_key=False,
                ))
                rec_proxy = usage.record(
                    base_url="http://127.0.0.1:3000/v1",
                    model="DeepSeek-V4.1-Flash",
                    usage={"prompt_tokens": 100_000, "completion_tokens": 20_000},
                    job="反代测试讲",
                    stage="有问必答",
                    has_api_key=True,
                )
                self.assertIsNotNone(rec_proxy)
                self.assertGreater(rec_proxy["cost_cny"], 0)

                # 2) HTTP 200 空内容但已返回 usage：summarize._chat_once 抛错前仍记账并计入合计费用
                class FakeEmptyResp:
                    status_code = 200
                    text = ""

                    def json(self):
                        return {
                            "model": "DeepSeek-V4.1-Flash",
                            "choices": [{"message": {"content": ""}}],
                            "usage": {"prompt_tokens": 50_000, "completion_tokens": 10_000},
                        }

                with mock.patch.object(summarize.requests, "post", return_value=FakeEmptyResp()):
                    with self.assertRaises(RuntimeError):
                        summarize._chat_once({
                            "provider": "api",
                            "base_url": "https://api.example.com/v1",
                            "model": "DeepSeek-V4.1-Flash",
                            "api_key": "sk-valid-key-123456",
                            "max_retries": 1,
                            "_usage_job": "空包测试讲",
                            "_usage_stage": "纯语音总结",
                        }, [{"role": "user", "content": "hi"}])

                ov = usage.overview(days="all")
                self.assertEqual(ov["totals"]["ok"], 1)
                self.assertEqual(ov["totals"]["errors"], 1)
                self.assertEqual(ov["totals"]["prompt_tokens"], 150_000)
                self.assertEqual(ov["totals"]["completion_tokens"], 30_000)
                self.assertGreater(ov["totals"]["cost_cny"], rec_proxy["cost_cny"])

                # 3) WSL 手工记录同步：增量入库且幂等不重复
                fake_wsl_rows = [
                    {
                        "id": 41,
                        "created_at": 1_764_581_000.0,
                        "base_url": "https://llmapi.paratera.com/v1",
                        "model": "DeepSeek-V4.1-Flash",
                        "tier": "offpeak",
                        "price_source": "builtin",
                        "job": "信物 · 第 5 讲（仅语音）",
                        "stage": "5/7 语音分节",
                        "prompt_tokens": 40_000,
                        "completion_tokens": 8_000,
                        "cached_tokens": 0,
                        "cost_cny": 0.072,
                        "latency_ms": 750,
                        "status": "ok",
                        "http_status": 200,
                        "error": "",
                    }
                ]
                seen_after = []

                def fake_fetch(after_id, distro=None, limit=1000):
                    seen_after.append(after_id)
                    return [r for r in fake_wsl_rows if r["id"] > after_id]

                with mock.patch.object(usage, "_fetch_wsl_usage_rows", side_effect=fake_fetch):
                    n1 = usage.sync_from_wsl(force=True)
                    n2 = usage.sync_from_wsl(force=True)
                self.assertEqual(n1, 1)
                self.assertEqual(n2, 0)
                self.assertEqual(seen_after, [0, 41])
                ov_after = usage.overview(days="all")
                self.assertEqual(ov_after["totals"]["ok"], 2)
                self.assertIn("信物 · 第 5 讲（仅语音）", [v["job"] for v in ov_after["videos"]])


if __name__ == "__main__":
    unittest.main()

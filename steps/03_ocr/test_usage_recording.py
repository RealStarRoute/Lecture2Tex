"""验证 steps/03_ocr/api_base.record_api_usage 直接落库到本地用量 SQLite。"""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api_base


class UsageRecordingTest(unittest.TestCase):
    def test_retry_metering_retains_first_response_and_terminal_attempt(self):
        import io
        import json
        from urllib.error import HTTPError

        class Reply(io.BytesIO):
            def getcode(self):
                return 200

        url = "https://test.invalid/v1"
        cfg = dict(api_base.DEFAULTS, api_key="test-only", base_url=url,
                   model="lecture", max_retries=2, retry_backoff_s=0)
        def failed():
            data = {"error": "invalid answer", "model": "real-model",
                    "usage": {"prompt_tokens": 60, "prompt_cache_hit_tokens": 20, "estimated_cost_cny": .003}}
            return HTTPError(url, 502, "gateway", {}, io.BytesIO(json.dumps(data).encode()))
        ok = Reply(b'{"model":"real-model","usage":{"prompt_tokens":40,"estimated_cost_cny":0.001},'
                   b'"choices":[{"message":{"content":"ok"}}]}')
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, LECTURE_USAGE_DB=tmp+"/usage.sqlite3", LECTURE_API_USAGE_LOG=tmp+"/bridge.jsonl",
                         LECTURE_USAGE_SKIP_SQLITE="0", LECTURE_API_JOB="retry-test"),
              patch.object(api_base, "gateway_for", return_value=True),
              patch.object(api_base, "gateway_open", side_effect=[
                  failed(), TimeoutError(), ok, failed(), failed(), failed()]) as send):
            client = api_base.APIClient(cfg)
            self.assertEqual(client.chat([{}])[0], "ok")
            with self.assertRaises(api_base.APIError):
                client.chat([{}])
            bridge = [json.loads(r) for r in (Path(tmp)/"bridge.jsonl").read_text("utf8").splitlines()]
            self.assertEqual(len(bridge), send.call_count)
            self.assertEqual([r["http_status"] for r in bridge], [502,None,200,502,502,502])
            conn = sqlite3.connect(Path(tmp)/"usage.sqlite3")
            try:
                rows = conn.execute("SELECT model,status,prompt_tokens,cached_tokens,cost_cny FROM api_usage ORDER BY id").fetchall()
            finally:
                conn.close()
            billed_error = ("real-model","error",60,20,.003)
            self.assertEqual(rows, [billed_error,("lecture","error",0,0,None),
                                    ("real-model","ok",40,0,.001)] + [billed_error]*3)

    def test_cached_daily_limit_does_not_create_phantom_requests(self):
        import io
        from urllib.error import HTTPError
        cfg = dict(api_base.DEFAULTS, api_key="test-only",base_url="https://test.invalid/v1")
        fail = HTTPError(cfg["base_url"],429,"limited",{},io.BytesIO("今日团队模型调用次数已用完".encode()))
        with (patch.object(api_base,"gateway_for",return_value=True),
              patch.object(api_base,"gateway_open",side_effect=fail) as send,
              patch.object(api_base,"record_api_usage") as log):
            client = api_base.APIClient(cfg)
            for _ in range(3):
                with self.assertRaises(api_base.APIError):
                    client.chat([{}])
            self.assertEqual((send.call_count, log.call_count), (1,1))

    def test_first_pass_marker_is_gateway_only_and_old_gateway_model_wins(self):
        base = "https://students.example"
        plus = "qwen/qwen3.5-plus"
        reply = {"model": plus, "choices": [{"message": {"content": "abc"}}],
                 "usage": {"prompt_tokens": 42}}
        with (patch.dict(os.environ, L2T_GATEWAY_URL=base),
              patch.object(api_base, "record_api_usage") as record,
              patch.object(api_base.APIClient, "_json", return_value=reply) as send):
            for url, expected in [(base + "/api/model/v1", "board_ocr_pass1"),
                                  ("https://third-party.invalid/v1", None)]:
                cfg = dict(api_base.DEFAULTS, base_url=url, model="lecture", api_key="no-key")
                client = api_base.APIClient(cfg, board_ocr_pass1=True)
                client.chat([{"role": "user", "content": "sample"}])
                self.assertEqual(send.call_args.kwargs["payload"].get("purpose"), expected)
                self.assertEqual(record.call_args.args[1:3], (plus, reply["usage"]))

    def test_concurrent_ledger_preserves_every_response(self):
        import json
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "usage.jsonl"
            env = {"LECTURE_API_USAGE_LOG": str(log), "LECTURE_USAGE_SKIP_SQLITE": "1"}
            def record(i):
                api_base.record_api_usage("test","mock",{"prompt_tokens":42}, "审校",job=str(i))
            with patch.dict(os.environ,env), ThreadPoolExecutor(10) as workers:
                list(workers.map(record,range(250)))
            jobs = [int(json.loads(line)["job"]) for line in log.read_text("utf8").splitlines()]
            self.assertEqual(sorted(jobs),list(range(250)))

    def test_record_api_usage_writes_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.sqlite3"
            env = {
                "LECTURE_USAGE_DB": str(db),
                "LECTURE_API_JOB": "高等代数 · 第 1 讲",
                "LECTURE_API_STAGE": "3/7 板级 OCR · 首轮",
            }
            with patch.dict(os.environ, env, clear=False):
                api_base.record_api_usage(
                    "https://llmapi.paratera.com/v1",
                    "GLM-4.6V",
                    {"prompt_tokens": 5000, "completion_tokens": 1000},
                    "fallback-stage",
                    latency_ms=420,
                )
            self.assertTrue(db.is_file())
            conn = sqlite3.connect(str(db))
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM api_usage").fetchall()
            conn.close()
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual(r["job"], "高等代数 · 第 1 讲")
            self.assertEqual(r["stage"], "3/7 板级 OCR · 首轮")
            self.assertEqual(r["model"], "GLM-4.6V")
            self.assertEqual(r["prompt_tokens"], 5000)
            self.assertEqual(r["completion_tokens"], 1000)
            self.assertGreater(r["cost_cny"], 0)
            self.assertEqual(r["latency_ms"], 420)

    def test_record_api_usage_jsonl_bridge_and_skip_sqlite(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.sqlite3"
            log = Path(tmp) / "usage.jsonl"
            env = {
                "LECTURE_USAGE_DB": str(db),
                "LECTURE_API_USAGE_LOG": str(log),
                "LECTURE_USAGE_SKIP_SQLITE": "1",
                "LECTURE_API_JOB": "信物 · 第 2 讲（仅语音）",
                "LECTURE_API_STAGE": "5/7 语音分节",
            }
            with patch.dict(os.environ, env, clear=False):
                api_base.record_api_usage(
                    "https://llmapi.paratera.com/v1",
                    "DeepSeek-V4.1-Flash",
                    {"prompt_tokens": 8000, "completion_tokens": 2000},
                    "5/7 互证融合",
                    latency_ms=610,
                )
                api_base.record_api_usage(
                    "https://llmapi.paratera.com/v1",
                    "DeepSeek-V4.1-Flash",
                    {},
                    "5/7 互证融合",
                    latency_ms=120,
                    status="error",
                    http_status=429,
                    error="rate limit",
                )
            self.assertFalse(db.exists())
            lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["job"], "信物 · 第 2 讲（仅语音）")
            self.assertEqual(lines[0]["stage"], "5/7 语音分节")
            self.assertEqual(lines[0]["usage"]["prompt_tokens"], 8000)
            self.assertEqual(lines[0]["status"], "ok")
            self.assertEqual(lines[1]["status"], "error")
            self.assertEqual(lines[1]["http_status"], 429)

    def test_batch_output_and_malformed_chat_record_usage(self):
        import json

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "usage.sqlite3"
            env = {
                "LECTURE_USAGE_DB": str(db),
                "LECTURE_API_JOB": "数学分析 · 第 3 讲",
                "LECTURE_API_STAGE": "",
            }
            cfg = api_base.load_api_config(
                require_key=False,
                base_url="http://127.0.0.1:3000/v1",
                api_key="sk-real-proxy-key-123456",
                model="GLM-4.6V",
            )
            client = api_base.APIClient(cfg)
            batch_jsonl = "\n".join([
                json.dumps({
                    "custom_id": "line-1",
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": "GLM-4.6V",
                            "choices": [{"message": {"content": "ok"}}],
                            "usage": {"prompt_tokens": 4000, "completion_tokens": 500},
                        },
                    },
                }),
                json.dumps({
                    "custom_id": "line-2",
                    "error": {"message": "bad image"},
                    "response": {"status_code": 400, "body": {}},
                }),
            ]).encode("utf-8")
            with patch.dict(os.environ, env, clear=False):
                with patch.object(client, "_request", return_value=(200, batch_jsonl)):
                    out = client.download_batch_output({"output_file_id": "f1", "metadata": {"model": "GLM-4.6V"}})
                self.assertEqual(len(out), 2)
                # HTTP 200 返回结构异常但含 usage 时也必须记账（含本地反代地址 + 真实 Key）
                malformed = {"usage": {"prompt_tokens": 3000, "completion_tokens": 1000}}
                with patch.object(client, "_json", return_value=malformed):
                    with self.assertRaises(api_base.APIError):
                        client.chat([{"role": "user", "content": "hi"}])

            conn = sqlite3.connect(str(db))
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT stage, status, prompt_tokens, completion_tokens, cost_cny FROM api_usage ORDER BY id").fetchall()
            conn.close()
            self.assertEqual(len(rows), 3)
            self.assertEqual(rows[0]["stage"], "3/7 板级 OCR · Batch")
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["prompt_tokens"], 4000)
            self.assertGreater(rows[0]["cost_cny"], 0)
            self.assertEqual(rows[1]["status"], "error")
            self.assertEqual(rows[2]["status"], "error")
            self.assertEqual(rows[2]["prompt_tokens"], 3000)
            self.assertGreater(rows[2]["cost_cny"], 0)


if __name__ == "__main__":
    unittest.main()

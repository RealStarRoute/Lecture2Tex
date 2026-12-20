"""验证 steps/03_ocr/api_base.record_api_usage 直接落库到本地用量 SQLite。"""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api_base


class UsageRecordingTest(unittest.TestCase):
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

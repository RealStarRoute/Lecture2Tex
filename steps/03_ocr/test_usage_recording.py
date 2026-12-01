"""验证 steps/03_ocr/api_base.record_api_usage 直接落库到本地用量 SQLite。"""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api_base


class UsageRecordingTest(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()

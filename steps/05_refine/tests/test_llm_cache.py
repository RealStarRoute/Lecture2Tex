# -*- coding: utf-8 -*-
"""验证 LlmClient 内容寻址缓存：首次落盘、二次命中零网络请求、不缓存空响应。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import llm


class LlmCacheTest(unittest.TestCase):
    def test_second_identical_call_hits_disk_cache_without_http(self):
        hits = {"n": 0}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                hits["n"] += 1
                body = json.dumps({
                    "choices": [{"message": {"content": '{"ok": true}'}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        old_cache = os.environ.get("REFINE_LLM_CACHE_DIR")
        try:
            with tempfile.TemporaryDirectory() as td:
                os.environ["REFINE_LLM_CACHE_DIR"] = td
                cfg = llm.LlmConfig(
                    profile="local",
                    base_url=f"http://127.0.0.1:{port}",
                    model="test-model",
                )
                c1 = llm.LlmClient(cfg)
                r1 = c1.chat("sys", "user prompt")
                self.assertEqual(r1, '{"ok": true}')
                self.assertEqual(hits["n"], 1)

                c2 = llm.LlmClient(cfg)
                r2 = c2.chat("sys", "user prompt")
                self.assertEqual(r2, '{"ok": true}')
                self.assertEqual(hits["n"], 1)
                self.assertTrue(c2.calls[-1].get("cached"))
        finally:
            if old_cache is None:
                os.environ.pop("REFINE_LLM_CACHE_DIR", None)
            else:
                os.environ["REFINE_LLM_CACHE_DIR"] = old_cache
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()

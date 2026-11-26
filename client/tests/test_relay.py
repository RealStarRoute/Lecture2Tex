# -*- coding: utf-8 -*-
"""统一 API 中转与用量看板：计价、Key/额度存储、经 server 的端到端转发（假上游）。

    cd client && python -m unittest tests.test_relay
"""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import auth  # noqa: E402
from app import relay  # noqa: E402
import server  # noqa: E402

UPSTREAM_KEY = "sk-upstream-secret-123456"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 100,
         "prompt_tokens_details": {"cached_tokens": 200}}


def _mktime(y, mo, d, h, mi):
    import calendar
    return calendar.timegm((y, mo, d, h, mi, 0))


class PricingTest(unittest.TestCase):
    def test_peak_hours_beijing(self):
        # 高峰 = 北京时间工作日 9:00–12:00、14:00–18:00（UTC+8，对应 UTC 的 -8 小时）
        self.assertTrue(relay.is_peak(_mktime(2026, 11, 26, 2, 0)))     # 周四 10:00 北京（上午高峰）
        self.assertTrue(relay.is_peak(_mktime(2026, 11, 26, 7, 59)))    # 15:59 北京（下午高峰内）
        self.assertFalse(relay.is_peak(_mktime(2026, 11, 26, 10, 0)))   # 18:00 北京（下午高峰已结束）
        self.assertFalse(relay.is_peak(_mktime(2026, 11, 26, 4, 0)))    # 12:00 北京（午休）
        self.assertFalse(relay.is_peak(_mktime(2026, 11, 26, 0, 59)))   # 08:59 北京（上午高峰未开始）
        self.assertFalse(relay.is_peak(_mktime(2026, 11, 28, 2, 0)))    # 周六

    def test_estimate_offpeak_is_half_of_peak(self):
        peak = relay.estimate("DeepSeek-V4.1-Flash", USAGE, _mktime(2026, 11, 26, 2, 0))
        off = relay.estimate("deepseek-flash", USAGE, _mktime(2026, 11, 26, 12, 0))
        self.assertEqual(peak["tier"], "peak")
        self.assertEqual(off["tier"], "offpeak")
        self.assertEqual(peak["model"], "DeepSeek-V4.1-Flash")       # 别名归一
        self.assertAlmostEqual(peak["cost_cny"], off["cost_cny"] * 2, places=10)
        # (1000-200)*2 + 200*0.04 + 100*8) / 1e6
        self.assertAlmostEqual(peak["cost_cny"], (800 * 2 + 200 * 0.04 + 100 * 8) / 1e6, places=12)

    def test_tokens_both_field_styles(self):
        self.assertEqual(relay.tokens_of({"prompt_tokens": 100, "completion_tokens": 10,
                                          "prompt_cache_hit_tokens": 30}), (100, 10, 30))
        self.assertEqual(relay.tokens_of({"prompt_tokens": 100, "completion_tokens": 10,
                                          "prompt_tokens_details": {"cached_tokens": 30}}), (100, 10, 30))
        self.assertEqual(relay.tokens_of({"prompt_tokens": 100, "prompt_cache_hit_tokens": 500}), (100, 0, 100))
        self.assertEqual(relay.tokens_of(None), (0, 0, 0))

    def test_model_not_listed_is_rejected(self):
        self.assertIsNone(relay.resolve_model("gpt-4o"))
        self.assertEqual(relay.resolve_model("DeepSeek-Flash"), "DeepSeek-V4.1-Flash")
        self.assertEqual(relay.resolve_model("DeepSeek-V4.1-Flash"), "DeepSeek-V4.1-Flash")

    def test_custom_price_overrides(self):
        with mock.patch.object(relay.cfgmod, "load",
                               return_value={"relay": {"prices": {"My-Model": {"flat": {"prompt": 1.0,
                                                                                              "completion": 2.0}}}}}):
            self.assertEqual(relay.resolve_model("my-model"), "My-Model")
            est = relay.estimate("My-Model", USAGE, 0)
            self.assertEqual(est["tier"], "flat")
            self.assertAlmostEqual(est["cost_cny"], (1000 * 1.0 + 100 * 2.0) / 1e6, places=12)

    def test_stage_group(self):
        self.assertEqual(relay._stage_group("3/7 板级 OCR · 首轮（给 ASR 当上下文）"), "3/7 板级 OCR")
        self.assertEqual(relay._stage_group("（未标注阶段）"), "（未标注阶段）")


class RelayStoreTest(unittest.TestCase):
    """纯存储层：Key 签发/鉴权/撤销、额度发放（走临时库）。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patcher = mock.patch.object(relay, "db_path", lambda: Path(self.tmp.name) / "relay.sqlite3")
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.tmp.cleanup()

    def test_issue_authenticate_revoke(self):
        issued = relay.issue_key("alice", "测试")
        self.assertTrue(issued["key"].startswith("l2t_"))
        self.assertEqual(issued["balance"]["granted"], 2000.0)       # 第一次领 Key 自动开户
        who = relay.authenticate("Bearer " + issued["key"])
        self.assertEqual(who, ("alice", issued["id"]))
        self.assertIsNone(relay.authenticate("Bearer l2t_not-a-key"))
        self.assertIsNone(relay.authenticate("sk-other-format"))
        self.assertTrue(relay.revoke_key("alice"))
        self.assertIsNone(relay.authenticate("Bearer " + issued["key"]))
        # 重发新 Key：余额保留，旧 Key 已失效
        again = relay.issue_key("alice")
        self.assertEqual(again["balance"]["granted"], 2000.0)
        self.assertIsNotNone(relay.authenticate("Bearer " + again["key"]))

    def test_grant_add_and_set(self):
        relay.grant_credits("bob", 100)
        relay.grant_credits("bob", 50)
        self.assertEqual(relay.grant_credits("bob", 10)["remaining"], 160.0)
        self.assertEqual(relay.grant_credits("bob", 9, mode="set")["granted"], 9.0)
        with self.assertRaises(ValueError):
            relay.grant_credits("", 10)
        with self.assertRaises(ValueError):
            relay.grant_credits("bob", "abc")

    def test_estimate_uses_call_time_tier(self):
        # usage 表里 tier 取调用时刻的峰/谷；同一天的 10 点与 20 点应分别记 peak / offpeak
        e1 = relay.estimate("DeepSeek-V4.1-Flash", USAGE, _mktime(2026, 11, 26, 2, 0))
        e2 = relay.estimate("DeepSeek-V4.1-Flash", USAGE, _mktime(2026, 11, 26, 12, 0))
        self.assertEqual((e1["tier"], e2["tier"]), ("peak", "offpeak"))


class _Upstream(BaseHTTPRequestHandler):
    """假上游：记录收到的请求，回一段带 usage 的标准 chat 响应。"""
    requests: list[dict] = []
    behave: dict = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        _Upstream.requests.append({"path": self.path, "auth": self.headers.get("Authorization"),
                                   "job": self.headers.get("X-Lecture-Job"),
                                   "stage": self.headers.get("X-Lecture-Stage"), "body": body})
        mode = _Upstream.behave.get("mode")
        if mode == "500":
            payload, code = json.dumps({"error": "upstream boom"}).encode(), 500
        elif mode == "garbage":
            payload, code = b"<html>not json</html>", 200
        else:
            payload, code = json.dumps({
                "id": "chat-1", "model": body.get("model"),
                "choices": [{"message": {"role": "assistant", "content": "你好"}}],
                "usage": dict(USAGE),
            }, ensure_ascii=False).encode(), 200
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class RelayHttpTest(unittest.TestCase):
    """经 server.Handler 的端到端：鉴权、转发、记账、402、看板接口。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.db = Path(cls.tmp.name) / "relay.sqlite3"
        # 先起假上游拿到端口，环境补丁一次配全（测试期间 server 里的 upstream() 读这个环境变量）
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
        cls.upstream_port = cls.upstream.server_address[1]
        cls.patchers = [
            mock.patch.object(relay, "db_path", lambda: cls.db),
            mock.patch.dict(os.environ, {
                "LECTURE_RELAY_UPSTREAM_URL": f"http://127.0.0.1:{cls.upstream_port}/v1",
                "LECTURE_RELAY_UPSTREAM_KEY": UPSTREAM_KEY,
                "LECTURE_ADMINS": "admin",
                "WEBUI_QUEUE_DB": str(Path(cls.tmp.name) / "queue.sqlite3"),
            }),
        ]
        for p in cls.patchers:
            p.start()
        threading.Thread(target=cls.upstream.serve_forever, daemon=True).start()

        cls.old_auth = server.auth.DB
        server.auth.DB = Path(cls.tmp.name) / "auth.sqlite3"
        server.auth.register("admin", "Admin12345!")
        server.auth.register("user", "User123456!")
        cls.admin_cookie = "vidsum_session=" + server.auth.login("admin", "Admin12345!")
        cls.user_cookie = "vidsum_session=" + server.auth.login("user", "User123456!")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.port = cls.srv.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.upstream.shutdown()
        for p in cls.patchers:
            p.stop()
        server.auth.DB = cls.old_auth
        cls.tmp.cleanup()

    def _req(self, method, path, body=None, headers=None, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        payload = body if raw else (json.dumps(body).encode() if body is not None else None)
        if isinstance(payload, str):
            payload = payload.encode()
        out_headers = dict(headers or {})
        if payload is not None:
            out_headers.setdefault("Content-Type", "application/json")
        c.request(method, path, body=payload, headers=out_headers)
        r = c.getresponse()
        data = r.read()
        headers_out = dict(r.getheaders())
        c.close()
        return r.status, headers_out, data

    def _chat(self, key, *, model="DeepSeek-V4.1-Flash", job=None, stage=None, extra=None):
        import urllib.parse
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        if job:
            # 与流水线客户端一致（api_base.relay_headers）：HTTP 头只许 ASCII，按 UTF-8 百分号编码
            headers["X-Lecture-Job"] = urllib.parse.quote(job, safe="")
        if stage:
            headers["X-Lecture-Stage"] = urllib.parse.quote(stage, safe="")
        body = {"model": model, "messages": [{"role": "user", "content": "你好"}]}
        if extra:
            body.update(extra)
        return self._req("POST", "/v1/chat/completions", body, headers)

    def test_new_workbench_keeps_usage_and_new_modules(self):
        from html.parser import HTMLParser
        class IDs(HTMLParser):
            def __init__(self):
                super().__init__(); self.ids = []
            def handle_starttag(self, tag, attrs):
                self.ids += [v for k, v in attrs if k == 'id']
        status, _, html = self._req('GET', '/', headers={'Cookie': self.user_cookie})
        self.assertEqual(status, 200)
        parser = IDs(); parser.feed(html.decode())
        for name in ['page-usage', 'page-qa', 'page-knowledge', 'page-courses', 'page-workspace']:
            self.assertIn(name, parser.ids)
        self.assertEqual(len(parser.ids), len(set(parser.ids)), '重复 DOM id')
        import re
        code = (ROOT / 'web/js/usage.js').read_text()
        for name in re.findall(r"\$\('([^']+)'\)", code):
            self.assertIn(name, parser.ids, f'用量看板缺少元素：{name}')
        for path in ['/assets/js/usage.js', '/assets/js/app.js', '/assets/styles.css']:
            self.assertEqual(self._req('GET', path)[0], 200, path)
        self.assertEqual(self._req('GET', '/api/usage/overview')[0], 401)
        self.assertEqual(self._req('GET', '/api/usage/overview', headers={
            'Cookie': self.user_cookie, 'Origin': 'https://foreign.invalid'})[0], 403)

    def test_relay_bypasses_same_origin_and_json_checks(self):
        # 恶意网页发不了这个请求（要 Bearer Key），所以中转不需要同源检查；
        # 反而必须**不**被同源检查挡住：客户端程序不带 Origin/Sec-Fetch 头。
        issued = relay.issue_key("user")
        st, _, data = self._chat(issued["key"])
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["choices"][0]["message"]["content"], "你好")

    def test_auth_and_forward_and_ledger(self):
        issued = relay.issue_key("user")
        before = relay.overview("user")["totals"]
        st, hdr, data = self._chat(issued["key"], job="线代 09-07", stage="6/7 JSON to TeX")
        self.assertEqual(st, 200)
        # 上游收到的是服务端自己的 Key；X-Lecture-* 归属标签只用于本端记账，不透传上游
        up = _Upstream.requests[-1]
        self.assertEqual(up["auth"], "Bearer " + UPSTREAM_KEY)
        self.assertIsNone(up["job"])
        self.assertNotIn(issued["key"], data.decode())
        # 响应头带费用信息，余额按响应头里的积分扣减
        credits = float(hdr["X-Lecture-Credits"])
        self.assertGreater(credits, 0)
        after = relay.overview("user")["totals"]
        self.assertEqual(after["ok"], before["ok"] + 1)
        self.assertAlmostEqual(after["credits"], before["credits"] + credits, places=4)
        row = relay.overview("user")["recent"][0]
        self.assertEqual(row["job"], "线代 09-07")
        self.assertEqual(row["stage"], "6/7 JSON to TeX")
        self.assertEqual(row["model"], "DeepSeek-V4.1-Flash")
        self.assertEqual(row["cached_tokens"], 200)

    def test_bad_key_and_model_and_stream(self):
        self.assertEqual(self._chat("l2t_wrong")[:1], (401,))
        self.assertEqual(self._chat("l2t_wrong")[2].decode().find("invalid_api_key") >= 0, True)
        issued = relay.issue_key("user")
        st, _, data = self._chat(issued["key"], model="gpt-4o")
        self.assertEqual(st, 403)
        self.assertIn(b"model_not_allowed", data)
        st, _, data = self._chat(issued["key"], extra={"stream": True})
        self.assertEqual(st, 400)
        self.assertIn(b"stream_not_supported", data)

    def test_upstream_5xx_is_recorded_not_charged(self):
        issued = relay.issue_key("user")
        before = relay.overview("user")["totals"]
        _Upstream.behave["mode"] = "500"
        try:
            st, _, data = self._chat(issued["key"])
            self.assertEqual(st, 500)
            self.assertIn(b"upstream boom", data)
        finally:
            _Upstream.behave["mode"] = ""
        after = relay.overview("user")["totals"]
        self.assertEqual(after["cost_cny"], before["cost_cny"])
        self.assertEqual(after["errors"], before["errors"] + 1)
        self.assertEqual(after["ok"], before["ok"])

    def test_quota_denied_402_without_touching_upstream(self):
        issued = relay.issue_key("poor")
        relay.grant_credits("poor", 0, mode="set")         # 余额清零：任何一笔费用都付不起
        calls = len(_Upstream.requests)
        st, _, data = self._chat(issued["key"])
        self.assertEqual(st, 402)
        self.assertIn(b"insufficient_quota", data)
        self.assertEqual(len(_Upstream.requests), calls)   # 没有转发
        denied = relay.overview("poor")["totals"]["denied"]
        self.assertEqual(denied, 1)

    def test_models_endpoint(self):
        st, _, data = self._req("GET", "/v1/models")
        self.assertEqual(st, 200)
        ids = [m["id"] for m in json.loads(data)["data"]]
        self.assertIn("DeepSeek-V4.1-Flash", ids)
        # 浏览器接口的同源检查不适用于中转路径
        st, _, _ = self._req("GET", "/v1/models", headers={"Origin": "http://evil.example"})
        self.assertEqual(st, 200)

    # ---- 网页端接口（登录会话） ----
    def test_web_key_issue_and_usage_overview(self):
        st, _, data = self._req("GET", "/api/relay/key", headers={"Cookie": self.user_cookie})
        self.assertEqual(st, 200)
        info = json.loads(data)
        self.assertFalse(info["is_admin"])
        self.assertIn("configured", info)
        self.assertIn("price_note", info)
        st, _, data = self._req("POST", "/api/relay/key", {"name": "测试"}, {"Cookie": self.user_cookie})
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(data)["key"].startswith("l2t_"))

    def test_usage_overview_scoped_and_admin_only_all(self):
        st, _, data = self._req("GET", "/api/usage/overview?days=30", headers={"Cookie": self.user_cookie})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(data)["owner"], "user")
        # 非管理员带 all=1 仍只看自己
        st, _, data = self._req("GET", "/api/usage/overview?all=1", headers={"Cookie": self.user_cookie})
        self.assertEqual(json.loads(data)["owner"], "user")
        st, _, data = self._req("GET", "/api/usage/overview?all=1", headers={"Cookie": self.admin_cookie})
        self.assertIsNone(json.loads(data)["owner"])

    def test_quota_api_admin_only(self):
        st, _, data = self._req("POST", "/api/relay/quota",
                                {"username": "user", "credits": 100},
                                {"Cookie": self.user_cookie, "Content-Type": "application/json"})
        self.assertEqual(st, 403)
        # 用户余额被前面的用例扣过一点，期望值按发放前的余额动态算
        _, _, data = self._req("GET", "/api/relay/key", headers={"Cookie": self.user_cookie})
        before = json.loads(data)["balance"]["remaining"]
        st, _, data = self._req("POST", "/api/relay/quota",
                                {"username": "user", "credits": 100},
                                {"Cookie": self.admin_cookie, "Content-Type": "application/json"})
        self.assertEqual(st, 200)
        self.assertAlmostEqual(json.loads(data)["balance"]["remaining"], before + 100, places=4)
        st, _, data = self._req("GET", "/api/relay/users", headers={"Cookie": self.admin_cookie})
        owners = {u["owner_id"] for u in json.loads(data)["users"]}
        self.assertIn("user", owners)

    def test_usage_csv_export(self):
        st, _, data = self._req("GET", "/api/usage/export.csv?days=30", headers={"Cookie": self.user_cookie})
        self.assertEqual(st, 200)
        self.assertTrue(data.startswith(b"\xef\xbb\xbf"))

    def test_unknown_relay_api_404(self):
        st, _, _ = self._req("GET", "/api/relay/nope", headers={"Cookie": self.user_cookie})
        self.assertEqual(st, 404)


if __name__ == "__main__":
    unittest.main()

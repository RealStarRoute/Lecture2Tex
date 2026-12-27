"""网关鉴权、自动接入、配额和共享内容边界回归。所有数据放临时目录。"""
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
import gateway_access
from app import cloud_study, cloud_sync, config, gateway_security as security
from app.routes import model_gateway


class SharedBudgetTest(unittest.TestCase):
    def test_glm54_hold_meter_failure_and_receipt(self):
        from contextlib import closing
        from types import SimpleNamespace
        import sqlite3
        from app import pipeline, usage

        model = "z-ai/glm-5.4"
        responses = []
        handler = SimpleNamespace(headers={"Content-Length": "128"}, gateway_subject="test",
            _body=lambda: dict(messages=[dict(role="user", content="mock")], purpose="content_review"),
            _json=lambda data, code=200: responses.append((code, data)))
        counts = dict(input_tokens=1000, output_tokens=100, input_tokens_details={"cached_tokens": 400})
        replies = [
            dict(choices=[dict(message=dict(content="ok"))], usage=counts),
            dict(error="bad reply", usage=dict(counts, cost_cny=.0031)),
            dict(choices=[dict(message=dict(content="ok"))], usage={}),
        ]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, L2T_MODEL_BASE_URL="https://mock.invalid/v1",
                         L2T_MODEL_KEY="test-only", L2T_JUDGE_MODEL=model,
                         L2T_MODEL_DAILY_CNY="8", L2T_MODEL_DAILY_REQUESTS="100"),
              patch.object(config, "db_dir", return_value=Path(tmp)),
              patch.object(usage, "db_path", return_value=Path(tmp) / "usage.sqlite3"),
              patch.object(security, "consume", return_value=True),
              patch.object(model_gateway, "upstream_open",
                           side_effect=[io.BytesIO(json.dumps(r).encode()) for r in replies]) as upstream):
            model_gateway.complete(handler)
            self.assertEqual(responses.pop()[0], 429)
            upstream.assert_not_called()
            os.environ["L2T_MODEL_DAILY_CNY"] = "20"
            for _ in replies:
                model_gateway.complete(handler)
            self.assertEqual([code for code, _ in responses], [200, 502, 200])
            self.assertEqual(responses[0][1]["usage"]["estimated_cost_cny"], .0084)
            self.assertNotIn("estimated_cost_cny", responses[1][1]["usage"])
            self.assertNotIn("estimated_cost_cny", responses[2][1]["usage"])
            with closing(sqlite3.connect(Path(tmp) / "model_budget.sqlite3")) as db:
                totals = db.execute("SELECT sum(spent),sum(held),sum(settled) FROM model_spend").fetchone()
                self.assertEqual(totals, (8400 + 3100 + 8 * (1 << 20) + 28 * 8192, 0, 3))
            log = Path(tmp) / "usage.jsonl"
            log.write_text("".join(json.dumps(dict(model=data["model"], stage="review", usage=data["usage"],
                status="ok" if code == 200 else "error"))+"\n" for code, data in responses), "utf8")
            rows = []
            pipeline._drain_usage_log(log, rows=rows)
            self.assertEqual([item["price_source"] for item in rows], ["gateway_estimate", "api", "unknown"])
            doc = pipeline._usage_receipt(Path(tmp), "job", rows)
            self.assertEqual((doc["estimated_cny"], doc["cached_tokens"], doc["calls"], doc["unpriced"]),
                             (.0115, 800, 3, 1))

    def test_failed_response_retains_only_usage_and_rounds_budget_once(self):
        import sqlite3
        from urllib.error import HTTPError
        from types import SimpleNamespace
        from contextlib import closing
        responses = []
        handler = SimpleNamespace(headers={"Content-Length":"256"}, gateway_subject="qa",
                                  _body=lambda: {"messages":[{"role":"user","content":"sample"}]},
                                  _json=lambda data,code=200: responses.append((code,data)))
        def malformed(cost):
            return io.BytesIO(json.dumps({"error":"private provider detail", "model":"untrusted",
                        "usage":{"cost_cny":cost,"input_tokens":200,"output_tokens":30,
                                 "input_tokens_details":{"cached_tokens":120},"secret":"unsafe"}}).encode())
        replies = [malformed(.001975), HTTPError("https://upstream.invalid",503,"private",{},malformed(.002014)),
                   malformed(.0000001), io.BytesIO(b"provider unavailable")]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, L2T_MODEL_BASE_URL="https://upstream.invalid/v1",
                         L2T_MODEL_KEY="test-only", L2T_TEXT_MODEL="qwen/qwen3.5-plus",
                         L2T_MODEL_DAILY_CNY="20", L2T_MODEL_DAILY_REQUESTS="100"),
              patch.object(config,"db_dir",return_value=Path(tmp)),
              patch.object(security,"consume",return_value=True),
              patch.object(model_gateway,"upstream_open",side_effect=replies)):
            for _ in replies:
                model_gateway.complete(handler)
            for (code, item), cost in zip(responses[:3], (.001975,.002014,.0000001)):
                self.assertEqual(code,502)
                self.assertEqual(item["model"], "qwen/qwen3.5-plus")
                self.assertEqual(item["usage"], dict(prompt_tokens=200, completion_tokens=30,
                    total_tokens=230, prompt_cache_hit_tokens=120, cost_cny=cost))
                self.assertNotIn("private", str(item))
            self.assertEqual(responses[3], (502,{"error":"团队模型暂时无法响应"}))
            with closing(sqlite3.connect(Path(tmp)/"model_budget.sqlite3")) as db:
                totals = db.execute("SELECT sum(spent),sum(held),sum(settled) FROM model_spend").fetchone()
                self.assertEqual(totals, (1975 + 2014 + 1 + 4 * (1 << 20) + 24 * 8192, 0, 4))

    def test_alternate_usage_fields_settle_once_and_preserve_missing_usage_hold(self):
        import sqlite3
        from types import SimpleNamespace
        from contextlib import closing
        responses = []
        handler = SimpleNamespace(headers={"Content-Length": "256"}, gateway_subject="qa",
                                  _body=lambda: {"messages": [{"role": "user", "content": "test"}]},
                                  _json=lambda data, code=200: responses.append(data))
        alt = dict(input_tokens=1000, output_tokens=500, input_tokens_details={"cached_tokens": 100})
        replies = [alt, dict(alt, prompt_tokens=0, completion_tokens=1, cost_cny=.002345), {}]
        def provider(*args, **kwargs):
            result = {"choices": [{"message": {"content": "ok"}}], "usage": replies.pop(0)}
            return io.BytesIO(json.dumps(result).encode())
        with (tempfile.TemporaryDirectory() as tmp,
              patch.dict(os.environ, L2T_MODEL_BASE_URL="https://provider.invalid/v1",
                         L2T_MODEL_KEY="test-only-key", L2T_TEXT_MODEL="qwen/qwen3.5-plus",
                         L2T_MODEL_DAILY_CNY="20", L2T_MODEL_DAILY_REQUESTS="100"),
              patch.object(config, "db_dir", return_value=Path(tmp)),
              patch.object(security, "consume", return_value=True),
              patch.object(model_gateway, "upstream_open", side_effect=provider)):
            for _ in range(3):
                model_gateway.complete(handler)
            self.assertEqual(responses[0]["usage"], dict(prompt_tokens=1000, completion_tokens=500, total_tokens=1500,
                                                   prompt_cache_hit_tokens=100, estimated_cost_cny=.003136))
            self.assertEqual(responses[1]["usage"], dict(prompt_tokens=0, completion_tokens=1, total_tokens=1,
                                                   prompt_cache_hit_tokens=0, cost_cny=.002345))
            self.assertNotIn("estimated_cost_cny", responses[2]["usage"])
            with closing(sqlite3.connect(Path(tmp)/"model_budget.sqlite3")) as db:
                spent, held, settled = db.execute("SELECT sum(spent),sum(held),sum(settled) FROM model_spend").fetchone()
                self.assertEqual((spent, held, settled), (3136 + 2345 + 4 * (1 << 20) + 24 * 8192, 0, 3))

    def test_server_test_device_grant_is_scoped_and_expires(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "L2T_MODEL_TEST_POLICY": str(Path(tmp)/"policy.json")}):
            dest = Path(tmp)/"policy.json"
            kind = "model-tokens"
            now = int(time.time())
            rule = {"device_hash": hashlib.sha256(b"qa").hexdigest(), "start": now-1,
                    "end": now+900, kind: 64000000, "upload": 999}
            dest.write_text(json.dumps(rule))
            self.assertEqual(security.device_limit("qa", kind, 24000000), 64000000)
            self.assertEqual(security.device_limit("student", kind, 24000000), 24000000)
            self.assertEqual(security.device_limit("qa", "upload", 5), 5)
            for end in (now-1, now+86401):
                dest.write_text(json.dumps(dict(rule, end=end)))
                self.assertEqual(security.device_limit("qa", kind, 24000000), 24000000)
            dest.write_text("invalid")
            self.assertEqual(security.device_limit("qa", kind, 24000000), 24000000)

    def test_parallel_reservations_and_rollover(self):
        import sqlite3
        from concurrent.futures import ThreadPoolExecutor
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                config, "db_dir", return_value=Path(tmp)), patch.object(model_gateway, "time") as clock:
            clock.time.return_value = 86400
            self.assertTrue(model_gateway.reserve_request(2000))
            reserve = model_gateway._reserve_model
            with ThreadPoolExecutor(max_workers=8) as pool:
                tickets = list(pool.map(lambda i: reserve(10000, 10_000_000, 16384)[0], range(12)))
            a, b = [t for t in tickets if t]
            model_gateway._settle_model(a, 0.25)
            c, error = reserve(10000, 10_000_000, 8192)
            self.assertIsNone(error)
            self.assertIn("次数", reserve(4, 10_000_000, 8192)[1])
            clock.time.return_value = 172800
            model_gateway._settle_model(b, None)
            model_gateway._settle_model(c, 0.50)
            self.assertTrue(reserve(1, 10_000_000, 8192)[0])
            db = sqlite3.connect(Path(tmp) / "model_budget.sqlite3")
            try:
                self.assertEqual(db.execute("SELECT spent,held,settled FROM model_spend WHERE day=1").fetchone(),
                                 (750000 + b[1], 0, 3))
            finally:
                db.close()


class GatewaySecurityTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = dict(LECTURE_HOSTED_SERVICE='1', L2T_GATEWAY_URL='',
                        L2T_MODEL_BASE_URL='https://private.invalid/v1', L2T_MODEL_KEY='test-only-key',
                        L2T_TEXT_MODEL='allowed', L2T_VISION_MODEL='vision', L2T_MODEL_DAILY_REQUESTS='100', L2T_IMAGE_DAILY_REQUESTS='100',
                        LOCALAPPDATA=str(self.root))
        for ctx in (patch.dict(os.environ, self.env),
                    patch.object(config, 'db_dir', return_value=self.root/'db'),
                    patch.object(config, 'runtime_dir', return_value=self.root/'runtime')):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.srv = ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)

    def request(self, method, path, body=None, token=None):
        headers = {'Content-Type': 'application/json'}
        if token:
            headers['X-L2T-Session'] = token
        data = json.dumps(body).encode() if body is not None else None
        conn = http.client.HTTPConnection('127.0.0.1', self.srv.server_port, timeout=15)
        try:
            conn.request(method, path, data, headers)
            response = conn.getresponse()
            return response.status, json.load(response)
        finally:
            conn.close()

    def token(self, sid='test'):
        return security._sign(dict(kind='access', sid=sid, exp=time.time()+60))

    def test_anonymous_and_forged_requests_cannot_write_or_bill(self):
        with patch.object(model_gateway, 'upstream_open') as upstream:
            for path in ('/api/model/v1/chat/completions', '/api/model/v1/images/generations',
                         '/api/cloud/contributions/_101_1', '/api/cloud/contributions/_101_1/finish',
                         '/api/cloud/study/'+'a'*64+'/distill'):
                method = 'PUT' if path.endswith('_101_1') else 'POST'
                for token in (None, self.token()+'bad'):
                    self.assertEqual(self.request(method, path, {}, token)[0], 401, path)
            upstream.assert_not_called()
        self.assertEqual(self.request('PUT', '/api/cloud/study/'+'a'*64, {'alerts': []})[0], 410)

    def test_enrollment_replay_expiry_refresh_and_revoke(self):
        status, doc = self.request('GET', '/api/access/challenge')
        self.assertEqual(status, 200)
        prefix, proof = doc['challenge']+':', 0
        while int.from_bytes(hashlib.sha256((prefix+str(proof)).encode()).digest(), 'big') >> (256-doc['bits']):
            proof += 1
        body = dict(challenge=doc['challenge'], proof=str(proof))
        code, result = self.request('POST', '/api/access/enroll', body)
        self.assertEqual(code, 200)
        self.assertEqual(self.request('POST', '/api/access/enroll', body)[0], 401)
        sid = security.verify(result['access'], 'access')['sid']
        code, renewed = self.request('POST', '/api/access/renew', {'refresh': result['refresh']})
        self.assertEqual(code, 200)
        self.assertEqual(security.verify(renewed['access'], 'access')['sid'], sid)
        with security.database() as db:
            db.execute('INSERT INTO revoked VALUES (?)', (sid,))
            db.commit()
        self.assertEqual(self.request('POST', '/api/access/renew', {'refresh': result['refresh']})[0], 401)
        with self.assertRaises(ValueError):
            security.verify(security._sign(dict(kind='access', sid='x', exp=0)), 'access')

    def test_verify_during_write_and_concurrent_quota(self):
        from concurrent.futures import ThreadPoolExecutor
        token = security._sign(dict(kind="access", sid="race", exp=time.time()+60))
        with ThreadPoolExecutor(max_workers=16) as pool:
            with security.database() as db:
                db.execute("BEGIN IMMEDIATE")
                check = pool.submit(security.verify, token, "access")
                self.assertEqual(check.result(timeout=3)["sid"], "race")
            def request(_):
                security.verify(token, "access")
                return security.consume("race", "test-daily", limit=23, period=86400)
            self.assertEqual(sum(pool.map(request, range(96))), 23)
        with security.database(readonly=True) as db:
            self.assertEqual(db.execute("PRAGMA quick_check").fetchone()[0], "ok")

    def test_persistent_budget_and_parallel_admission(self):
        self.assertTrue(security.consume('s', 'test', 2, 3))
        self.assertFalse(security.consume('s', 'test', 2, 3))
        self.assertTrue(security.consume('s', 'test', 1, 3))
        self.assertFalse(security.consume('s', 'test', 1, 3))
        self.assertFalse(security.consume('new', 'test', 4, 3))
        self.assertTrue(security.consume('new', 'test', 3, 3))
        class Handler:
            headers = {'X-L2T-Session': self.token()}
            def _json(h, body, code): h.status = code
        h = Handler()
        with security.admission(h, 'finish') as first:
            self.assertTrue(first)
            with security.admission(h, 'finish') as second:
                self.assertFalse(second)
                self.assertEqual(h.status, 429)
        with security.admission(h, 'finish') as released:
            self.assertTrue(released)

    def test_zero_configuration_transport_and_models(self):
        base = 'https://students.example'
        self.addCleanup(gateway_access._CACHE.clear)
        local = f'http://127.0.0.1:{self.srv.server_port}'
        real = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        observed = []
        class Transport:
            def open(_, req, timeout):
                observed.append((req.full_url, bool(req.get_header('X-l2t-session'))))
                mapped = urllib.request.Request(req.full_url.replace(base, local), data=req.data,
                           headers=dict(req.header_items()), method=req.get_method())
                return real.open(mapped, timeout=timeout)
        expected_text = "allowed"
        def upstream(req, timeout):
            if req.full_url.endswith("/images/generations"):
                return io.BytesIO(b'{"task_id":"image-test"}')
            if "/images/tasks/" in req.full_url:
                return io.BytesIO(b'{"status":"succeed","data":[{"url":"https://aitoken-image.qnaigc.com/test.png"}]}')
            if req.full_url.endswith("/test.png"):
                return io.BytesIO(b"\x89PNG\r\n\x1a\nimage-test")
            self.assertEqual(req.get_header('Authorization'), 'Bearer test-only-key')
            self.assertEqual(json.loads(req.data)['model'], 'vision' if b'image_url' in req.data else expected_text)
            return io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
        with patch.dict(os.environ, L2T_GATEWAY_URL=base), patch.object(gateway_access, '_opener', return_value=Transport()), \
             patch.object(model_gateway, 'upstream_open', side_effect=upstream):
            for content in ('hello', [{'type':'image_url','image_url':{'url':'data:image/png;base64,AA=='}}]):
                request = urllib.request.Request(base+'/api/model/v1/chat/completions',
                          data=json.dumps({'messages':[{'role':'user','content':content}]}).encode(),
                          headers={'Content-Type':'application/json'})
                with gateway_access.open_request(request) as response:
                    self.assertEqual(json.load(response)['choices'][0]['message']['content'], 'ok')
            # OCR、互证、内容校验与图片 SDK 都走同一个自动连接通道。
            import importlib.util
            repo = Path(server.__file__).resolve().parent.parent
            def load(name, relative):
                source = repo / relative
                sys.path.insert(0, str(source.parent))
                spec = importlib.util.spec_from_file_location(name, source)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                return module
            api = load("security_api_base", "steps/03_ocr/api_base.py")
            sdk = api.APIClient({"base_url": base+"/api/model/v1", "api_key":"no-key", "endpoints":{},
                                "max_retries":0, "timeout_s":15})
            self.assertEqual(sdk._json("POST","/chat/completions",payload={
                "messages":[{"role":"user","content":"hello"}]})["choices"][0]["message"]["content"],"ok")
            refine = load("security_refine_llm", "steps/05_refine/llm.py")
            with patch.dict(os.environ, REFINE_LLM_NO_CACHE="1", LECTURE_USAGE_SKIP_SQLITE="1"):
                client = refine.LlmClient(refine.LlmConfig(base_url=base+"/api/model/v1", api_key="no-key"))
                self.assertEqual(client.chat("system", "hello"), "ok")
            pgl = load("security_pgl", "steps/06b_content_review/pgl_adapter.py")
            expected_text = "qwen/qwen3.5-plus"
            callback = pgl.openai_complete(base+"/api/model/v1", "lecture", api_key="no-key", recorder=lambda **k:None)
            self.assertEqual(callback([{"role":"user","content":"hello"}]), "ok")
            image = load("security_image", "steps/04_pictures/image_api.py")
            client = image.ImageAPIClient({"base_url":base+"/api/model/v1","api_key":"no-key","model":"lecture"})
            import base64
            payload = {"prompt":"redraw", "image":"data:image/png;base64,"+base64.b64encode(b"\x89PNG\r\n\x1a\nimage-test").decode()}
            with patch.object(model_gateway.time, "sleep", lambda _:None):
                code, raw = client._http_post("/images/generations",json.dumps(payload).encode(),"application/json")
            self.assertEqual(code, 200, raw)
            self.assertEqual(base64.b64decode(json.loads(raw)["data"][0]["b64_json"]),b"\x89PNG\r\n\x1a\nimage-test")
        self.assertEqual(sum(url.endswith('/enroll') for url, _ in observed), 1)
        self.assertTrue(all(auth for url, auth in observed if '/api/model/' in url))

    def test_shared_alerts_are_model_generated_and_empty_cannot_claim(self):
        digest = 'b'*64
        path = '/api/cloud/study/'+digest+'/distill'
        catalog = {'courses': {'c': {'lectures': {'l': {'sha256': digest}}}}}
        reply = {'choices':[{'message':{'content':'[{"kind":"exam","time_sec":120,"text":"下周安排课堂考试"}]'}}]}
        with patch.object(cloud_sync, 'fetch_catalog', return_value=catalog), \
             patch.object(model_gateway, 'upstream_open', side_effect=lambda *a, **k: io.BytesIO(json.dumps(reply).encode())) as upstream:
            code, _ = self.request('POST', path, {'snippets': []}, self.token())
            self.assertEqual(code, 200)
            self.assertFalse(cloud_study._file(digest, 'alerts').exists())
            code, result = self.request('POST', path, {'snippets':[{'time_sec':120,'context':'下周有考试'}]}, self.token())
            self.assertEqual(code, 200)
            self.assertEqual(result['alerts'][0]['text'], '下周安排课堂考试')
            self.assertEqual(self.request('POST', path, {'alerts': []}, self.token())[0], 400)
            self.assertEqual(self.request('POST', path, {'snippets':[]}, self.token('other'))[1], result)
            self.assertEqual(upstream.call_count, 1)
        saved = json.loads(cloud_study._file(digest, 'alerts').read_text())
        self.assertEqual(saved['source'], 'server-model')

    def test_acquire_then_check_cloud_before_generation(self):
        from app import generation_lease as leases
        from unittest.mock import Mock
        work = self.root / "student"
        work.mkdir()
        (work / "pku_meta.json").write_text(json.dumps({"pku_course_id":"c1","video_id":"v1"}))
        ex = Mock()
        ex.cancel_event.wait.return_value = False
        with patch.object(config, "gateway_url", return_value="https://local.invalid"), \
             patch.object(leases, "request", side_effect=[False, True, True]) as request, \
             patch.object(leases, "reuse", return_value=True):
            with leases.coordinate(ex, {"mode":"notes","work_dir":str(work)}) as reused:
                self.assertTrue(reused)
            self.assertEqual([c.args[-1] for c in request.call_args_list], ["acquire","acquire","release"])

    def test_lease_rejects_missing_or_invalid_size(self):
        from app import generation_lease
        from unittest.mock import Mock
        for bad in ({}, {"Content-Length": "1025"}, {"Content-Length": "9" * 5000}):
            handler = Mock(headers=bad)
            generation_lease.handle(handler)
            self.assertTrue(handler.close_connection)
            handler._body.assert_not_called()
            self.assertEqual(handler._json.call_args.args[1], 413)

    def test_lease_endpoint(self):
        path = "/api/model/v1/lecture-lease"
        body = dict(key="a"*64, owner="b"*32, action="acquire")
        self.assertEqual(self.request("POST", path, body)[0], 401)
        for user, action, expected in [("a","acquire",True),("b","acquire",False),
                ("a","renew",True),("b","release",False),("a","release",True),("b","acquire",True)]:
            body["action"] = action
            code, data = self.request("POST", path, body, self.token(user))
            self.assertEqual(code, 200)
            self.assertEqual(data["ok"], expected)

    def test_generation_lease(self):
        from app import generation_lease as leases
        from concurrent.futures import ThreadPoolExecutor
        key = "a"*64
        def take(n):
            return leases.transition(str(n), key, str(n)*32, "acquire")
        with ThreadPoolExecutor(6) as pool:
            winners = list(pool.map(take, range(6)))
        self.assertEqual(sum(winners), 1)
        n = str(winners.index(True))
        self.assertFalse(leases.transition("other", key, n*32, "release"))
        self.assertTrue(leases.transition(n, key, n*32, "renew"))
        with patch.object(leases.time, "time", return_value=2200000000):
            self.assertTrue(leases.transition("other", key, "b"*32, "acquire"))
            self.assertFalse(leases.transition(n, key, n*32, "release"))
            self.assertTrue(leases.transition("other", key, "b"*32, "release"))

    def test_judge_routing(self):
        body = {"model": "arbitrary", "messages": [{"role":"user","content":"你评审课堂讲义。"}]}
        with patch.dict(os.environ, L2T_JUDGE_MODEL="judge"):
            self.assertEqual(model_gateway.select_model(body, False), "allowed")
            body["messages"][0]["role"] = "system"
            self.assertEqual(model_gateway.select_model(body, False), "judge")
            body["messages"][0]["content"] = "custom"
            body["purpose"] = "content_review"
            self.assertEqual(model_gateway.select_model(body, False), "judge")
            self.assertEqual(model_gateway.select_model(body, True), "vision")

    def test_first_pass_requires_server_opt_in_image_and_purpose(self):
        flash = "qwen/qwen3.7-flash"
        legacy = {"model": flash, "messages": [{"role": "user", "content": "首轮"}]}
        first = dict(legacy, purpose="board_ocr_pass1")
        for option in ("", "not-allowed", "qwen3.7-flash", flash):
            with patch.dict(os.environ, L2T_OCR_PASS1_MODEL=option):
                self.assertEqual(model_gateway.select_model(legacy, True), "vision")
                self.assertEqual(model_gateway.select_model(first, False), "allowed")
                self.assertEqual(model_gateway.select_model(first, True),
                                 flash if option == flash else "vision")
                self.assertEqual(model_gateway.select_model(dict(legacy, purpose="board_ocr"), True), "vision")
        with patch.dict(os.environ, L2T_OCR_PASS1_MODEL=flash, L2T_VISION_MODEL=""):
            self.assertEqual(model_gateway.select_model(first, True), "")

    def test_first_pass_and_final_through_gateway_and_usage_ledger(self):
        import importlib.util
        import sqlite3
        from app import pipeline
        if not importlib.util.find_spec("cv2") or not importlib.util.find_spec("numpy"):
            self.skipTest("运行完整 OCR 入口需要 OpenCV 和 NumPy")
        with patch.object(sys, "path", [str(Path(server.__file__).parents[1] / "steps/03_ocr"), *sys.path]):
            import api_base
            import board_ocr

        base = "https://students.example"
        flash, plus = "qwen/qwen3.7-flash", "qwen/qwen3.5-plus"
        cfg = dict(api_base.DEFAULTS, base_url=base + "/api/model/v1", model="lecture",
                   api_key="no-key", max_retries=0)
        log = self.root / "usage.jsonl"
        img = self.root / "mock.png"
        board_ocr.cv_image_io.imwrite(str(img), board_ocr.np.zeros((100, 200, 3), dtype="uint8"))
        sent, selected = [], []

        def transport(req, timeout):
            body = json.loads(req.data)
            sent.append(body.get("purpose"))
            code, obj = self.request("POST", "/api/model/v1/chat/completions", body, self.token())
            self.assertEqual(code, 200)
            response = io.BytesIO(json.dumps(obj).encode())
            response.getcode = lambda: code
            return response

        def provider(req, timeout):
            body = json.loads(req.data)
            self.assertNotIn("purpose", body)
            selected.append(body["model"])
            counts = dict(prompt_tokens=1000, completion_tokens=500,
                          prompt_tokens_details={"cached_tokens": 100})
            if len(selected) == 2:
                counts["cost_cny"] = .002345
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "a+b"}}],
                                         "usage": counts}).encode())

        with (patch.dict(os.environ, L2T_GATEWAY_URL=base, L2T_VISION_MODEL=plus,
                         L2T_OCR_PASS1_MODEL=flash, L2T_MODEL_DAILY_CNY="20",
                         LECTURE_API_USAGE_LOG=str(log), LECTURE_USAGE_SKIP_SQLITE="1",
                         LECTURE_USAGE_DB=str(self.root / "usage.sqlite3")),
              patch.object(api_base, "load_api_config", side_effect=lambda: dict(cfg)),
              patch.object(api_base, "gateway_open", side_effect=transport),
              patch.object(model_gateway, "upstream_open", side_effect=provider)):
            for dest in ("board_ocr_pass1", "board_ocr"):
                rc = board_ocr.main([str(img), "--mode", "whole", "--task", "board",
                                     "--ocr-backend", "api", "--no-retry", "--outdir", str(self.root/dest)])
                self.assertEqual(rc, 0)
            rows = []
            pipeline._drain_usage_log(log, rows=rows)
        self.assertEqual(sent, ["board_ocr_pass1", None])
        self.assertEqual(selected, [flash, plus])
        self.assertEqual([(r["model"], r["price_source"], r["cost_cny"]) for r in rows],
                         [(flash, "gateway_estimate", .000584), (plus, "api", .002345)])
        db = sqlite3.connect(self.root / "db/model_budget.sqlite3")
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT sum(spent),sum(held),sum(settled) FROM model_spend").fetchone(),
                         (2929, 0, 2))

    def test_one_device_cannot_spend_entire_team_budget(self):
        path = "/api/model/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "hello"}]}
        with patch.dict(os.environ, L2T_MODEL_DAILY_REQUESTS="4"), patch.object(
                model_gateway, "upstream_open", side_effect=lambda *a, **k:
                io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')) as upstream:
            for _ in range(3):
                self.assertEqual(self.request("POST", path, body, self.token("one"))[0], 200)
            self.assertEqual(self.request("POST", path, body, self.token("one"))[0], 429)
            self.assertEqual(self.request("POST", path, body, self.token("two"))[0], 200)
            self.assertEqual(upstream.call_count, 4)

    def test_pdf_parser_rejects_actions_but_accepts_page_destination(self):
        import pymupdf
        import subprocess
        script = Path(server.__file__).parent / "app/pdf_inspect.py"
        path = self.root / "lecture.pdf"
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((72,72), "Lecture [05:19]")
            doc.xref_set_key(doc.pdf_catalog(), "OpenAction", f"[{page.xref} 0 R /Fit]")
            doc.save(path)
        safe = subprocess.run([sys.executable, str(script), str(path)], capture_output=True, timeout=25)
        self.assertEqual(safe.returncode, 0, safe.stderr)
        self.assertEqual(json.loads(safe.stdout)["pages"], [[1,319]])
        with pymupdf.open(path) as doc:
            doc.xref_set_key(doc.pdf_catalog(), "OpenAction", "<</S/JavaScript/JS(test)>>")
            doc.save(self.root / "bad.pdf")
        bad = subprocess.run([sys.executable, str(script), str(self.root/"bad.pdf")], capture_output=True, timeout=25)
        self.assertNotEqual(bad.returncode, 0)

    def test_unverified_legacy_alerts_are_not_shared(self):
        digest = 'c'*64
        cloud_sync._atomic_write_json(cloud_study._file(digest, 'alerts'), {'alerts': [{'text':'fake'}]})
        catalog = {'c': {'lectures': {'l': {'sha256': digest}}}}
        self.assertNotIn('alerts', cloud_study.enrich_catalog(catalog)['c']['lectures']['l'])

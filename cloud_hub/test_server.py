# -*- coding: utf-8 -*-
"""cloud_hub/server.py 单元测试（鉴权、原子发布、ETag 304、Range 断点续传、单讲上传）。"""
from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import server as hub  # noqa: E402

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class CloudHubServerTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["HUB_QUIET"] = "1"
        self.td = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.td.name)
        self.read_tok = "read_secret_123"
        self.admin_tok = "admin_secret_456"
        self.srv = hub.create_server(
            "127.0.0.1", 0, self.data_dir,
            read_token=self.read_tok, admin_token=self.admin_tok,
        )
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.td.cleanup()

    def _req(self, method: str, path: str, *, token: str = "", data: bytes | None = None, headers: dict | None = None):
        hdrs = dict(headers or {})
        if path.endswith("/lectures/one"):
            hdrs.setdefault("X-Video-Id", "v1")
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        if data is not None:
            hdrs.setdefault("Content-Length", str(len(data)))
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=hdrs, method=method)
        try:
            with NO_PROXY.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, dict(exc.headers), exc.read()

    def test_auth_matrix_and_pdf_validation(self):
        # 无 Token 访问 catalog 被拒 401
        st, _, _ = self._req("GET", "/api/v1/catalog")
        self.assertEqual(st, 401)

        # Read Token 可访问 health(role=read) 和 catalog，但 PUT 返回 403
        st, _, body = self._req("GET", "/api/v1/health", token=self.read_tok)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body)["role"], "read")

        pdf1 = b"%PDF-1.5\nhello course v1\n%%EOF\n"
        st, _, _ = self._req("PUT", "/api/v1/courses/_100_1/lectures/one", token=self.read_tok, data=pdf1)
        self.assertEqual(st, 403)

        # 非 PDF 内容被拒 400
        st, _, _ = self._req("PUT", "/api/v1/courses/_100_1/lectures/one", token=self.admin_tok, data=b"NOT_A_PDF")
        self.assertEqual(st, 400)

        # 错误 SHA-256 被拒 400
        st, _, _ = self._req(
            "PUT", "/api/v1/courses/_100_1/lectures/one", token=self.admin_tok, data=pdf1,
            headers={"X-Content-SHA256": "0" * 64},
        )
        self.assertEqual(st, 400)

    def test_booklet_disabled(self):
        url = "/api/v1/courses/example/pdf"
        self.assertEqual(self._req("PUT", url, token=self.admin_tok, data=b"%PDF-1.5\\n%%EOF")[0], 410)
        self.assertEqual(self._req("GET", url, token=self.read_tok)[0], 410)

    def test_failed_update_preserves_published_pdf(self):
        url = "/api/v1/courses/rollback/lectures/one"
        original = b"%PDF-1.5\noriginal\n%%EOF\n"
        self.assertEqual(self._req("PUT", url, token=self.admin_tok, data=original)[0], 200)
        status, _, _ = self._req("PUT", url, token=self.admin_tok,
                                 data=original.replace(b"original", b"changed"),
                                 headers={"X-Content-SHA256": "0" * 64})
        self.assertEqual(status, 400)
        status, _, body = self._req("GET", url, token=self.read_tok)
        self.assertEqual(status, 200)
        self.assertEqual(body, original)

    def test_atomic_versioned_publish_etag_and_range(self):
        pdf_v1 = b"%PDF-1.5\n" + (b"A" * 4096) + b"\n%%EOF\n"
        sha_v1 = hashlib.sha256(pdf_v1).hexdigest()
        st, _, body = self._req(
            "PUT", "/api/v1/courses/_200_1/lectures/one", token=self.admin_tok, data=pdf_v1,
            headers={
                "X-Course-Name": urllib.parse.quote("数学分析 Ⅰ"),
                "X-Course-Term": urllib.parse.quote("26-27学年第1学期"),
                "X-Lecture-Count": "3",
                "X-Content-SHA256": sha_v1,
            },
        )
        self.assertEqual(st, 200)
        c1 = json.loads(body)["lecture"]
        self.assertEqual(c1["version"], 1)
        self.assertEqual(c1["sha256"], sha_v1)
        self.assertEqual(c1["file"], "one.v1.pdf")

        # ETag 304 校验
        st, hdrs, raw = self._req("GET", "/api/v1/courses/_200_1/lectures/one", token=self.read_tok)
        self.assertEqual(st, 200)
        self.assertEqual(raw, pdf_v1)
        etag1 = hdrs.get("ETag")
        st304, _, _ = self._req(
            "GET", "/api/v1/courses/_200_1/lectures/one", token=self.read_tok,
            headers={"If-None-Match": etag1},
        )
        self.assertEqual(st304, 304)

        # Range 断点续传 206
        st206, hdrs206, part = self._req(
            "GET", "/api/v1/courses/_200_1/lectures/one", token=self.read_tok,
            headers={"Range": "bytes=100-199", "If-Range": etag1},
        )
        self.assertEqual(st206, 206)
        self.assertEqual(part, pdf_v1[100:200])
        self.assertIn("bytes 100-199/", hdrs206.get("Content-Range", ""))

        # 发布 v2：If-Range 带旧 ETag 时应自动退回 200 完整新版
        pdf_v2 = b"%PDF-1.5\n" + (b"B" * 5000) + b"\n%%EOF\n"
        st, _, body2 = self._req("PUT", "/api/v1/courses/_200_1/lectures/one", token=self.admin_tok, data=pdf_v2)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body2)["lecture"]["version"], 2)

        st_full, _, got_v2 = self._req(
            "GET", "/api/v1/courses/_200_1/lectures/one", token=self.read_tok,
            headers={"Range": "bytes=100-199", "If-Range": etag1},
        )
        self.assertEqual(st_full, 200)
        self.assertEqual(got_v2, pdf_v2)

        # 单讲上传与下载
        lec_pdf = b"%PDF-1.5\nlecture 2026-12-07\n%%EOF\n"
        st, _, _ = self._req(
            "PUT", "/api/v1/courses/_200_1/lectures/2026-12-07", token=self.admin_tok, data=lec_pdf,
            headers={"X-Lecture-Date": "2026-12-07"},
        )
        self.assertEqual(st, 400)
        st, _, _ = self._req(
            "PUT", "/api/v1/courses/_200_1/lectures/2026-12-07", token=self.admin_tok, data=lec_pdf,
            headers={"X-Lecture-Date": "2026-12-07", "X-Video-Id": "video1"},
        )
        self.assertEqual(st, 200)
        st, _, got_lec = self._req("GET", "/api/v1/courses/_200_1/lectures/2026-12-07", token=self.read_tok)
        self.assertEqual(st, 200)
        self.assertEqual(got_lec, lec_pdf)

    def test_auto_publish_skips_existing_video_and_preserves_other_video(self):
        course = "/api/v1/courses/_200_1/lectures/"
        first = b"%PDF-1.5\nfirst\n%%EOF\n"
        second = b"%PDF-1.5\nsecond\n%%EOF\n"
        self.assertEqual(self._req("PUT", course + "one", token=self.admin_tok, data=first,
                                   headers={"X-Video-Id": "video-one"})[0], 200)
        status, _, body = self._req("PUT", course + "another-key", token=self.admin_tok, data=second,
                                     headers={"X-Video-Id": "video-one", "X-Skip-Existing-Video": "1"})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["lecture"]["skipped_existing"])
        status, _, body = self._req("PUT", course + "one", token=self.admin_tok, data=second,
                                     headers={"X-Video-Id": "video-two", "X-Skip-Existing-Video": "1"})
        self.assertEqual(status, 200)
        self.assertNotEqual(json.loads(body)["lecture"]["lecture_key"], "one")
        self.assertEqual(self._req("GET", course + "one", token=self.read_tok)[2], first)

    def test_repair_only_flagged_current_version(self):
        import hashlib
        import os
        from unittest.mock import patch
        path = "/api/v1/courses/_222_1/lectures/example"
        old = b"%PDF-1.5\nold\n%%EOF\n"
        new = old.replace(b"old", b"new")
        headers = {"X-Video-Id": "vid", "X-Skip-Existing-Video": "1"}

        def put(data):
            status, _, body = self._req("PUT", path, token=self.admin_tok, data=data, headers=headers)
            self.assertEqual(status, 200)
            return json.loads(body)["lecture"]

        digest = hashlib.sha256(old).hexdigest()
        put(old)
        headers["X-Replace-SHA256"] = digest
        self.assertTrue(put(new)["skipped_existing"])
        with patch.dict(os.environ, HUB_REPAIR_SHA256=digest):
            headers["X-Replace-SHA256"] = "0" * 64
            self.assertTrue(put(new)["skipped_existing"])
            headers["X-Replace-SHA256"] = digest
            self.assertEqual(put(new)["replaces_sha256"], digest)
            self.assertTrue(put(old)["skipped_existing"])
            self.assertEqual(self._req("GET", path, token=self.read_tok)[2], new)

    def test_open_read_with_admin_only_publish_token(self):
        # 未设 read_token、仅设 admin_token：所有人无需令牌即可 GET，但 PUT/DELETE 仍被 403 拦截
        with tempfile.TemporaryDirectory() as td2:
            srv2 = hub.create_server("127.0.0.1", 0, Path(td2), read_token="", admin_token="only_admin")
            port2 = srv2.server_address[1]
            t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
            t2.start()
            try:
                base2 = f"http://127.0.0.1:{port2}"
                pdf = b"%PDF-1.5\nopen read course\n%%EOF\n"
                # 无令牌 PUT -> 403
                req_no = urllib.request.Request(f"{base2}/api/v1/courses/_500_1/lectures/one", data=pdf,
                                                headers={"Content-Length": str(len(pdf))}, method="PUT")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    NO_PROXY.open(req_no, timeout=10)
                ctx.exception.close()
                self.assertEqual(ctx.exception.code, 403)
                # 带 admin_token PUT -> 200
                req_ok = urllib.request.Request(
                    f"{base2}/api/v1/courses/_500_1/lectures/one", data=pdf,
                    headers={"X-Video-Id": "v1", "Authorization": "Bearer only_admin", "Content-Length": str(len(pdf))},
                    method="PUT",
                )
                with NO_PROXY.open(req_ok, timeout=10) as r:
                    self.assertEqual(r.status, 200)
                # 无令牌 GET 目录与 PDF -> 200
                with NO_PROXY.open(f"{base2}/api/v1/catalog", timeout=10) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("_500_1", json.loads(r.read())["courses"])
                with NO_PROXY.open(f"{base2}/api/v1/courses/_500_1/lectures/one", timeout=10) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.read(), pdf)
            finally:
                srv2.shutdown()
                srv2.server_close()


class HubResourceLimitTest(unittest.TestCase):
    """并发上限、许可可靠释放、空闲超时与令牌权限语义（本地临时目录 + 回环 socket）。"""

    def setUp(self) -> None:
        os.environ["HUB_QUIET"] = "1"

    def _start(self, *, read_token: str = "", admin_token: str = "", **kw):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        srv = hub.create_server("127.0.0.1", 0, Path(td.name),
                                read_token=read_token, admin_token=admin_token, **kw)
        self.addCleanup(srv.server_close)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)
        return srv

    def _wait_until(self, predicate, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return True
            time.sleep(0.01)
        return predicate()

    def _open_conn(self, srv) -> socket.socket:
        c = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
        self.addCleanup(lambda: c.close())
        return c

    def _get_status(self, srv, path: str = "/api/v1/health", token: str = "") -> int:
        hdrs = {"Authorization": f"Bearer {token}"} if token else {}
        req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}{path}", headers=hdrs)
        try:
            with NO_PROXY.open(req, timeout=10) as resp:
                resp.read()
                return resp.status
        except urllib.error.HTTPError as exc:
            exc.read()
            exc.close()
            return exc.code

    def test_invalid_limits_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in (0, -1, float("nan"), float("inf"), float("-inf")):
                with self.assertRaises(ValueError, msg=f"idle_timeout={bad}"):
                    hub.LimitedThreadingHTTPServer(("127.0.0.1", 0), object, idle_timeout=bad)
            with self.assertRaises(ValueError):
                hub.LimitedThreadingHTTPServer(("127.0.0.1", 0), object, max_workers=0)
            with self.assertRaises(ValueError):
                hub.create_server("127.0.0.1", 0, Path(td), read_token="same", admin_token="same")

    def test_concurrency_cap_rejects_and_releases(self):
        srv = self._start(read_token="rt", max_workers=1, idle_timeout=0.5)
        self.assertEqual(self._get_status(srv), 200)

        # 占住唯一许可：连接已 accept 但未发送任何请求字节
        busy = self._open_conn(srv)
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 1),
                        f"active_workers={srv.active_workers}")

        # 满载时新连接被立即关闭（非阻塞获取失败 -> 不建线程）
        rejected = self._open_conn(srv)
        self.assertTrue(self._wait_until(lambda: srv.rejected_connections == 1))
        self.assertEqual(rejected.recv(16), b"")
        self.assertEqual(srv.active_workers, 1)

        # 空闲超时关闭占位连接 -> 许可归还，服务恢复
        self.assertEqual(busy.recv(64), b"")
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 0),
                        f"active_workers={srv.active_workers}")
        self.assertEqual(self._get_status(srv), 200)  # 满载期间从未真正占死

    def test_slot_released_on_thread_start_failure(self):
        srv = self._start(read_token="rt", max_workers=2, idle_timeout=30)
        busy = self._open_conn(srv)
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 1))

        orig = threading.Thread.start
        calls = {"n": 0}

        def boom(self_, *a, **kw):
            calls["n"] += 1
            raise RuntimeError("模拟线程资源耗尽")

        bad = None
        threading.Thread.start = boom
        try:
            bad = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
            self.assertTrue(self._wait_until(lambda: calls["n"] >= 1), "未走到建线程路径")
        finally:
            threading.Thread.start = orig
        # 建线程抛错后：许可已归还（active_workers 不变），且被拒连接立刻关闭
        self.assertEqual(srv.active_workers, 1)
        if bad is not None:
            bad.settimeout(5)
            self.assertEqual(bad.recv(16), b"")
            bad.close()
        busy.close()
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 0),
                        f"active_workers={srv.active_workers}")
        self.assertEqual(self._get_status(srv), 200)

    def test_idle_timeout_closes_quiet_connection(self):
        srv = self._start(read_token="rt", max_workers=4, idle_timeout=0.5)
        s = self._open_conn(srv)
        s.settimeout(5)
        start = time.monotonic()
        self.assertEqual(s.recv(64), b"")
        self.assertLess(time.monotonic() - start, 4.0)
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 0))

    def test_idle_keepalive_request_then_timeout(self):
        srv = self._start(read_token="rt", max_workers=4, idle_timeout=0.5)
        s = self._open_conn(srv)
        s.settimeout(5)
        s.sendall(b"GET /api/v1/health HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\n\r\n")
        # 读完整个响应（含响应体），否则剩余字节会被误当作「连接是否关闭」的信号
        buf = b""
        while b'"courses_count"' not in buf:
            chunk = s.recv(4096)
            self.assertTrue(chunk, "连接在响应完成前被关闭")
            buf += chunk
        self.assertIn(b"200 OK", buf)
        # 响应已完整读走，随后空闲超过 idle_timeout -> 服务端关闭连接
        self.assertEqual(s.recv(64), b"")
        self.assertTrue(self._wait_until(lambda: srv.active_workers == 0))

    def test_dual_empty_tokens_public_read_but_no_anonymous_admin(self):
        srv = self._start(read_token="", admin_token="")
        pdf = b"%PDF-1.5\ndual empty\n%%EOF\n"
        # 公开读仍可用
        self.assertEqual(self._get_status(srv, "/api/v1/catalog"), 200)
        self.assertEqual(self._get_status(srv, "/api/v1/health"), 200)
        # 匿名管理被拒：PUT / DELETE 均 403
        for method in ("PUT", "DELETE"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{srv.server_address[1]}/api/v1/courses/_900_1/lectures/one",
                data=pdf if method == "PUT" else None,
                headers={"Content-Length": str(len(pdf))} if method == "PUT" else {},
                method=method,
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                NO_PROXY.open(req, timeout=10)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()

    def test_admin_only_still_public_read(self):
        srv = self._start(read_token="", admin_token="only_admin", max_workers=4)
        pdf = b"%PDF-1.5\nadmin only\n%%EOF\n"
        self.assertEqual(self._get_status(srv, "/api/v1/catalog"), 200)
        st, _, _ = self._put(srv, pdf, token="only_admin")
        self.assertEqual(st, 200)
        self.assertEqual(self._get_status(srv, "/api/v1/courses/_901_1/lectures/one"), 200)

    def _put(self, srv, pdf: bytes, *, token: str = ""):
        hdrs = {"X-Video-Id": "v1", "Content-Length": str(len(pdf))}
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(
            f"http://127.0.0.1:{srv.server_address[1]}/api/v1/courses/_901_1/lectures/one",
            data=pdf, headers=hdrs, method="PUT",
        )
        try:
            with NO_PROXY.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()
            exc.close()
            return exc.code, dict(exc.headers), body


if __name__ == "__main__":
    unittest.main()

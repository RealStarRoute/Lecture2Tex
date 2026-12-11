# -*- coding: utf-8 -*-
"""cloud_hub/server.py 单元测试（鉴权、原子发布、ETag 304、Range 断点续传、单讲上传）。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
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
        if token:
            hdrs["Authorization"] = f"Bearer {token}"
        if data is not None:
            hdrs.setdefault("Content-Length", str(len(data)))
        req = urllib.request.Request(f"{self.base}{path}", data=data, headers=hdrs, method=method)
        try:
            with NO_PROXY.open(req, timeout=10) as resp:
                return resp.status, dict(resp.headers), resp.read()
        except urllib.error.HTTPError as exc:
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
        st, _, _ = self._req("PUT", "/api/v1/courses/_100_1/pdf", token=self.read_tok, data=pdf1)
        self.assertEqual(st, 403)

        # 非 PDF 内容被拒 400
        st, _, _ = self._req("PUT", "/api/v1/courses/_100_1/pdf", token=self.admin_tok, data=b"NOT_A_PDF")
        self.assertEqual(st, 400)

        # 错误 SHA-256 被拒 400
        st, _, _ = self._req(
            "PUT", "/api/v1/courses/_100_1/pdf", token=self.admin_tok, data=pdf1,
            headers={"X-Content-SHA256": "0" * 64},
        )
        self.assertEqual(st, 400)

    def test_atomic_versioned_publish_etag_and_range(self):
        pdf_v1 = b"%PDF-1.5\n" + (b"A" * 4096) + b"\n%%EOF\n"
        sha_v1 = hashlib.sha256(pdf_v1).hexdigest()
        st, _, body = self._req(
            "PUT", "/api/v1/courses/_200_1/pdf", token=self.admin_tok, data=pdf_v1,
            headers={
                "X-Course-Name": urllib.parse.quote("数学分析 Ⅰ"),
                "X-Course-Term": urllib.parse.quote("26-27学年第1学期"),
                "X-Lecture-Count": "3",
                "X-Content-SHA256": sha_v1,
            },
        )
        self.assertEqual(st, 200)
        c1 = json.loads(body)["course"]
        self.assertEqual(c1["version"], 1)
        self.assertEqual(c1["sha256"], sha_v1)
        self.assertEqual(c1["file"], "course.v1.pdf")

        # ETag 304 校验
        st, hdrs, raw = self._req("GET", "/api/v1/courses/_200_1/pdf", token=self.read_tok)
        self.assertEqual(st, 200)
        self.assertEqual(raw, pdf_v1)
        etag1 = hdrs.get("ETag")
        st304, _, _ = self._req(
            "GET", "/api/v1/courses/_200_1/pdf", token=self.read_tok,
            headers={"If-None-Match": etag1},
        )
        self.assertEqual(st304, 304)

        # Range 断点续传 206
        st206, hdrs206, part = self._req(
            "GET", "/api/v1/courses/_200_1/pdf", token=self.read_tok,
            headers={"Range": "bytes=100-199", "If-Range": etag1},
        )
        self.assertEqual(st206, 206)
        self.assertEqual(part, pdf_v1[100:200])
        self.assertIn("bytes 100-199/", hdrs206.get("Content-Range", ""))

        # 发布 v2：If-Range 带旧 ETag 时应自动退回 200 完整新版
        pdf_v2 = b"%PDF-1.5\n" + (b"B" * 5000) + b"\n%%EOF\n"
        st, _, body2 = self._req("PUT", "/api/v1/courses/_200_1/pdf", token=self.admin_tok, data=pdf_v2)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(body2)["course"]["version"], 2)

        st_full, _, got_v2 = self._req(
            "GET", "/api/v1/courses/_200_1/pdf", token=self.read_tok,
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
        self.assertEqual(st, 200)
        st, _, got_lec = self._req("GET", "/api/v1/courses/_200_1/lectures/2026-12-07", token=self.read_tok)
        self.assertEqual(st, 200)
        self.assertEqual(got_lec, lec_pdf)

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
                req_no = urllib.request.Request(f"{base2}/api/v1/courses/_500_1/pdf", data=pdf,
                                                headers={"Content-Length": str(len(pdf))}, method="PUT")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    NO_PROXY.open(req_no, timeout=10)
                self.assertEqual(ctx.exception.code, 403)
                # 带 admin_token PUT -> 200
                req_ok = urllib.request.Request(
                    f"{base2}/api/v1/courses/_500_1/pdf", data=pdf,
                    headers={"Authorization": "Bearer only_admin", "Content-Length": str(len(pdf))},
                    method="PUT",
                )
                with NO_PROXY.open(req_ok, timeout=10) as r:
                    self.assertEqual(r.status, 200)
                # 无令牌 GET 目录与 PDF -> 200
                with NO_PROXY.open(f"{base2}/api/v1/catalog", timeout=10) as r:
                    self.assertEqual(r.status, 200)
                    self.assertIn("_500_1", json.loads(r.read())["courses"])
                with NO_PROXY.open(f"{base2}/api/v1/courses/_500_1/pdf", timeout=10) as r:
                    self.assertEqual(r.status, 200)
                    self.assertEqual(r.read(), pdf)
            finally:
                srv2.shutdown()
                srv2.server_close()


if __name__ == "__main__":
    unittest.main()

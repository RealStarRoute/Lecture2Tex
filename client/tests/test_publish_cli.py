"""使用本机临时 HTTP 服务验证客户端发布 CLI，不接触真实更新服务器。"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client/windows"))
import publish_update as cli


class _Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, status, data=b""):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(status)
        if status == 307:
            self.send_header("Location", "/other")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _record(self):
        s = self.server
        s.calls.append((self.command, self.path, "Authorization" in self.headers))
        return s

    def do_GET(self):
        s = self._record()
        if self.path == cli.LATEST:
            if s.initial_status and not s.release:
                return self._reply(s.initial_status)
            if not s.release:
                return self._reply(404)
            return self._reply(200, {**s.release, **s.metadata_override})
        if self.path == s.release.get("url"):
            return self._reply(200, s.package if not s.corrupt else b"x" * len(s.package))
        self._reply(404)

    def do_PUT(self):
        s = self._record()
        data = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path == "/other":
            return self._reply(500)
        if s.redirect_upload:
            return self._reply(307)
        s.package = data
        s.release = {
            "version": self.path.split("/")[-1][:-4],
            "url": self.path,
            "min_launcher": int(self.headers["X-Min-Launcher"]),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        if s.public:
            s.public.release = s.release
            s.public.package = data
        self._reply(200, {"ok": True, "release": s.release})


class PublishCliTest(unittest.TestCase):
    def _server(self):
        s = ThreadingHTTPServer(("127.0.0.1", 0), _Endpoint)
        s.calls = []
        s.release = {}
        s.metadata_override = {}
        s.initial_status = None
        s.corrupt = False
        s.redirect_upload = False
        s.public = None
        s.base = f"http://127.0.0.1:{s.server_port}"
        th = threading.Thread(target=s.serve_forever, args=(0.02,), daemon=True)
        th.start()
        self.addCleanup(s.server_close)
        self.addCleanup(th.join)
        self.addCleanup(s.shutdown)
        return s

    def setUp(self):
        self.hub = self._server()
        self.public = self._server()
        self.hub.public = self.public
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "client.zip"
        env = patch.dict(os.environ, LECTURE_HUB_URL=self.hub.base, HUB_ADMIN_TOKEN="unit-test")
        env.start()
        self.addCleanup(env.stop)
        self._package()

    def _package(self, version="2026.12.16.10", forbidden=False):
        with zipfile.ZipFile(self.path, "w") as z:
            z.writestr("client/launch_client.py", "print(1)")
            if version is not None:
                z.writestr("app_version.txt", version + "\n")
            if forbidden:
                z.writestr("desktop/invalid.py", "")

    def _run(self, *args):
        with contextlib.redirect_stdout(io.StringIO()):
            return cli.main(["--zip", str(self.path), "--public-base", self.public.base, *args])

    def _fails(self, reason, *args):
        errors = io.StringIO()
        with self.assertRaises(SystemExit) as raised, contextlib.redirect_stderr(errors):
            self._run(*args)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(reason, errors.getvalue())
        self.assertNotIn("unit-test", errors.getvalue())

    def test_first_publish_and_anonymous_readback(self):
        self.assertEqual(self._run(), 0)
        pkg = "/api/v1/client/packages/2026.12.16.10.zip"
        reads = [("GET", cli.LATEST, False), ("GET", pkg, False)]
        self.assertEqual(self.hub.calls, [("GET", cli.LATEST, False), ("PUT", pkg, True)] + reads)
        self.assertEqual(self.public.calls, reads)
        self.assertEqual(self.hub.package, self.path.read_bytes())

    def test_local_validation_before_network(self):
        self._fails("不一致", "--version", "2026.12.16.1")
        self._package(None)
        self._fails("app_version.txt")
        self._package("1/2")
        self._fails("版本号格式")
        self._package(forbidden=True)
        self._fails("白名单")
        self.assertFalse(self.hub.calls)

    def test_refuse_plaintext_before_publication(self):
        for flag in ("--hub", "--public-base"):
            self._fails("仅允许 HTTPS", flag, "http://example.invalid")
        self.assertFalse(self.hub.calls)
        self.assertEqual(cli._base("http://[::1]:8780/"), "http://[::1]:8780")
        self.assertEqual(cli._base("http://localhost:8780/"), "http://localhost:8780")

    def test_invalid_token_never_reaches_request_or_diagnostic(self):
        self._fails("管理员令牌", "--token", "unit-test\ninvalid")
        self.assertFalse(self.hub.calls)

    def test_check_increasing_version_like_client(self):
        for previous in ("2026.12.16.10", "2026.12.16.010", "2026.12.16.11"):
            self.hub.release = {"version": previous}
            self._fails("必须高于")
        self.assertTrue(all(command == "GET" for command, *_ in self.hub.calls))
        self.hub.release = {"version": "2026.12.16.9"}
        self.assertEqual(self._run("--version", "2026.12.16.10"), 0)

    def test_fail_closed_on_hub_error_or_redirect(self):
        self.hub.initial_status = 503
        self._fails("503")
        self.hub.initial_status = 307
        self._fails("307")
        self.hub.initial_status = None
        self.hub.redirect_upload = True
        self._fails("307")
        self.assertEqual([c[0] for c in self.hub.calls], ["GET", "GET", "GET", "PUT"])

    def test_hub_manifest_mismatch(self):
        self.hub.metadata_override = {"min_launcher": 9}
        self._fails("Hub回读验证失败")
        self.assertFalse(self.public.calls)

    def test_reject_changed_public_url_before_download(self):
        self.public.metadata_override = {"url": self.hub.base + "/other"}
        self._fails("url")
        self.assertEqual(self.public.calls, [("GET", cli.LATEST, False)])

    def test_public_download_hash_mismatch(self):
        self.public.corrupt = True
        self._fails("学生网关回读验证失败")
        self.assertEqual(len(self.public.calls), 2)


if __name__ == "__main__":
    unittest.main()

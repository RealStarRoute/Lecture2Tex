# -*- coding: utf-8 -*-
"""验证交互式讲义阅读器 API（/reader、/media Range 206、/asset 权限与防目录穿越）。"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import server
from app import auth, config as cfgmod, store


class ReaderApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_auth, cls.old_env = server.auth.DB, dict(os.environ)
        server.auth.DB = Path(cls.td.name) / "auth.sqlite3"
        auth.register("alice", "AlicePass123!")
        auth.register("bob", "BobPass123!")
        cls.alice_cookie = "vidsum_session=" + auth.login("alice", "AlicePass123!")
        cls.bob_cookie = "vidsum_session=" + auth.login("bob", "BobPass123!")
        cls.db = Path(cls.td.name) / "queue.sqlite3"
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(cls.db)

        cls.out_root = Path(cls.td.name) / "outputs"
        cls._orig_outputs = cfgmod.outputs_dir
        cfgmod.outputs_dir = lambda _cfg: cls.out_root

        cls.media = Path(cls.td.name) / "demo.mp4"
        cls.media.write_bytes(b"0123456789abcdefghij")

        conn = store.connect(cls.db)
        up = store.register_upload(conn, "alice", "demo.mp4", str(cls.media), 20)
        cls.jid, _ = store.create_job(conn, "alice", str(cls.media),
                                      {"mode": "notes", "backend": "api", "title": "测试课"},
                                      upload_id=up)
        conn.close()

        work = cls.out_root / cls.jid / "work"
        (work / "boards").mkdir(parents=True, exist_ok=True)
        (work / "boards" / "b00e00_s00.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (work / "boards.json").write_text(json.dumps({
            "boards": [{"stem": "b00e00_s00", "image": "boards/b00e00_s00.png",
                        "mode": "ppt", "t_start": 10.0, "t_done": 30.0,
                        "time_spans": [[10.0, 30.0], [90.0, 110.0]]}]
        }), encoding="utf-8")
        (work / "fuse.json").write_text(json.dumps({
            "sections": [{
                "id": 1, "title": "牛顿第二定律", "t_start": 10.0, "t_end": 30.0,
                "time_spans": [[10.0, 30.0], [90.0, 110.0]],
                "blocks": [{"kind": "formula", "text": "F = ma", "t": 15.5}],
            }]
        }), encoding="utf-8")

        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.th = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.th.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cfgmod.outputs_dir = cls._orig_outputs
        server.auth.DB = cls.old_auth
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _get(self, path: str, cookie: str, extra: dict | None = None):
        headers = {"Cookie": cookie}
        if extra:
            headers.update(extra)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers)
        try:
            with self.opener.open(req, timeout=5) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_owner_can_read_payload_media_range_and_assets(self):
        st, _, raw = self._get(f"/api/jobs/{self.jid}/reader", self.alice_cookie)
        self.assertEqual(st, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertTrue(doc["available"])
        self.assertEqual(doc["sections"][0]["title"], "牛顿第二定律")
        self.assertEqual(len(doc["boards"]), 1)

        st2, hdr2, raw2 = self._get(f"/api/jobs/{self.jid}/media", self.alice_cookie,
                                    {"Range": "bytes=0-9"})
        self.assertEqual(st2, 206)
        self.assertEqual(raw2, b"0123456789")
        self.assertIn("bytes 0-9/20", hdr2.get("Content-Range", ""))

        st3, _, raw3 = self._get(f"/api/jobs/{self.jid}/asset/boards/b00e00_s00.png",
                                 self.alice_cookie)
        self.assertEqual(st3, 200)
        self.assertTrue(raw3.startswith(b"\x89PNG"))

    def test_non_owner_and_path_traversal_are_blocked(self):
        st, _, _ = self._get(f"/api/jobs/{self.jid}/reader", self.bob_cookie)
        self.assertEqual(st, 404)
        st2, _, _ = self._get(f"/api/jobs/{self.jid}/asset/../../etc/passwd", self.alice_cookie)
        self.assertEqual(st2, 404)


if __name__ == "__main__":
    unittest.main()

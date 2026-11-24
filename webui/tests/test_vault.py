# -*- coding: utf-8 -*-
"""验证 Local-First Vault 索引、本地免密客户端模式与防目录穿越。"""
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


class VaultClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_env = dict(os.environ)
        vault = Path(cls.td.name) / "vault"
        lec = vault / "3" / "8"
        (lec / "boards").mkdir(parents=True, exist_ok=True)
        (lec / "build").mkdir(parents=True, exist_ok=True)
        (lec / "8.mp4").write_bytes(b"0123456789abcdefghij")
        (lec / "build" / "notes.pdf").write_bytes(b"%PDF-1.4 demo")
        (lec / "boards" / "b00e00_s00.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        (lec / "boards.json").write_text(json.dumps({
            "boards": [{"stem": "b00e00_s00", "image": "boards/b00e00_s00.png",
                        "mode": "ppt", "t_start": 5.0, "t_done": 15.0}]
        }), encoding="utf-8")
        (lec / "fuse.json").write_text(json.dumps({
            "sections": [{"id": 1, "title": "动量定理", "t_start": 5.0, "t_end": 15.0,
                          "blocks": [{"kind": "formula", "text": "$F=ma$", "t": 8.0}]}]
        }), encoding="utf-8")

        os.environ["LECTURE_LOCAL_CLIENT"] = "1"
        os.environ["LECTURE_VAULT_DIR"] = str(vault)
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(Path(cls.td.name) / "q.sqlite3")

        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.th = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.th.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _get(self, path: str, headers: dict | None = None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", headers=headers or {})
        try:
            with self.opener.open(req, timeout=5) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_local_client_lists_and_reads_vault_without_login(self):
        st, _, raw = self._get("/api/vault/lectures")
        self.assertEqual(st, 200)
        doc = json.loads(raw.decode("utf-8"))
        self.assertTrue(doc["local_client"])
        self.assertEqual(len(doc["lectures"]), 1)
        lid = doc["lectures"][0]["id"]
        self.assertEqual(lid, "3__8")

        st2, _, raw2 = self._get(f"/api/vault/lectures/{lid}/reader")
        self.assertEqual(st2, 200)
        rd = json.loads(raw2.decode("utf-8"))
        self.assertTrue(rd["has_video"])
        self.assertTrue(rd["has_pdf"])
        self.assertEqual(rd["media_url"], f"/api/vault/lectures/{lid}/media")
        self.assertEqual(rd["prepare_media_url"], f"/api/vault/lectures/{lid}/prepare-media")
        self.assertEqual(rd["sections"][0]["title"], "动量定理")

        st3, hdr3, raw3 = self._get(f"/api/vault/lectures/{lid}/media", {"Range": "bytes=0-4"})
        self.assertEqual(st3, 206)
        self.assertEqual(raw3, b"01234")
        self.assertIn("bytes 0-4/20", hdr3.get("Content-Range", ""))

        st4, _, raw4 = self._get(f"/api/vault/lectures/{lid}/pdf")
        self.assertEqual(st4, 200)
        self.assertTrue(raw4.startswith(b"%PDF-1.4"))

        st5, _, _ = self._get("/api/vault/lectures/..__etc/reader")
        self.assertEqual(st5, 404)


if __name__ == "__main__":
    unittest.main()

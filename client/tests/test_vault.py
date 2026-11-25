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
        lec1 = vault / "1"
        lec1.mkdir(parents=True, exist_ok=True)
        (lec1 / "1.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42LECTURE1DATA")
        (lec1 / "fuse.json").write_text(json.dumps({
            "sections": [{"id": 1, "title": "第一讲导论", "t_start": 0.0, "t_end": 10.0, "blocks": []}]
        }), encoding="utf-8")

        lec = vault / "3" / "8"
        (lec / "boards").mkdir(parents=True, exist_ok=True)
        (lec / "build").mkdir(parents=True, exist_ok=True)
        (lec / "8.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42LECTURE8DATA")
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
        lids = [x["id"] for x in doc["lectures"]]
        self.assertEqual(lids, ["1", "3__8"])

        # 验证不同讲次返回各自独立的 media_url / prepare_media_url 与不同视频字节流
        seen_bytes = set()
        for lid, expected_vname in (("1", "1.mp4"), ("3__8", "8.mp4")):
            st2, _, raw2 = self._get(f"/api/vault/lectures/{lid}/reader")
            self.assertEqual(st2, 200)
            rd = json.loads(raw2.decode("utf-8"))
            self.assertTrue(rd["has_video"])
            self.assertTrue(rd["video_ready"])
            self.assertEqual(rd["video_name"], expected_vname)
            self.assertEqual(rd["media_url"], f"/api/vault/lectures/{lid}/media")
            self.assertEqual(rd["prepare_media_url"], f"/api/vault/lectures/{lid}/prepare-media")

            st_p, _, raw_p = self._get(rd["prepare_media_url"])
            self.assertEqual(st_p, 200)
            pm = json.loads(raw_p.decode("utf-8"))
            self.assertTrue(pm["ready"])
            self.assertEqual(pm["media_url"], rd["media_url"])

            st3, hdr3, raw3 = self._get(rd["media_url"], {"Range": "bytes=0-23"})
            self.assertEqual(st3, 206)
            self.assertIn("bytes 0-23/24", hdr3.get("Content-Range", ""))
            seen_bytes.add(raw3)
        self.assertEqual(len(seen_bytes), 2)

        st4, _, raw4 = self._get("/api/vault/lectures/3__8/pdf")
        self.assertEqual(st4, 200)
        self.assertTrue(raw4.startswith(b"%PDF-1.4"))

        st5, _, _ = self._get("/api/vault/lectures/..__etc/reader")
        self.assertEqual(st5, 404)

    def test_link_unlink_and_save_reading_state(self):
        from urllib.parse import quote, urlencode

        def post(path, body):
            request = urllib.request.Request(
                f"http://127.0.0.1:{self.port}" + path,
                json.dumps(body).encode(), {"Content-Type": "application/json"},
            )
            with self.opener.open(request, timeout=5) as response:
                return response.status, json.load(response)

        self.assertEqual(json.loads(self._get("/api/auth/me")[2])["local_client"], True)
        root = Path(self.td.name)
        pdf = root / "original.pdf"
        video = root / "original.mp4"
        pdf.write_bytes(b"%PDF-1.4 source")
        video.write_bytes(b"\x00\x00\x00\x18ftypmp42abcd")
        status, result = post("/api/vault/import", {"title": "本地关联", "pdf": str(pdf), "video": str(video)})
        self.assertEqual(status, 201)
        lid = result["id"]
        base = "/api/vault/lectures/" + quote(lid)
        self.assertEqual(self._get(base + "/pdf")[2], pdf.read_bytes())
        doc = json.loads(self._get(base + "/reader")[2])
        self.assertEqual(doc["title"], "本地关联")
        self.assertTrue(doc["media_url"])
        state = {"seconds": 9, "marks": [{"sec": 9, "page": 1, "text": "本地笔记"}]}
        self.assertEqual(post("/api/vault/reading-state", {"key": base, "state": state})[1], state)
        self.assertEqual(json.loads(self._get("/api/vault/reading-state?" + urlencode({"key": base}))[2]), state)
        self.assertEqual(post("/api/vault/unlink", {"id": lid})[0], 200)
        self.assertEqual(self._get(base + "/reader")[0], 404)
        self.assertTrue(pdf.is_file() and video.is_file())

    def test_reader_html_no_stale_vault_id_in_load_payload(self):
        html = (Path(__file__).resolve().parent.parent / "web" / "reader.html").read_text(encoding="utf-8")
        self.assertIn("vaultId = vaultSelect.value;", html)
        self.assertNotIn("cdn.jsdelivr.net", html)
        self.assertIn("/assets/vendor/pdfjs/pdf.min.js", html)
        self.assertIn("/assets/vendor/katex/katex.min.css", html)
        start = html.index("function loadPayload(")
        end = html.index("async function boot()", start)
        load_body = html[start:end]
        self.assertNotIn("vaultId", load_body)

    def test_media_cache_lru_prune_and_clear_endpoints(self):
        import time
        from app import vault as vaultmod

        cdir = Path(self.td.name) / "media_cache"
        cdir.mkdir(parents=True, exist_ok=True)
        old_dir = vaultmod._REMUX_CACHE_DIR
        vaultmod._REMUX_CACHE_DIR = cdir
        try:
            f1 = cdir / "a.mp4"
            f2 = cdir / "b.mp4"
            f3 = cdir / "c.mp4"
            for i, f in enumerate((f1, f2, f3)):
                f.write_bytes(b"x" * 2048)
                os.utime(f, (time.time() - (30 - i * 10), time.time() - (30 - i * 10)))

            # 限制为 4500 字节且保护最旧的 f1，应淘汰次旧的 f2
            pruned = vaultmod.prune_media_cache(keep=f1, max_bytes=4500, cache_dir=cdir)
            self.assertEqual(pruned["evicted"], 1)
            self.assertTrue(f1.exists())
            self.assertFalse(f2.exists())
            self.assertTrue(f3.exists())

            st, _, raw = self._get("/api/vault/cache")
            self.assertEqual(st, 200)
            stats = json.loads(raw.decode("utf-8"))
            self.assertEqual(stats["count"], 2)
            self.assertEqual(stats["total_bytes"], 4096)

            req = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/api/vault/cache/clear",
                method="POST",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with self.opener.open(req, timeout=5) as r:
                self.assertEqual(r.status, 200)
                cleared = json.loads(r.read().decode("utf-8"))
            self.assertEqual(cleared["removed"], 2)
            self.assertEqual(cleared["freed_bytes"], 4096)
        finally:
            vaultmod._REMUX_CACHE_DIR = old_dir


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""真实浏览器刷新/重连测试（Playwright；没有浏览器时自动 skip）。"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - optional dependency
    sync_playwright = None

from app import auth  # noqa: E402
from app import jobs as jobsmod  # noqa: E402
import server  # noqa: E402


@unittest.skipIf(sync_playwright is None, "Playwright 未安装")
class BrowserRefreshTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_auth, cls.old_env = auth.DB, dict(os.environ)
        auth.DB = Path(cls.td.name) / "auth.sqlite3"
        auth.register("browseruser", "BrowserPass123!")
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(Path(cls.td.name) / "queue.sqlite3")
        server.MGR = jobsmod.JobManager({"outputs_dir": cls.td.name})
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.media = Path(cls.td.name) / "browser.mp4"
        cls.media.write_bytes(b"not-a-real-video")
        cls.pw = sync_playwright().start()
        try:
            cls.browser = cls.pw.chromium.launch(headless=True)
        except Exception as e:  # browser binary missing
            cls.pw.stop()
            cls.srv.shutdown(); cls.srv.server_close()
            raise unittest.SkipTest(f"Chromium 不可用: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.srv.shutdown(); cls.srv.server_close()
        auth.DB = cls.old_auth
        os.environ.clear(); os.environ.update(cls.old_env)
        cls.td.cleanup()

    def test_login_submit_reload_and_resume_cursor(self):
        base = f"http://127.0.0.1:{self.port}"
        page = self.browser.new_page()
        page.goto(base + "/login")
        page.fill("#username", "browseruser")
        page.fill("#password", "BrowserPass123!")
        page.click("#submit")
        page.wait_for_url(base + "/", timeout=5000)
        page.goto(base + "/#/workspace")
        r = page.request.post(base + "/api/jobs", data={
            "path": str(self.media), "mode": "notes",
            "backend": "local", "title": "browser-queue-job"})
        self.assertEqual(r.status, 202, r.text())
        jid = r.json()["job"]["id"]
        page.wait_for_timeout(500)
        page.reload()
        page.get_by_text("browser-queue-job").first.wait_for(timeout=8000)
        # 刷新后仍能用事件游标接回任务
        detail = page.request.get(base + f"/api/jobs/{jid}?after=0")
        self.assertEqual(detail.status, 200, detail.text())
        body = detail.json()
        self.assertEqual(body["id"], jid)
        self.assertIn("events", body)
        page.close()


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""真实浏览器刷新/重连测试（Playwright；没有浏览器时自动 skip）。"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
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
from app import store  # noqa: E402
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

    def test_audio_task_uses_transcript_and_keeps_pdf_and_tex(self):
        with closing(store.connect()) as conn:
            for mode in ("summary", "notes"):
                work = Path(self.td.name) / mode
                work.mkdir()
                (work / "summary.md").write_text("Markdown preview", encoding="utf-8")
                (work / "summary.tex").write_text(r"\section{Audio summary}", encoding="utf-8")
                (work / "summary.pdf").write_bytes(b"%PDF-1.4")
                (work / "transcript.txt").write_text("Spoken text", encoding="utf-8")
                jid, _ = store.create_job(conn, "browseruser", str(self.media),
                                          {"mode": mode, "work_dir": str(work)}, title=f"{mode} result")
                conn.execute("UPDATE jobs SET status='succeeded', stage='succeeded' WHERE id=?", (jid,))
            conn.commit()

        base = f"http://127.0.0.1:{self.port}"
        page = self.browser.new_page()
        try:
            page.context.add_cookies([{"name": "vidsum_session", "url": base,
                                      "value": auth.login("browseruser", "BrowserPass123!")}])
            page.goto(base + "/#/workspace")
            page.get_by_text("notes result", exact=True).first.click()
            page.get_by_role("button", name="📋 总结", exact=True).wait_for()
            page.locator("#resBox").get_by_text("Markdown preview").wait_for()

            page.get_by_text("summary result", exact=True).first.click()
            page.locator("#resBox").get_by_text("Spoken text").wait_for()
            self.assertTrue(page.get_by_role("button", name="📋 总结", exact=True).is_hidden())
            page.get_by_role("button", name="总结 TeX").click()
            page.locator("#resBox").get_by_text(r"\section{Audio summary}", exact=True).wait_for()
            with page.expect_download() as result:
                page.get_by_role("button", name="总结 PDF").click()
            self.assertEqual(result.value.suggested_filename, "summary result_summary.pdf")
        finally:
            page.close()

    def test_audio_notes_form_submits_shared_pipeline(self):
        base = f"http://127.0.0.1:{self.port}"
        page = self.browser.new_page()
        try:
            page.context.add_cookies([{"name": "vidsum_session", "url": base,
                                      "value": auth.login("browseruser", "BrowserPass123!")}])
            page.goto(base + "/#/workspace")
            self.assertEqual(page.locator("#mode").input_value(), "audio")
            self.assertTrue(page.locator("#summaryOptions").is_hidden())
            page.locator("#backend").select_option("local")
            page.locator("#mediaPath").fill(str(self.media))
            with page.expect_response(lambda res: res.url == base + "/api/jobs"
                                      and res.request.method == "POST") as response:
                page.locator("#btnStart").click()
            self.assertEqual(response.value.status, 202)
            params = response.value.json()["job"]["params"]
            self.assertEqual(params["mode"], "notes")
            self.assertEqual(params["input_source"], "audio")
            self.assertFalse(params["summarize"])
        finally:
            page.close()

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

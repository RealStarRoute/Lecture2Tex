# -*- coding: utf-8 -*-
"""WebUI 领域路由拆分与 SSE 实时事件流（/api/jobs/{id}/stream）单元测试。"""
from __future__ import annotations

import http.client
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from app import jobs as jobsmod  # noqa: E402
from app import store as storemod  # noqa: E402


def _parse_sse(raw: str) -> list[dict]:
    events = []
    cur: dict = {"event": "message", "data": [], "id": None}
    for line in raw.splitlines():
        if not line:
            if cur["data"]:
                events.append({
                    "event": cur["event"],
                    "id": cur["id"],
                    "data": json.loads("\n".join(cur["data"])),
                })
                cur = {"event": "message", "data": [], "id": None}
            continue
        if line.startswith(":"):
            continue
        k, _, v = line.partition(":")
        v = v.lstrip(" ")
        if k == "event":
            cur["event"] = v
        elif k == "id":
            cur["id"] = v
        elif k == "data":
            cur["data"].append(v)
    return events


class RoutesAndSseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_auth = server.auth.DB
        cls.old_env = dict(os.environ)
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(Path(cls.td.name) / "queue.sqlite3")
        server.auth.DB = Path(cls.td.name) / "auth.sqlite3"
        server.auth.register("sse_user", "SseUser123!")
        cls.cookie = "vidsum_session=" + server.auth.login("sse_user", "SseUser123!")
        server.MGR = jobsmod.JobManager({"outputs_dir": cls.td.name})
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        server.auth.DB = cls.old_auth
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _req(self, method: str, path: str, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {"Cookie": self.cookie}
        if headers:
            hdrs.update(headers)
        conn.request(method, path, headers=hdrs)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        ct = resp.getheader("Content-Type") or ""
        status = resp.status
        conn.close()
        return status, ct, body

    def test_domain_routers_dispatch_and_404(self):
        st, _ct, body = self._req("GET", "/api/system")
        self.assertEqual(st, 200)
        self.assertIn("asr_model", json.loads(body))

        st, _ct, body = self._req("GET", "/api/nonexistent-route-xyz")
        self.assertEqual(st, 404)
        self.assertIn("error", json.loads(body))

    def test_sse_stream_for_terminal_queue_job(self):
        media = Path(self.td.name) / "demo.mp4"
        media.write_bytes(b"fake-media")
        conn = server._qconn()
        try:
            jid, _ = storemod.create_job(
                conn, "sse_user", str(media), {"mode": "notes", "backend": "local"},
                title="SSE 测试讲义",
            )
            claimed = storemod.claim_next(conn, "sse-worker")
            self.assertIsNotNone(claimed)
            storemod.append_event(conn, jid, claimed["attempt"], "log", {"line": "hello sse"})
            storemod.finish(conn, jid, claimed["attempt"], "sse-worker", "succeeded")
        finally:
            conn.close()

        st, ct, body = self._req("GET", f"/api/jobs/{jid}/stream?after=0&timeout=2")
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", ct)
        events = _parse_sse(body)
        names = [e["event"] for e in events]
        self.assertIn("state", names)
        self.assertEqual(names[-1], "done")
        state_ev = next(e for e in events if e["event"] == "state")
        self.assertEqual(state_ev["data"]["status"], "done")
        self.assertTrue(state_ev["data"]["events"])

    def test_sse_stream_timeout_for_active_job_does_not_hang(self):
        media = Path(self.td.name) / "active.mp4"
        media.write_bytes(b"fake-media")
        conn = server._qconn()
        try:
            jid, _ = storemod.create_job(
                conn, "sse_user", str(media), {"mode": "notes", "backend": "local"},
                title="SSE 活跃任务",
            )
        finally:
            conn.close()

        st, ct, body = self._req("GET", f"/api/jobs/{jid}/stream?after=0&timeout=0.3")
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", ct)
        events = _parse_sse(body)
        names = [e["event"] for e in events]
        self.assertIn("state", names)
        self.assertEqual(names[-1], "timeout")

    def test_sse_connection_cap_returns_503_and_releases(self):
        from app.routes import jobs_routes

        media = Path(self.td.name) / "cap.mp4"
        media.write_bytes(b"fake-media")
        conn = server._qconn()
        try:
            jid, _ = storemod.create_job(
                conn, "sse_user", str(media), {"mode": "notes", "backend": "local"},
                title="SSE 限流测试",
            )
        finally:
            conn.close()

        orig_max = jobs_routes.MAX_SSE_CONNS
        orig_active = jobs_routes._SSE_ACTIVE
        try:
            jobs_routes.MAX_SSE_CONNS = 1
            jobs_routes._SSE_ACTIVE = 1
            st, ct, body = self._req("GET", f"/api/jobs/{jid}/stream?after=0&timeout=0.3")
            self.assertEqual(st, 503)
            self.assertIn("application/json", ct)
            self.assertIn("上限", body)
            # 释放槽位后可恢复正常流式推送
            jobs_routes._SSE_ACTIVE = 0
            st2, _, _ = self._req("GET", f"/api/jobs/{jid}/stream?after=0&timeout=0.3")
            self.assertEqual(st2, 200)
            self.assertEqual(jobs_routes._SSE_ACTIVE, 0)
        finally:
            jobs_routes.MAX_SSE_CONNS = orig_max
            jobs_routes._SSE_ACTIVE = orig_active
            conn2 = server._qconn()
            try:
                claimed = storemod.claim_next(conn2, "sse-cap-cleanup")
                if claimed is not None:
                    storemod.finish(conn2, claimed["id"], claimed["attempt"], "sse-cap-cleanup", "cancelled")
            finally:
                conn2.close()


if __name__ == "__main__":
    unittest.main()

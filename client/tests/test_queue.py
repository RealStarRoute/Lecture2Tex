# -*- coding: utf-8 -*-
"""持久化队列 + 独立 Worker 的最小回归（不启动真实视频流水线）。"""
from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock
from http.server import ThreadingHTTPServer
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import auth  # noqa: E402
from app import cloud_sync  # noqa: E402
from app import jobs as jobsmod  # noqa: E402
from app import store  # noqa: E402
import server  # noqa: E402
import worker  # noqa: E402


class StudentPublishTest(unittest.TestCase):
    def test_personal_copy_precedes_sync_and_failure_does_not_skip_sync(self):
        for error in (None, OSError("export failed")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as td:
                work = Path(td)
                pdf = work / "notes.pdf"
                pdf.write_bytes(b"%PDF-original")
                events = []

                def export(*args):
                    events.append("personal")
                    if error:
                        raise error

                with (mock.patch.object(worker.cfgmod, "load", return_value={}),
                      mock.patch.object(worker, "_report_reuse"),
                      mock.patch.object(worker, "_additional_usage"),
                      mock.patch("app.editions.export_personal", side_effect=export),
                      mock.patch.object(worker, "_maybe_auto_publish_cloud",
                                        side_effect=lambda *args: events.append("sync"))):
                    status = worker._exec_notes(mock.Mock(), dict(id="one", media_path=str(work / "1.mp4")),
                                                dict(work_dir=td, edition="brief-blue"))
                self.assertEqual(status, ("succeeded", ""))
                self.assertEqual(events, ["personal", "sync"])
                self.assertEqual(pdf.read_bytes(), b"%PDF-original")

    def test_student_publication_includes_tex_and_retries(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "pku_meta.json").write_text('{"pku_course_id":"course"}', "utf8")
            ex = mock.Mock()
            settings = dict(enabled=True, student=True, auto_publish=True)
            result = dict(total_lectures=1, existing_lectures=1, uploaded_lectures=0,
                          failed_tex=0, uploaded_tex=1, conflicting_lectures=0, candidate_lectures=0)
            with mock.patch.dict(os.environ, {"L2T_GENERATED_HUB_URL":""}), \
                    mock.patch.object(worker.cfgmod, "load", return_value={}), \
                    mock.patch.object(worker.pku_sync, "load_course_record", return_value={}), \
                    mock.patch.object(cloud_sync, "cloud_settings", return_value=settings), \
                    mock.patch.object(worker.time, "sleep"), \
                    mock.patch.object(cloud_sync, "publish_course",
                        side_effect=[dict(result, failed_tex=1),result]) as publish:
                worker._maybe_auto_publish_cloud(work, {"course":"course"}, ex)
            self.assertEqual(publish.call_count, 2)
            for call in publish.call_args_list:
                self.assertTrue(call.kwargs["include_tex"])
                self.assertEqual(call.kwargs["generated_lecture_dir"], work)
            self.assertIn("补传 TeX 1", ex.log.call_args.args[0])


class QueueStoreTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.db = Path(self.td.name) / "queue.sqlite3"
        self.conn = store.connect(self.db)

    def tearDown(self):
        self.conn.close()
        self.td.cleanup()

    def test_peak_bypasses_batch(self):
        from unittest.mock import patch
        deferred, _ = store.create_job(self.conn, "alice", "/tmp/b.mp4", {"offpeak_batch":True})
        urgent, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        with patch("app.usage.is_peak", return_value=True):
            self.assertEqual(store.claim_next(self.conn, "w1")["id"], urgent)
            self.assertIsNone(store.claim_next(self.conn, "w1"))
        with patch("app.usage.is_peak", return_value=False):
            self.assertEqual(store.claim_next(self.conn, "w1")["id"], deferred)

    def test_cancel_queued_job_is_terminal(self):
        jid, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        self.assertTrue(store.request_cancel(self.conn, "alice", jid))
        self.assertEqual(store.get_job(self.conn, "alice", jid)["status"], "cancelled")
        self.assertIsNone(store.claim_next(self.conn, "w1"))

    def test_claim_cancel_and_retry(self):
        up = store.register_upload(self.conn, "alice", "a.mp4", "/tmp/a.mp4", 10)
        jid, how = store.create_job(self.conn, "alice", "/tmp/a.mp4",
                                    {"mode": "notes"}, upload_id=up)
        self.assertEqual(how, "created")
        job = store.claim_next(self.conn, "w1")
        self.assertEqual(job["id"], jid)
        self.assertTrue(store.same_execution(job, job["attempt"], "w1"))
        self.assertTrue(store.request_cancel(self.conn, "alice", jid))
        self.assertTrue(store.cancel_requested(self.conn, jid, job["attempt"], "w1"))
        self.assertTrue(store.finish(self.conn, jid, job["attempt"], "w1", "cancelled"))
        self.assertEqual(store.retry(self.conn, "alice", jid), 2)
        queued = store.get_job(self.conn, "alice", jid)
        self.assertEqual(queued["status"], "queued")
        self.assertIsNone(queued["started_at"])
        with mock.patch.object(store, "now", return_value=job["started_at"] + 120):
            retried = store.claim_next(self.conn, "w2")
        self.assertEqual(retried["started_at"], job["started_at"] + 120)

    def test_idempotency_returns_same_job_and_rejects_changed_body(self):
        jid1, how1 = store.create_job(self.conn, "alice", "/tmp/a.mp4",
                                      {"mode": "notes", "backend": "local"},
                                      idem_key="same-key")
        jid2, how2 = store.create_job(self.conn, "alice", "/tmp/a.mp4",
                                      {"mode": "notes", "backend": "local"},
                                      idem_key="same-key")
        self.assertEqual((how1, how2), ("created", "exists"))
        self.assertEqual(jid1, jid2)
        with self.assertRaises(ValueError):
            store.create_job(self.conn, "alice", "/tmp/a.mp4",
                             {"mode": "notes", "backend": "api"},
                             idem_key="same-key")

    def test_expired_lease_is_recovered_as_interrupted(self):
        jid, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        claimed = store.claim_next(self.conn, "dead-worker", lease=-1)
        self.assertEqual(claimed["id"], jid)
        touched = store.recover_orphans(self.conn, "new-worker")
        self.assertIn(jid, touched)
        self.assertEqual(store.get_job(self.conn, "alice", jid)["status"], "interrupted")
        self.assertEqual(store.retry(self.conn, "alice", jid), 2)

    def test_restart_before_old_lease_expires(self):
        jid, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        old = store.claim_next(self.conn, "old")
        self.assertEqual(store.recover_orphans(self.conn, "new"), [])
        with mock.patch.object(store, "now", return_value=old["lease_until"] + 1):
            self.assertEqual(store.recover_orphans(self.conn, "old", startup=False), [])
            self.assertEqual(store.recover_orphans(self.conn, "new", startup=False), [jid])
        self.assertFalse(store.heartbeat(self.conn, jid, old["attempt"], "old"))
        self.assertEqual(store.retry(self.conn, "alice", jid), 2)

    def test_two_workers_claim_different_jobs(self):
        j1, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        j2, _ = store.create_job(self.conn, "alice", "/tmp/b.mp4", {})
        c2 = store.connect(self.db)
        got = []
        barrier = threading.Barrier(2)

        def claim(conn, name):
            barrier.wait()
            row = store.claim_next(conn, name)
            got.append(row["id"] if row else None)

        try:
            threads = [threading.Thread(target=claim, args=(self.conn, "w1")),
                       threading.Thread(target=claim, args=(c2, "w2"))]
            for t in threads: t.start()
            for t in threads: t.join()
        finally:
            c2.close()
        self.assertEqual(set(got), {j1, j2})

    def test_job_and_cursor_survive_connection_reopen(self):
        jid, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        store.append_event(self.conn, jid, 1, "log", {"msg": "before restart"})
        first, nxt = store.events_after(self.conn, "alice", jid, 0)
        self.conn.close()
        self.conn = store.connect(self.db)
        self.assertIsNotNone(store.get_job(self.conn, "alice", jid))
        later, nxt2 = store.events_after(self.conn, "alice", jid, nxt)
        self.assertFalse(later)
        self.assertEqual(nxt2, nxt)
        self.assertTrue(first)

    def test_event_cursor_is_stable_after_new_events(self):
        jid, _ = store.create_job(self.conn, "alice", "/tmp/a.mp4", {})
        evs1, nxt = store.events_after(self.conn, "alice", jid, 0)
        store.append_event(self.conn, jid, 1, "log", {"msg": "later"})
        evs2, nxt2 = store.events_after(self.conn, "alice", jid, nxt)
        self.assertEqual(nxt, evs1[-1]["id"])
        self.assertEqual(len(evs2), 1)
        self.assertGreater(nxt2, nxt)


class ReuseSkipTest(unittest.TestCase):
    def test_notes_tex_reuses_only_compile(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            self.assertIsNone(worker.pipeline.reuse_skip(work))
            (work / "notes.tex").write_text("x", encoding="utf-8")
            self.assertEqual(worker.pipeline.reuse_skip(work),
                             "1,2,3,4,5,7")

    def test_legacy_checkpoint_without_board_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            media = work / "v.mp4"
            media.write_bytes(b"x")
            params = {"mode": "notes", "backend": "api"}
            path = work / worker.pipeline.MANIFEST_NAME
            path.write_text(json.dumps({"video": worker.pipeline._media_fp(media),
                                        "params": params, "completed_steps": 1, "hashes": {}}))
            self.assertIsNone(worker.pipeline.reuse_skip(work, media, params))
            worker.pipeline.record_stage(work, media, params, 1)
            self.assertEqual(json.loads(path.read_text())["completed_steps"], 0)

    def test_layout_retry_reuses_only_verified_complete_tex(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "build").mkdir()
            media = work / "input.mp4"
            media.write_bytes(b"movie")
            params = {"mode":"notes","backend":"api"}
            for name in ("boards.json","asr.json","ocr.json","pictures.json","fuse.json","notes.tex"):
                (work / name).write_text("{}", encoding="utf8")
            worker.pipeline.record_stage(work,media,params,6)
            (work / "build/.quality-failed").touch()
            audit = work / "build/pdf_check.json"
            audit.write_text('{"severe_overfull_hboxes":[{"pt":130}]}')
            skip = lambda: worker.pipeline.reuse_skip(work,media,params)
            self.assertEqual(skip(),"1,2,3,4,5,7")
            (work / ".writing-incomplete").touch()
            self.assertEqual(skip(),"1,2,3,4,5")
            (work / ".writing-incomplete").unlink()
            (work / "notes.tex").write_text("edited")
            (work / "content_review.json").write_text("{}")
            self.assertEqual(skip(),"1,2,3,4,5")

    def test_date_pdf_and_missing_draft_reuse_only_verified_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "2026-12-16"
            (work / "build").mkdir(parents=True)
            media = work / "2026-12-16.mp4"
            media.write_bytes(b"movie")
            params = {"mode": "notes", "backend": "api"}
            for name in ("boards.json", "asr.json", "ocr.json", "pictures.json", "fuse.json", "notes.tex"):
                (work / name).write_text("{}", encoding="utf8")
            pdf = work / "build/2026-12-16.pdf"
            pdf.write_bytes(b"%PDF")
            worker.pipeline.record_stage(work, media, params, 7)
            manifest = work / worker.pipeline.MANIFEST_NAME
            meta = json.loads(manifest.read_text(encoding="utf8"))
            self.assertEqual(meta["completed_steps"], 7)
            self.assertEqual(meta["hashes"].pop("build/2026-12-16.pdf"), worker.pipeline._sha256(pdf))
            manifest.write_text(json.dumps(meta), encoding="utf8")
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params), "1,2,3,4,5,7")
            pdf.unlink()
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params), "1,2,3,4,5,7")
            (work / "notes.tex").unlink()
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params), "1,2,3,4,5")
            self.assertIsNone(worker.pipeline.reuse_skip(work, media, dict(params,backend="local")))
            (work / "asr.json").write_text('{"invalid":true}', encoding="utf8")
            self.assertIsNone(worker.pipeline.reuse_skip(work, media, params))

    def test_manifest_resumes_from_completed_stage(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            media = work / "v.mp4"; media.write_bytes(b"x")
            params = {"mode": "notes", "backend": "api"}
            for name in ("boards.json", "asr.json", "ocr.json", "pictures.json"):
                (work / name).write_text("{}", encoding="utf-8")
            worker.pipeline.record_stage(work, media, params, 4)
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params),
                             "1,2,3,4")
            # backend 改变，manifest 失效且没有 notes.tex → 从头跑
            self.assertIsNone(worker.pipeline.reuse_skip(
                work, media, {"mode": "notes", "backend": "local"}))
            # 上游产物被改动 → 哈希不匹配，不能按旧阶段复用
            (work / "fuse.json").write_text("{}", encoding="utf-8")
            worker.pipeline.record_stage(work, media, params, 5)
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params),
                             "1,2,3,4,5")
            (work / "fuse.json").write_text('{"changed":1}', encoding="utf-8")
            self.assertIsNone(worker.pipeline.reuse_skip(work, media, params))

    def test_two_pass_ocr_crash_in_asr_does_not_skip_asr(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            media = work / "v.mp4"; media.write_bytes(b"x")
            params = {"mode": "notes", "backend": "api"}
            (work / "boards.json").write_text('{"boards":[]}', encoding="utf-8")
            # 两轮模式下先进入 3/7 首轮，再进入 2/7 ASR：此时 asr.json 尚未产出
            done1 = worker.pipeline.completed_before_stage(3, "板级 OCR · 首轮（给 ASR 当上下文）", work)
            self.assertEqual(done1, 1)
            worker.pipeline.record_stage(work, media, params, done1)
            done2 = worker.pipeline.completed_before_stage(2, "ASR 转写（Qwen3-ASR，板书上下文）", work)
            self.assertEqual(done2, 1)
            worker.pipeline.record_stage(work, media, params, done2)
            # ASR 失败后 retry：只能跳过 1，绝不能跳过 2（ASR）
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params), "1")
            # ASR 跑完后进入 3/7 终稿：才推进到 2
            (work / "asr.json").write_text('{"segments":[]}', encoding="utf-8")
            worker.pipeline.record_stage(work, media, params, 2)
            self.assertNotIn("2", worker.pipeline.reuse_skip(work, media, params) or "")
            (work / "asr.json").write_text('{"segments":[{"text":"课堂"}]}', encoding="utf-8")
            done3 = worker.pipeline.completed_before_stage(3, "板级 OCR · 终稿（讲话上下文）", work)
            self.assertEqual(done3, 2)
            worker.pipeline.record_stage(work, media, params, done3)
            self.assertEqual(worker.pipeline.reuse_skip(work, media, params), "1,2")


class WorkerOnceTest(unittest.TestCase):
    def test_capture_heartbeat(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "queue.db"
            with closing(store.connect(db)) as conn:
                jid, _ = store.create_job(conn, "alice", "/tmp/v.mp4", {"mode": "notes"})
                job = store.claim_next(conn, "test-worker")
                ex = worker.Execution(conn, job, "test-worker", db)
                ex.capture_log = Path(td) / "capture.log"
                ex.on_stage(1, "整板采集")
                def report(points, label, age=0):
                    data = json.dumps([time.time() - age, points, label])
                    ex.capture_log.write_text("BOARD_PROGRESS " + data + "\n")
                report(30, "旧任务", 60)
                self.assertEqual(ex.capture_update(), {})
                report(8.5, "扫描视频 · 已处理 50/100 帧")
                with mock.patch.object(store, "LEASE_HEARTBEAT", 0.02):
                    thread = ex.start_heartbeat()
                    try:
                        for _ in range(100):
                            row = store.get_job(conn, "alice", jid)
                            if "50/100" in row["pipeline_step"]:
                                break
                            time.sleep(0.02)
                        self.assertAlmostEqual(row["progress"], 0.085)
                        self.assertIn("50/100", row["pipeline_step"])
                        report(8, "回退")
                        self.assertAlmostEqual(ex.capture_update()["progress"], 0.085)
                        ex.on_stage(3, "板级 OCR · 首轮")
                        self.assertEqual(ex.capture_update(), {})
                        ex.on_stage(2, "ASR 转写（Qwen3-ASR，板书上下文）")
                        asr = Path(td) / "asr.log"
                        asr.write_text("  转写 8/16 块\n", encoding="utf8")
                        row = ex.capture_update()
                        self.assertIn("8/16", row["pipeline_step"])
                        self.assertGreater(row["progress"], .38)
                        asr.write_text("  转写 16/16 块\n", encoding="utf8")
                        self.assertIn("对齐", ex.capture_update()["pipeline_step"])
                    finally:
                        ex.stop_heartbeat(thread)

    def test_worker_executes_one_notes_job(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            conn = store.connect(db)
            up = store.register_upload(conn, "alice", "v.mp4", "/tmp/v.mp4", 10)
            jid, _ = store.create_job(conn, "alice", "/tmp/v.mp4",
                                      {"mode": "notes", "backend": "local"},
                                      upload_id=up)
            conn.close()

            def fake_run(media, work, backend, cancel, on_log, on_stage, skip=None):
                work.mkdir(parents=True, exist_ok=True)
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(b"%PDF-1.4 fake")
                on_stage(7, "TeX to PDF")
                self.assertIn("skip", locals())
                return pdf

            with mock.patch.object(worker.cfgmod, "outputs_dir",
                                   return_value=Path(td) / "outputs"), \
                    mock.patch.object(worker.pipeline, "run_notes", fake_run):
                rc = worker.main(["--db", str(db), "--once", "--worker-id", "test-worker"])
            self.assertEqual(rc, 0)
            conn = store.connect(db)
            try:
                row = store.get_job(conn, "alice", jid)
                self.assertEqual(row["status"], "succeeded")
                stages = store.stages_of(conn, jid, 1)
                self.assertTrue(any(s["stage_key"].startswith("7/7") for s in stages))
            finally:
                conn.close()


class QueueServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_auth, cls.old_env = server.auth.DB, dict(os.environ)
        server.auth.DB = Path(cls.td.name) / "auth.sqlite3"
        auth.register("queueuser", "QueuePass123!")
        auth.register("otheruser", "OtherPass123!")
        cls.cookie = "vidsum_session=" + auth.login("queueuser", "QueuePass123!")
        cls.other_cookie = "vidsum_session=" + auth.login("otheruser", "OtherPass123!")
        cls.db = Path(cls.td.name) / "queue.sqlite3"
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(cls.db)
        server.MGR = jobsmod.JobManager({"outputs_dir": cls.td.name})
        cls.media = Path(cls.td.name) / "v.mp4"
        cls.media.write_bytes(b"not-a-real-video")
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        server.auth.DB = cls.old_auth
        os.environ.clear(); os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _raw(self, path, body, headers, cookie=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        h = {"Cookie": cookie or self.cookie, **headers}
        if os.environ.get("LECTURE_HOSTED_SERVICE") == "1" and path.startswith("/api/model/"):
            from app import gateway_security
            h["X-L2T-Session"] = gateway_security._sign({"kind": "access", "sid": "queue-test", "exp": time.time()+60})
        c.request("POST", path, body=body, headers=h)
        r = c.getresponse(); data = r.read(); c.close()
        return r.status, json.loads(data) if data else {}

    def _req(self, method, path, body=None, cookie=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Cookie": cookie or self.cookie}
        if os.environ.get("LECTURE_HOSTED_SERVICE") == "1" and path.startswith("/api/model/"):
            from app import gateway_security
            headers["X-L2T-Session"] = gateway_security._sign({"kind": "access", "sid": "queue-test", "exp": time.time()+60})
        if body is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(body).encode()
        c.request(method, path, body=body, headers=headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data) if data else {}

    def test_ignore_review_only_after_terminal_and_matching_report(self):
        import hashlib
        work = Path(self.td.name) / "review-retry"
        work.mkdir()
        original = b"% original"
        tex = work / "notes.tex"
        tex.write_bytes(original)
        (work / "content_review.json").write_text(json.dumps({
            "notes": {"sha256": hashlib.sha256(original).hexdigest()},
            "status": "errors", "confirmed_errors": [{"tex_line": 1}],
            "generated_at": "2020-01-01T00:00:00+08:00",
        }), encoding="utf8")
        with closing(store.connect(self.db)) as conn:
            jid, _ = store.create_job(conn, "queueuser", str(self.media),
                                      {"mode": "notes", "work_dir": str(work)})
            route = f"/api/jobs/{jid}/"
            conn.execute("UPDATE jobs SET status='running' WHERE id=?", (jid,))
            conn.commit()
            for action in ("ignore-review", "edit-tex"):
                st, out = self._req("POST", route + action, {})
                self.assertEqual(st, 409, out)
                self.assertIn("复查", out["error"])
            conn.execute("UPDATE jobs SET status='interrupted' WHERE id=?", (jid,))
            conn.commit()
            tex.write_bytes(b"% changed")
            self.assertEqual(self._req("POST", route + "ignore-review", {})[0], 409)
            tex.write_bytes(original)
            st, out = self._req("POST", route + "ignore-review", {})
            self.assertEqual(st, 200, out)
            self.assertEqual(out["attempt"], 2)
            self.assertEqual(self._req("POST", route + "ignore-review", {})[0], 409)
            job = store.get_job(conn, "queueuser", jid)
            self.assertTrue(json.loads(job["params_json"])["ignore_review_block"])
            self.assertEqual(job["attempt"], 2)

    def test_submit_list_detail_and_cancel(self):
        st, out = self._req("POST", "/api/jobs", {
            "path": str(self.media), "mode": "notes", "backend": "local"})
        self.assertEqual(st, 202, out)
        jid = out["job"]["id"]
        self.assertEqual(out["job"]["status"], "queued")
        st, out = self._req("GET", "/api/jobs")
        self.assertTrue(any(j["id"] == jid for j in out["jobs"]))
        st, out = self._req("GET", f"/api/jobs/{jid}")
        self.assertEqual(st, 200)
        self.assertEqual(out["id"], jid)
        st, out = self._req("POST", f"/api/jobs/{jid}/meta",
                            {"title": "新标题", "category": "测试分类"})
        self.assertEqual(st, 200)
        self.assertEqual(out["job"]["title"], "新标题")
        self.assertEqual(out["job"]["category"], "测试分类")
        st, out = self._req("GET", f"/api/jobs/{jid}/events?after=0&limit=10")
        self.assertEqual(st, 200)
        self.assertIn("events", out)
        st, out = self._req("POST", f"/api/jobs/{jid}/cancel")
        self.assertEqual(st, 200)
        self.assertTrue(out["ok"])

    def test_hosted_reader_rejects_generation_and_video_upload(self):
        status = {"notes_pipeline": True, "llm_base_url": "https://model.example",
                  "key_masked": "masked"}
        with mock.patch.dict(os.environ, {"LECTURE_HOSTED_SERVICE": "1"}):
            for path in ("/api/jobs", "/api/upload/chunk"):
                with self.subTest(path=path):
                    code, out = self._req("POST", path, {})
                    self.assertEqual(code, 403, out)
                    self.assertIn("本机客户端", out["error"])
            with mock.patch.object(server, "api_system", return_value=status):
                code, out = self._req("GET", "/api/system")
            self.assertEqual(code, 200, out)
            self.assertTrue(out["hosted_service"])
            self.assertFalse(out["notes_pipeline"])
            self.assertNotIn("llm_base_url", out)
            self.assertNotIn("key_masked", out)
            catalog = {"online": True, "courses": {"physics": {"clean_name": "信物"}},
                       "error": "private origin"}
            with mock.patch.object(cloud_sync, "fetch_catalog", return_value=catalog):
                code, out = self._req("GET", "/api/cloud/catalog")
            self.assertEqual(code, 200, out)
            self.assertEqual(out["courses"], catalog["courses"])
            self.assertNotIn("error", out)

    def test_model_gateway_fixed_upstream_and_quota(self):
        import io
        from app.routes import model_gateway
        endpoint = "https://private.example/v1"
        env = {"LECTURE_HOSTED_SERVICE": "1", "L2T_MODEL_BASE_URL": endpoint,
               "L2T_MODEL_KEY": "test-only-secret", "L2T_TEXT_MODEL": "allowed",
               "L2T_VISION_MODEL": "vision", "L2T_MODEL_DAILY_REQUESTS": "3"}
        path = "/api/model/v1/chat/completions"
        body = {"model": "client-selected", "messages": [{"role": "user", "content": "hello"}]}
        with (mock.patch.dict(os.environ, env),
              mock.patch.object(model_gateway.config, "db_dir", return_value=Path(self.td.name)),
              mock.patch.object(model_gateway, "upstream_open") as upstream):
            upstream.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"ok"}}]}')
            code, out = self._req("POST", path, body)
            self.assertEqual(code, 200, out)
            request = upstream.call_args.args[0]
            self.assertEqual(request.full_url, endpoint + "/chat/completions")
            self.assertEqual(json.loads(request.data)["model"], "allowed")
            self.assertNotIn("test-only-secret", str(out))
            upstream.side_effect = OSError(endpoint + " test-only-secret")
            body["messages"][0]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]
            code, out = self._req("POST", path, body)
            self.assertEqual(code, 502)
            self.assertEqual(json.loads(upstream.call_args.args[0].data)["model"], "vision")
            self.assertNotIn("private.example", str(out))
            self.assertNotIn("test-only-secret", str(out))
            self.assertEqual(self._req("POST", path, body)[0], 429)
            self.assertEqual(upstream.call_count, 2)

    def test_project_relative_job_is_persisted_and_serves_media(self):
        with tempfile.TemporaryDirectory() as td:
            project = Path(td).resolve()
            relative = "data/世界电影史/1/1.ts"
            media = project / relative
            media.parent.mkdir(parents=True)
            media.write_bytes(b"video fixture")
            with mock.patch.object(server.cfgmod, "PROJECT_ROOT", project), \
                    mock.patch.dict(os.environ, {"LECTURE_VAULT_DIR": "data"}):
                status, listing = self._req("GET", f"/api/browse?path={quote(relative)}")
                self.assertEqual(status, 200, listing)
                self.assertEqual(listing["files"][0]["path"], relative)
                # Relative paths work for new submissions and old absolute paths
                # are normalized on submission.
                for reference in (relative, str(media)):
                    status, result = self._req("POST", "/api/jobs", {
                        "path": reference, "mode": "notes"})
                    self.assertEqual(status, 202, result)
                    jid = result["job"]["id"]
                    conn = store.connect(self.db)
                    try:
                        row = store.get_job(conn, "queueuser", jid)
                    finally:
                        conn.close()
                    self.assertEqual(row["media_path"], relative)
                    self.assertEqual(store.params_of(row)["work_dir"], "data/世界电影史/1")
                    self.assertEqual(result["job"]["work_dir"], "data/世界电影史/1")

                    media_conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
                    try:
                        media_conn.request("GET", f"/api/jobs/{jid}/media",
                                           headers={"Cookie": self.cookie})
                        response = media_conn.getresponse()
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.read(), b"video fixture")
                    finally:
                        media_conn.close()

    def test_other_user_cannot_see_or_open_job(self):
        st, out = self._req("POST", "/api/jobs", {
            "path": str(self.media), "mode": "notes", "backend": "local"})
        self.assertEqual(st, 202)
        jid = out["job"]["id"]
        st, out = self._req("GET", "/api/jobs", cookie=self.other_cookie)
        self.assertFalse(any(j["id"] == jid for j in out["jobs"]))
        st, _ = self._req("GET", f"/api/jobs/{jid}", cookie=self.other_cookie)
        self.assertEqual(st, 404)

    def test_resumable_chunk_upload_and_offset_conflict(self):
        with tempfile.TemporaryDirectory() as td:
            up = Path(td) / "uploads"
            with mock.patch.object(server.cfgmod, "uploads_dir", return_value=up), \
                    mock.patch.object(server.cfgmod, "upload_max_bytes", return_value=100):
                h = {"Content-Type": "application/octet-stream",
                     "X-Upload-Id": "chunk-test-0001", "X-Upload-Name": "v.mp4",
                     "X-Upload-Offset": "0", "X-Upload-Total": "10"}
                st, out = self._raw("/api/upload/chunk", b"12345", h)
                self.assertEqual(st, 200, out)
                self.assertFalse(out["complete"])
                self.assertEqual(out["offset"], 5)
                bad = dict(h, **{"X-Upload-Offset": "0"})
                st, out = self._raw("/api/upload/chunk", b"xxxxx", bad)
                self.assertEqual(st, 409)
                self.assertEqual(out["offset"], 5)
                h2 = dict(h, **{"X-Upload-Offset": "5"})
                st, out = self._raw("/api/upload/chunk", b"67890", h2)
                self.assertEqual(st, 200, out)
                self.assertTrue(out["complete"])
                self.assertEqual(Path(out["path"]).read_bytes(), b"1234567890")

    def test_legacy_summary_request_creates_audio_notes_job(self):
        st, out = self._req("POST", "/api/jobs", {
            "path": str(self.media), "mode": "summary", "backend": "api"})
        self.assertEqual(st, 202, out)
        jid = out["job"]["id"]
        st, out = self._req("GET", f"/api/jobs/{jid}")
        self.assertEqual(st, 200)
        self.assertIn("notes.pdf", out["files"])
        self.assertIn("notes.tex", out["files"])
        self.assertIn("transcript.txt", out["files"])
        self.assertNotIn("summary.md", out["files"])
        self.assertEqual(out["params"]["mode"], "notes")
        self.assertEqual(out["params"]["input_source"], "audio")
        self.assertFalse(out["params"]["summarize"])
        live = {"pct": 50, "speed": 1.2, "remain": 3, "text": "课堂原话"}
        conn = store.connect(self.db)
        try:
            store.append_event(conn, jid, 1, "live", live)
            conn.commit()
        finally:
            conn.close()
        st, out = self._req("GET", f"/api/jobs/{jid}")
        self.assertEqual(st, 200)
        event = next(e for e in out["events"] if e["type"] == "live")
        self.assertEqual({key: event[key] for key in live}, live)


class StageResumeTest(unittest.TestCase):
    def test_notes_summary_reuses_asr_and_exposes_both_results(self):
        with tempfile.TemporaryDirectory() as td, closing(store.connect(Path(td) / "q.sqlite3")) as conn:
            db = Path(td) / "q.sqlite3"
            jid, _ = store.create_job(conn, "alice", "/tmp/v.mp4", {
                "mode": "notes", "backend": "api", "summarize": True,
                "style": "course", "extra_request": "重点整理公式",
            })
            outputs = Path(td) / "outputs"
            work = outputs / jid / "work"
            pdf = work / "build" / "notes.pdf"
            pdf.parent.mkdir(parents=True)
            (work / "asr.json").write_text(json.dumps({"duration": 3, "segments": [
                {"start": 0, "end": 3, "text": "课堂原话"}
            ]}), encoding="utf-8")

            def finish_pipeline(*args, **kwargs):
                pdf.write_bytes(b"%PDF")
                return pdf

            with mock.patch.object(worker.cfgmod, "outputs_dir", return_value=outputs), \
                    mock.patch.object(worker.cfgmod, "llm_settings", return_value={}), \
                    mock.patch.object(worker.pipeline, "run_notes", side_effect=finish_pipeline), \
                    mock.patch.object(worker.transcribe, "extract_audio") as extract, \
                    mock.patch.object(worker.summarize, "summarize_transcript",
                                      return_value=("课堂总结", [])) as summarize:
                worker.main(["--db", str(db), "--once"])
                row = store.get_job(conn, "alice", jid)
                self.assertEqual(row["status"], "succeeded")
                files = server._queue_view(row, full=True)["files"]
                self.assertTrue(files["notes.pdf"])
                self.assertTrue(files["summary.md"])
                self.assertTrue(files["transcript.txt"])
                result = server._queue_result(row, "summary.md")
                self.assertEqual(result.read_text(encoding="utf-8"), "课堂总结")
                self.assertIsNone(server._queue_result(row, "../config.json"))
            extract.assert_not_called()
            self.assertEqual(summarize.call_args.args[0][0]["text"], "课堂原话")
            self.assertEqual(summarize.call_args.kwargs["extra_request"], "重点整理公式")

    def test_failure_at_five_resumes_from_refine(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            conn = store.connect(db)
            jid, _ = store.create_job(conn, "alice", "/tmp/v.mp4",
                                      {"mode": "notes", "backend": "local"})
            conn.close()
            skips = []

            def fake_run(media, work, backend, cancel, on_log, on_stage, skip=None):
                skips.append(skip)
                if len(skips) == 1:
                    for n, label in ((1, "采集"), (2, "ASR"), (3, "OCR"),
                                     (4, "提图"), (5, "互证")):
                        on_stage(n, label)
                        if n <= 4:
                            artifact = worker.pipeline._STAGE_ARTIFACTS[n][0]
                            (work / artifact).write_text("{}", encoding="utf-8")
                    raise RuntimeError("fail at refine")
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(b"%PDF")
                return pdf

            with mock.patch.object(worker.cfgmod, "outputs_dir",
                                   return_value=Path(td) / "outputs"), \
                    mock.patch.object(worker.pipeline, "run_notes", fake_run):
                self.assertEqual(worker.main(["--db", str(db), "--once"], ), 0)
                conn = store.connect(db)
                try:
                    self.assertEqual(store.get_job(conn, "alice", jid)["status"], "failed")
                    self.assertEqual(store.retry(conn, "alice", jid), 2)
                finally:
                    conn.close()
                self.assertEqual(worker.main(["--db", str(db), "--once"]), 0)
            self.assertEqual(skips, [None, "1,2,3,4"])
            conn = store.connect(db)
            try:
                self.assertEqual(store.get_job(conn, "alice", jid)["status"], "succeeded")
            finally:
                conn.close()

    def test_queued_legacy_voice_job_runs_zero_board_pipeline_in_own_directory(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            lecture = Path(td) / "lecture"
            lecture.mkdir()
            media = lecture / "1.mp4"
            media.write_bytes(b"fake")
            (lecture / "boards.json").write_text('{"boards": [{}]}', encoding="utf-8")
            conn = store.connect(db)
            try:
                jid, _ = store.create_job(conn, "alice", str(media), {
                    "mode": "summary", "work_dir": str(lecture), "summarize": True,
                })
                outputs = Path(td) / "outputs"

                def finish_pipeline(_media, work, _backend, _cancel, _log, _stage, *, skip, audio_only):
                    self.assertTrue(audio_only)
                    self.assertEqual(work, lecture / "audio-only")
                    (work / "asr.json").write_text(json.dumps({"segments": [
                        {"start": 0, "end": 12, "text": "今天讲线性空间。"},
                    ]}), encoding="utf-8")
                    pdf = work / "build" / "notes.pdf"
                    pdf.parent.mkdir()
                    pdf.write_bytes(b"%PDF")
                    return pdf

                with mock.patch.object(worker.cfgmod, "outputs_dir", return_value=outputs), \
                        mock.patch.object(worker.pipeline, "run_notes", side_effect=finish_pipeline), \
                        mock.patch.object(worker, "_exec_summary") as legacy:
                    self.assertEqual(worker.main(["--db", str(db), "--once"]), 0)
                legacy.assert_not_called()
                row = store.get_job(conn, "alice", jid)
                self.assertEqual(row["status"], "succeeded", row["error"])
                self.assertEqual(store.params_of(row)["input_source"], "audio")
                self.assertIn("今天讲线性空间。", (lecture / "audio-only" / "transcript.txt").read_text("utf-8"))
                self.assertEqual((lecture / "boards.json").read_text("utf-8"), '{"boards": [{}]}')
            finally:
                conn.close()


class CompileRetryTest(unittest.TestCase):
    def test_existing_tex_skips_to_compile(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            conn = store.connect(db)
            jid, _ = store.create_job(conn, "alice", "/tmp/v.mp4",
                                      {"mode": "notes", "backend": "local"})
            conn.close()
            work = Path(td) / "outputs" / jid / "work"
            work.mkdir(parents=True)
            (work / "notes.tex").write_text("x", encoding="utf-8")
            seen = {}

            def fake_run(media, work, backend, cancel, on_log, on_stage, skip=None):
                seen["skip"] = skip
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(b"%PDF")
                return pdf

            with mock.patch.object(worker.cfgmod, "outputs_dir",
                                   return_value=Path(td) / "outputs"), \
                    mock.patch.object(worker.pipeline, "run_notes", fake_run):
                self.assertEqual(worker.main(["--db", str(db), "--once"]), 0)
            self.assertEqual(seen["skip"], "1,2,3,4,5,7")


class PipelineOverlapTest(unittest.TestCase):
    def test_gpu_slot_released_on_cloud_stage_allows_second_lecture_overlap(self):
        """第 1 讲进入 ⑤ 云端阶段后释放 GPU 槽，第 2 讲在它结束前即可并发启动 GPU 阶段。"""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            conn = store.connect(db)
            j1, _ = store.create_job(conn, "alice", "/tmp/v1.mp4",
                                     {"mode": "notes", "backend": "api", "title": "lec1"})
            j2, _ = store.create_job(conn, "alice", "/tmp/v2.mp4",
                                     {"mode": "notes", "backend": "api", "title": "lec2"})
            job1 = store.claim_next(conn, "w1")
            job2 = store.claim_next(conn, "w1")
            conn.close()
            # 同一时刻入队时会按随机 ID 排序。场景要求 v1 先运行。
            self.assertEqual({job1["id"], job2["id"]}, {j1, j2})
            if job1["id"] != j1:
                job1, job2 = job2, job1

            gate = worker.GpuSlotGate()
            j1_cloud_entered = threading.Event()
            j2_gpu_started = threading.Event()
            overlap_observed = {"ok": False}

            def fake_run(media, work, backend, cancel, on_log, on_stage, skip=None, job_name=None):
                on_stage(1, "整板采集")
                if "v1.mp4" in str(media):
                    on_stage(5, "OCR × ASR 互证 + 嵌图")
                    j1_cloud_entered.set()
                    # 等待第 2 讲在自己还在云端阶段时启动 GPU 阶段
                    if j2_gpu_started.wait(timeout=3.0):
                        overlap_observed["ok"] = True
                else:
                    j2_gpu_started.set()
                    on_stage(5, "OCR × ASR 互证 + 嵌图")
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(b"%PDF")
                return pdf

            def run_job(job):
                jc = store.connect(db)
                try:
                    return worker.execute(jc, job, "w1", db, gpu_gate=gate)
                finally:
                    jc.close()

            with mock.patch.object(worker.cfgmod, "outputs_dir",
                                   return_value=Path(td) / "outputs"), \
                    mock.patch.object(worker.pipeline, "run_notes", fake_run):
                t1 = threading.Thread(target=run_job, args=(job1,))
                t1.start()
                self.assertTrue(j1_cloud_entered.wait(timeout=3.0))
                self.assertTrue(gate.is_free)
                t2 = threading.Thread(target=run_job, args=(job2,))
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)

            self.assertTrue(overlap_observed["ok"])
            self.assertTrue(gate.is_free)

    def test_skip_needs_gpu_logic(self):
        self.assertTrue(worker._skip_needs_gpu("", False, "api"))
        self.assertFalse(worker._skip_needs_gpu("1,2,3,4,5,6,7,9", False, "api"))
        self.assertFalse(worker._skip_needs_gpu("2", True, "api"))
        self.assertTrue(worker._skip_needs_gpu("1,2,3,4", False, "local"))

    def test_manifest_tolerates_06b_patched_notes_tex(self):
        """⑥b 局部纠错修改 notes.tex 后，reuse_skip 仍应返回 1,2,3,4,5,7 而非整条重跑。"""
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            work.mkdir()
            video = Path(td) / "v.mp4"
            video.write_bytes(b"video")
            params = {"mode": "notes", "backend": "api"}
            for name, content in (
                ("boards.json", '{"boards":[{"id":1}]}'),
                ("asr.json", '{"segments":[{"text":"课堂"}]}'),
                ("ocr.json", '{}'),
                ("pictures.json", '[]'),
                ("fuse.json", '{}'),
                ("notes.tex", "v1 tex"),
            ):
                (work / name).write_text(content, encoding="utf-8")
            worker.pipeline.record_stage(work, video, params, 6)
            # 模拟 ⑥b 局部纠错按区提交补丁后更新了 notes.tex 并留下 content_review.json
            (work / "notes.tex").write_text("v2 patched tex", encoding="utf-8")
            (work / "content_review.json").write_text(
                json.dumps({"state": "errors_after_patch", "errors": 2}), encoding="utf-8"
            )
            self.assertEqual(worker.pipeline.reuse_skip(work, video, params), "1,2,3,4,5,7")

    def test_three_round_pause_and_manual_publish(self):
        from contextlib import closing
        with tempfile.TemporaryDirectory() as td, closing(store.connect(Path(td) / "q.sqlite3")) as conn:
            db = Path(td) / "q.sqlite3"
            store.create_job(conn, "alice", "/tmp/v.mp4", {"mode": "notes", "backend": "api"})
            job = store.claim_next(conn, "w1")

            def simulate(media, work, *args, **options):
                tex = work / "notes.tex"
                tex.write_text("test", encoding="utf-8")
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                if options.get("unblocked_review"):
                    pdf.write_bytes(b"%PDF annotated")
                    return pdf
                pdf.write_bytes(b"%PDF old")
                (work / "content_review.json").write_text(json.dumps({
                    "status": "errors", "notes": {"sha256": worker.pipeline._short_sha(tex)},
                    "confirmed_errors": [{"id": 1}], "repair_rounds": [{}, {}, {}],
                }), encoding="utf-8")
                raise worker.pipeline.PipelineError("内容校验未通过")

            with (mock.patch.object(worker.cfgmod, "outputs_dir", return_value=Path(td) / "outputs"),
                  mock.patch.object(worker.pipeline, "run_notes", side_effect=simulate) as run,
                  mock.patch.object(worker, "_maybe_auto_publish_cloud") as publish):
                status, err = worker.execute(conn, job, "w1", db)
                self.assertEqual(status, "interrupted", err)
                run.assert_called_once()
                publish.assert_not_called()
                job = dict(job)
                job["params_json"] = json.dumps({"mode": "notes", "backend": "api", "ignore_review_block": True})
                status, err = worker.execute(conn, job, "w1", db)
                self.assertEqual(status, "succeeded", err)
                publish.assert_called_once()
                self.assertTrue(run.call_args.kwargs["unblocked_review"])

    def test_review_block_auto_retries_06b_only(self):
        """⑥b 校验拦截时，worker 应自动以 skip=1,2,3,4,5,7 续跑 ⑥b+⑦ 直到通过。"""
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "q.sqlite3"
            conn = store.connect(db)
            _, _ = store.create_job(conn, "alice", "/tmp/v.mp4",
                                    {"mode": "notes", "backend": "api"})
            job = store.claim_next(conn, "w1")
            conn.close()

            calls = []

            def fake_run(media, work, backend, cancel, on_log, on_stage, skip=None, job_name=None):
                calls.append(skip)
                tex = work / "notes.tex"
                tex.write_text("tex round " + str(len(calls)), encoding="utf-8")
                sha = worker.pipeline._sha256(tex)
                if len(calls) == 1:
                    (work / "content_review.json").write_text(
                        json.dumps({
                            "status": "errors",
                            "notes": {"sha256": sha},
                            "confirmed_errors": [{"id": 1}, {"id": 2}],
                        }),
                        encoding="utf-8",
                    )
                    raise worker.pipeline.PipelineError("内容校验未通过")
                (work / "content_review.json").write_text(
                    json.dumps({
                        "status": "pass",
                        "notes": {"sha256": sha},
                        "confirmed_errors": [],
                    }),
                    encoding="utf-8",
                )
                pdf = work / "build" / "notes.pdf"
                pdf.parent.mkdir(parents=True, exist_ok=True)
                pdf.write_bytes(b"%PDF")
                return pdf

            jc = store.connect(db)
            try:
                with mock.patch.object(worker.cfgmod, "outputs_dir",
                                       return_value=Path(td) / "outputs"), \
                        mock.patch.object(worker.pipeline, "run_notes", fake_run):
                    status, err = worker.execute(jc, job, "w1", db)
            finally:
                jc.close()

            self.assertEqual(status, "succeeded", err)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1], "1,2,3,4,5,7")


if __name__ == "__main__":
    unittest.main()

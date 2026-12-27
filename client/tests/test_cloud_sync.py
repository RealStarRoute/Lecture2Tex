# -*- coding: utf-8 -*-
"""client/app/cloud_sync.py 单元测试（课程两级唯一性匹配、人工绑定、Range 断点续传与离线兜底）。"""
from __future__ import annotations

import hashlib
import http.client
import io
import json
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import quote

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO / "client"), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cloud_hub import server as hub  # noqa: E402
from app import cloud_sync, pku_sync  # noqa: E402


class GatewayPdfRangeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source.pdf"
        self.pdf = b"%PDF-1.5\nexample lecture\n%%EOF\n"
        self.source.write_bytes(self.pdf)
        self.digest = hashlib.sha256(self.pdf).hexdigest()
        self.etag = f'"{self.digest}"'

    def serve(self, headers, method="GET"):
        from app.routes.cloud_routes import _serve_pdf_file
        response = io.BytesIO()
        response.headers = {}
        handler = Mock(command=method, headers=headers, wfile=response)
        handler.send_header.side_effect = response.headers.__setitem__
        _serve_pdf_file(handler, self.source)
        response.status = handler.send_response.call_args.args[0]
        response.seek(0)
        return response

    def test_resume_uses_only_tail_and_checks_whole_pdf(self):
        target = self.source.with_name("cached.pdf")
        target.with_suffix(".pdf.part").write_bytes(self.pdf[:7])
        target.with_suffix(".pdf.part.etag").write_text(self.digest, encoding="utf8")

        def gateway(req, **kwargs):
            response = self.serve({k.title(): v for k, v in req.header_items()})
            self.assertEqual(response.status, 206)
            self.assertEqual(response.headers["Content-Range"], f"bytes 7-{len(self.pdf)-1}/{len(self.pdf)}")
            self.assertEqual(response.headers["X-Content-SHA256"], self.digest)
            self.assertEqual(response.getvalue(), self.pdf[7:])
            return response

        with patch.object(cloud_sync, "_http_open", side_effect=gateway):
            cloud_sync._download_with_resume("https://example.invalid/pdf", target,
                                             target.with_suffix(".json"), token="",
                                             expected_sha256=self.digest, timeout=2)
        self.assertEqual(target.read_bytes(), self.pdf)
        self.assertFalse(target.with_suffix(".pdf.part").exists())

    def test_if_range_miss_restarts_and_cache_validation_takes_priority(self):
        response = self.serve({"Range": "bytes=7-", "If-Range": '"old"'})
        self.assertEqual(response.status, 200)
        self.assertEqual(response.read(), self.pdf)
        self.assertNotIn("Content-Range", response.headers)
        self.assertEqual(response.headers["ETag"], self.etag)
        response = self.serve({"Range": "bytes=7-", "If-None-Match": self.etag})
        self.assertEqual(response.status, 304)
        self.assertEqual(response.read(), b"")

    def test_bounds_suffix_head_and_unsatisfiable_ranges(self):
        for value, expected in [("bytes=2-6", self.pdf[2:7]), ("bytes=-4", self.pdf[-4:]),
                                ("bytes=9-999", self.pdf[9:])]:
            for method in ("GET", "HEAD"):
                response = self.serve({"Range": value}, method)
                self.assertEqual(response.status, 206)
                self.assertEqual(response.headers["Content-Length"], str(len(expected)))
                self.assertEqual(response.read(), expected if method == "GET" else b"")
        for value in ("bytes=999-", "bytes=5-3", "bytes=-0", "bytes=-", "bytes=1-2,5-6"):
            response = self.serve({"Range": value})
            self.assertEqual(response.status, 416)
            self.assertEqual(response.headers["Content-Range"], f"bytes */{len(self.pdf)}")
            self.assertEqual(response.read(), b"")


class CloudSyncClientTest(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["HUB_QUIET"] = "1"
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)
        self.hub_dir = self.root / "hub_data"
        self.cache_dir = self.root / "client_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.srv = hub.create_server(
            "127.0.0.1", 0, self.hub_dir,
            read_token="rtok", admin_token="atok", generated_token="generated-test-token",
        )
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()
        self.cfg_read = {
            "cloud_hub": {
                "enabled": True,
                "base_url": self.base,
                "read_token": "rtok",
                "admin_token": "",
                "timeout": 15,
            }
        }
        self.cfg_admin = {
            "cloud_hub": {
                "enabled": True,
                "base_url": self.base,
                "read_token": "rtok",
                "admin_token": "atok",
                "timeout": 15,
            }
        }
        cloud_sync._CATALOG_MEM.update({"url": "", "ts": 0.0, "etag": "", "data": None})

    def tearDown(self) -> None:
        try:
            self.srv.shutdown()
            self.srv.server_close()
        except Exception:
            pass
        self.td.cleanup()

    def test_pku_student_contribution_skips_existing_and_updates_booklet(self):
        import pymupdf
        import server as gateway

        def pdf(text):
            with pymupdf.open() as doc:
                doc.new_page().insert_text((72, 72), text)
                return doc.tobytes()

        with ThreadingHTTPServer(("127.0.0.1", 0), gateway.Handler) as public:
            thread = threading.Thread(target=public.serve_forever, daemon=True)
            thread.start()

            def submit(video_id, data, origin=None, digest=None, replace=None):
                headers = {
                           "Content-Type": "application/pdf", "X-Video-Id": video_id,
                           "X-Course-Name": quote("信息科学中的物理学（上）")}
                from app import gateway_security
                with patch.object(gateway_security.config, "db_dir", return_value=self.root / "security"):
                    headers["X-L2T-Session"] = gateway_security._sign({"kind": "access", "sid": "student-test", "exp": __import__("time").time()+60})
                if replace:
                    headers["X-Replace-SHA256"] = replace
                if origin:
                    headers["Origin"] = origin
                conn = http.client.HTTPConnection("127.0.0.1", public.server_port, timeout=10)
                try:
                    if digest:
                        import hashlib
                        headers.update({"X-PDF-SHA256": digest, "Content-Type": "application/x-tex",
                                        "X-Content-SHA256": hashlib.sha256(data).hexdigest()})
                    conn.request("PUT", "/api/cloud/contributions/_101_1" + ("/tex" if digest else ""), data, headers)
                    reply = conn.getresponse()
                    return reply.status, json.load(reply)
                finally:
                    conn.close()

            first = pdf("First recording")
            try:
                with patch.dict(os.environ, {"LECTURE_HOSTED_SERVICE": "1",
                                             "VIDSUM_PUBLIC_ORIGIN": "https://lectures.example.edu",
                                             "L2T_GENERATED_HUB_URL": self.base,
                                             "L2T_GENERATED_HUB_TOKEN": "generated-test-token"}), patch.object(
                        gateway.cfgmod, "db_dir", return_value=self.root / "security"), patch.object(
                        gateway.cfgmod, "runtime_dir", return_value=self.root / "runtime"):
                    self.assertEqual(submit("first", first, origin="https://unrelated.example")[0], 403)
                    self.assertEqual(submit("first", b"%PDF-invalid")[0], 400)
                    self.assertEqual(submit("first", first), (200, {"ok": True, "skipped_existing": False}))
                    import hashlib
                    digest = hashlib.sha256(first).hexdigest()
                    rows = {"_101_1": {"lectures": {"k": {"sha256": digest, "video_id": "first"}}}}
                    from app import cloud_study
                    with patch.object(cloud_sync, "fetch_catalog", return_value={"courses": rows}):
                        tex = rb"\begin{document}Theorem $x^2$% private"
                        self.assertEqual(submit("wrong", tex, digest=digest)[0], 409)
                        self.assertEqual(submit("first", tex, digest=digest),
                                         (200, {"ok": True, "skipped_existing": False}))
                        self.assertEqual(submit("first", b"other", digest=digest),
                                         (200, {"ok": True, "skipped_existing": True}))
                        self.assertTrue(cloud_study.enrich_catalog(rows)["_101_1"]["lectures"]["k"]["has_tex"])
                        conn = http.client.HTTPConnection("127.0.0.1", public.server_port, timeout=10)
                        conn.request("GET", "/api/cloud/tex/" + digest)
                        with conn.getresponse() as reply:
                            self.assertEqual(reply.read(), b"Theorem $x^2$")
                        conn.close()
                    self.assertEqual(submit("first", pdf("Replacement")),
                                     (200, {"ok": True, "skipped_existing": True,
                                            "identical": False, "candidate_saved": True}))
                    second = pdf("Second recording")
                    self.assertEqual(submit("second", second),
                                     (200, {"ok": True, "skipped_existing": False}))
                    old = hashlib.sha256(second).hexdigest()
                    with pymupdf.open() as doc:
                        page = doc.new_page()
                        page.insert_text((72, 72), ("[01:25] Calculus and linear algebra. Section two.\n" * 38))
                        fixed = doc.tobytes()
                    with patch.dict(os.environ, HUB_REPAIR_SHA256=old):
                        self.assertEqual(submit("second", pdf("Empty"), replace=old)[0], 422)
                        self.assertEqual(submit("second", fixed, replace=old),
                                     (200, {"ok": True, "skipped_existing": False}))
            finally:
                public.shutdown()
                thread.join()

        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir):
            catalog = cloud_sync.fetch_catalog(self.cfg_read, force=True)
            course = catalog["courses"]["_101_1"]
            self.assertEqual(course["lecture_count"], 2)
            self.assertEqual(course["page_count"], 2)
            self.assertEqual(course["booklet_version"], 3)
            self.assertIn(hashlib.sha256(fixed).hexdigest(), [r["sha256"] for r in course["lectures"].values()])
            first_saved = next(row for row in course["lectures"].values() if row["video_id"] == "first")
            self.assertEqual(first_saved["sha256"], hashlib.sha256(first).hexdigest())
            candidates = list(self.hub_dir.rglob("candidates/*/*.pdf"))
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0].with_suffix(".json").is_file(), True)

    def test_course_matching_priority_and_ambiguity(self):
        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir):
            courses = {
                "_101_1": {"pku_course_id": "_101_1", "clean_name": "数学分析 Ⅰ", "term": "26-27-1", "file": "course.v1.pdf", "sha256": "aaa", "version": 1},
                "_102_1": {"pku_course_id": "_102_1", "clean_name": "数学分析 (I)", "term": "26-27-2", "file": "course.v1.pdf", "sha256": "bbb", "version": 1},
                "_201_1": {"pku_course_id": "_201_1", "clean_name": "高等代数 Ⅰ", "term": "26-27-1", "file": "course.v1.pdf", "sha256": "ccc", "version": 1},
            }
            # 1. 精确 ID 匹配
            m1 = cloud_sync.match_course("_101_1", "数学分析 Ⅰ", courses)
            self.assertEqual(m1["match_type"], "exact_id")
            self.assertEqual(m1["remote_course_id"], "_101_1")

            # 2. 归一化课程名 + term 匹配
            m2 = cloud_sync.match_course("_999_1", "数学分析 Ⅰ", courses, term="26-27-2")
            self.assertEqual(m2["match_type"], "name_and_term")
            self.assertEqual(m2["remote_course_id"], "_102_1")

            # 3. 无 term 且同名唯一 -> 自动匹配
            m3 = cloud_sync.match_course("_888_1", "高等代数 (I)", courses)
            self.assertEqual(m3["match_type"], "unique_name")
            self.assertEqual(m3["remote_course_id"], "_201_1")

            # 4. 无 term 且同名多条 -> ambiguous（绝不盲猜）
            m4 = cloud_sync.match_course("_777_1", "数学分析 Ⅰ", courses)
            self.assertEqual(m4["match_status"], "ambiguous")
            self.assertEqual(len(m4["candidates"]), 2)

            # 5. 人工绑定后立刻唯一定位
            cloud_sync.save_binding("_777_1", "_102_1")
            m5 = cloud_sync.match_course("_777_1", "数学分析 Ⅰ", courses)
            self.assertEqual(m5["match_type"], "manual_binding")
            self.assertEqual(m5["remote_course_id"], "_102_1")

            # 6. 严格按老师/班匹配：不同老师的平行班绝不自动跨班匹配
            courses_with_teacher = {
                "_100724_1": {
                    "pku_course_id": "_100724_1",
                    "clean_name": "高等代数（I）",
                    "term": "2026-2027-1",
                    "teacher": "王立中",
                    "version": 1,
                    "file": "course.v1.pdf",
                }
            }
            mt_same = cloud_sync.match_course(
                "_999999_1", "高等代数（I）", courses_with_teacher,
                term="2026-2027-1", teacher="王立中",
            )
            self.assertEqual(mt_same["match_status"], "matched")
            self.assertEqual(mt_same["match_type"], "name_and_teacher")

            mt_diff = cloud_sync.match_course(
                "_100725_1", "高等代数（I）", courses_with_teacher,
                term="2026-2027-1", teacher="张老师",
            )
            self.assertEqual(mt_diff["match_status"], "ambiguous")
            self.assertEqual(mt_diff["reason"], "different_teacher")
            self.assertFalse(mt_diff["available"])
            self.assertEqual(mt_diff["candidates"][0]["teacher"], "王立中")

    def test_range_resume_incremental_update_and_offline_fallback(self):
        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir):
            # 生产端上传 v1
            pdf_v1 = b"%PDF-1.5\n" + (b"0123456789" * 1000) + b"\n%%EOF\n"
            sha_v1 = hashlib.sha256(pdf_v1).hexdigest()
            p1 = self.root / "v1.pdf"
            p1.write_bytes(pdf_v1)
            cloud_sync._put_pdf_file(
                f"{self.base}/api/v1/courses/_301_1/lectures/one", p1,
                admin_token="atok", extra_headers={"X-Video-Id":"v1", "X-Course-Name": "TestCourse"}, timeout=15,
            )

            # 模拟下载中断：预先写入前 2000 字节的 .pdf.part 与 .part.etag
            cdir = self.cache_dir / "courses" / "_301_1" / "lectures"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "one.pdf.part").write_bytes(pdf_v1[:2000])
            (cdir / "one.pdf.part.etag").write_text(sha_v1, encoding="utf-8")

            # 客户端续传并完成 SHA-256 校验与原子替换
            r1 = cloud_sync.pull_lecture_pdf(self.cfg_read, "_301_1", "one", force=True)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["sha256"], sha_v1)
            self.assertEqual(Path(r1["path"]).read_bytes(), pdf_v1)
            self.assertFalse((cdir / "one.pdf.part").exists())

            # 二次拉取命中本地缓存
            r2 = cloud_sync.pull_lecture_pdf(self.cfg_read, "_301_1", "one")
            self.assertTrue(r2["from_cache"])

            # 生产端发布 v2 -> 客户端感知更新并下载新版
            pdf_v2 = b"%PDF-1.5\n" + (b"ABCDEFGHIJ" * 1200) + b"\n%%EOF\n"
            sha_v2 = hashlib.sha256(pdf_v2).hexdigest()
            p2 = self.root / "v2.pdf"
            p2.write_bytes(pdf_v2)
            cloud_sync._put_pdf_file(
                f"{self.base}/api/v1/courses/_301_1/lectures/one", p2,
                admin_token="atok", extra_headers={"X-Video-Id":"v1", "X-Course-Name": "TestCourse"}, timeout=15,
            )
            cat = cloud_sync.fetch_catalog(self.cfg_read, force=True)
            m = cloud_sync.match_course("_301_1", "TestCourse", cat["courses"])
            self.assertTrue(m["update_available"])

            r3 = cloud_sync.pull_lecture_pdf(self.cfg_read, "_301_1", "one", force=True)
            self.assertEqual(r3["sha256"], sha_v2)
            self.assertEqual(Path(r3["path"]).read_bytes(), pdf_v2)

            # 断网兜底：关闭服务端后依然能读到已缓存的 v2
            self.srv.shutdown()
            self.srv.server_close()
            r_off = cloud_sync.pull_lecture_pdf(self.cfg_read, "_301_1", "one", force=True)
            self.assertTrue(r_off["from_cache"])
            self.assertTrue(r_off["stale_fallback"])
            self.assertFalse(r_off["ok"])
            self.assertEqual(Path(r_off["path"]).read_bytes(), pdf_v2)

    def test_token_priority_read_only_and_admin_only(self):
        # 普通读优先只读令牌；发布只用管理员令牌，且绝不降级为只读令牌
        s_both = cloud_sync.cloud_settings(self.cfg_admin)
        self.assertEqual(cloud_sync._auth_token(s_both), "rtok")
        self.assertEqual(cloud_sync._auth_token(s_both, require_admin=True), "atok")

        s_admin_only = cloud_sync.cloud_settings(
            {"cloud_hub": {"enabled": True, "base_url": self.base, "read_token": "", "admin_token": "atok"}}
        )
        # 仅管理员配置：兼容用管理员令牌读
        self.assertEqual(cloud_sync._auth_token(s_admin_only), "atok")
        self.assertEqual(cloud_sync._auth_token(s_admin_only, require_admin=True), "atok")

        s_read_only = cloud_sync.cloud_settings(self.cfg_read)
        self.assertEqual(cloud_sync._auth_token(s_read_only), "rtok")
        self.assertEqual(cloud_sync._auth_token(s_read_only, require_admin=True), "")
        with self.assertRaises(RuntimeError):
            cloud_sync._admin_auth_token(s_read_only)

    def test_read_token_used_for_catalog_and_pull(self):
        """双令牌配置下，读路径只发只读令牌也能正常拉取（管理员令牌不外泄到只读请求）。"""
        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir):
            pdf = b"%PDF-1.5\n" + (b"token-priority" * 300) + b"\n%%EOF\n"
            p = self.root / "prio.pdf"
            p.write_bytes(pdf)
            cloud_sync._put_pdf_file(
                f"{self.base}/api/v1/courses/_401_1/lectures/one", p,
                admin_token="atok", extra_headers={"X-Video-Id":"v1", "X-Course-Name": "Prio"}, timeout=15,
            )
            cfg_both = {
                "cloud_hub": {"enabled": True, "base_url": self.base,
                              "read_token": "rtok", "admin_token": "atok", "timeout": 15}
            }
            cat = cloud_sync.fetch_catalog(cfg_both, force=True)
            self.assertTrue(cat["online"])
            self.assertIn("_401_1", cat["courses"])
            r = cloud_sync.pull_lecture_pdf(cfg_both, "_401_1", "one", force=True)
            self.assertEqual(Path(r["path"]).read_bytes(), pdf)

    def test_generated_worker_publishes_missing_single_notes_and_course_booklet(self):
        import fitz

        cid = "_401_1"
        lectures = []
        for index in (1, 2):
            lid = str(index)
            folder = self.root / lid
            folder.mkdir()
            with fitz.open() as pdf:
                pdf.new_page().insert_text((40, 65), f"Lecture {index}")
                pdf.save(folder / "notes.pdf")
            cloud_sync._atomic_write_json(folder / "pku_meta.json", {"pku_course_id": cid, "video_id": lid})
            lectures.append({"id": lid, "title": f"第 {index} 讲", "has_pdf": True})
        cfg_service = {"cloud_hub": {"enabled": True, "base_url": self.base, "admin_token": "generated-test-token"}}
        with (patch.object(cloud_sync, "cache_root", return_value=self.cache_dir),
              patch.object(cloud_sync.vault, "list_lectures", return_value=lectures),
              patch.object(cloud_sync.vault, "resolve_lecture_dir", side_effect=lambda lid: self.root / lid),
              patch.object(pku_sync, "load_course_record", return_value={"pku_course_id": cid,
                           "videos": [{"video_id": "1"}, {"video_id": "2"}]})):
            for lid in ("1", "2"):
                result = cloud_sync.publish_course(cfg_service, pku_course_id=cid, clean_name="信物",
                            generated_lecture_dir=self.root / lid, service_publish=True)
                self.assertEqual(result["uploaded_lectures"], 1)
            result = cloud_sync.publish_course(cfg_service, pku_course_id=cid, clean_name="信物",
                        generated_lecture_dir=self.root / "2", service_publish=True)
            self.assertEqual((result["uploaded_lectures"], result["existing_lectures"]), (0, 1))
            self.assertEqual(result["course"]["booklet_version"], 2)
            with fitz.open(cloud_sync.pull_booklet(self.cfg_read, cid)) as booklet:
                self.assertEqual(len(booklet), 2)
                self.assertEqual([page.get_text().strip() for page in booklet], ["Lecture 1", "Lecture 2"])

    def test_publish_and_pull_two_lectures(self):
        # 只替代本地课程发现和排版，上传、下载与服务端存储均走真实 HTTP。
        lectures = []
        for key in ("1", "2", "unbound", "wrong-course", "old-video"):
            folder = self.root / key
            folder.mkdir()
            (folder / "notes.pdf").write_bytes(b"%PDF-1.5\n" + key.encode() * 300000 + b"\n%%EOF\n")
            lectures.append(dict(id=key, title="第" + key + "讲", has_pdf=True))
        def bind(cid):
            for key in ("1", "2", "wrong-course", "old-video"):
                cloud_sync._atomic_write_json(self.root / key / "pku_meta.json", {
                    "pku_course_id": "other" if key == "wrong-course" else cid,
                    "video_id": "1" if key == "wrong-course" else key,
                })
        bind("course")
        with (
            patch.object(cloud_sync, "cache_root", return_value=self.cache_dir),
            patch.object(cloud_sync.vault, "list_lectures", return_value=lectures),
            patch.object(cloud_sync.vault, "resolve_lecture_dir", side_effect=lambda key: self.root / key),
            patch.object(pku_sync, "load_course_record", side_effect=lambda cid: {
                "pku_course_id": cid, "videos": [{"video_id": "1"}, {"video_id": "2"}]}),
            patch("app.pdf_tools.build_course_booklet", side_effect=AssertionError("禁止云端合订")) as build,
        ):
            def publish(cid, include=True):
                return cloud_sync.publish_course(self.cfg_admin, pku_course_id=cid,
                    clean_name="数学分析", teacher="王老师", include_lectures=include)

            with self.assertRaisesRegex(RuntimeError, "没有已绑定"):
                publish("another")
            build.assert_not_called()
            published = publish("course")
            self.assertEqual(published["uploaded_lectures"], 2)
            self.assertEqual(published["skipped_lectures"], 3)
            build.assert_not_called()
            self.assertFalse(published["course"]["file"])
            self.assertEqual(published["course"]["teacher"], "王老师")
            self.assertEqual(published["course"]["lecture_count"], 2)
            self.assertFalse(list(self.hub_dir.glob("courses/*/course*.pdf")))
            result = cloud_sync.pull_course_pdf(self.cfg_read, "course", include_lectures=True)
            self.assertEqual(result["lecture_errors"], [])
            self.assertEqual(result["synced_lectures"], 2)
            path = self.cache_dir / "courses" / "course" / "course.pdf"
            self.assertFalse(path.exists())
            for key in ("1", "2"):
                self.assertEqual((path.parent / "lectures" / (key + ".pdf")).read_bytes(),
                                 (self.root / key / "notes.pdf").read_bytes())
            self.assertEqual(publish("course")["uploaded_lectures"], 0)
            second = self.root / "2" / "notes.pdf"
            second.write_bytes(second.read_bytes().replace(b"222", b"333"))
            automatic = cloud_sync.publish_course(self.cfg_admin, pku_course_id="course",
                clean_name="数学分析", generated_lecture_dir=second.parent)
            self.assertEqual((automatic["uploaded_lectures"], automatic["existing_lectures"],
                              automatic["total_lectures"]), (0, 0, 1))
            self.assertEqual(automatic["conflicting_lectures"], 1)
            self.assertEqual(publish("course")["uploaded_lectures"], 1)
            updated = cloud_sync.pull_course_pdf(self.cfg_read, "course", include_lectures=True)
            self.assertEqual((updated["synced_lectures"], updated["cached_lectures"]), (1, 1))
            self.assertEqual((path.parent / "lectures/2.pdf").read_bytes(), second.read_bytes())
            with self.assertRaisesRegex(ValueError, "单讲"):
                publish("course", False)
            build.assert_not_called()
            path = path.parent / "lectures/2.pdf"
            path.write_bytes(b"broken")
            repaired = cloud_sync.pull_lecture_pdf(self.cfg_read, "course", "2")
            self.assertFalse(repaired["from_cache"])
            self.assertEqual(path.read_bytes(), second.read_bytes())

    def test_forced_download_checks_catalog_and_reports_old_cache(self):
        pdf = b"%PDF-1.7\nold\n%%EOF"
        alt = pdf.replace(b"old", b"new")
        digest = hashlib.sha256(pdf).hexdigest()
        cat = {"courses": {"course": {"lectures": {"one": {"sha256": digest}}}}}
        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir), \
             patch.object(cloud_sync, "fetch_catalog", return_value=cat):
            initial = io.BytesIO(pdf)
            initial.headers = {}
            with patch.object(cloud_sync, "_http_open", return_value=initial):
                result = cloud_sync.pull_lecture_pdf(self.cfg_read, "course", "one")
            path = Path(result["path"])
            for headers in ({}, {"X-Content-SHA256":hashlib.sha256(alt).hexdigest()}):
                wrong = io.BytesIO(alt)
                wrong.headers = headers
                with patch.object(cloud_sync, "_http_open", return_value=wrong) as opened:
                    result = cloud_sync.pull_course_pdf(self.cfg_read, "course", force=True)
                    opened.assert_called_once()
                self.assertFalse(result["ok"])
                self.assertEqual(result["cached_lectures"] + result["synced_lectures"], 0)
                self.assertEqual(path.read_bytes(), pdf)

    def test_short_response_and_concurrent_resume(self):
        pdf = b"%PDF-1.5\n" + b"data" * 10000 + b"\n%%EOF\n"
        sha = hashlib.sha256(pdf).hexdigest()
        source = self.root / "source.pdf"
        source.write_bytes(pdf)
        url = self.base + "/api/v1/courses/resume/lectures/one"
        cloud_sync._put_pdf_file(url, source, admin_token="atok", extra_headers={"X-Video-Id":"v1", }, timeout=10)
        target = self.cache_dir / "course.pdf"

        def download():
            return cloud_sync._download_with_resume(
                url, target, self.cache_dir / "meta.json", token="rtok",
                expected_sha256=sha, timeout=10)

        short = io.BytesIO(pdf[:1500])
        short.headers = {"Content-Length": str(len(pdf)), "ETag": sha}
        with patch.object(cloud_sync, "_http_open", return_value=short):
            with self.assertRaisesRegex(RuntimeError, "下载中断"):
                download()
        self.assertEqual(target.with_suffix(".pdf.part").read_bytes(), pdf[:1500])
        with patch.object(cloud_sync, "_http_open", wraps=cloud_sync._http_open) as opened:
            with ThreadPoolExecutor(max_workers=5) as pool:
                results = list(pool.map(lambda _: download(), range(5)))
            self.assertEqual(opened.call_count, 1)
            self.assertEqual(opened.call_args.args[0].get_header("Range"), "bytes=1500-")
        self.assertEqual(sum(r["from_cache"] for r in results), 4)
        self.assertEqual(target.read_bytes(), pdf)

    def test_publish_requires_admin_token(self):
        with patch.object(cloud_sync, "cache_root", return_value=self.cache_dir):
            cfg = {"cloud_hub": {"enabled": True, "base_url": self.base,
                                 "read_token": "rtok", "admin_token": "", "timeout": 15}}
            with self.assertRaises(RuntimeError) as ctx:
                cloud_sync.publish_course(cfg, pku_course_id="_402_1", clean_name="ReadOnly")
            self.assertIn("admin_token", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

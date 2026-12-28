# -*- coding: utf-8 -*-
"""北大教学网同步、实录与本地讲义对齐、流下载入队及脚本加载单元测试。"""
from __future__ import annotations

import base64
import http.server
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import launch_client  # noqa: E402
import server  # noqa: E402
import worker  # noqa: E402
from app import config as cfgmod  # noqa: E402
from app import pipeline, pku_downloader, pku_sync, store, vault  # noqa: E402
from app.routes import jobs_routes, pku_routes, system_routes  # noqa: E402


class PkuIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # 预置一门本地已有课程：与教学网 <clean_name>-<teacher> 一致的 数学分析 (I)-王振富/1
        l1 = self.root / "数学分析 (I)-王振富" / "1"
        (l1 / "build").mkdir(parents=True)
        (l1 / "build" / "notes.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        (l1 / "pku_meta.json").write_text(json.dumps({
            "pku_course_id": "_100708_1",
            "video_id": "v_001",
            "title": "2026-12-07第3-4节",
        }, ensure_ascii=False), encoding="utf-8")

        self._p_root = patch.object(vault, "vault_root", return_value=self.root)
        self._p_root.start()
        pku_downloader._TASKS.clear()

    def tearDown(self):
        self._p_root.stop()
        self.tmp.cleanup()

    def test_generate_without_nvidia_defers_hardware_selection(self):
        handler = Mock()
        srv = Mock(MGR=None)
        srv._queue_enabled.return_value = False
        body = {"pku_course_id": "_100708_1", "video_id": "v_002", "stream_url": "test"}
        handler._body.return_value = body
        with (
            patch.object(pku_sync, "has_cloud_lecture", return_value=False),
            patch.object(pipeline, "available", return_value=(True, "")),
            patch.object(pipeline.ondemand, "enabled", return_value=True),
            patch.object(pipeline.ondemand, "detect", side_effect=RuntimeError("no NVIDIA")) as detect,
            patch.object(pku_downloader, "clear_stale_enqueued"),
            patch.object(pku_downloader, "start_stream_download_and_enqueue", return_value={}) as download,
            patch.object(pku_downloader, "enqueue_bound_video", return_value={}) as reuse,
        ):
            for cached in (False, True):
                body["reuse_video"] = cached
                pku_routes.dispatch(srv, handler, "POST", "/api/pku/generate", {}, cfgmod.DEFAULTS, "tester", True)
                self.assertEqual(handler._json.call_args.args, ({"ok": True, "download": {}},))
            self.assertTrue(callable(download.call_args.kwargs["enqueue_fn"]))
            reuse.assert_called_once()
            detect.assert_not_called()

    def test_cloud_lecture_blocks_generation_before_download(self):
        cloud = pku_sync.cloud_sync
        cid = "_100708_1"
        cfg = {"cloud_hub": {"enabled": True, "base_url": "https://example.invalid"}}
        record = {"clean_name": "数学分析", "videos": [
            {"video_id": "v_001", "title": "第一讲", "date": "2026-12-07"},
            {"video_id": "v_002", "title": "第二讲", "date": "2026-12-07"},
        ]}
        course = {"pku_course_id": cid, "file": "book.pdf",
                  "lectures": {"1": {"video_id": "v_001", "title": "第一讲", "date": "2026-12-07"}}}
        catalog = {"courses": {cid: course}, "online": False}
        handler = Mock()
        body = {"pku_course_id": cid, "video_id": "v_001", "stream_url": "test"}
        handler._body.return_value = body
        with (
            patch.object(pku_sync, "load_course_record", return_value=record),
            patch.object(cloud, "cache_root", return_value=self.root / "cache"),
            patch.object(cloud, "fetch_catalog", return_value=catalog) as fetch,
            patch.object(pipeline, "available", return_value=(False, "pipeline")) as available,
            patch.object(pku_downloader, "start_stream_download_and_enqueue") as download,
        ):
            def submit():
                pku_routes.dispatch(None, handler, "POST", "/api/pku/generate", {}, cfg, "tester", True)
                return handler._json.call_args.args[1]

            self.assertEqual(submit(), 409)
            fetch.assert_called_once_with(cfg, force=True)
            available.assert_not_called()
            download.assert_not_called()
            body["video_id"] = "v_002"
            self.assertEqual(submit(), 400)
            available.assert_called_once()
            course["lectures"] = {"2026-12-07": {"title": "单讲"}}
            self.assertEqual(submit(), 400)
            course["lectures"]["2026-12-07"]["title"] = "第二讲"
            self.assertEqual(submit(), 409)
            course["lectures"] = {}
            self.assertFalse(pku_sync.has_cloud_lecture(cfg, cid, "v_001", body))
            self.assertFalse(pku_sync.has_cloud_lecture({}, cid, "v_001", body))

    def _recordings(self, cid="classA"):
        pku_sync.save_course_record({"pku_course_id": cid, "clean_name": "高等代数", "videos": [
            {"video_id": key, "title": "2026-12-07第" + period + "节",
             "teacher": "李老师", "date": "2026-12-07"}
            for key, period in [("a", "1-2"), ("b", "3-4")]]})
        return "高等代数-李老师"

    def test_repair_needs_bidirectional_video_binding(self):
        course = self._recordings()
        folder = self.root / course / "2026-12-07"
        (folder / "build").mkdir(parents=True)
        (folder / "build/notes.pdf").write_bytes(b"%PDF-1.4")
        (folder / "2026-12-07.ts").write_bytes(b"x" * 2048)
        (folder / "pku_meta.json").write_text(json.dumps({
            "pku_course_id": "classA", "video_id": "b"}))
        with patch.object(pku_sync.cloud_sync, "cloud_settings", return_value={"enabled": False}):
            def card():
                return pku_sync.build_course_view("classA")["videos"][1]
            self.assertTrue(card()["local_lecture"]["has_video"])
            self.assertFalse(card()["reuse_video"])
            pku_sync.bind_video_to_lecture("classA", "b", card()["local_lecture"]["id"])
            self.assertTrue(card()["reuse_video"])

    def test_bound_video_desktop_action_queues_one_styled_job(self):
        course = self._recordings()
        name = "高等代数 - 2026-12-07第3至4节 - 李老师.mp4"
        path, info = system_routes._course_allocator(Mock(cfgmod=cfgmod), course)(name)
        path.write_bytes(b"x"*2048)
        system_routes._finish_upload(Mock(cfgmod=cfgmod), dict(info, path=str(path), orig_name=name))
        db = self.root / "queues.sqlite3"
        srv = Mock()
        srv._queue_enabled.return_value = True
        srv._qconn.side_effect = lambda: store.connect(db)
        srv._queue_view.side_effect = server._queue_view

        def local_post(base, route, payload):
            handler = Mock()
            handler._body.return_value = payload
            self.assertTrue(pku_routes.dispatch(srv, handler, "POST", route, {}, cfgmod.DEFAULTS, "local", True))
            return handler._json.call_args.args[0]

        with (patch.object(launch_client, "_post_local_json", side_effect=local_post),
              patch.object(pipeline, "available", return_value=(True, "")),
              patch.object(cfgmod, "notes_api_source", return_value="settings"),
              patch.object(pku_sync, "has_cloud_lecture", return_value=False)):
            api = launch_client.DesktopActions()
            meta = dict(pku_course_id="classA", video_id="b", reuse_video=True, edition="full-blue")
            first = api.pku_capture_stream("", meta)
            self.assertTrue(first["ok"], first)
            again = api.pku_capture_stream("", meta)
            self.assertEqual(first["download"]["job_id"], again["download"]["job_id"])
        conn = store.connect(db)
        try:
            job = store.claim_next(conn, "qa")
            self.assertEqual(job["id"], first["download"]["job_id"])
            self.assertIsNone(store.claim_next(conn, "qa2"))
            params = store.params_of(job)
            self.assertEqual((params["mode"], params["backend"], params["edition"]),
                             ("notes", "api", "brief-blue"))
            self.assertEqual(cfgmod.project_path(params["work_dir"]), path.parent)
            self.assertEqual(cfgmod.project_path(job["media_path"]), path)
        finally:
            conn.close()

    def test_import_period_and_reuse(self):
        course = self._recordings()
        srv = Mock(cfgmod=cfgmod)
        name = "高等代数 - 2026-12-07第3至4节 - 李老师.mp4"
        path, info = system_routes._course_allocator(srv, course)(name)
        path.write_bytes(b"x" * 2048)
        system_routes._finish_upload(srv, dict(info, path=str(path), orig_name=name))
        self.assertEqual(pku_sync._read_meta(path.parent)["video_id"], "b")
        self.assertEqual(pku_downloader._allocate_lecture_dir(course, "b", course_id="classA")[0], path.parent)
        for cid, vid in [("classA", "a"), ("classB", "b")]:
            other, _ = pku_downloader._allocate_lecture_dir(
                course, vid, course_id=cid, title="2026-12-07第3-4节", date="2026-12-07")
            self.assertNotEqual(other, path.parent)
        with patch.object(pku_sync.cloud_sync, "cloud_settings", return_value={"enabled": False}):
            cards = pku_sync.build_course_view("classA")["videos"]
        self.assertIsNone(cards[0]["local_lecture"])
        self.assertIsNotNone(cards[1]["local_lecture"])
        self.assertTrue(cards[1]["reuse_video"])
        enqueue = Mock(return_value="reuse-job")
        for _ in range(2):
            state = pku_downloader.enqueue_bound_video("classA", "b", enqueue)
            self.assertEqual(state["job_id"], "reuse-job")
        enqueue.assert_called_once()
        self.assertEqual(cfgmod.project_path(enqueue.call_args.kwargs["media_path"]), path)
        with self.assertRaises(ValueError):
            pku_downloader.enqueue_bound_video("classA", "a", enqueue)
        self.assertFalse(pku_sync.import_matches(course, name.replace("李老师", "赵老师")))
        self.assertFalse(pku_sync.import_matches(course, name.replace("3至4", "7至8")))
        self._recordings("classB")
        self.assertEqual(len(pku_sync.import_matches(course, name)), 2)

    def test_confirm_import_then_guard_cloud(self):
        course = self._recordings()
        srv = Mock(cfgmod=cfgmod)
        srv._queue_enabled.return_value = False
        name = "高等代数 - 2026-12-07 - 李老师.mp4"
        path, info = system_routes._course_allocator(srv, course)(name)
        path.write_bytes(b"x" * 2048)
        system_routes._finish_upload(srv, dict(info, path=str(path), orig_name=name))
        body = {"path": str(path), "mode": "notes", "backend": "api"}
        handler = Mock()
        handler._body.return_value = body
        def submit():
            jobs_routes.dispatch(srv, handler, "POST", "/api/jobs", {}, {}, "tester", True)
            return handler._json.call_args.args
        with patch.object(pipeline, "available", return_value=(True, "")):
            response, status = submit()
            self.assertEqual(status, 409)
            self.assertEqual(len(response["pku_choices"]), 2)
            body["pku_selection"] = ["classA", "wrong"]
            self.assertEqual(submit()[1], 409)
            srv.MGR.create.assert_not_called()
            body["pku_selection"] = ["classA", "b"]
            body["edition"] = "full-blue"
            self.assertIn("job", submit()[0])
            self.assertEqual(srv.MGR.create.call_args.args[1]["edition"], "brief-blue")
            self.assertEqual(pku_sync._read_meta(path.parent)["video_id"], "b")
            body.pop("pku_selection")
            with patch.object(pku_sync, "has_cloud_lecture", return_value=True):
                self.assertEqual(submit()[1], 409)
            srv.MGR.create.assert_called_once()
        pku_sync.merge_course_payload("classA", {"videos": [
            {"video_id": "new", "title": "2026-12-07第3-4节", "date": "2026-12-07"}]})
        self.assertFalse(pku_sync.load_course_record("classA")["videos"][0]["vault_lecture_id"])

    def test_upload_date_is_not_recording_date(self):
        course = self._recordings()
        folder = self.root / course / "2026-12-07"
        folder.mkdir(parents=True)
        pku_sync.remember_source(folder, "unknown.mp4")
        matches = pku_sync.import_matches(course, "2026-12-07.mp4", folder)
        self.assertEqual(len(matches), 2)
        self.assertTrue(all(m["needs_confirmation"] for m in matches))
        (folder / "clip.part.mp4").write_bytes(b"partial")
        self.assertIsNone(vault._find_video(folder))

    def test_recording_identity_survives_refresh_and_upgrade(self):
        row = {"title": "2026-12-07第1-2节", "teacher": "李老师",
               "play_url": "https://example.invalid/play?course_id=classA&token=old"}
        old = "row_0_" + row["title"]
        pku_sync.save_course_record({"pku_course_id": "classA", "clean_name": "高等代数",
            "videos": [{**row, "video_id": old, "vault_lecture_id": "lec", "job_id": "job"}]})
        slot = pku_sync.load_course_record("classA")["videos"][0]["video_id"]
        self.assertTrue(slot.startswith("slot_"))
        self.assertNotEqual(slot, pku_sync._slot_id("classB", row))
        self.assertNotEqual(slot, pku_sync._slot_id("classA", dict(row, teacher="王老师")))
        moved = dict(row, title="2026-12-07第1至2节", play_url="?token=new")
        def sync(v):
            return pku_sync.merge_course_payload("classA", {"videos": [
                dict(row, title="2026-12-07第3-4节"), v]})["videos"]
        videos = sync(moved)
        self.assertEqual(videos[1]["video_id"], slot)
        self.assertNotEqual(videos[0]["video_id"], slot)
        videos = sync(dict(moved, play_url="?course_id=classA&id=generic&videoId=real%2D42"))
        self.assertEqual(videos[1]["video_id"], "real-42")
        self.assertEqual(pku_sync.canonical_video_id(videos, old), "real-42")
        self.assertEqual(pku_sync.canonical_video_id(videos, slot), "real-42")
        self.assertEqual(sync(moved)[1]["job_id"], "job")
        self.assertEqual(sync(moved)[1]["video_id"], "real-42")
        self.assertEqual(sync(dict(moved, video_id="different"))[1]["job_id"], "")

    def test_ambiguous_recordings_require_confirmation(self):
        row = {"title": "2026-12-07第1-2节", "teacher": "李老师"}
        def sync(keys):
            return pku_sync.merge_course_payload("classA", {"raw_name": "高等代数",
                "videos": [dict(row, play_url="?token=" + k) for k in keys]})["videos"]
        first = sync("ab")
        ids = [v["video_id"] for v in first]
        self.assertEqual(len(set(ids)), 2)
        self.assertTrue(all(vid.startswith("confirm_") for vid in ids))
        pku_sync.bind_video_to_lecture("classA", ids[0], "lec")
        reordered = sync("ba")
        self.assertEqual(reordered[1]["vault_lecture_id"], "lec")
        self.assertFalse(any(v["vault_lecture_id"] for v in sync("cd")))
        matches = pku_sync.import_matches("高等代数-李老师", "高等代数 - 2026-12-07第1-2节 - 李老师.mp4")
        self.assertEqual([m["source_position"] for m in matches], [1, 2])
        self.assertTrue(all(m["needs_confirmation"] for m in matches))
        pku_sync.merge_course_payload("classA", {"videos": [{"title": "2026-12-09", "teacher": "李老师"}]})
        single = pku_sync.import_matches("高等代数-李老师", "高等代数 - 2026-12-09 - 李老师.mp4")
        self.assertTrue(single[0]["needs_confirmation"])

    def test_clean_course_name_strips_term(self):
        self.assertEqual(pku_sync.clean_course_name("数学分析 (I) (26-27学年第1学期)"), "数学分析 (I)")
        self.assertEqual(pku_sync.clean_course_name("00131420-高等代数（2025-2026学年第2学期）"), "高等代数")

    def test_sync_courses_and_build_view_matches_local_lecture(self):
        r = pku_sync.upsert_course_list([{
            "pku_course_id": "_100708_1",
            "raw_name": "数学分析 (I) (26-27学年第1学期)",
            "url": "https://course.pku.edu.cn/webapps/blackboard/execute/launcher?type=Course&id=_100708_1",
        }])
        self.assertEqual(r["synced"], 1)

        pku_sync.merge_course_payload("_100708_1", {
            "raw_name": "数学分析 (I) (26-27学年第1学期)",
            "videos": [
                {"video_id": "v_001", "title": "2026-12-07第3-4节", "date": "2026-12-07 10:10:00", "teacher": "王振富", "play_url": "https://course.pku.edu.cn/play?id=1"},
                {"video_id": "v_002", "title": "2026-12-02第1-2节", "date": "2026-12-02 08:00:00", "teacher": "王振富", "play_url": "https://course.pku.edu.cn/play?id=2"},
            ],
            "announcements": [{"title": "期中考试通知", "date": "2026-11-01", "summary": "范围前六章"}],
            "assignments": [{"title": "习题五", "due": "2026-12-12"}],
            "materials": [{"name": "Lec1.pdf", "url": "https://course.pku.edu.cn/bbcswebdav/Lec1.pdf"}],
        })

        view = pku_sync.build_course_view("_100708_1")
        self.assertEqual(view["local_course"], "数学分析 (I)-王振富")
        self.assertEqual(view["teacher"], "王振富")
        self.assertEqual(view["stats"]["video_count"], 2)
        self.assertEqual(view["stats"]["generated_count"], 1)
        self.assertEqual(view["stats"]["announcement_count"], 1)
        self.assertEqual(view["stats"]["assignment_count"], 1)
        self.assertEqual(view["stats"]["material_count"], 1)
        # 实录按时间倒序排列：最新的 v_001 (2026-12-07) 在前，较早的 v_002 (2026-12-02) 在后
        self.assertEqual([v["video_id"] for v in view["videos"]], ["v_001", "v_002"])
        self.assertIsNotNone(view["videos"][0]["local_lecture"])
        self.assertTrue(view["videos"][0]["local_lecture"]["has_pdf"])
        self.assertIsNone(view["videos"][1]["local_lecture"])

    def test_date_dir_matches_even_when_row_index_shifts(self):
        # 预置日期目录，即使教学网新增实录导致 row_N 索引变化也能通过日期稳定匹配
        d_sep = self.root / "数学分析 (I)" / "2026-09-07"
        (d_sep / "build").mkdir(parents=True)
        (d_sep / "build" / "notes.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        pku_sync.upsert_course_list([{"pku_course_id": "_100708_1", "raw_name": "数学分析 (I)"}])
        pku_sync.merge_course_payload("_100708_1", {
            "videos": [
                {"video_id": "row_99_2026-09-07第5-6节", "title": "2026-09-07第5-6节", "date": "2026-09-07 13:00:00"},
            ],
        })
        view = pku_sync.build_course_view("_100708_1")
        self.assertEqual(len(view["videos"]), 1)
        self.assertIsNotNone(view["videos"][0]["local_lecture"])
        self.assertEqual(view["videos"][0]["local_lecture"]["id"], "数学分析 (I)__2026-09-07")
        self.assertTrue(view["videos"][0]["local_lecture"]["has_pdf"])

    def test_new_algebra_replays_above_older_cached_rows(self):
        cid = "_100724_1"
        def row(day):
            return {"title": f"2026-12-{day}第1-2节", "date": f"2026-12-{day} 08:00:00",
                    "teacher": "王立中", "play_url": f"https://course.pku.edu.cn/playVideo.action?token={day}"}
        pku_sync.merge_course_payload(cid, {"raw_name": "高等代数（I）", "videos": [row(10)]})
        pku_sync.merge_course_payload(cid, {"videos": [row(15), row(17)], "videos_partial": True})
        view = pku_sync.build_course_view(cid)
        self.assertEqual([v["date"][:10] for v in view["videos"]],
                         ["2026-12-17", "2026-12-15", "2026-12-10"])

    def test_partial_replay_sync_preserves_cached_later_pages(self):
        cid = "_100708_1"
        first = {"video_id": "v_001", "title": "第一讲", "date": "2026-12-07"}
        second = {"video_id": "v_002", "title": "第二讲", "date": "2026-12-02"}
        pku_sync.merge_course_payload(cid, {"videos": [first, second]})
        pku_sync.bind_video_to_lecture(cid, "v_002", "数学分析 (I)-王振富__1")
        rec = pku_sync.merge_course_payload(cid, {"videos": [first], "videos_partial": True})
        self.assertEqual([v["video_id"] for v in rec["videos"]], ["v_001", "v_002"])
        self.assertEqual(rec["videos"][1]["vault_lecture_id"], "数学分析 (I)-王振富__1")
        rec = pku_sync.merge_course_payload(cid, {"videos": [first], "videos_partial": False})
        self.assertEqual([v["video_id"] for v in rec["videos"]], ["v_001", "v_002"])
        self.assertEqual(rec["videos"][1]["vault_lecture_id"], "数学分析 (I)-王振富__1")

    def test_stale_row_ids_do_not_hide_linked_and_uniquely_matching_lectures(self):
        cid = "_100708_1"
        course = "数学分析 (I)-王振富"
        videos = []
        metadata = [
            ("2026-12-07", "3-4", True),
            ("2026-12-02", "5-6", False),
        ]
        for index, (day, period, linked) in enumerate(metadata, 2):
            folder = self.root / course / str(index)
            (folder / "build").mkdir(parents=True)
            (folder / "build" / "notes.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            title = f"{day}第{period}节"
            (folder / "pku_meta.json").write_text(json.dumps({
                "pku_course_id": cid, "video_id": f"row_{index}_{title}",
                "title": title, "date": day, "teacher": "王振富",
            }, ensure_ascii=False), encoding="utf-8")
            videos.append({"video_id": f"slot_{index}", "title": title, "date": day, "teacher": "王振富",
                           "vault_lecture_id": f"{course}__{index}" if linked else ""})
        videos.append({**videos[1], "video_id": "other_period", "title": "2026-12-02第3-4节"})
        with (patch.object(pku_sync, "load_course_record", return_value={"clean_name": "数学分析 (I)", "videos": videos}),
              patch.object(pku_sync.cloud_sync, "cloud_settings", return_value={"enabled": False})):
            view = pku_sync.build_course_view(cid)
        by_vid = {v["video_id"]: v for v in view["videos"]}
        self.assertEqual(view["stats"]["generated_count"], 2)
        self.assertEqual(by_vid["slot_2"]["local_lecture"]["id"], f"{course}__2")
        self.assertEqual(by_vid["slot_3"]["local_lecture"]["id"], f"{course}__3")
        self.assertIsNone(by_vid["other_period"]["local_lecture"])
        publishable = pku_sync.publishable_lectures(cid, {"pku_course_id": cid, "videos": videos},
                                                   vault.list_lectures(course_name=course))
        self.assertEqual(publishable, {f"{course}__2": "slot_2"})

    def test_stream_download_and_auto_enqueue(self):
        pku_sync.upsert_course_list([{
            "pku_course_id": "_100708_1",
            "raw_name": "数学分析 (I) (26-27学年第1学期)",
        }])
        pku_sync.merge_course_payload("_100708_1", {
            "videos": [{"video_id": "v_002", "title": "2026-12-02第1-2节", "date": "2026-12-02", "teacher": "王振富", "play_url": "https://course.pku.edu.cn/play?id=2"}],
        })

        enqueued = []

        def fake_enqueue(*, media_path, title, category):
            enqueued.append((media_path, title, category))
            return "job-pku-999"

        def fake_dl(url, dest, jwt, key):
            dest.write_bytes(b"0" * (2 * 1024 * 1024))

        with patch.object(pku_downloader, "_download_mp4", side_effect=fake_dl):
            st = pku_downloader.start_stream_download_and_enqueue(
                pku_course_id="_100708_1",
                video_id="v_002",
                title="2026-12-02第1-2节",
                date="2026-12-02",
                teacher="王振富",
                play_url="https://course.pku.edu.cn/play?id=2",
                stream_url="https://cdn.pku.edu.cn/v2.mp4",
                jwt="tok123",
                is_hls=False,
                enqueue_fn=fake_enqueue,
            )
            self.assertEqual(st["vault_lecture_id"], "数学分析 (I)-王振富__2026-12-02")
            for _ in range(80):
                snap = pku_downloader.get_downloads_snapshot().get("_100708_1:v_002", {})
                if snap.get("status") == "enqueued" and snap.get("job_id"):
                    break
                time.sleep(0.02)

        self.assertEqual(len(enqueued), 1)
        self.assertEqual(enqueued[0][2], "数学分析 (I)-王振富")
        snap = pku_downloader.get_downloads_snapshot()["_100708_1:v_002"]
        self.assertEqual(snap["job_id"], "job-pku-999")
        self.assertTrue((self.root / "数学分析 (I)-王振富" / "2026-12-02" / "pku_meta.json").is_file())

    def test_launch_client_loads_pku_art_and_bridge_scripts(self):
        bridge_js, art_js = launch_client._load_pku_scripts("http://127.0.0.1:8322")
        self.assertIn("__L2T_LOCAL_BASE__", bridge_js)
        self.assertIn("takeoverVideoListPage", bridge_js)
        self.assertIn("prefetchHlsPayload", bridge_js)
        self.assertIn("mountIaaaCredBar", bridge_js)
        self.assertIn("PKU-Art", art_js)

    def test_iaaa_cred_vault_dpapi_roundtrip_and_origin_guard(self):
        from types import SimpleNamespace
        from app import cred_vault

        cred_file = self.root / "pku_cred.dpapi"
        res = cred_vault.save_cred("2300012345", "SuperSecret!99", path=cred_file)
        self.assertTrue(res["ok"])
        self.assertTrue(cred_file.is_file())
        if os.name == "nt":
            # Windows DPAPI 密文中绝不能出现明文密码
            self.assertNotIn(b"SuperSecret!99", cred_file.read_bytes())

        loaded = cred_vault.load_cred(path=cred_file)
        self.assertTrue(loaded["saved"])
        self.assertEqual(loaded["username"], "2300012345")
        self.assertEqual(loaded["password"], "SuperSecret!99")

        # 校验 DesktopActions 域名隔离：非 iaaa.pku.edu.cn 一律拒绝读写凭据
        actions = launch_client.DesktopActions()
        with patch.object(cred_vault, "default_cred_path", return_value=cred_file):
            actions._window = SimpleNamespace(get_current_url=lambda: "https://course.pku.edu.cn/webapps/portal")
            self.assertFalse(actions.pku_load_saved_cred()["saved"])
            self.assertFalse(actions.pku_save_cred("u", "p")["ok"])

            actions._window = SimpleNamespace(get_current_url=lambda: "https://iaaa.pku.edu.cn/iaaa/oauth.jsp?appID=blackboard")
            got = actions.pku_load_saved_cred()
            self.assertTrue(got["saved"])
            self.assertEqual(got["username"], "2300012345")
            self.assertEqual(got["password"], "SuperSecret!99")
            self.assertTrue(actions.pku_clear_cred()["ok"])
            self.assertFalse(actions.pku_load_saved_cred()["saved"])

    def test_e2e_aes128_hls_prefetch_remux_enqueue_and_worker_inplace(self):
        """端到端真实回归：
        1) 本地 HTTP 服务的密钥端点强制返回 401（模拟 harpocrates）；
        2) 使用真实 FFmpeg（本机或 WSL）生成 AES-128 加密 HLS 分片；
        3) 通过浏览器预取的 aes_keys 完成并发下载 + 纯本地离线解密封装为原生 ftyp MP4；
        4) 走真实 pku_routes._make_enqueue_fn 写入真实 SQLite 队列（验证 work_dir / backend / str jid）；
        5) 模拟 worker.py 领取并原地产出 build/notes.pdf，验证 build_course_view 立即切换为 has_pdf=True。
        """
        # 检查是否可用本机或 WSL ffmpeg
        try:
            _ = pku_downloader._build_local_remux_cmd(self.root / "a.m3u8", self.root / "a.mp4")
        except RuntimeError:
            self.skipTest("本机和 WSL 均无 ffmpeg，跳过真实 HLS 解密封装测试")

        # 用真实 ffmpeg 在同盘目录下生成 2 秒 AES-128 加密 HLS 流（2 个分片）
        hls_dir = self.root / "_mock_cdn"
        hls_dir.mkdir(parents=True, exist_ok=True)
        raw_key = os.urandom(16)
        key_file = hls_dir / "secret.key"
        key_file.write_bytes(raw_key)

        # 启动真实本地 HTTP 服务：/key 强制 401（绝不允许 Python 直接下载密钥），/seg 与 /playlist 正常 200
        key_hits = []

        class _MockPkuHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path.startswith("/taskflow/harpocrates/"):
                    key_hits.append(self.path)
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"UNAUTHORIZED")
                    return
                rel = self.path.lstrip("/").split("?", 1)[0]
                fp = hls_dir / rel
                if not fp.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                data = fp.read_bytes()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockPkuHandler)
        port = httpd.server_address[1]
        srv_t = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_t.start()

        try:
            key_url = f"http://127.0.0.1:{port}/taskflow/harpocrates/rose/testkey"
            keyinfo = hls_dir / "keyinfo.txt"
            if os.name == "nt" and not shutil.which("ffmpeg"):
                prefix = pipeline._wsl_prefix(cfgmod.ROOT.parent)
                wsl_key = pipeline._wsl_path(key_file, prefix)
                wsl_keyinfo = pipeline._wsl_path(keyinfo, prefix)
                wsl_pl = pipeline._wsl_path(hls_dir / "playlist.m3u8", prefix)
                wsl_seg = pipeline._wsl_path(hls_dir / "seg_%03d.ts", prefix)
                keyinfo.write_text(f"{key_url}\n{wsl_key}\n0102030405060708090a0b0c0d0e0f10\n", encoding="utf-8")
                gen_sh = (
                    'FF="$(command -v ffmpeg || true)"; '
                    '[ -x "$FF" ] || FF="$HOME/.local/bin/ffmpeg"; '
                    f'"$FF" -nostdin -y -v error '
                    '-f lavfi -i color=c=blue:s=160x120:d=2:r=10 '
                    '-f lavfi -i sine=frequency=440:duration=2 '
                    '-c:v libx264 -pix_fmt yuv420p -c:a aac -b:a 64k '
                    '-f hls -hls_time 1 -hls_list_size 0 '
                    f'-hls_key_info_file "{wsl_keyinfo}" '
                    f'-hls_segment_filename "{wsl_seg}" "{wsl_pl}"'
                )
                r = subprocess.run([*prefix, "bash", "-lc", gen_sh], capture_output=True, text=True, timeout=60)
            else:
                keyinfo.write_text(f"{key_url}\n{key_file}\n0102030405060708090a0b0c0d0e0f10\n", encoding="utf-8")
                r = subprocess.run([
                    "ffmpeg", "-nostdin", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=2:r=10",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
                    "-f", "hls", "-hls_time", "1", "-hls_list_size", "0",
                    "-hls_key_info_file", str(keyinfo),
                    "-hls_segment_filename", str(hls_dir / "seg_%03d.ts"),
                    str(hls_dir / "playlist.m3u8"),
                ], capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"生成测试加密 HLS 失败: {r.stderr}")
            pl_text = (hls_dir / "playlist.m3u8").read_text(encoding="utf-8")
            self.assertIn("#EXT-X-KEY:METHOD=AES-128", pl_text)

            # 准备课程记录与独立 SQLite 队列 DB
            pku_sync.upsert_course_list([{
                "pku_course_id": "_999_1",
                "raw_name": "数学分析 (I) (26-27学年第1学期)",
            }])
            pku_sync.merge_course_payload("_999_1", {
                "videos": [{
                    "video_id": "v_hls_01",
                    "title": "2026-12-09第3-4节",
                    "date": "2026-12-09 10:10:00",
                    "teacher": "唐克超",
                    "play_url": "https://course.pku.edu.cn/play?id=hls01",
                }],
            })

            db_file = self.root / "queue.sqlite3"
            stream_url = f"http://127.0.0.1:{port}/playlist.m3u8"
            aes_keys = {key_url: base64.b64encode(raw_key).decode("ascii")}

            with patch.dict(os.environ, {"WEBUI_QUEUE": "1", "WEBUI_QUEUE_DB": str(db_file)}):
                with patch.object(cfgmod, "notes_api_source", return_value="pipeline"):
                    enq_fn = pku_routes._make_enqueue_fn(server, cfgmod.load(), "local")
                    st = pku_downloader.start_stream_download_and_enqueue(
                        pku_course_id="_999_1",
                        video_id="v_hls_01",
                        title="2026-12-09第3-4节",
                        date="2026-12-09 10:10:00",
                        teacher="唐克超",
                        play_url="https://course.pku.edu.cn/play?id=hls01",
                        stream_url=stream_url,
                        jwt="fake-jwt",
                        is_hls=True,
                        aes_keys=aes_keys,
                        playlist_text=pl_text,
                        playlist_base_url=stream_url,
                        enqueue_fn=enq_fn,
                    )
                    self.assertEqual(st["vault_lecture_id"], "数学分析 (I)-唐克超__2026-12-09")

                    # 等待下载 + 本地解密封装 + SQLite 入队完成
                    snap = {}
                    for _ in range(120):
                        snap = pku_downloader.get_downloads_snapshot().get("_999_1:v_hls_01", {})
                        if snap.get("status") == "error" or (snap.get("status") == "enqueued" and snap.get("job_id")):
                            break
                        time.sleep(0.1)

                self.assertEqual(snap.get("status"), "enqueued", f"下载/入队异常: {snap}")
                jid = snap.get("job_id")
                self.assertIsInstance(jid, str)
                self.assertTrue(len(jid) >= 8)
                # 确认 401 密钥接口一次都没有被 Python 请求过
                self.assertEqual(key_hits, [])

                # 校验落地 MP4 是标准 ISO-BMFF (ftyp) 文件且非空
                mp4_path = self.root / "数学分析 (I)-唐克超" / "2026-12-09" / "2026-12-09.mp4"
                self.assertTrue(mp4_path.is_file())
                hdr = mp4_path.read_bytes()[:16]
                self.assertEqual(hdr[4:8], b"ftyp", f"封装出的文件不是标准 MP4: {hdr!r}")

                # 校验 SQLite 队列记录里的 params 完全符合 worker.py 契约
                conn = store.connect(db_file)
                try:
                    row = store.get_job(conn, "local", jid)
                    self.assertIsNotNone(row)
                    params = store.params_of(row)
                    self.assertEqual(params.get("mode"), "notes")
                    self.assertEqual(params.get("backend"), "api")
                    self.assertEqual(params.get("course"), "数学分析 (I)-唐克超")
                    self.assertEqual(
                        cfgmod.project_path(params["work_dir"]).resolve(),
                        (self.root / "数学分析 (I)-唐克超" / "2026-12-09").resolve(),
                    )

                    # 验证 worker 领取并原地执行时，确实把 PDF 写到 data/数学分析 (I)-唐克超/2026-12-09/build/notes.pdf
                    claimed = store.claim_next(conn, "test-worker")
                    self.assertIsNotNone(claimed)
                    self.assertEqual(claimed["id"], jid)

                    def fake_run_notes(media, work, backend, cancel, on_log, on_stage, **opts):
                        self.assertEqual(backend, "api")
                        self.assertEqual(Path(work).resolve(), (self.root / "数学分析 (I)-唐克超" / "2026-12-09").resolve())
                        pdf_out = Path(work) / "build" / "notes.pdf"
                        pdf_out.parent.mkdir(parents=True, exist_ok=True)
                        pdf_out.write_bytes(b"%PDF-1.4\n%%EOF\n")
                        return pdf_out

                    with patch.object(pipeline, "run_notes", side_effect=fake_run_notes):
                        status, err = worker.execute(conn, claimed, "test-worker", db_file)
                    self.assertEqual(status, "succeeded", f"worker 执行失败: {err}")
                    store.finish(conn, jid, int(claimed["attempt"]), "test-worker", status, err)
                finally:
                    conn.close()

                # 校验 build_course_view 立即感知 PDF 完成，卡片可切换为「联动阅读」
                view = pku_sync.build_course_view(
                    "_999_1",
                    jobs_by_id=pku_routes._jobs_by_id(server, "local"),
                    downloads_by_key=pku_downloader.get_downloads_snapshot(),
                )
                card = view["videos"][0]
                self.assertIsNotNone(card["local_lecture"])
                self.assertTrue(card["local_lecture"]["has_pdf"])
                self.assertEqual(card["job"]["status"], "done")
                self.assertEqual(view["stats"]["generated_count"], 1)

                # 校验失败任务后 clear_stale_enqueued 允许重试而不死锁
                pku_downloader.clear_stale_enqueued("_999_1:v_hls_01", active_job_ids=set())
                self.assertNotIn("_999_1:v_hls_01", pku_downloader.get_downloads_snapshot())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_canonical_local_course_no_subcourse_collision(self):
        """强制 local_course == clean_name，习题课绝不与主课串目录。"""
        (self.root / "数学分析 Ⅰ").mkdir(parents=True, exist_ok=True)
        pku_sync.upsert_course_list([
            {"pku_course_id": "_100708_1", "raw_name": "数学分析（I） (26-27学年第1学期)"},
            {"pku_course_id": "_100715_1", "raw_name": "数学分析 (I)习题 (26-27学年第1学期)"},
        ])
        r_main = pku_sync.load_course_record("_100708_1")
        r_ex = pku_sync.load_course_record("_100715_1")
        self.assertEqual(r_main["local_course"], "数学分析（I）")
        self.assertEqual(r_ex["local_course"], "数学分析 (I)习题")
        self.assertNotEqual(r_main["local_course"], r_ex["local_course"])

    def test_parse_and_infer_course_from_filename(self):
        """导入视频时自动按结构化文件名（含不同老师平行班）、标准名、归一化名与简称提取教学网课程名。"""
        pku_courses = {
            "_100708_1": {"clean_name": "数学分析（I）", "teacher": "王振富"},
            "_100715_1": {"clean_name": "数学分析 (I)习题", "teacher": "王振富"},
            "_100724_1": {"clean_name": "高等代数（I）", "teacher": "王立中"},
            "_100725_1": {"clean_name": "高等代数（I）", "teacher": "张老师"},
            "_100728_1": {"clean_name": "高等代数（I）习题", "teacher": "王立中"},
            "_104108_1": {"clean_name": "信息科学中的物理学（上）", "teacher": "唐克超"},
        }
        # 1. 结构化回放文件名（按老师精准区分平行班）
        h1 = pku_sync.infer_course_from_text(
            "高等代数（I） - 2026-11-12第1-2节 - 王立中.mp4", pku_courses=pku_courses
        )
        self.assertIsNotNone(h1)
        self.assertEqual(h1["course"], "高等代数（I）-王立中")
        self.assertEqual(h1["pku_course_id"], "_100724_1")
        self.assertEqual(h1["date"], "2026-11-12")
        self.assertEqual(h1["teacher"], "王立中")
        self.assertEqual(h1["lecture_title"], "2026-11-12第1-2节")

        # 1b. 同名课程另一位老师的平行班自动分开目录
        h1b = pku_sync.infer_course_from_text(
            "高等代数（I） - 2026-11-12第1-2节 - 张老师.mp4", pku_courses=pku_courses
        )
        self.assertEqual(h1b["course"], "高等代数（I）-张老师")
        self.assertEqual(h1b["pku_course_id"], "_100725_1")

        # 2. 半角括号自动对齐到教学网全角标准名并保留老师后缀
        h2 = pku_sync.infer_course_from_text(
            "高等代数 (I) - 2026-11-17第3-4节 - 王立中.mp4", pku_courses=pku_courses
        )
        self.assertEqual(h2["course"], "高等代数（I）-王立中")
        self.assertEqual(h2["pku_course_id"], "_100724_1")

        # 3. 习题课不被主课误吞
        h3 = pku_sync.infer_course_from_text(
            "高等代数（I）习题 - 2026-11-19第1-2节 - 王立中.mp4", pku_courses=pku_courses
        )
        self.assertEqual(h3["course"], "高等代数（I）习题-王立中")
        self.assertEqual(h3["pku_course_id"], "_100728_1")

        # 4. 目录含旧名罗马数字归一化匹配
        h4 = pku_sync.infer_course_from_text(
            "D:/videos/数学分析 Ⅰ/2026-12-07.mp4", pku_courses=pku_courses
        )
        self.assertEqual(h4["course"], "数学分析（I）-王振富")
        self.assertEqual(h4["pku_course_id"], "_100708_1")

        # 5. 简称兜底
        h5 = pku_sync.infer_course_from_text("数分第8讲.mp4", pku_courses=pku_courses)
        self.assertEqual(h5["course"], "数学分析（I）-王振富")

        # 6. 无课程信息不瞎猜
        self.assertIsNone(pku_sync.infer_course_from_text("1.mp4", pku_courses=pku_courses))


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""北大教学网同步、实录与本地讲义对齐、流下载入队及脚本加载单元测试。"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import launch_client  # noqa: E402
from app import pku_downloader, pku_sync, vault  # noqa: E402


class PkuIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        # 预置一门本地已有课程：数学分析/1
        l1 = self.root / "数学分析" / "1"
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
        self.assertEqual(view["local_course"], "数学分析")
        self.assertEqual(view["stats"]["video_count"], 2)
        self.assertEqual(view["stats"]["generated_count"], 1)
        self.assertEqual(view["stats"]["announcement_count"], 1)
        self.assertEqual(view["stats"]["assignment_count"], 1)
        self.assertEqual(view["stats"]["material_count"], 1)
        # v_001 应自动关联到本地已有讲义（带 PDF），v_002 为未生成
        self.assertIsNotNone(view["videos"][0]["local_lecture"])
        self.assertTrue(view["videos"][0]["local_lecture"]["has_pdf"])
        self.assertIsNone(view["videos"][1]["local_lecture"])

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
            self.assertEqual(st["vault_lecture_id"], "数学分析__2")
            for _ in range(40):
                snap = pku_downloader.get_downloads_snapshot().get("_100708_1:v_002", {})
                if snap.get("status") == "enqueued":
                    break
                time.sleep(0.05)

        self.assertEqual(len(enqueued), 1)
        self.assertEqual(enqueued[0][2], "数学分析")
        snap = pku_downloader.get_downloads_snapshot()["_100708_1:v_002"]
        self.assertEqual(snap["job_id"], "job-pku-999")
        self.assertTrue((self.root / "数学分析" / "2" / "pku_meta.json").is_file())

    def test_launch_client_loads_pku_art_and_bridge_scripts(self):
        bridge_js, art_js = launch_client._load_pku_scripts("http://127.0.0.1:8322")
        self.assertIn("__L2T_LOCAL_BASE__", bridge_js)
        self.assertIn("takeoverVideoListPage", bridge_js)
        self.assertIn("PKU-Art", art_js)


if __name__ == "__main__":
    unittest.main()

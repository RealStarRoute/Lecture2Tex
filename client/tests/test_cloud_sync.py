# -*- coding: utf-8 -*-
"""client/app/cloud_sync.py 单元测试（课程两级唯一性匹配、人工绑定、Range 断点续传与离线兜底）。"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO / "client"), str(REPO / "cloud_hub")):
    if p not in sys.path:
        sys.path.insert(0, p)

import server as hub  # noqa: E402
from app import cloud_sync  # noqa: E402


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
            read_token="rtok", admin_token="atok",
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
                f"{self.base}/api/v1/courses/_301_1/pdf", p1,
                admin_token="atok", extra_headers={"X-Course-Name": "TestCourse"}, timeout=15,
            )

            # 模拟下载中断：预先写入前 2000 字节的 .pdf.part 与 .part.etag
            cdir = self.cache_dir / "courses" / "_301_1"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "course.pdf.part").write_bytes(pdf_v1[:2000])
            (cdir / "course.pdf.part.etag").write_text(sha_v1, encoding="utf-8")

            # 客户端续传并完成 SHA-256 校验与原子替换
            r1 = cloud_sync.pull_course_pdf(self.cfg_read, "_301_1", force=True)
            self.assertTrue(r1["ok"])
            self.assertEqual(r1["sha256"], sha_v1)
            self.assertEqual(Path(r1["path"]).read_bytes(), pdf_v1)
            self.assertFalse((cdir / "course.pdf.part").exists())

            # 二次拉取命中本地缓存
            r2 = cloud_sync.pull_course_pdf(self.cfg_read, "_301_1")
            self.assertTrue(r2["from_cache"])

            # 生产端发布 v2 -> 客户端感知更新并下载新版
            pdf_v2 = b"%PDF-1.5\n" + (b"ABCDEFGHIJ" * 1200) + b"\n%%EOF\n"
            sha_v2 = hashlib.sha256(pdf_v2).hexdigest()
            p2 = self.root / "v2.pdf"
            p2.write_bytes(pdf_v2)
            cloud_sync._put_pdf_file(
                f"{self.base}/api/v1/courses/_301_1/pdf", p2,
                admin_token="atok", extra_headers={"X-Course-Name": "TestCourse"}, timeout=15,
            )
            cat = cloud_sync.fetch_catalog(self.cfg_read, force=True)
            m = cloud_sync.match_course("_301_1", "TestCourse", cat["courses"])
            self.assertTrue(m["update_available"])

            r3 = cloud_sync.pull_course_pdf(self.cfg_read, "_301_1", force=True)
            self.assertEqual(r3["sha256"], sha_v2)
            self.assertEqual(Path(r3["path"]).read_bytes(), pdf_v2)

            # 断网兜底：关闭服务端后依然能读到已缓存的 v2
            self.srv.shutdown()
            self.srv.server_close()
            r_off = cloud_sync.pull_course_pdf(self.cfg_read, "_301_1", force=True)
            self.assertTrue(r_off["from_cache"])
            self.assertEqual(Path(r_off["path"]).read_bytes(), pdf_v2)


if __name__ == "__main__":
    unittest.main()

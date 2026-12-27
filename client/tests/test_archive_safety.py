"""本机归档、历史绑定与 Windows 原生转封装回归，禁止访问实际网关。"""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import cloud_sync, pku_downloader, pku_sync, transcribe, vault


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        from contextlib import ExitStack
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "课程" / "2026-11-12"
        self.folder.mkdir(parents=True)
        (self.folder / "2026-11-12.mp4").write_bytes(b"video")
        (self.folder / "notes.tex").write_text("secret")
        self.pdf = self.folder / "notes.pdf"
        self.pdf.write_bytes(b"%PDF-original")
        self.digest = hashlib.sha256(self.pdf.read_bytes()).hexdigest()
        self.row = {"file": "lecture.pdf", "date": self.folder.name, "sha256": self.digest}
        self.catalog = {"online": True, "courses": {"cid": {"lectures": {"old": self.row}}}}
        self.lectures = [{"id": "course__1", "has_pdf": True}]
        self.record = {"pku_course_id": "cid", "local_course": "课程", "videos": [{"video_id": "vid"}]}
        self.match = {"pku_course_id": "cid", "video_id": "vid", "date": self.folder.name}
        for obj, name, value in (
            (vault, "resolve_lecture_dir", self.folder), (vault, "list_lectures", self.lectures),
            (cloud_sync, "cache_root", self.root / "cache"),
            (pku_sync, "load_course_record", self.record),
            (pku_sync, "import_matches", [self.match]),
            (cloud_sync, "fetch_catalog", self.catalog),
            (cloud_sync, "cloud_settings", dict(enabled=True, student=True,
                                                base_url="https://invalid.test", timeout=5)),
        ):
            stack.enter_context(patch.object(obj, name, return_value=value))
        stack.enter_context(patch.object(cloud_sync, "_http_open"))
        stack.enter_context(patch.object(cloud_sync, "_publish_sources", side_effect=AssertionError("禁止上传 TeX")))
        self.put = stack.enter_context(patch.object(cloud_sync, "_put_pdf_file"))

    def publish(self):
        cloud_sync._atomic_write_json(self.folder / "pku_meta.json", self.match)
        return cloud_sync.publish_course({}, pku_course_id="cid", clean_name="课程")

    def test_legacy_requires_unique_evidence(self):
        def find():
            return pku_sync.verified_legacy_bindings(self.lectures, self.catalog)
        self.assertEqual(find()[0][1]["binding_sha256"], self.digest)
        with patch.object(pku_sync, "import_matches", return_value=[self.match] * 2):
            self.assertFalse(find())
        self.row["video_id"] = "different"
        self.assertFalse(find())
        self.row["video_id"] = "vid"
        self.pdf.write_bytes(b"%PDF-other")
        self.assertFalse(find())

    def test_same_pdf_without_video_id_skips_duplicate(self):
        self.assertEqual(self.publish()["existing_lectures"], 1)
        self.put.assert_not_called()

    def test_student_only_sends_changed_pdf_once_per_confirmed_candidate(self):
        self.row["video_id"] = "vid"
        self.assertEqual(self.publish()["existing_lectures"], 1)
        self.put.assert_not_called()
        self.pdf.write_bytes(b"%PDF-changed")
        self.put.return_value = {"ok": True, "skipped_existing": True}
        self.assertEqual(self.publish()["conflicting_lectures"], 1)
        self.put.return_value["candidate_saved"] = True
        for _ in range(2):
            result = self.publish()
            self.assertEqual(result["candidate_lectures"], 1)
            self.assertEqual(result["existing_lectures"], 0)
        self.assertEqual(self.put.call_count, 2)
        self.pdf.write_bytes(b"%PDF-newer")
        self.publish()
        self.assertEqual(self.put.call_count, 3)

    def test_native_remux_failure_does_not_launch_wsl(self):
        src = self.folder / "input.ts"
        src.write_bytes(b"video")
        # Avoid clearing unrelated empty environment variables on Windows
        # when unittest restores the mapping (including Git configuration).
        with (patch.object(os, "environ", dict(os.environ, L2T_RUNTIME="windows")),
              patch.object(vault, "_REMUX_CACHE_DIR", self.root / "cache"),
              patch.object(vault, "_find_ffmpeg", return_value="ffmpeg.exe"),
              patch.object(vault.subprocess, "run", return_value=Mock(returncode=1, stderr=b"failed")) as run):
            self.assertIsNone(vault.prepare_media(src)[0])
            self.assertEqual(run.call_count, 1)
            with (patch.object(transcribe, "_find_ffmpeg", return_value="missing-tool"),
                  patch.object(pku_downloader.pipeline, "_wsl_prefix", side_effect=AssertionError)):
                with self.assertRaises(RuntimeError):
                    pku_downloader._build_local_remux_cmd(src, self.folder / "out.mp4")

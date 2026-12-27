"""单讲补传仅使用临时资料库和模拟网关，禁止外部请求。"""
from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import cloud_sync as cloud, pku_sync, vault


class PublicationRetryTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.folder = root / "课程" / "2026-12-16"
        self.folder.mkdir(parents=True)
        self.cid = "_101_1"
        self.vid = "recording-1"
        self.gateway = "https://example.invalid"
        self.cache = root / ".cache"
        self.cache.mkdir()
        stack.enter_context(patch.dict(os.environ, L2T_GENERATED_HUB_URL="", L2T_GENERATED_HUB_TOKEN=""))
        stack.enter_context(patch.object(cloud.cfgmod, "load", return_value={}))
        stack.enter_context(patch.object(cloud.cfgmod, "hosted_service", return_value=False))
        stack.enter_context(patch.object(cloud.cfgmod, "gateway_url", return_value=self.gateway))
        stack.enter_context(patch.object(vault, "vault_root", return_value=root))
        stack.enter_context(patch.object(cloud, "cache_root", return_value=self.cache))
        self.sleep = stack.enter_context(patch.object(cloud.time, "sleep"))
        self.http = stack.enter_context(patch.object(cloud, "_http_open", side_effect=self.open))
        self.catalog = stack.enter_context(patch.object(cloud, "fetch_catalog"))
        self.post = stack.enter_context(patch.object(cloud, "_put_pdf", return_value={"ok": True}))
        self.meta = {"pku_course_id": self.cid, "video_id": self.vid}
        self.record = {"pku_course_id": self.cid, "local_course": "课程", "clean_name": "课程",
                       "videos": [{"video_id": self.vid}, {"video_id": "recording-2"}]}
        cloud._atomic_write_json(pku_sync._course_path(self.cid), self.record)
        cloud._atomic_write_json(self.folder / "pku_meta.json", self.meta)
        self.pdf = self.folder / "notes.pdf"
        self.pdf.write_bytes(b"%PDF-first")
        self.tex = self.folder / "notes.tex"
        self.tex.write_text("lecture one", encoding="utf8")
        self.row = {"file": "one.pdf", "sha256": cloud._sha256_file(self.pdf), "video_id": self.vid}
        self.empty = {"online": True, "courses": {}}
        self.offline = {"online": False, "courses": {}}
        self.logs = []

    def open(self, req, **kwargs):
        self.assertIn(req.full_url, (self.gateway + "/healthz",
                                     self.gateway + "/api/cloud/contributions/" + self.cid + "/finish"))
        return io.BytesIO(b'{"ok":true}')

    def remote(self, **extra):
        return {"online": True, "courses": {self.cid: {"lectures": {"one": dict(self.row, **extra)}}}}

    def failures(self):
        return list((self.cache / "failed_publications").glob("*.json"))

    def generate(self):
        cloud.publish_generated_notes(self.folder, {"course": "课程"}, on_log=self.logs.append)

    def fail_offline(self):
        self.catalog.return_value = self.offline
        self.generate()
        self.assertEqual(len(self.failures()), 1)
        self.assertEqual(self.catalog.call_count, 2)
        self.catalog.reset_mock()
        self.http.reset_mock()

    def test_process_exit_during_first_finish_recovers_booklet_and_tex(self):
        def interrupt(req, **kwargs):
            self.assertEqual(len(self.failures()), 1)
            if req.full_url.endswith("/finish"):
                raise SystemExit
            return self.open(req, **kwargs)

        self.catalog.return_value = self.empty
        self.http.side_effect = interrupt
        with self.assertRaises(SystemExit):
            self.generate()
        self.assertEqual(len(self.failures()), 1)
        self.assertEqual(self.post.call_count, 1)
        self.sleep.assert_not_called()
        pending = self.remote()
        pending["courses"][self.cid]["booklet_pending"] = True
        self.catalog.side_effect = [pending, self.remote()]
        self.http.side_effect = self.open
        self.http.reset_mock()
        cloud._retry_failed_publications({})
        self.assertTrue(any(c.args[0].full_url.endswith("/finish") for c in self.http.call_args_list))
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.post.call_args.args[0].endswith("/tex"))
        self.assertFalse(self.failures())

    def test_finish_then_offline_never_reports_success_and_retries_tex_only(self):
        self.catalog.side_effect = [self.empty, self.offline, self.offline]
        self.generate()
        self.assertFalse(any("归档完成" in line for line in self.logs))
        self.assertEqual(self.post.call_count, 1)
        self.assertEqual(len(self.failures()), 1)
        self.catalog.side_effect = [self.remote()]
        cloud._retry_failed_publications({})
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.post.call_args.args[0].endswith("/tex"))
        self.assertEqual(self.post.call_args.args[1], b"lecture one")
        self.assertFalse(self.failures())

    def test_stale_online_catalog_needs_fresh_pdf_confirmation(self):
        self.catalog.side_effect = [self.empty, self.empty, self.remote()]
        self.generate()
        self.sleep.assert_called_once_with(2)
        self.assertEqual(self.post.call_count, 2)
        self.assertIn("补传 TeX 1", self.logs[-1])
        self.assertFalse(self.failures())

    def test_concurrent_same_pdf_upload_reloads_catalog_before_source(self):
        self.catalog.side_effect = [self.empty, self.remote()]
        self.post.side_effect = [{"ok": True, "skipped_existing": True, "identical": True}, {"ok": True}]
        self.generate()
        self.assertIn("已有 1 讲", self.logs[-1])
        self.assertIn("补传 TeX 1", self.logs[-1])
        self.assertFalse(self.failures())

    def test_pending_booklet_disappears_from_catalog_is_not_success(self):
        pending = self.remote()
        pending["courses"][self.cid]["booklet_pending"] = True
        self.catalog.side_effect = [pending, {"online": True, "courses": {self.cid: {"lectures": {}}}},
                                    self.offline]
        self.generate()
        self.assertFalse(any("归档完成" in line for line in self.logs))
        self.assertEqual(len(self.failures()), 1)
        self.post.assert_not_called()

    def test_no_scan_without_receipt_and_only_failed_lecture_replays(self):
        other = self.folder.parent / "2026-12-17"
        other.mkdir()
        (other / "notes.pdf").write_bytes(b"%PDF-other")
        cloud._atomic_write_json(other / "pku_meta.json", dict(self.meta, video_id="recording-2"))
        with patch.object(vault, "list_lectures", side_effect=AssertionError("禁止遍历课程")):
            cloud._retry_failed_publications({})
        self.http.assert_not_called()
        self.fail_offline()
        self.catalog.side_effect = [self.empty, self.remote()]
        cloud._retry_failed_publications({})
        self.assertEqual([c.args[1] for c in self.post.call_args_list], [b"%PDF-first", b"lecture one"])
        self.assertFalse(self.failures())

    def test_retry_offline_keeps_marker_then_avoids_different_cloud_version(self):
        self.fail_offline()
        cloud._retry_failed_publications({})
        self.assertEqual(len(self.failures()), 1)
        self.catalog.return_value = self.remote(sha256="a" * 64, needs_replacement=True)
        cloud._retry_failed_publications({})
        self.post.assert_not_called()
        self.assertFalse(self.failures())

    def test_different_cloud_pdf_does_not_receive_candidate_on_retry(self):
        self.fail_offline()
        self.catalog.return_value = self.remote(sha256="a" * 64)
        cloud._retry_failed_publications({})
        self.post.assert_not_called()
        self.assertFalse(self.failures())

    def test_no_upload_to_different_gateway_or_after_course_moved(self):
        self.fail_offline()
        with patch.object(cloud.cfgmod, "gateway_url", return_value="https://another.invalid"):
            cloud._retry_failed_publications({})
        self.http.assert_not_called()
        self.assertFalse(self.failures())
        self.fail_offline()
        cloud._atomic_write_json(pku_sync._course_path(self.cid), dict(self.record, local_course="另一门课"))
        cloud._retry_failed_publications({})
        self.http.assert_not_called()
        self.assertFalse(self.failures())

    def test_unwritable_receipt_does_not_block_delivery_or_immediate_retry(self):
        self.catalog.return_value = self.offline
        with patch.object(cloud, "_atomic_write_json", side_effect=PermissionError):
            self.generate()
        self.sleep.assert_called_once_with(2)
        self.assertTrue(any("无法更新" in line for line in self.logs))
        self.assertEqual(self.pdf.read_bytes(), b"%PDF-first")

    def test_same_quarantined_pdf_is_not_reported_as_shared(self):
        self.catalog.return_value = self.remote(needs_replacement=True)
        self.generate()
        self.assertIn("隔离", self.logs[-1])
        self.assertFalse(any("归档完成" in line for line in self.logs))
        self.assertFalse(self.failures())
        self.post.assert_not_called()
        self.sleep.assert_not_called()

    def test_no_retry_on_rebinding_edit_or_pending_compile(self):
        for path, data in (
            (self.folder / "pku_meta.json", json.dumps(dict(self.meta, pku_course_id="_202_2")).encode()),
            (self.folder / "pku_meta.json", json.dumps(dict(self.meta, video_id="recording-2")).encode()),
            (self.pdf, b"%PDF-edited"), (self.tex, b"new text"), (self.folder / ".publication-pending", b"")
        ):
            with self.subTest(file=path.name):
                original = path.read_bytes() if path.exists() else None
                self.fail_offline()
                path.write_bytes(data)
                cloud._retry_failed_publications({})
                self.http.assert_not_called()
                self.post.assert_not_called()
                self.assertFalse(self.failures())
                if original is None:
                    path.unlink()
                else:
                    path.write_bytes(original)

    def test_binding_change_during_catalog_refresh_stops_upload(self):
        self.fail_offline()

        def change(*args, **kwargs):
            cloud._atomic_write_json(self.folder / "pku_meta.json", dict(self.meta, video_id="recording-2"))
            return self.empty

        self.catalog.side_effect = change
        cloud._retry_failed_publications({})
        self.post.assert_not_called()
        self.assertFalse(self.failures())

    def test_failed_tex_delivery_remains_pending(self):
        self.catalog.return_value = self.remote()
        self.post.return_value = {"ok": False}
        self.generate()
        self.assertEqual(len(self.failures()), 1)
        cloud._retry_failed_publications({})
        self.assertEqual(len(self.failures()), 1)
        self.catalog.return_value = self.remote(has_tex=True)
        cloud._retry_failed_publications({})
        self.assertFalse(self.failures())
        self.assertEqual(self.post.call_count, 3)


if __name__ == "__main__":
    unittest.main()

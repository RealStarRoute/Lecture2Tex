"""Cloud-only study flow with an isolated vault and no network."""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from app import cloud_study, cloud_sync, config, pku_downloader, pku_sync, vault


class CloudStudyTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for ctx in (patch.dict(os.environ, LECTURE_VAULT_DIR=temp.name, L2T_GATEWAY_URL=""),
                    patch.object(config, "runtime_dir", return_value=self.root / ".runtime"),
                    patch.object(pku_downloader, "_TASKS", {})):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_pdf_download_then_video_only_and_reuse(self):
        cid, vid = "_177_1", "vid1"
        recording = dict(video_id=vid, date="2026-12-09", title="physics", teacher="T",
                         play_url="https://example.invalid/play")
        pku_sync.save_course_record(dict(pku_course_id=cid, clean_name="Physics", videos=[recording]))
        with pymupdf.open() as doc:
            doc.new_page().insert_text((32, 40), "[05:19]")
            data = doc.tobytes()
            digest = hashlib.sha256(data).hexdigest()
            cloud_study.index_pdf(doc, digest)
        pdf = self.root / ".runtime" / "sample.pdf"
        pdf.write_bytes(data)
        cat = cloud_study.enrich_catalog({cid: {"lectures": {"k": dict(sha256=digest, **recording)}}})
        self.assertEqual(cat[cid]["lectures"]["k"]["pages"], [[1, 319]])
        with patch.object(cloud_sync, "cloud_settings", return_value=dict(enabled=True, admin_token="")), \
                patch.object(cloud_sync, "fetch_catalog", return_value=dict(courses=cat)), \
                patch.object(cloud_sync, "pull_lecture_pdf", return_value={"path": pdf}) as pull:
            prepared = cloud_study.prepare({}, cid, vid)
            self.assertFalse(prepared["has_video"])
            lid = prepared["id"]
            self.assertEqual(vault.build_vault_reader_payload(lid)["page_times"], [[1, 319]])
            with patch.object(pku_downloader, "_download_mp4",
                              side_effect=lambda url, dest, *_: dest.write_bytes(b"x"*1024)), \
                    patch.object(pku_downloader.threading.Thread, "start", lambda t: t.run()):
                state = pku_downloader.start_stream_download_and_enqueue(
                    pku_course_id=cid, **recording, stream_url="https://example.invalid/movie",
                    jwt="", is_hls=False, enqueue_fn=None)
            self.assertEqual(state["vault_lecture_id"], lid)
            self.assertEqual(pku_downloader.get_downloads_snapshot()[cid+":"+vid]["status"], "ready")
            self.assertTrue(cloud_study.prepare({}, cid, vid)["has_video"])
            self.assertEqual(pull.call_count, 1)
            self.assertFalse(pku_sync.publishable_lectures(cid, pku_sync.load_course_record(cid),
                                                          vault.list_lectures()))

    def test_missing_asr_is_created_once(self):
        folder = self.root / "Physics" / "lecture"
        folder.mkdir(parents=True)
        (folder / "video.mp4").write_bytes(b"video")
        result = {"segments": [{"start": 0, "text": "这是转写的内容"}]}
        with patch.object(cloud_study.transcribe, "extract_audio") as audio, \
                patch.object(cloud_study.transcribe, "transcribe", return_value=result) as transcribe:
            for force in (False, False, True):
                self.assertEqual(cloud_study.distill(folder, "physics", {}, force), [])
            audio.assert_called_once()
            transcribe.assert_called_once()
            self.assertEqual(vault._load_json(folder / "asr.json"), result)

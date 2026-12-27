"""Cloud-only study flow with an isolated vault and no network."""
import hashlib
import os
import tempfile
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor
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

    def test_known_term_conflict_never_autolinks_same_teacher(self):
        candidate = dict(pku_course_id="old", clean_name="物理学", teacher="唐老师", term="2025-2026-1")
        with patch.object(cloud_sync, "load_bindings", return_value={}):
            def match():
                return cloud_sync.match_course("now", "物理学", {"old":candidate},
                                               teacher="唐老师", term="26-27学年第1学期")
            self.assertEqual(match()["reason"], "different_term")
            candidate["term"] = "2026-2027-1"
            self.assertEqual(match()["match_type"], "name_and_teacher")

    def test_undated_title_cannot_override_recording_id(self):
        video = dict(video_id="new", title="第一讲")
        lectures = [dict(video_id="old", title="第一讲", pdf_url="/pdf")]
        hit = lambda: pku_sync._match_cloud_lecture(video, lectures, {"new":video})
        self.assertIsNone(hit())
        video["previous_ids"] = ["old"]
        self.assertEqual(hit(), lectures[0])
        video["previous_ids"] = []
        video["date"] = lectures[0]["date"] = "2026-12-17"
        self.assertEqual(hit(), lectures[0])

    def test_rebind_before_or_during_transfer_preserves_destination(self):
        folder = self.root / "course" / "one"
        folder.mkdir(parents=True)
        (folder / "notes.tex").touch()
        def bind(cid, vid):
            cloud_sync._atomic_write_json(folder / "pku_meta.json",dict(pku_course_id=cid,video_id=vid))
        source = self.root / "a.pdf"
        source.write_bytes(b"old")
        view = dict(cloud_note=dict(remote_course_id="c"),videos=[
            dict(video_id="a",local_lecture=dict(id="course__one"),
                 cloud_lecture=dict(sha256=hashlib.sha256(b"old").hexdigest(),lecture_key="a"))])
        for cid, vid in (("d","a"), ("c","b")):
            bind(cid,vid)
            with patch.object(cloud_sync,"pull_lecture_pdf") as pull, self.assertRaises(ValueError):
                cloud_study.prepare({}, "c", "a",snapshot=view)
            pull.assert_not_called()
            bind("c","a")
            def transfer(*args):
                bind(cid,vid)
                return {"path":source}
            with patch.object(cloud_sync,"pull_lecture_pdf",transfer),self.assertRaises(ValueError):
                cloud_study.prepare({}, "c", "a",snapshot=view)
            self.assertFalse(any(folder.glob("*cloud*")))
        bind("c","old-id")
        with patch.object(pku_sync, "load_course_record",
                          return_value={"videos":[dict(video_id="a",previous_ids=["old-id"])]}):
            self.assertEqual(cloud_study._verify_binding(folder,"c","a")["video_id"],"old-id")

    def test_local_pdf_completed_while_waiting_for_shared_copy(self):
        from app import generation_lease
        folder = self.root / "course" / "one"
        folder.mkdir(parents=True)
        view = dict(videos=[dict(video_id="a",cloud_lecture=dict(sha256="x"))])
        def local_result(*args, **kw):
            (folder / "notes.pdf").write_bytes(b"%PDF-test")
        with patch.object(pku_sync, "build_course_view",return_value=view), \
                patch.object(cloud_sync,"fetch_catalog") as fetch, \
                patch.object(cloud_study,"prepare",side_effect=local_result) as prepare:
            self.assertFalse(generation_lease.reuse({},folder,"c","a"))
            self.assertFalse(generation_lease.reuse({},folder,"c","a"))
            fetch.assert_called_once()
            prepare.assert_called_once()

    def test_other_lecture_can_open_while_sync_waits(self):
        cid = "course"
        a = self.root / cid / "a"
        b = self.root / cid / "b"
        for folder in (a, b):
            folder.mkdir(parents=True)
            cloud_sync._atomic_write_json(folder / "pku_meta.json",
                                          dict(pku_course_id=cid, video_id=folder.name))
        (a / "notes.tex").touch()
        (b / "notes.pdf").write_bytes(b"pdf")
        source = self.root / "sample.pdf"
        source.write_bytes(b"test")
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        view = dict(cloud_note=dict(remote_course_id=cid), videos=[
            dict(video_id=a.name, local_lecture=dict(id=cid+"__"+a.name),
                 cloud_lecture=dict(sha256=digest, lecture_key="a")),
            dict(video_id=b.name, local_lecture=dict(id=cid+"__"+b.name, has_pdf=True))])
        entered, release = threading.Event(), threading.Event()

        def slow_pull(*args):
            entered.set()
            release.wait(5)
            return {"path": source}

        with patch.object(cloud_sync, "pull_lecture_pdf", slow_pull),                 patch.object(pku_sync, "build_course_view", return_value=view) as build,                 ThreadPoolExecutor(2) as pool:
            bg = pool.submit(cloud_study.prepare, {}, cid, a.name, snapshot=view)
            try:
                self.assertTrue(entered.wait(2))
                fg = pool.submit(cloud_study.prepare, {}, cid, b.name)
                self.assertEqual(fg.result(timeout=2)["id"], cid+"__"+b.name)
                build.assert_called_once_with(cid, cached_catalog=True)
            finally:
                release.set()
            bg.result()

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

    def test_startup_download_and_local_booklet(self):
        from app import pdf_tools
        with pymupdf.open() as doc:
            doc.new_page()
            data = doc.tobytes()
        pdf = self.root / "sample.pdf"
        pdf.write_bytes(data)
        catalog = {}
        for cid in ("Physics", "Math"):
            videos = [dict(video_id=k, title=k, date="2026-11-0"+str(i))
                      for i, k in enumerate(("one", "two"), 1)]
            pku_sync.save_course_record(dict(pku_course_id=cid, clean_name=cid, videos=videos))
            catalog[cid] = dict(pku_course_id=cid, lectures={
                v["video_id"]: dict(**v, sha256=hashlib.sha256(data).hexdigest()) for v in videos})
            folder = self.root / cid / "2026-11-01"
            folder.mkdir(parents=True)
            (folder / "notes.pdf").write_bytes(data)
            pku_sync.persist_import(folder, dict(**videos[0], pku_course_id=cid))
        settings = dict(enabled=True, student=True, admin_token="")
        with patch.object(cloud_sync, "cloud_settings", return_value=settings), \
                patch.object(cloud_sync, "fetch_catalog", return_value=dict(courses=catalog)), \
                patch.object(cloud_sync, "pull_lecture_pdf", return_value={"path": pdf}) as pull, \
                patch.object(pdf_tools, "BOOKLET_DIR", self.root / ".booklets"), \
                patch.object(cloud_study.threading.Thread, "start", lambda t: t.run()):
            cloud_study.schedule_downloads({})
            cloud_study.schedule_downloads({})
            self.assertEqual(pull.call_count, 2)
            for cid in catalog:
                self.assertEqual((self.root / cid / "2026-11-02" / "cloud.pdf").read_bytes(), data)
                self.assertFalse((self.root / cid / "2026-11-01" / "cloud.pdf").exists())
                view = pku_sync.build_course_view(cid)
                self.assertEqual(view["cloud_hub"]["publishable_count"], 1)
                self.assertEqual(view["stats"]["generated_count"], 2)
                result = pdf_tools.build_course_booklet(view["local_course_id"], use_tex_front=False)
                self.assertEqual(result["lectures"], 2)

    def test_rescan_when_recordings_change_during_download(self):
        cid = "late"
        first = {"videos": [{"video_id": "a", "cloud_lecture": {"lecture_key": "a"}}], "cloud_note": {}}
        second = {"videos": [{"video_id": "b", "cloud_lecture": {"lecture_key": "b"}}], "cloud_note": {}}
        seen = []

        def on_download(cfg, key, vid, **kwargs):
            seen.append(vid)
            if vid == "a":
                cloud_study.schedule_downloads(cfg, key)

        with patch.object(cloud_sync, "cloud_settings", return_value={"student": True}), \
                patch.object(pku_sync, "load_course_record", return_value=first), \
                patch.object(pku_sync, "build_course_view", side_effect=[first, second]), \
                patch.object(cloud_study, "prepare", side_effect=on_download), \
                patch.object(cloud_study.threading.Thread, "start", lambda t: t.run()):
            cloud_study.schedule_downloads({}, cid)
        self.assertEqual(seen, ["a", "b"])
        self.assertEqual(cloud_study.download_status(cid), {"running": False, "failed": 0})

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

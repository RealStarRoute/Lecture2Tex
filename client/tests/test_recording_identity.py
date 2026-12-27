import base64
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import cloud_study, pku_sync
from launch_client import DesktopActions, _PlayerCapture


class RecordingIdentityTest(unittest.TestCase):
    def test_wrong_recording(self):
        token = base64.urlsafe_b64encode(b'{"hqyCourseId":1,"hqySubId":2}').decode()
        row = dict(play_url="https://example.org/?token=a." + token + ".b", date="2026-12-07")
        source = dict(course_id="1", sub_id="2", sub_title="2026-12-07")
        pku_sync.verify_player(row, source)
        for change in [dict(course_id="3"), dict(sub_id="4"), dict(sub_title="2026-11-30")]:
            with self.assertRaises(ValueError):
                pku_sync.verify_player(row, {**source, **change})

    def test_late_player_reply(self):
        owner = DesktopActions()
        old = _PlayerCapture(owner, threading.Event())
        owner._cap_event = threading.Event()
        new = _PlayerCapture(owner, owner._cap_event)
        for sender, expected in [(old, False), (new, True), (new, False)]:
            self.assertEqual(sender.pku_stream_captured(dict(stream_url="x"))["ok"], expected)

    def test_media_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a/video.mp4"
            other = Path(tmp) / "b/video.mp4"
            for f in (path, other):
                f.parent.mkdir()
                f.write_bytes(b"x" * 2048)
            self.assertFalse(pku_sync.reusable_media(path, {}, {}))
            meta = dict(player_identity=dict(sub_id="2"), media_fingerprint=pku_sync.media_fingerprint(path))
            self.assertTrue(pku_sync.reusable_media(path, {}, meta))
            path.write_bytes(b"y" * 2048)
            self.assertFalse(pku_sync.reusable_media(path, {}, meta))

    def test_only_refresh_downloaded_copy(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cloud_study.vault, "resolve_lecture_dir", return_value=Path(tmp)
        ):
            (Path(tmp) / "cloud_index.json").write_text('{"sha256":"old"}')
            local = dict(has_pdf=True, cloud_copy=True, id="x")
            video = dict(local_lecture=local, cloud_lecture=dict(sha256="new"))
            self.assertTrue(cloud_study._needs_download(video))
            local["cloud_copy"] = False
            self.assertFalse(cloud_study._needs_download(video))

    @patch("app.cred_vault.load_cred", side_effect=lambda: {"saved": True})
    def test_single_login(self, load):
        owner = DesktopActions()
        owner._window = Mock()
        url = owner._window.get_current_url
        url.return_value = "https://course.pku.edu.cn.example.org/webapps/login/"
        self.assertFalse(owner.pku_start_saved_login())
        load.assert_not_called()
        url.return_value = "https://course.pku.edu.cn/webapps/login/"
        self.assertTrue(owner.pku_start_saved_login())
        self.assertFalse(owner.pku_start_saved_login())
        url.return_value = "https://iaaa.pku.edu.cn/iaaa/oauth.jsp"
        self.assertTrue(owner.pku_load_saved_cred()["auto_submit"])
        self.assertFalse(owner.pku_load_saved_cred()["auto_submit"])

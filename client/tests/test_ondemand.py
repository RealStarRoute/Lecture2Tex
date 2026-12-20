"""单文件客户端的硬件分档、按需安装和断点续传。"""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from app import ondemand as od


class OnDemandTest(unittest.TestCase):
    def test_hardware(self):
        self.assertEqual(od.gpu_profile("0, RTX A, 6144, 576.0, 8.6")[-1], 2)
        self.assertEqual(od.gpu_profile("0, RTX A, 8151, 616.56, 12.0")[-1], 6)
        self.assertEqual(od.gpu_profile("0, A, 8151, 616.56, 12.0\n1, B, 16000, 616.56, 12.0"),
                         ("1", "B", 16000, 8))
        for text in ("", "0, A, 4096, 616.56, 8.6", "0, A, 8192, 400, 8.6", "0, A, 8192, 616.56, 7.5"):
            with self.assertRaises(RuntimeError):
                od.gpu_profile(text)

    def test_busy_device(self):
        self.assertEqual(od.gpu_profile("0, A, 16000, 616.56, 8.6, 1024\n1, B, 8192, 616.56, 8.6, 7900")[0], "1")

    def test_no_gpu_uses_only_visual_weights(self):
        import json
        with tempfile.TemporaryDirectory() as tmp, patch.object(od, "ROOT", Path(tmp)), \
                patch.object(od, "CACHE", Path(tmp)), patch.object(od, "enabled", return_value=True), \
                patch.object(od, "detect", side_effect=RuntimeError), \
                patch.object(od, "_install") as install, patch.object(od, "_lock", return_value=MagicMock()), \
                patch.object(od.subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(od.subprocess, "run", return_value=MagicMock(returncode=0)):
            specs = {n: dict(size=1, unpack=1, sha256=n) for n in od.REQUIRED}
            (Path(tmp)/"assets.json").write_text(json.dumps(specs))
            (Path(tmp)/"app_version.txt").write_text("test")
            env = od.ensure("generate")
            self.assertEqual(env["ASR_BACKEND"], "api")
            self.assertEqual(env["ASR_MODE"], "filetrans")
            self.assertEqual(env["L2T_CPU_ONLY"], "1")
            names = [c.args[0] for c in install.call_args_list]
            self.assertIn("cpu", names)
            self.assertIn(od.BOARD_CPU, names)
            self.assertEqual(env["OPENVINO_TELEMETRY_OPTOUT"], "1")
            self.assertNotIn("runtime", names)
            self.assertIn("vision", names)
            self.assertNotIn("models", names)

    def test_optional_board_cpu_install_can_fall_back_but_respects_cancel(self):
        specs = {od.BOARD_CPU: dict(size=1, unpack=1, sha256="hash")}
        log = MagicMock()
        with patch.object(od, "_ready", return_value=False), \
                patch.object(od.shutil, "disk_usage", return_value=MagicMock(free=10 << 30)), \
                patch.object(od, "_install", side_effect=[RuntimeError("offline"), InterruptedError()]) as install:
            od._optional_board_cpu({}, log, None)
            install.assert_not_called()
            od._optional_board_cpu(specs, log, None)
            self.assertIn("offline", log.call_args.args[0])
            with self.assertRaises(InterruptedError):
                od._optional_board_cpu(specs, log, None)

    def test_disabled(self):
        with patch.object(od, "enabled", return_value=False), patch.object(od, "detect") as detect:
            self.assertEqual(od.ensure("generate"), {})
            od.ensure("media")
            detect.assert_not_called()

    def test_media_install_does_not_overwrite_old_tools(self):
        import json
        import zipfile
        from app import transcribe
        for current in (False, True):
            with self.subTest(current=current), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cache = root / ".packages"
                cache.mkdir()
                source = cache / "download"
                with zipfile.ZipFile(source, "w") as archive:
                    for name in od.REQUIRED["media"]:
                        archive.writestr(name, b"current")
                        (root / name).parent.mkdir(parents=True, exist_ok=True)
                        (root / name).write_bytes(b"current" if current else b"old")
                spec = dict(sha256="a"*64, unpack=14)
                (root / "assets.json").write_text(json.dumps({"media": spec}))
                old = root / od.REQUIRED["media"][0]
                before = old.stat().st_ino
                with (patch.object(od, "ROOT", root), patch.object(od, "CACHE", cache),
                      patch.object(od, "enabled", return_value=True),
                      patch.object(od, "_download", return_value=source)):
                    od._install("media", spec, lambda _: None, None)
                    self.assertTrue(od._ready("media", spec))
                    self.assertEqual(old.stat().st_ino, before)
                    self.assertEqual(old.read_bytes(), b"current" if current else b"old")
                    self.assertEqual(od.media_bin() == old.parent, current)
                    self.assertEqual(Path(transcribe._find_ffmpeg()), od.media_bin() / "ffmpeg.exe")
                    self.assertEqual(Path(transcribe._find_ffprobe()), od.media_bin() / "ffprobe.exe")

    def test_media_ready_requires_read_access(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(od, "ROOT", Path(tmp)), \
                patch.object(od, "CACHE", Path(tmp)):
            (Path(tmp) / "media.ready").write_text("abc")
            for name in od.REQUIRED["media"]:
                tool = Path(tmp) / name
                tool.parent.mkdir(parents=True, exist_ok=True)
                tool.write_bytes(b"tool")
            original = Path.open

            def restricted(path, *args, **kwargs):
                if path.name == "ffmpeg.exe":
                    raise PermissionError(path)
                return original(path, *args, **kwargs)

            with patch.object(Path, "open", restricted):
                self.assertFalse(od._ready("media", {"sha256": "abc"}))

    def test_remux_retries_only_denied_launch(self):
        from app import pku_downloader as dl
        with patch.object(dl.time, "sleep"), patch.object(dl.subprocess, "run") as run:
            run.side_effect = [PermissionError(), "started"]
            self.assertEqual(dl._run_remux(["ffmpeg.exe"]), "started")
            run.side_effect = PermissionError()
            with self.assertRaisesRegex(RuntimeError, "拒绝启动"):
                dl._run_remux(["ffmpeg.exe"])

    def test_resume(self):
        spec = dict(sha256=hashlib.sha256(b"abc").hexdigest(), size=3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(od,"CACHE",Path(tmp)), \
                patch("requests.Session") as factory:
            dest = od.CACHE / (spec["sha256"] + ".part")
            dest.write_bytes(b"a")
            get = factory.return_value.__enter__.return_value.get
            response = get.return_value.__enter__.return_value
            response.status_code = 206
            response.headers = {"Content-Range": "bytes 1-2/3"}
            response.iter_content.return_value = [b"bc"]
            self.assertEqual(od._download("media", spec, MagicMock(), None).read_bytes(), b"abc")
            self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=1-2")
            dest.write_bytes(b"xxx")
            with self.assertRaises(RuntimeError):
                od._download("media", spec, MagicMock(), None)
            self.assertFalse(dest.exists())
            dest.write_bytes(b"a")
            response.status_code = 200
            with self.assertRaises(RuntimeError):
                od._download("media", spec, MagicMock(), None)
            self.assertEqual(dest.read_bytes(), b"a")

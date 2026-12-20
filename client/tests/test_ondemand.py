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
            self.assertNotIn("runtime", names)
            self.assertIn("vision", names)
            self.assertNotIn("models", names)

    def test_disabled(self):
        with patch.object(od, "enabled", return_value=False), patch.object(od, "detect") as detect:
            self.assertEqual(od.ensure("generate"), {})
            od.ensure("media")
            detect.assert_not_called()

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

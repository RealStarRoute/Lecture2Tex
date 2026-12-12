"""Windows 安装入口的离线回归测试。"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import setup_client as setup


class SetupTest(unittest.TestCase):
    def test_missing_model_config(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "config.json").touch()
            with self.assertRaisesRegex(ValueError, "config.json"):
                setup.check_snapshot(folder, True)

    def test_repair_only_wsl_cache_links(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "snapshots" / "main"
            folder.mkdir(parents=True)
            file = folder / "config.json"
            file.touch()
            blob = Path(tmp) / "blobs" / ("a" * 40)
            blob.parent.mkdir()
            blob.write_bytes(b"model")
            original = Path.lstat

            def fake_stat(path):
                if path == file:
                    return SimpleNamespace(st_reparse_tag=0xA000001D)
                return original(path)

            with patch.object(Path, "lstat", fake_stat), patch.object(setup.subprocess, "check_output") as link:
                link.return_value = "../../outside/" + blob.name
                with self.assertRaises(ValueError):
                    setup.repair_links(folder)
                self.assertEqual(file.stat().st_size, 0)
                link.return_value = "../../blobs/" + blob.name
                setup.repair_links(folder)
            setup.repair_links(folder)
            self.assertTrue(file.samefile(blob))

    def test_check_does_not_install(self):
        with patch.object(setup, "run") as run:
            setup.prepare(Path(setup.sys.executable), True)
            run.assert_not_called()

    def test_custom_python(self):
        with patch.dict(os.environ, {"ASR_PY": "test env/Scripts/python.exe"}):
            self.assertEqual(setup.interpreter("asr", "ASR_PY"), Path(os.environ["ASR_PY"]))


if __name__ == "__main__":
    unittest.main()

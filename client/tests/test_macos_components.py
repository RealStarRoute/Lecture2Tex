"""验证 Mac 按需安装时的并行、离线复用、取消和可选组件失败。"""
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.name == "posix", "安装锁使用 POSIX flock")
class Components(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        self.addCleanup(sys.path.pop, 0)
        from macos import online
        self.m = online
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, JIXUE_CONFIG_DIR=tmp))
        spec = {g: {} for g in online.GROUPS["generate"]}
        self.enterContext(patch.multiple(online, _manifest=lambda: ("test",spec),
            _sync_engine_modules=lambda _:None, _ready=lambda path:path.exists()))
        self.enterContext(patch.object(online.platform, "machine", return_value="arm64"))

    def test_overlap_and_reuse(self):
        barrier = threading.Barrier(2)
        def install(group, folder, *args):
            if group in ("media","sense"):
                barrier.wait(timeout=4)
            folder.mkdir()
        with patch.object(self.m, "_install", side_effect=install) as calls:
            first = self.m.ensure("generate", lambda _:None, None)
            self.assertIn("JIXUE_SENSE_DIR", first)
            self.assertEqual(first, self.m.ensure("generate",lambda _:None,None))
            self.assertEqual(calls.call_count,6)

    def test_only_optional_failure_can_fall_back(self):
        def failed(group, *args):
            if group == "sense":
                raise RuntimeError("offline")
        with patch.object(self.m,"_install", side_effect=failed):
            self.assertNotIn("JIXUE_SENSE_DIR",self.m.ensure("asr",lambda _:None,None))
        for err in (InterruptedError, RuntimeError):
            with patch.object(self.m,"_install",side_effect=err):
                with self.assertRaises(err):
                    self.m.ensure("generate",lambda _:None,None)

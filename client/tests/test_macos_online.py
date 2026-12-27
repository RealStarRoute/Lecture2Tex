"""通用学生版的首次任务、缓存和脚本回退。仅使用本地模拟组件。"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

CLIENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT))
import server
from app import config, ondemand, pipeline, transcribe


@unittest.skipIf(os.name == "nt", "需要 POSIX 文件锁和符号链接")
class OnlineMacTest(unittest.TestCase):
    def setUp(self):
        from macos import online
        self.online = online
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())) / "记学 资源"
        self.root.mkdir()
        (self.root / "steps").mkdir()
        for name in ("figure_schema.py", "config_center.py"):
            (self.root / "steps" / name).write_bytes(b"# fixture\n")
        self.enterContext(patch.object(online, "_prepare_speech", return_value=None))
        self.home = self.root.parent / "应用支持"
        self.home.mkdir()
        self.enterContext(patch.dict(os.environ, dict(JIXUE_CONFIG_DIR=str(self.home),
                         LECTURE_VAULT_DIR=str(self.home / "课程"), LECTURE_HOSTED_SERVICE="0",
                         L2T_GATEWAY_URL=config.STUDENT_GATEWAY)))
        self.enterContext(patch.multiple(config, CONFIG_PATH=self.home / "config.json"))
        self.enterContext(patch.object(online, "ROOT", self.root))
        self.enterContext(patch.object(ondemand, "ROOT", self.root))
        self.enterContext(patch.object(transcribe, "ASR_API_SCRIPT", self.root / "no-asr.py"))
        self.enterContext(patch.object(pipeline, "RUN_PY", self.root / "no-pipeline.py"))
        self.enterContext(patch.object(online.platform, "machine", return_value="arm64"))
        self.enterContext(patch.object(sys, "platform", "darwin"))
        self.video = self.home / "数学 第一讲.mp4"
        self.video.touch()
        self.script = b"""import os,sys
from pathlib import Path
assert Path.cwd()==Path(__file__).parent
assert os.environ['JIXUE_ENGINE']==str(Path.cwd())
assert ('vision/site' in os.environ['PYTHONPATH']) == ('--audio-only' not in sys.argv)
dest=Path(sys.argv[1])/'build'
dest.mkdir(parents=True)
(dest/'notes.pdf').write_bytes(b'%PDF')
"""
        with ZipFile(self.root / "scripts.zip", "w") as z:
            z.writestr("run_pipeline.py", self.script)
            for name in ("figure_schema.py", "config_center.py"):
                z.writestr("steps/" + name, "# fixture\n")
        spec = {g: {} for g in online.GROUPS["generate"]}
        spec.update(local={}, scripts={"run_pipeline.py": hashlib.sha256(self.script).hexdigest()})
        for name in ("figure_schema.py", "config_center.py"):
            spec["scripts"]["steps/" + name] = hashlib.sha256(b"# fixture\n").hexdigest()
        spec["engine"] = {"package": {"size": 1234, "label": "脚本"}}
        (self.root / "online.json").write_text(json.dumps({"arm64": spec, "shared": {}}))
        self.download = self.enterContext(patch.object(online, "fetch", side_effect=RuntimeError("HTTP 404")))
        online.configure(self.home)
        self.version = self.home / "组件" / online._manifest()[0]

    def test_startup_and_info_offline(self):
        status = server.api_system(config.load())
        self.assertTrue(status["notes_pipeline"] and status["mac_on_demand"] and status["asr_available"])
        self.assertFalse(self.version.exists())
        self.download.assert_not_called()

    def test_first_video_and_reuse(self):
        def install(group, dest, *args):
            if group == "engine":
                return original(group, dest, *args)
            dest.mkdir()
            (dest / "ok").write_bytes(b"ok")
            (dest / ".installed").write_text('{"ok":2}')

        original = self.online._install
        with patch.object(self.online, "_install", side_effect=install) as prepare:
            for i, audio in enumerate([True, False, False]):
                out = self.home / str(i)
                result = pipeline.run_notes(self.video, out, "api", threading.Event(), Mock(), Mock(),
                                            audio_only=audio)
                self.assertEqual(result, out / "build/notes.pdf")
                self.assertEqual((self.version / "vision").exists(), not audio)
            self.assertEqual([c.args[0] for c in prepare.call_args_list],
                             ["media", "tex", "engine", "core", "vision"])
        self.download.assert_not_called()

    def test_desktop_usage_update_reuses_components_and_rolls_back_engine(self):
        online = self.online
        usage, marker = self.root / online.USAGE, self.root / online.USAGE_DIGEST
        usage.parent.mkdir(parents=True)
        marker.parent.mkdir(parents=True)
        old, new = b"# old\n", b"# new\n"
        usage.write_bytes(old)
        manifest = self.root / "online.json"
        doc = json.loads(manifest.read_bytes())
        doc["shared"]["local"] = {online.USAGE: hashlib.sha256(old).hexdigest()}
        del doc["arm64"]["local"]
        manifest.write_text(json.dumps(doc))
        version = self.home / "组件" / online._manifest()[0]
        tex = version / "tex"
        tex.mkdir(parents=True)
        (tex / "ok").write_bytes(b"ok")
        (tex / ".installed").write_text('{"ok":2}')

        def engine():
            return Path(online.ensure("tex", Mock(), None)["JIXUE_ENGINE"])

        first = engine()
        self.assertEqual((first / online.USAGE).read_bytes(), old)
        usage.write_bytes(new)
        with self.assertRaisesRegex(RuntimeError, "用量模块"):
            online._manifest()
        marker.write_text("f" * 64)
        with self.assertRaisesRegex(RuntimeError, "用量模块"):
            online._manifest()
        marker.write_text(hashlib.sha256(new).hexdigest())
        second = engine()
        self.assertEqual(first.parent, second.parent)
        self.assertNotEqual(first, second)
        self.assertEqual((second / online.USAGE).read_bytes(), new)
        (second / online.USAGE).write_bytes(old)
        self.assertEqual((engine() / online.USAGE).read_bytes(), new)
        usage.write_bytes(old)
        marker.unlink()
        with patch.object(online, "_install", side_effect=AssertionError("缓存应可回退")):
            self.assertEqual(engine(), first)
        self.assertEqual((first / online.USAGE).read_bytes(), old)
        self.download.assert_not_called()

    def test_bad_scripts_never_committed(self):
        with ZipFile(self.root / "scripts.zip", "w") as z:
            z.writestr("run_pipeline.py", "damaged")
        _, spec = self.online._manifest()
        self.version.mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, "不一致"):
            self.online._install("engine", self.version / "engine", self.version / "下载",
                                 spec, Mock(), None)
        self.assertFalse((self.version / "engine").exists())

    def test_cancel_before_fetch(self):
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            ondemand.ensure("generate", Mock(), cancel)
        self.download.assert_not_called()

    def test_reject_traversal_in_wheel(self):
        archive = self.root / "wheel"
        with ZipFile(archive, "w") as z:
            z.writestr("../bad.py", b"x")
        with self.assertRaises(ValueError):
            self.online._wheel(archive, self.root / "site", None)
        self.assertFalse((self.root / "bad.py").exists())

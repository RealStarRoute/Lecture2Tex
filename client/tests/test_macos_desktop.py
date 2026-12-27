"""在临时主目录测试 Mac 原生菜单、本地服务与文件位置，无需访问教学网。"""
import inspect
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

CLIENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT))
import launch_client
from app import student_storage
from macos import desktop


class OfflinePackageTests(unittest.TestCase):
    def test_hosted_routes_excluded_and_client_transports_retained(self):
        from macos import build
        from windows import ci_package
        hosted = {"client/app/routes/" + name for name in ci_package.SERVER}
        hosted.add("steps/06_dsh_writer/dsh_worker_server.py")
        clients = {"steps/02_asr/filetrans.py", "steps/06_dsh_writer/remote_dsh_client.py"}
        paths = "\0".join(sorted(hosted | clients)).encode()
        with patch.object(build.subprocess, "check_output", return_value=paths):
            selected = build.source_names()
        self.assertTrue(clients <= selected)
        self.assertFalse(hosted & selected)


class PlayerNavigationTests(unittest.TestCase):
    def test_bounded_same_video_retry(self):
        url = "https://example.invalid/video"
        for waits, late, expected, visits in [
                ([True],False,True,1), ([False],True,True,1),
                ([False,True],False,True,2), ([False,False],False,False,2)]:
            windows, ready = [Mock(), Mock()], Mock()
            factory = Mock(side_effect=windows)
            ready.wait.side_effect = waits
            ready.is_set.return_value = late
            self.assertEqual(launch_client._wait_for_player(factory,url,ready),expected)
            self.assertEqual(factory.call_count, visits)
            for window in windows[:visits]:
                window.load_url.assert_called_once_with(url)
                window.destroy.assert_called_once_with()

    def test_navigation_error_closes_player(self):
        window = Mock()
        window.load_url.side_effect = RuntimeError("navigation failed")
        with self.assertRaises(RuntimeError):
            launch_client._wait_for_player(lambda: window, "test", Mock())
        window.destroy.assert_called_once_with()


class MacDesktopTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home), "USERPROFILE": str(self.home),
                                                 "L2T_GATEWAY_URL": "https://example.invalid"}))
        for name in ("WEBUI_QUEUE_DB", "LECTURE_VAULT_DIR", "LECTURE_HOSTED_SERVICE",
                     "L2T_ON_DEMAND", "LECTURE_USAGE_DB"):
            os.environ.pop(name, None)
        self.support = self.home / "Library/Application Support/记学"
        self.enterContext(patch.multiple(student_storage, ROOT=self.support, PREFS=self.support / "folders.json"))
        self.enterContext(patch.object(sys, "platform", "darwin"))

    def test_startup_ignores_stale_ocr_job_signals_and_keeps_arch_settings(self):
        signals = {"OCR_PASS1_READY": "1", "L2T_CAPTURE_PREVIEW_DIR": "old",
                   "JIXUE_ASR_OCR_BARRIER": "old"}
        for arch, gib, prefetch in (("arm64", 16, "1"), ("arm64", 8, "0"), ("x86_64", 32, "0")):
            with self.subTest(arch=arch, gib=gib), patch.dict(os.environ, signals, OCR_WORKERS="2"), \
                    patch("platform.machine", return_value=arch), \
                    patch.object(os, "sysconf", create=True, side_effect=[gib*1024**2, 1024]):
                desktop.configure(self.home / "Resources")
                self.assertFalse(signals.keys() & os.environ.keys())
                self.assertEqual(os.environ["OCR_WORKERS"], "2")
                self.assertEqual(os.environ["JIXUE_MAC_PREFETCH"], prefetch)
                self.assertEqual(os.environ["SCAN_WORKERS"], "1")
                self.assertEqual(os.environ["ASR_MODE"], "filetrans")

    def test_preferences_and_cache_live_outside_app(self):
        fake = self.home / "样例 记学.app/Contents/Resources"
        (fake / "tex-cache/files").mkdir(parents=True)
        (fake / "tex-cache/files/font").write_text("fixed")
        self.assertEqual(desktop.configure(fake), self.support)
        courses = self.home / "记学/课程资料"
        self.assertEqual(Path(os.environ["LECTURE_VAULT_DIR"]), courses)
        self.assertTrue(courses.is_dir())
        self.assertTrue((self.home / "记学/导出讲义").is_dir())
        cache = Path(os.environ["TECTONIC_CACHE_DIR"]) / "files/font"
        cache.write_text("updated")
        other = self.home / "其他课程"
        other.mkdir()
        student_storage.save_choice("vault", other)
        desktop.configure(fake)
        self.assertEqual(cache.read_text(), "updated")
        self.assertEqual((fake / "tex-cache/files/font").read_text(), "fixed")
        self.assertEqual(Path(os.environ["LECTURE_VAULT_DIR"]), other)
        self.assertFalse((fake / "config.json").exists())
        with patch("subprocess.run") as run:
            launch_client.DesktopActions().pku_storage("open", "vault")
            run.assert_called_once_with(["/usr/bin/open", str(other)], check=True)

    def test_navigation_limits_native_api_and_no_password_file(self):
        actions = launch_client.DesktopActions()
        window = actions._window = Mock()
        api = desktop.bridge(actions, lambda: window)
        self.assertEqual(inspect.getfullargspec(api.pku_storage).args, ["self", "action", "kind"])
        for url in ("https://course.pku.edu.cn/", actions._base + "/#/workspace"):
            window.get_current_url.return_value = url
            self.assertEqual(api.pku_get_last_videolist(), launch_client.PKU_HOME_URL)
        for url in ("https://course.pku.edu.cn.example.org", "http://course.pku.edu.cn",
                    "http://127.0.0.1:83221", "https://iaaa.pku.edu.cn/"):
            window.get_current_url.return_value = url
            with self.assertRaises(PermissionError):
                api.pku_get_last_videolist()
        with self.assertRaises(PermissionError):
            api.pku_save_cred("u", "p")
        self.assertFalse(actions.pku_save_cred("u", "p")["ok"])
        self.assertFalse(actions.pku_load_saved_cred()["saved"])
        self.assertEqual(list(vars(desktop.bridge(actions, lambda: window, player=True))),
                         ["pku_stream_captured"])
        self.assertIn("__L2T_MAC__ = true", launch_client._load_pku_scripts(actions._base)[0])

    @unittest.skipIf(os.name == "nt", "需要 POSIX 子进程")
    def test_boot_local_service_and_worker(self):
        # 仅窗口使用模拟对象，服务和 Worker 走真实解释器。绝不读取正式讲义库。
        webview = Mock()
        window = webview.create_window.return_value
        class Event:
            def __iadd__(self, func):
                return self
        window.events.loaded = Event()
        webview_menu = SimpleNamespace(Menu=lambda title, items: (title, items),
                                       MenuAction=lambda title, action: (title, action),
                                       MenuSeparator=lambda: None)
        def start(**options):
            self.assertEqual(options["gui"], "cocoa")
            self.assertIn("视频加工", [item[0] for item in options["menu"][0][1] if item])
            url = webview.create_window.call_args.args[1]
            self.assertTrue(url.endswith("/#/workspace"))
            base = url.split("/#")[0]
            status = launch_client._get_local_json(base, "/api/vault/status")
            self.assertTrue(status["local_client"])
            self.assertEqual(Path(status["vault_dir"]), self.home / "记学/课程资料")
            with launch_client.OPENER.open(base + "/assets/js/workspace.js", timeout=3) as r:
                self.assertIn(b"notes_api_only", r.read())
            launch_client._post_local_json(base, "/api/config", {"asr": {"initial_prompt": "测试"}})
            self.assertIn("测试", (self.support / "config.json").read_text())
            # 模拟窗口不能先退出并终止尚在初始化的 worker。
            deadline = time.monotonic() + 10
            while not list(self.support.glob("vaults/*/queue.sqlite3")) and time.monotonic() < deadline:
                time.sleep(0.05)

        webview.start.side_effect = start
        with patch.dict(sys.modules, {"webview": webview, "webview.menu": webview_menu}):
            self.assertEqual(launch_client.main(["--port", "19632"]), 0)
        webview.start.assert_called_once()
        self.assertTrue(list(self.support.glob("vaults/*/queue.sqlite3")))

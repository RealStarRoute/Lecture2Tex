# -*- coding: utf-8 -*-
"""客户端强制热更新 + cloud_hub 分发 + 启动失败自动回滚 端到端单元测试。"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import threading
import unittest
import zipfile
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIENT_DIR = ROOT / "client"
for p in (ROOT, CLIENT_DIR, CLIENT_DIR / "windows"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app import updater  # noqa: E402
from cloud_hub import server as hub_server  # noqa: E402
import publish_update  # noqa: E402


def _make_client_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(rel, content)
    return path


class ClientUpdaterE2ETest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.tmp = Path(self.td.name)
        self.hub_dir = self.tmp / "hub_data"
        self.app_root = self.tmp / "JixueRuntime"
        self.app_root.mkdir(parents=True)
        # 模拟初始 v1 客户端与不可被更新触碰的运行库/数据文件
        (self.app_root / "client").mkdir(parents=True)
        (self.app_root / "client" / "launch_client.py").write_text("# v1\n", encoding="utf-8")
        (self.app_root / "client" / "old_only.py").write_text("# obsolete\n", encoding="utf-8")
        (self.app_root / "desktop").mkdir(parents=True)
        (self.app_root / "desktop" / "keep.txt").write_text("do-not-touch", encoding="utf-8")
        (self.app_root / "app_version.txt").write_text("2026.12.13.1\n", encoding="utf-8")
        updater.save_state(self.app_root, {
            "version": "2026.12.13.1",
            "installed_files": ["client/launch_client.py", "client/old_only.py"],
            "boot_trial": False,
        })

        self.store = hub_server.HubStore(self.hub_dir)
        self.admin_token = "test-admin-secret-token"
        self.read_token = "test-read-token"
        os.environ["HUB_QUIET"] = "1"
        self.httpd = hub_server.ThreadingHTTPServer(
            ("127.0.0.1", 0),
            hub_server.make_handler(
                self.store,
                read_token=self.read_token,
                admin_token=self.admin_token,
            ),
        )
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.th = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.th.start()

        self._old_upd_url = os.environ.get("LECTURE_UPDATE_URL")
        os.environ["LECTURE_UPDATE_URL"] = f"{self.base_url}/api/v1/client/latest"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._old_upd_url is None:
            os.environ.pop("LECTURE_UPDATE_URL", None)
        else:
            os.environ["LECTURE_UPDATE_URL"] = self._old_upd_url
        self.td.cleanup()

    def test_publish_mandatory_update_and_boot_ok(self):
        pkg_v2 = _make_client_zip(self.tmp / "v2.zip", {
            "client/launch_client.py": "# v2 updated\n",
            "client/new_feature.py": "# new in v2\n",
            "app_version.txt": "2026.12.14.1\n",
        })

        # 非管理员令牌禁止发布
        import requests
        with self.assertRaises(requests.HTTPError) as ctx:
            publish_update.publish_zip(
                pkg_v2, version="2026.12.14.1",
                hub_url=self.base_url, admin_token=self.read_token,
            )
        self.assertEqual(ctx.exception.response.status_code, 403)

        # 管理员发布成功
        pub = publish_update.publish_zip(
            pkg_v2, version="2026.12.14.1",
            hub_url=self.base_url, admin_token=self.admin_token,
            notes="修复若干问题",
        )
        self.assertTrue(pub["ok"])
        self.assertEqual(pub["release"]["version"], "2026.12.14.1")

        # 客户端执行强制更新（无需 token 即可拉取公开更新）
        seen_progress = []
        res = updater.enforce_update(
            self.app_root,
            progress_cb=lambda pct, d, t, msg: seen_progress.append(pct),
        )
        self.assertTrue(res["updated"])
        self.assertEqual(res["from_version"], "2026.12.13.1")
        self.assertEqual(res["to_version"], "2026.12.14.1")
        self.assertTrue(seen_progress)

        # 新文件到位、旧废弃文件已删、desktop 目录完好无损
        self.assertEqual((self.app_root / "client" / "launch_client.py").read_text(encoding="utf-8"), "# v2 updated\n")
        self.assertTrue((self.app_root / "client" / "new_feature.py").is_file())
        self.assertFalse((self.app_root / "client" / "old_only.py").exists())
        self.assertEqual((self.app_root / "desktop" / "keep.txt").read_text(encoding="utf-8"), "do-not-touch")
        self.assertTrue(updater.load_state(self.app_root)["boot_trial"])

        # 启动成功清除 boot_trial 后，再次检查显示已是最新
        updater.mark_boot_ok(self.app_root)
        self.assertFalse(updater.load_state(self.app_root)["boot_trial"])
        res2 = updater.enforce_update(self.app_root)
        self.assertFalse(res2["updated"])
        self.assertEqual(res2["status"], "up_to_date")

    def test_auto_rollback_on_boot_crash_and_skip_broken_version(self):
        pkg_bad = _make_client_zip(self.tmp / "bad.zip", {
            "client/launch_client.py": "raise RuntimeError('broken v2')\n",
            "client/broken_only.py": "# broken\n",
        })
        publish_update.publish_zip(
            pkg_bad, version="2026.12.14.2",
            hub_url=self.base_url, admin_token=self.admin_token,
        )

        # 应用新版本后不调用 mark_boot_ok（模拟新版本启动即崩溃）
        res = updater.enforce_update(self.app_root)
        self.assertTrue(res["updated"])
        self.assertTrue((self.app_root / "client" / "broken_only.py").is_file())

        # 下次启动检测到 boot_trial 仍为 True → 自动回滚到 2026.12.13.1 并跳过坏版本
        res_after = updater.enforce_update(self.app_root)
        self.assertFalse(res_after["updated"])
        self.assertEqual(res_after["rolled_back"], "2026.12.14.2")
        self.assertEqual(res_after["status"], "skipped_failed_version")
        self.assertEqual(updater.current_version(self.app_root), "2026.12.13.1")
        self.assertEqual((self.app_root / "client" / "launch_client.py").read_text(encoding="utf-8"), "# v1\n")
        self.assertTrue((self.app_root / "client" / "old_only.py").is_file())
        self.assertFalse((self.app_root / "client" / "broken_only.py").exists())

    def test_interrupted_install_and_failed_recovery(self):
        root = self.app_root
        pkg = _make_client_zip(self.tmp/"app.zip", {
            "client/launch_client.py": "v2", "gateway_access.py": "new",
            "eval/asr_terms.py": "new", "lecture2tex.json": "{}"})
        def interrupt(*args):
            (root/"client/launch_client.py").write_text("broken")
            raise KeyboardInterrupt
        with patch.object(updater, "_atomic_extract_zip", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                updater.apply_package(root, pkg, version="2")
        with patch.object(updater, "_atomic_extract_zip", side_effect=OSError):
            with self.assertRaises(OSError):
                updater.recover_failed_boot(root)
        self.assertTrue(updater.load_state(root)["boot_trial"])
        self.assertEqual(updater.recover_failed_boot(root), "2")
        self.assertEqual((root/"client/launch_client.py").read_text(), "# v1\n")
        self.assertIn("client/old_only.py", updater.load_state(root)["installed_files"])

    def test_bootstrap_restarts_stable_after_trial_exit(self):
        with patch.dict(sys.modules, {"recovery": updater}):
            import update_boot
        pkg = _make_client_zip(self.tmp / "trial.zip", {
            "client/launch_client.py": "# v2\n", "app_version.txt": "2026.12.15.1\n",
        })
        calls = []

        def run(cmd, cwd):
            calls.append("--updated" in cmd)
            if len(calls) == 1:
                updater.apply_package(cwd, pkg, version="2026.12.15.1")
                return 42
            if len(calls) == 2:
                return 1
            self.assertEqual((cwd / "client/launch_client.py").read_text(), "# v1\n")
            return 0

        self.assertEqual(update_boot.start(self.app_root, run), 0)
        self.assertEqual(calls, [False, True, False])

    def test_download_via_gateway(self):
        from client import server
        from http.server import ThreadingHTTPServer
        package = _make_client_zip(self.tmp/"pkg.zip", {"client/launch_client.py":"v2"})
        version = "2026.12.16.1"
        publish_update.publish_zip(package, version=version, hub_url=self.base_url, admin_token=self.admin_token)
        with ThreadingHTTPServer(("127.0.0.1", 0), server.Handler) as gateway, patch.dict(
                os.environ, LECTURE_HOSTED_SERVICE="1", L2T_HUB_READ_URL=self.base_url,
                LECTURE_UPDATE_URL=f"http://127.0.0.1:{gateway.server_port}/api/v1/client/latest"):
            threading.Thread(target=gateway.serve_forever, daemon=True).start()
            try:
                result = updater.enforce_update(self.app_root)
                self.assertEqual(result["to_version"], version)
                self.assertEqual((self.app_root/"client/launch_client.py").read_text(), "v2")
            finally:
                gateway.shutdown()

    def test_min_launcher_guard_and_offline_fallback(self):
        pkg_v3 = _make_client_zip(self.tmp / "v3.zip", {
            "client/launch_client.py": "# v3\n",
        })
        publish_update.publish_zip(
            pkg_v3, version="2026.12.15.1",
            hub_url=self.base_url, admin_token=self.admin_token,
            min_launcher=99, notes="升级了 Python 3.12 运行库",
        )
        with self.assertRaises(updater.LauncherUpgradeRequired):
            updater.enforce_update(self.app_root)

        # 离线时不阻断打开已有客户端
        os.environ["LECTURE_UPDATE_URL"] = "http://127.0.0.1:9/api/v1/client/latest"
        offline = updater.enforce_update(self.app_root, check_timeout=1.0)
        self.assertFalse(offline["updated"])
        self.assertEqual(offline["status"], "offline_or_none")

    def test_updater_files_pass_build_online_secret_scan(self):
        pat = re.compile(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----")
        for p in (
            ROOT / "client" / "app" / "updater.py",
            ROOT / "client" / "windows" / "online_start.py",
        ):
            self.assertIsNone(pat.search(p.read_bytes()), f"命中私密扫描规则：{p}")


if __name__ == "__main__":
    unittest.main()

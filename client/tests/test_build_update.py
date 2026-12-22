"""用临时 Git 对象库验证热更新包，测试不修改开发仓库的提交和暂存区。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windows import build_update as builder  # noqa: E402


class BuildUpdateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.repo = root / "repo"
        self.repo.mkdir()
        self.git("init", "-q")
        self.assets = root / "assets.json"
        self.manifest = {name: {"sha256": "a" * 64, "size": 13, "unpack": 42}
                         for name in ("runtime", "models", "media", "tex")}
        self.assets.write_text(json.dumps(self.manifest), encoding="ascii")
        self.out = root / "build" / "client.zip"
        for name in builder.REQUIRED - set(builder.RENAME.values()) | set(builder.RENAME):
            self.write(name)
        self.version = "2026.12.16.2"

    def write(self, name, content=b"original\n"):
        dest = self.repo / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "-c", "core.autocrlf=false", *args], cwd=self.repo,
        ).decode().strip()

    def snapshot(self):
        self.git("add", "-f", "-A")
        return self.git("commit-tree", self.git("write-tree"), "-m", "fixture")

    def build(self, ref):
        return builder.build_update(repo=self.repo, ref=ref, assets=self.assets,
                                    version=self.version, out=self.out)

    def test_snapshot_and_reproducibility(self):
        keep = {"steps/new.py", "steps/abc/prompts/中文.md", "eval/a.py",
                "client/web/js/new.js", "client/app/routes/new.py"}
        drop = {"client/windows/update_boot.py", "client/config.json", "steps/foo/api_config.json",
                "steps/foo/bar.example.json", "steps/foo/tests/any.py", "steps/foo/test_abc.py",
                "steps/guide.md", "steps/test.sh", "steps/diagram.dot", "cloud_hub/server.py",
                "data/lecture.txt", "desktop/recovery.py"}
        for name in keep | drop:
            self.write(name)
        ref = self.snapshot()
        self.git("update-ref", "HEAD", ref)
        self.assertEqual(self.build("HEAD"), ref)
        first = self.out.read_bytes()
        self.write("client/launch_client.py", b"staged")
        self.write("client/windows/verify.py", b"staged")
        self.write("client/windows/online_start.py", b"staged")
        self.git("add", "-A")
        self.write("steps/not_committed.py")
        (self.repo / "client/web/js/new.js").unlink()
        self.build(ref)
        self.assertEqual(first, self.out.read_bytes())
        with zipfile.ZipFile(self.out) as z:
            entries = builder.REQUIRED | keep | {"assets.json", "app_version.txt"}
            self.assertEqual(z.namelist(), sorted(entries))
            for name in builder.REQUIRED | keep:
                self.assertEqual(z.read(name), b"original\n")
            self.assertEqual(z.read("app_version.txt"), (self.version + "\n").encode("ascii"))
            self.assertEqual(json.loads(z.read("assets.json")), self.manifest)

    def test_release_manifest_keeps_student_files_only(self):
        listed = {"client/app/l2t-edge.pem", "steps/06_dsh_writer/AGENTS.md", "eval/cost_report.py"}
        blocked = {"client/app/routes/asr_gateway.py", "client/app/routes/filetrans_api.py",
                   "client/app/routes/dsh_gateway.py", "steps/06_dsh_writer/dsh_worker_server.py",
                   "eval/unpublished.py", "steps/not_for_students.json"}
        for name in listed | blocked | {"steps/new.py", "client/web/new.js"}:
            self.write(name)
        self.write("client/windows/release_files.txt", "\n".join(sorted(listed)).encode())
        ref = self.snapshot()
        self.write("client/windows/release_files.txt", b"eval/unpublished.py")
        self.build(ref)
        with zipfile.ZipFile(self.out) as z:
            self.assertTrue(listed | {"steps/new.py", "client/web/new.js"} <= set(z.namelist()))
            self.assertTrue(blocked.isdisjoint(z.namelist()))

    def test_current_cpu_assets_and_legacy_manifest(self):
        current = self.manifest | {
            "board_cpu_2025_4": self.manifest["runtime"],
            "cpu": self.manifest["runtime"],
            "vision": self.manifest["runtime"] | {"offset": 5, "total": 13, "size": 8},
        }
        raw = json.dumps(current).encode()
        self.write("client/windows/release_assets.json", raw)
        ref = self.snapshot()
        self.build(ref)
        old_input = self.out.read_bytes()
        with zipfile.ZipFile(self.out) as z:
            self.assertEqual(z.read("assets.json"), raw)
        self.assets.write_bytes(raw)
        self.build(ref)
        self.assertEqual(self.out.read_bytes(), old_input)
        for invalid in ({"offset": 3}, {"total": 8}, {"sha256": "invalid"}, {"unexpected": 1}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "assets.json"):
                self.assets.write_text(json.dumps(current | {"vision": current["vision"] | invalid}))
                self.build(ref)
        with self.assertRaisesRegex(ValueError, "assets.json"):
            self.assets.write_text(json.dumps(self.manifest | {"models": self.manifest["models"] | {"size": 99}}))
            self.build(ref)

    def test_missing_required_file(self):
        (self.repo / "client/app/updater.py").unlink()
        with self.assertRaisesRegex(ValueError, "updater.py"):
            self.build(self.snapshot())
        self.assertFalse(self.out.exists())

    def test_secret_detection_preserves_existing_zip(self):
        self.build(self.snapshot())
        previous = self.out.read_bytes()
        for name, secret in [
            ("client/windows/verify.py", b"sk-" + b"x" * 24),
            ("client/windows/online_start.py", b"l2t_a_" + b"x" * 16),
            ("steps/new.py", b"-----BEGIN PRIVATE KEY-----"),
        ]:
            with self.subTest(name=name):
                self.write(name, secret)
                with self.assertRaisesRegex(ValueError, "疑似私密配置") as error:
                    self.build(self.snapshot())
                self.assertNotIn(secret.decode(), str(error.exception))
                self.assertEqual(self.out.read_bytes(), previous)
                self.write(name)

    def test_block_private_paths_and_windows_collisions(self):
        for path in ("client/app/.env", "steps/config.json", "client/app/local.key",
                     "client/web/INDEX.html"):
            with self.subTest(path=path):
                if path.endswith("INDEX.html") and (self.repo / path).exists():
                    continue  # 大小写不敏感的文件系统不能创建这对同名文件。
                self.write(path)
                with self.assertRaises(ValueError):
                    self.build(self.snapshot())
                (self.repo / path).unlink()
                self.assertFalse(self.out.exists())

    def test_block_symlink(self):
        try:
            (self.repo / "client/app/linked.py").symlink_to("config.py")
        except OSError as exc:
            self.skipTest(str(exc))
        with self.assertRaisesRegex(ValueError, "普通文件"):
            self.build(self.snapshot())

    def test_manifest_and_version_validation(self):
        ref = self.snapshot()
        for manifest in ({}, {"other": 1, **self.manifest},
                         {**self.manifest, "runtime": {"size": -1}},
                         {**self.manifest, "tex": {**self.manifest["tex"], "token": "private"}}):
            self.assets.write_text(json.dumps(manifest), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "assets.json"):
                self.build(ref)
        self.assets.write_text(json.dumps(self.manifest), encoding="ascii")
        for version in ("", "../escape", "bad/v", "1..0", "1" * 49):
            self.version = version
            with self.assertRaisesRegex(ValueError, "版本号"):
                self.build(ref)

    def test_client_validator_before_replacement(self):
        ref = self.snapshot()
        with patch.object(builder.updater, "_validate_zip", side_effect=ValueError("已拒绝")):
            with self.assertRaisesRegex(ValueError, "已拒绝"):
                self.build(ref)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.out.parent.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

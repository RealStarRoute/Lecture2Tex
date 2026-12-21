"""Run the publisher with disposable signing keys and a local stand-in for each endpoint."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from deploy import mac_publisher as pub, mac_store


class PublisherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        keys = Path(tmp.name)

        def openssl(*args):
            return subprocess.run(["openssl", *args], check=True, capture_output=True, timeout=10).stdout

        cls.key, cls.other, cls.public = (keys / x for x in ("key", "other", "public"))
        for key in (cls.key, cls.other):
            openssl("genpkey", "-algorithm", "EC", "-pkeyopt", "ec_paramgen_curve:P-256", "-out", key)
        openssl("pkey", "-in", cls.key, "-pubout", "-out", cls.public)
        cls.team = keys / "team"
        openssl("pkey", "-in", cls.other, "-pubout", "-out", cls.team)
        cls.pin = pub.digest(openssl("pkey", "-in", cls.key, "-pubout", "-outform", "DER"))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.state = self.home / "published.json"
        self.directory = self.home / "live"
        self.directory.mkdir()
        self.latest = self.directory / "latest.json"
        self.cfg = dict(gateway="https://gateway.invalid", cert=self.home / "cert",
                        key=self.key, public=self.public, team_public=self.team, openssl="openssl")
        self.enterContext(patch.object(pub, "PUBLIC_KEY", self.pin))
        self.enterContext(patch.object(pub, "TEAM_KEY", pub.mac_update.fingerprint(self.team)))
        self.enterContext(patch.object(pub.mac_update, "OPENSSL", "openssl"))
        self.read = self.enterContext(patch.object(pub.mac_update, "_read", side_effect=self.fetch))
        self.remote = self.enterContext(patch.object(pub, "remote", side_effect=self.store))
        self.assemble = self.enterContext(patch.object(pub.package, "assemble", return_value=b"update"))
        self.base = b"old package"
        self.enterContext(patch.object(pub.package, "BASE", pub.digest(self.base)))
        (self.directory / pub.package.BASE).write_bytes(self.base)
        self.old = pub.sign(self.cfg, dict(channel="mac-1", version=20008,
                                          sha256=pub.package.BASE, size=len(self.base)))
        self.latest.write_bytes(self.old)
        self.commit("a" * 40)

    def commit(self, sha):
        self.head = sha
        self.run = dict(head_sha=sha, head_repository=dict(full_name=pub.student.REPO),
                        event="push", head_branch="main", id=123, status="completed", conclusion="success")
        meta = dict(sha=sha, run=123, base=pub.package.BASE, sha256=pub.digest(b"sources"))
        self.artifact = pub.package.pack({"metadata.json": json.dumps(meta).encode(), "sources.zip": b"sources"})
        self.item = dict(name="student-mac-" + sha, id=7, expired=False,
                         digest="sha256:" + pub.digest(self.artifact))

    def get(self, path, binary=False):
        if path == pub.REF:
            return {"object": {"sha": self.head}}
        if path.startswith("actions/workflows/ci.yml/runs?"):
            return {"workflow_runs": [self.run]}
        if path == "actions/runs/123/artifacts":
            return {"artifacts": [self.item]}
        self.assertEqual((path, binary), ("actions/artifacts/7/zip", True))
        return self.artifact

    def fetch(self, url, cert, limit):
        name = url.rsplit("/", 1)[1]
        self.assertEqual(url, self.cfg["gateway"] + pub.mac_update.PREFIX + name)
        self.assertEqual(cert, self.cfg["cert"])
        data = (self.directory / name).read_bytes()
        self.assertLessEqual(len(data), limit)
        return data

    def store(self, cfg, *args):
        mac_store.store(self.directory, *args)

    def release(self):
        pub.release(self.cfg, self.get, self.state)

    def test_signed_release_skip_and_increment(self):
        self.release()
        self.assemble.assert_called_once_with(self.base, b"sources")
        msg = pub.mac_update.check(self.latest.read_bytes(), self.public)
        self.assertEqual((msg["version"], msg["commit"], msg["run"]), (20010, self.head, 123))
        self.assertEqual((self.directory / msg["sha256"]).read_bytes(), b"update")
        self.assertEqual([c.args[1] for c in self.remote.call_args_list], ["upload", "switch"])
        self.release()
        self.assertEqual(self.assemble.call_count, 1)
        self.commit("b" * 40)
        self.release()
        self.assertEqual(self.remote.call_count, 2)
        self.assertEqual(json.loads(self.state.read_bytes())["sha"], self.head)
        self.commit("c" * 40)
        anchor = self.latest.read_bytes()
        self.cfg["key"] = self.other
        self.assemble.return_value = b"new update"
        self.release()
        self.assertEqual(pub.latest(self.cfg)[1]["version"], 20011)
        self.assertEqual(anchor, self.latest.read_bytes())
        with self.assertRaises(subprocess.CalledProcessError):
            pub.mac_update.check((self.directory / "team.json").read_bytes(), self.public)
        self.commit("d" * 40)
        self.cfg["key"] = self.key
        self.assemble.return_value = b"update by original key"
        self.release()
        self.assertEqual(pub.latest(self.cfg)[1]["version"], 20012)
        self.assertEqual(anchor, self.latest.read_bytes())

    def test_ci_and_artifact_gate(self):
        self.run["conclusion"] = "failure"
        self.release()
        self.run["conclusion"] = "success"
        self.item["expired"] = True
        with self.assertRaises(ValueError):
            self.release()
        self.item["expired"] = False
        self.artifact += b"!"
        with self.assertRaisesRegex(ValueError, "artifact digest"):
            self.release()
        self.commit("b" * 40)
        self.head = "a" * 40
        self.run["head_sha"] = self.head
        self.item["name"] = "student-mac-" + self.head
        with self.assertRaisesRegex(ValueError, "artifact metadata"):
            self.release()
        self.assemble.assert_not_called()
        self.remote.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_superseded_after_upload(self):
        def advance(cfg, *args):
            self.store(cfg, *args)
            self.head = "b" * 40

        self.remote.side_effect = advance
        self.release()
        self.assertEqual(self.remote.call_count, 1)
        self.assertEqual(self.latest.read_bytes(), self.old)
        self.assertFalse(self.state.exists())

    def test_wrong_signing_key_or_invalid_live_signature(self):
        self.cfg["key"] = self.other
        with self.assertRaisesRegex(ValueError, "wrong signing key"):
            self.release()
        self.cfg["key"] = self.key
        self.latest.write_bytes(self.old.replace(b"20008", b"20009"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.release()
        self.remote.assert_not_called()
        self.assertFalse(self.state.exists())

    def test_bad_download_before_switch(self):
        self.read.side_effect = lambda url, *args: (
            b"broken" if url.endswith(pub.digest(b"update")) else self.fetch(url, *args))
        with self.assertRaisesRegex(ValueError, "public package mismatch"):
            self.release()
        self.assertEqual(self.latest.read_bytes(), self.old)
        self.assertFalse(self.state.exists())
        self.read.side_effect = self.fetch
        self.release()
        self.assertEqual(pub.latest(self.cfg)[1]["version"], 20010)

    def test_stale_gateway_after_switch_retries_without_republishing(self):
        self.read.side_effect = lambda url, *args: (
            self.old if url.endswith("/latest.json") else self.fetch(url, *args))
        with self.assertRaisesRegex(ValueError, "gateway manifest mismatch"):
            self.release()
        self.assertFalse(self.state.exists())
        self.assertNotEqual(self.latest.read_bytes(), self.old)
        self.read.side_effect = self.fetch
        self.release()
        self.assertEqual(json.loads(self.state.read_bytes())["version"], 20010)
        self.assertEqual(self.remote.call_count, 2)

    def test_bridge_first_run_team_update_offline_and_rollback(self):
        # 模拟 .app 已通过原公钥验证 20010，并由原应用确认窗口和后台进程。
        update = pub.mac_update
        signed_root = self.home / "热更新" / "20010"
        app = self.home / "记学.app" / "Contents" / "Resources"
        for root in (app, signed_root):
            (root / "client/macos").mkdir(parents=True)
            (root / "client/macos/update.pem").write_bytes(self.public.read_bytes())
        (app / "mac_origin").write_text(self.cfg["gateway"])
        (signed_root / "client/macos/teammate_pub.pem").write_bytes(self.team.read_bytes())
        self.cfg["cert"] = signed_root / "client/app/l2t-edge.pem"
        self.release()
        (signed_root / "manifest").write_bytes(self.latest.read_bytes())
        update.save(signed_root.parent, {"trial": 20010})

        def boot():
            import io
            lock = getattr(update, "_lock", None)
            if lock:
                lock.close()
            return update.select_team(signed_root, app, io.StringIO())

        self.addCleanup(lambda: update._lock.close() if hasattr(update, "_lock") else None)
        self.assertEqual(boot(), signed_root)
        update.confirm(signed_root)
        self.assertEqual(boot(), signed_root)
        self.cfg["key"] = self.other

        def push(n):
            self.commit(n * 40)
            self.assemble.return_value = pub.package.pack({
                path: n.encode() for path in ("client/launch_client.py", "client/server.py", "client/worker.py",
                                              "online.json", "scripts.zip", "client/app/l2t-edge.pem")})
            self.release()

        push("b")
        trial = boot()
        self.assertEqual(trial, signed_root.parent / "team/20011")
        self.assertEqual(boot(), signed_root)  # 上次未确认
        push("c")
        good = boot()
        self.assertEqual(good.name, "20012")
        update.confirm(good)
        self.read.side_effect = OSError("offline")
        self.assertEqual(boot(), good)
        (signed_root / "client/macos/teammate_pub.pem").write_bytes(self.public.read_bytes())
        with self.assertRaisesRegex(ValueError, "团队入口"):
            boot()

    def test_legacy_import_dispatches_team_launcher_once(self):
        import importlib.util
        import shutil
        import sys
        from types import SimpleNamespace
        client = self.home / "20010/client"
        (client / "macos").mkdir(parents=True)
        app = self.home / "app"
        app.mkdir()
        (app / "mac_origin").write_text(self.cfg["gateway"])
        for root in (app, client.parent):
            (root / "client/macos").mkdir(parents=True, exist_ok=True)
            (root / "client/macos/update.pem").write_bytes(self.public.read_bytes())
        (client / "macos/teammate_pub.pem").write_bytes(self.team.read_bytes())
        self.release()
        (client.parent / "manifest").write_bytes(self.latest.read_bytes())
        pub.mac_update.save(self.home, {"good": 20010})
        source = Path(__file__).resolve().parents[1] / "client"
        for name in ("launch_client.py", "macos/mac_update.py"):
            shutil.copyfile(source / name, client / name)
        self.commit("b" * 40)
        self.cfg["key"] = self.other
        self.assemble.return_value = pub.package.pack({
            "client/launch_client.py": b"import sys\ndef main(argv): return sys.path[0], __name__, argv",
            "client/server.py": b"", "client/worker.py": b"", "online.json": b"{}",
            "scripts.zip": b"", "client/app/l2t-edge.pem": b""})
        self.release()
        spec = importlib.util.spec_from_file_location("launch_client", client / "launch_client.py")
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        legacy = SimpleNamespace(__file__=str(app / "client/macos/mac_update.py"))

        def load_updater(*args, **kwargs):
            return {"select_team": pub.mac_update.select_team}

        import runpy
        real_run = runpy.run_path
        self.cfg["cert"] = client / "app/l2t-edge.pem"
        with patch.dict(sys.modules, mac_update=legacy), patch.object(sys, "platform", "darwin"), \
                patch.object(sys, "path", sys.path.copy()), patch.object(
                    runpy, "run_path", side_effect=lambda path: load_updater() if path.endswith(
                        "/mac_update.py") else real_run(path)):
            path, module, args = launcher.main(["--example"])
            self.assertEqual(path, str(self.home / "team/20011/client"))
            self.assertNotEqual(module, "launch_client")
            self.assertEqual(args, ["--example"])
            pub.mac_update._lock.close()

"""Exercise the SSH payload against a disposable Linux directory."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from deploy import mac_store


def sha(data):
    return hashlib.sha256(data).hexdigest()


def manifest(package, **extra):
    doc = dict(channel="mac-1", version=20010, size=len(package), sha256=sha(package),
               signature="c2ln")
    return json.dumps({**doc, **extra}).encode()


class MacStoreTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve() / "mac"
        self.root.mkdir()
        self.latest = self.root / "latest.json"
        self.old = manifest(b"old", version=20008)
        self.latest.write_bytes(self.old)
        self.package = b"mac\x00\xff\n"
        self.digest = sha(self.package)
        self.blob = self.root / self.digest
        self.new = manifest(self.package)
        self.team = self.root / "team.json"
        self.key = sha(b"team key")
        self.bridge = manifest(self.package, team_key=self.key)

    def run_store(self, op, data=b""):
        mac_store.store(self.root, op, sha(self.old), self.digest, data)

    def test_ssh_upload_then_switch(self):
        script = Path(mac_store.__file__).read_text()
        for op, data in (("probe", b""), ("upload", self.package), ("upload", self.package),
                         ("switch", self.new)):
            subprocess.run([sys.executable, "-c", script, str(self.root), op, sha(self.old),
                            self.digest], input=data, check=True, timeout=5)
            self.assertEqual(self.latest.read_bytes(), self.new if op == "switch" else self.old)
        self.assertEqual(self.blob.read_bytes(), self.package)
        for path in (self.latest, self.blob):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
        for op in ("probe", "upload", "switch"):
            with self.assertRaisesRegex(ValueError, "latest changed"):
                self.run_store(op)
        self.assertEqual(self.latest.read_bytes(), self.new)

    def test_reject_invalid_inputs(self):
        for op, data in (("release", b""), ("probe", b"bytes"), ("upload", b"wrong")):
            with self.assertRaises(ValueError):
                self.run_store(op, data)
        for digest in ("../latest.json", self.digest.upper(), self.digest + "\n"):
            with self.assertRaises(ValueError):
                mac_store.store(self.root, "upload", sha(self.old), digest, self.package)
        self.assertFalse(self.blob.exists())
        self.run_store("upload", self.package)
        for change in (dict(version=20008), dict(version=20007), dict(version=True),
                       dict(size=True), dict(size=2), dict(size=33 << 20),
                       dict(channel="mac-2"), dict(sha256=sha(b"other")),
                       dict(signature=""), dict(signature="!!")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_store("switch", manifest(self.package, **change))
        for data in (b'{"version":1,' + self.new[1:], self.new + b" " * 8192):
            with self.assertRaises(ValueError):
                self.run_store("switch", data)
        self.assertEqual(self.latest.read_bytes(), self.old)

    def test_missing_or_changed_package(self):
        with self.assertRaises(FileNotFoundError):
            self.run_store("switch", self.new)
        self.blob.write_bytes(b"x" * len(self.package))
        with self.assertRaisesRegex(ValueError, "package mismatch"):
            self.run_store("switch", self.new)
        with self.assertRaisesRegex(ValueError, "conflicting package"):
            self.run_store("upload", self.package)
        self.assertEqual(self.latest.read_bytes(), self.old)

    def test_unsafe_paths(self):
        link = self.root / "link"
        link.symlink_to(self.root.parent)
        for directory in (Path("mac"), self.root / ".." / "mac", link / "mac"):
            with self.assertRaises((ValueError, OSError)):
                mac_store.store(directory, "probe", sha(self.old), self.digest, b"")
        self.blob.symlink_to(self.latest)
        with self.assertRaises(OSError):
            self.run_store("upload", self.package)
        self.blob.unlink()
        os.mkfifo(self.blob)
        with self.assertRaises(ValueError):
            self.run_store("switch", self.new)
        self.assertEqual(self.latest.read_bytes(), self.old)
        old = self.latest.rename(self.root / "original")
        self.latest.symlink_to(old)
        with self.assertRaises(OSError):
            self.run_store("probe")

    def test_failed_rename_keeps_old_manifest(self):
        self.run_store("upload", self.package)
        with patch.object(mac_store.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            self.run_store("switch", self.new)
        self.assertEqual(self.latest.read_bytes(), self.old)
        self.assertEqual(set(self.root.iterdir()), {self.latest, self.blob})

    def test_only_one_concurrent_switch_wins(self):
        self.run_store("upload", self.package)
        candidates = [manifest(self.package, version=v) for v in range(20010, 20018)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            attempts = [pool.submit(self.run_store, "switch", data) for data in candidates]
            results = [task.exception(timeout=5) for task in attempts]
        self.assertEqual(results.count(None), 1)
        self.assertEqual(self.latest.read_bytes(), candidates[results.index(None)])
        self.assertTrue(all(str(e) == "latest changed" for e in results if e))

    def test_bridge_then_team_only_release(self):
        self.run_store("upload", self.package)
        self.run_store("switch", self.bridge)
        self.assertEqual(self.team.read_bytes(), self.bridge)
        package = b"x" * 9000  # larger than the SSH manifest input limit
        new = manifest(package, version=20011, team_key=self.key)
        script = Path(mac_store.__file__).read_text()
        for op, data in (("team-probe", b""), ("team-upload", package), ("team-switch", new)):
            subprocess.run([sys.executable, "-c", script, str(self.root), op, sha(self.bridge),
                            sha(package)], input=data, check=True, timeout=5)
            self.assertEqual(self.latest.read_bytes(), self.bridge)
        self.assertEqual(self.team.read_bytes(), new)
        for op in ("team-probe", "team-upload", "team-switch"):
            with self.assertRaisesRegex(ValueError, "latest changed"):
                mac_store.store(self.root, op, sha(self.bridge), sha(package), b"")
        with self.assertRaisesRegex(ValueError, "frozen"):
            mac_store.store(self.root, "switch", sha(self.bridge), sha(package), new)
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            mac_store.store(self.root, "team-switch", sha(new), sha(package), new)
        self.assertEqual(self.latest.read_bytes(), self.bridge)
        self.assertEqual(self.team.read_bytes(), new)

    def test_interrupted_bridge_retries_after_seeding(self):
        self.run_store("upload", self.package)
        replace = os.replace

        def interrupt(src, dst, **kwargs):
            if dst == "latest.json":
                raise OSError("interrupted")
            replace(src, dst, **kwargs)

        with patch.object(mac_store.os, "replace", interrupt), self.assertRaises(OSError):
            self.run_store("switch", self.bridge)
        self.assertEqual(self.latest.read_bytes(), self.old)
        self.assertEqual(self.team.read_bytes(), self.bridge)
        with self.assertRaisesRegex(ValueError, "not initialized"):
            self.run_store("team-probe")
        self.run_store("switch", self.bridge)
        self.assertEqual(self.latest.read_bytes(), self.bridge)
        self.assertEqual(self.team.read_bytes(), self.bridge)

    def test_bridge_rejects_wrong_version_conflicting_seed_or_symlink(self):
        self.run_store("upload", self.package)
        later = manifest(self.package, version=20011, team_key=self.key)
        with self.assertRaisesRegex(ValueError, "bridge version"):
            self.run_store("switch", later)
        self.team.write_bytes(later)
        with self.assertRaisesRegex(ValueError, "conflicting team manifest"):
            self.run_store("switch", self.bridge)
        self.assertEqual(self.team.read_bytes(), later)
        self.team.unlink()
        self.team.symlink_to(self.latest)
        with self.assertRaises(OSError):
            self.run_store("switch", self.bridge)
        self.assertEqual(self.latest.read_bytes(), self.old)

    def test_team_requires_pinned_key_and_newer_version_than_both(self):
        self.run_store("upload", self.package)
        for invalid in (self.key.upper(), None, "x"):
            with self.assertRaisesRegex(ValueError, "team key"):
                self.run_store("switch", manifest(self.package, team_key=invalid))
        self.run_store("switch", self.bridge)
        for fields in ({}, {"team_key": sha(b"other")}):
            candidate = manifest(self.package, version=20011, **fields)
            with self.assertRaisesRegex(ValueError, "team key mismatch"):
                mac_store.store(self.root, "team-switch", sha(self.bridge), self.digest, candidate)
        self.assertEqual(self.team.read_bytes(), self.bridge)
        self.team.write_bytes(candidate)
        with self.assertRaisesRegex(ValueError, "team key mismatch"):
            mac_store.store(self.root, "team-probe", sha(candidate), self.digest, b"")
        stale = manifest(self.package, team_key=self.key, version=20009)
        self.team.write_bytes(stale)
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            mac_store.store(self.root, "team-switch", sha(stale), self.digest, self.bridge)
        self.assertEqual(self.team.read_bytes(), stale)

    def test_probe_checks_write_access_without_creating_files(self):
        with patch.object(mac_store.os, "access", return_value=False) as access:
            with self.assertRaisesRegex(ValueError, "not writable"):
                self.run_store("probe")
            self.assertEqual(access.call_args.args[1], os.W_OK)
        self.assertEqual(set(self.root.iterdir()), {self.latest})

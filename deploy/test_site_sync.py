import io
import json
from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from deploy import site_collect as collect, site_sync


def bundle(name, data):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        archive.writestr(name, data)
    return buf.getvalue()


class SiteSyncTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_windows_installer_has_independent_version_and_hash(self):
        data = b"MZ" + bundle("app_version.txt", "2026.12.29.0754.123\n") + bundle("other", "ignored")
        self.assertEqual(collect.win_installer(data), collect.record("2026.12.29.0754.123", data))

    def test_mac_installers_compare_numeric_versions(self):
        for version in ["0.9.0", "0.10.0"]:
            data = bundle("App.app/Contents/Info.plist",
                          plistlib.dumps({"CFBundleShortVersionString": version}))
            (self.root / f"Jixue-macOS-{version}.zip").write_bytes(data)
        self.assertEqual(collect.mac_installer(self.root), collect.record("0.10.0", data))
        (self.root / "Jixue-macOS-0.11.0.zip").write_bytes(data)
        with self.assertRaises(ValueError):
            collect.mac_installer(self.root)

    def test_bridge_team_and_corruption(self):
        def write(name, version, key):
            data = str(version).encode()
            rec = collect.record(version, data)
            (self.root / rec["sha256"]).write_bytes(data)
            (self.root / name).write_text(json.dumps(dict(rec, team_key=key, base="same")))
            return rec
        entry = write("latest.json", 1, "a")
        self.assertEqual(collect.mac_release(self.root), entry)
        write("team.json", 2, "b")
        with self.assertRaises(ValueError):
            collect.mac_release(self.root)
        team = write("team.json", 2, "a")
        self.assertEqual(collect.mac_release(self.root), team)
        (self.root / team["sha256"]).write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            collect.mac_release(self.root)

    @patch("deploy.site_sync.remote")
    def test_failed_collection_never_publishes(self, remote):
        remote.side_effect = ValueError("missing file")
        with self.assertRaises(ValueError):
            site_sync.sync({})
        self.assertEqual(remote.call_count, 1)

    @patch("deploy.site_sync.remote")
    def test_both_sites_receive_only_public_fields(self, remote):
        record = collect.record(1, b"content")
        doc = dict(installer=record, update=record, private="not public")
        remote.side_effect = [json.dumps(dict(win=doc, mac=doc)), "updated", "updated"]
        site_sync.sync({})
        calls = remote.call_args_list[1:]
        self.assertEqual([c.args[1] for c in calls], ["gateway", "website"])
        self.assertEqual(calls[0].args[-1], calls[1].args[-1])
        self.assertNotIn(b"private", calls[0].args[-1])

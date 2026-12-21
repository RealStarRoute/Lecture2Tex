"""用合成的轻量版资源验证 Mac 更新包，无须网络或正式签名材料。"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from deploy import mac_package as mac

TABLE = "steps/06_json_to_tex/table_safety.py"
FIGURE = "steps/06_json_to_tex/figure_numbering.py"
PROMPT = "steps/06_json_to_tex/prompts/notes.zh.txt"
TEX = "steps/07_tex_to_pdf/tex_to_pdf.py"
CHECK = "steps/07_tex_to_pdf/pdf_check.py"
FONT = "client/web/sample.woff2"
CONFIG = "client/app/config.py"


class MacPackageTests(unittest.TestCase):
    def setUp(self):
        names = mac.MAC | mac.COMMON | mac.MODULES | {CONFIG, TABLE, FIGURE, TEX, CHECK}
        files = dict.fromkeys(names, b"# original\r\n")
        pub = "client/macos/teammate_pub.pem"
        files[pub] = (Path(__file__).resolve().parents[1] / pub).read_bytes()
        local = {TEX, CHECK, CONFIG, "gateway_access.py", "client/app/l2t-edge.pem",
                 "steps/02_asr/hotwords-default.txt", "steps/07_tex_to_pdf/warm_cache.tex"}
        self.scripts = {n: files[n] for n in names - local - mac.MODULES if not n.startswith("client/")}
        self.shared = {k: {n: mac.digest(files[n]) for n in group}
                       for k, group in (("local", local), ("scripts", self.scripts))}
        self.base = {n: files[n] for n in names - self.scripts.keys()}
        self.base.update({"scripts.zip": mac.pack(self.scripts), "tex-extra.zip": b"\x00fonts",
                          "online.json": json.dumps({"shared": self.shared}, sort_keys=True).encode(),
                          FONT: b"\xff\r\n\x00"})
        self.src = dict.fromkeys(names, b"# original\n") | {FONT: self.base[FONT], pub: files[pub]}

    def assemble(self):
        base = mac.pack(self.base)
        with patch.object(mac, "BASE", mac.digest(base)):
            return mac.assemble(base, mac.pack(self.src))

    def test_cache_and_pdf_helpers_survive_engine_changes(self):
        changes = {TEX: b"# new\n", TABLE: b"# fixed\n", PROMPT: b"prompt\n"}
        extra = "steps/02_asr/mac_sense.py"
        self.src.update(changes | {extra: b"# new module\n", "client/web/hub.js": b"new"})
        out = mac.unpack(self.assemble())
        for name in {"online.json", "scripts.zip", "tex-extra.zip"} | self.shared["local"].keys():
            self.assertEqual(out[name], self.base[name], name)
        scripts = mac.unpack(out["scripts.zip"])
        for name in (TABLE, FIGURE):
            self.assertEqual(mac.digest(scripts[name]), self.shared["scripts"][name])
        for name, data in changes.items():
            self.assertEqual(out[mac.OVERLAY + name], data.replace(b"\n", b"\r\n"))
        self.assertEqual(out[mac.OVERLAY + extra], self.src[extra])
        self.assertEqual(out["client/web/hub.js"], b"new")

    def test_rebuild_drops_obsolete_overlay_and_preserves_raw_bytes(self):
        original = mac.pack(self.base)
        self.assertEqual(self.assemble(), original)
        self.base[mac.OVERLAY + TEX] = b"# patch\n"
        self.src[TEX] = b"# patch\r\n"
        self.assertEqual(self.assemble(), mac.pack(self.base))
        self.src[TEX] = b"# original\n"
        self.assertEqual(self.assemble(), original)
        self.src[FONT] = b"\xff\n\x00"
        self.assertEqual(mac.unpack(self.assemble())[FONT], self.src[FONT])

    def test_reject_wrong_base_and_damaged_engine(self):
        with self.assertRaisesRegex(ValueError, "wrong Mac base"):
            mac.assemble(mac.pack(self.base), mac.pack(self.src))
        for name, data in ((TEX, b"corrupt"), ("scripts.zip", mac.pack(self.scripts | {TABLE: b"bad"}))):
            with patch.dict(self.base, {name: data}), self.assertRaisesRegex(ValueError, "damaged engine"):
                self.assemble()
        for name in (TABLE, FIGURE, TEX, CHECK):
            shared = json.loads(self.base["online.json"])
            del shared["shared"]["scripts" if name in self.scripts else "local"][name]
            with self.subTest(name=name), patch.dict(self.base, {"online.json": json.dumps(shared).encode()}):
                with self.assertRaisesRegex(ValueError, "incomplete PDF engine"):
                    self.assemble()

    def test_reject_missing_pinned_or_unsafe_inputs(self):
        for name in (TABLE, FIGURE, TEX, CHECK, FONT):
            with self.subTest(name=name), patch.dict(self.src), self.assertRaises(ValueError):
                del self.src[name]
                self.assemble()
        for name in (CONFIG, "client/macos/update.pem", "client/app/l2t-edge.pem", "../bad.py",
                     "client/app/../bad.py", "steps/mac_overlay/a.py", "client/app/.env",
                     "client/app/private.pem", "client/web/SAMPLE.woff2"):
            with self.subTest(name=name), patch.dict(self.src, {name: b"changed"}), self.assertRaises(ValueError):
                self.assemble()

    def test_ci_excludes_non_client_files_and_scans_content(self):
        from client.windows import ci_package as windows
        extra = {"deploy/server.py", "client/app/routes/dsh_gateway.py", "steps/tests/test_unit.py"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(windows, "ROOT", Path(tmp)):
            for name in mac.MAC:
                path = Path(tmp) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(self.src[name])
            out = Path(tmp) / "ci"
            with patch.object(windows, "files", return_value=self.src | dict.fromkeys(extra, b"unused")):
                mac.build(out, "abc", 7)
                self.assertEqual(mac.sources((out / "sources.zip").read_bytes()), self.src)
            bad = self.src | {"client/app/bad.py": b"# BEGIN EXAMPLE " + b"PRIVATE KEY-----"}
            with patch.object(windows, "files", return_value=bad), self.assertRaisesRegex(ValueError, "private"):
                mac.build(out, "abc", 8)

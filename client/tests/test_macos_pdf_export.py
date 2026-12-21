"""复现 Mac 轻量版 20008 的资源布局。只使用已缓存的排版工具和内置脚本。"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

CLIENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT))
from app import config, ondemand, pdf_tools, summary_pdf


@unittest.skipUnless(os.name == "posix", "Mac 安装器使用 POSIX 文件锁")
class MacPDFExport(unittest.TestCase):
    def setUp(self):
        from macos import online
        self.online = online
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = tmp / "Application Support/记学/热更新/20008"
        support = root.parents[1]
        root.mkdir(parents=True)
        self.enterContext(patch.dict(os.environ, JIXUE_CONFIG_DIR=str(support)))
        self.enterContext(patch.object(sys, "platform", "darwin"))
        self.enterContext(patch.object(online.platform, "machine", return_value="arm64"))
        self.enterContext(patch.object(online, "ROOT", root))
        self.enterContext(patch.object(ondemand, "ROOT", root))
        self.enterContext(patch.object(config, "ROOT", root / "client"))
        self.enterContext(patch.object(online, "fetch", side_effect=AssertionError("不应下载组件")))

        # 旧底包只有 07。06 在 scripts.zip，新版编译器在热更新覆盖层。
        compiler = "steps/07_tex_to_pdf/tex_to_pdf.py"
        self.enterContext(patch.object(summary_pdf, "TEX_TO_PDF_SCRIPT", root / compiler))
        old = b'raise AssertionError("old compiler")'
        (root / compiler).parent.mkdir(parents=True)
        (root / compiler).write_bytes(old)
        override = root / "steps/mac_overlay" / compiler
        override.parent.mkdir(parents=True)
        override.write_text("""from pathlib import Path
import sys
steps = Path(__file__).resolve().parents[1]
assert (steps / '06_json_to_tex/table_safety.py').is_file()
assert (steps / '06_json_to_tex/figure_numbering.py').is_file()
output = Path(sys.argv[sys.argv.index('--outdir') + 1])
(output / Path(sys.argv[1]).with_suffix('.pdf').name).write_bytes(b'%PDF-test')
""", encoding="utf8")
        scripts = {}
        with ZipFile(root / "scripts.zip", "w") as z:
            for name in ("figure_schema.py", "config_center.py",
                         "06_json_to_tex/table_safety.py", "06_json_to_tex/figure_numbering.py",
                         "07_tex_to_pdf/pdf_check.py"):
                rel = "steps/" + name
                data = (CLIENT.parent / rel).read_bytes()
                z.writestr(rel, data)
                scripts[rel] = hashlib.sha256(data).hexdigest()
                if "/" not in name:
                    (root / rel).write_bytes(data)
        spec = dict(tex={}, engine={}, scripts=scripts, local={compiler: hashlib.sha256(old).hexdigest()})
        (root / "online.json").write_text(json.dumps(dict(arm64={}, shared=spec)))
        self.cache = support / "组件" / online._manifest()[0]
        tex = self.cache / "tex"
        tex.mkdir(parents=True)
        (tex / "tectonic").write_bytes(b"tool")
        (tex / ".installed").write_text('{"tectonic":4}')
        self.engine = self.cache / online._engine_name()
        self.source = tmp / "_styled_ipad_test.tex"
        self.source.touch()

    def test_first_export_then_reuse_and_repair(self):
        out = self.source.parent
        with patch.object(self.online, "_install", wraps=self.online._install) as install:
            for i in range(3):
                with self.subTest(attempt=i):
                    if i == 2:
                        (self.engine / "steps/06_json_to_tex/table_safety.py").unlink()
                    ok, err = pdf_tools._compile_styled_tex(self.source, out)
                    self.assertTrue(ok, err)
                    self.assertEqual(self.source.with_suffix(".pdf").read_bytes(), b"%PDF-test")
        self.assertEqual([c.args[0] for c in install.call_args_list], ["engine", "engine"])

    def test_incomplete_package_fails_before_subprocess(self):
        manifest = self.online.ROOT / "online.json"
        doc = json.loads(manifest.read_bytes())
        del doc["shared"]["scripts"]["steps/06_json_to_tex/table_safety.py"]
        manifest.write_text(json.dumps(doc))
        cache = self.cache.with_name(self.online._manifest()[0])
        self.cache.rename(cache)
        with self.assertRaisesRegex(RuntimeError, "排版脚本不完整"):
            ondemand.prepare_tex_script(summary_pdf.TEX_TO_PDF_SCRIPT)

    def test_summary_uses_same_engine(self):
        with patch.object(summary_pdf, "_find_tectonic", return_value="tectonic"):
            self.assertEqual(summary_pdf.compile_summary_pdf(self.source), self.source.with_suffix(".pdf"))

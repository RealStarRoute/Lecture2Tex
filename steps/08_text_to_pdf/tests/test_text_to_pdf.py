"""⑧ 只做编译：输入文件必须原样交给 TeX 引擎。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import text_to_pdf as T  # noqa: E402


class PickTexTest(unittest.TestCase):
    def test_prefers_notes_tex(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "notes.tex").write_text("x", encoding="utf-8")
            (d / "other.tex").write_text("y", encoding="utf-8")
            self.assertEqual(T.pick_tex(d).name, "notes.tex")

    def test_single_tex_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "only.tex").write_text("x", encoding="utf-8")
            self.assertEqual(T.pick_tex(d).name, "only.tex")

    def test_missing_engine_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            tex = Path(td) / "notes.tex"
            tex.write_text("x", encoding="utf-8")
            rc, pdf, info = T.compile_tex(tex, Path(td) / "build",
                                          engine="/nonexistent/tectonic")
            self.assertIn(rc, (1, 2))
            self.assertIsNone(pdf)
            self.assertTrue(info)


if __name__ == "__main__":
    unittest.main()

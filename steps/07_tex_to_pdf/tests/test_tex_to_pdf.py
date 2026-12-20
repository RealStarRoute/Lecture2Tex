"""⑧ 只做编译：输入文件必须原样交给 TeX 引擎。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import tex_to_pdf as T  # noqa: E402


class ReviewLayoutTest(unittest.TestCase):
    def test_refit_preserves_markers_and_numbered_equations(self):
        src = (r"\usepackage{graphicx}" + "\n" + r"\begin{document}" + "\n" +
               r"\[a+b+c\]" + "\n" + r"\[x\tag{1}\]" + "\n" + r"\flag{2}")
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 1)
        self.assertIn(r"1.2\linewidth", out)
        self.assertIn(r"\[x\tag{1}\]", out)
        self.assertIn(r"\flag{2}", out)
        self.assertEqual(out.count("a+b+c"), 1)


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


class BadLinesTest(unittest.TestCase):
    def test_warnings_are_not_healed(self):
        out = "\n".join([
            "warning: notes.tex:90: Underfull \\hbox (badness 10000) in paragraph",
            "error: notes.tex:214: Missing $ inserted",
            "! Missing $ inserted.",
            "l.214 |a_",
        ])
        self.assertEqual(T._bad_lines(out), [214])


class StructLineTest(unittest.TestCase):
    def test_environment_lines_are_structural(self):
        for ln in ("\\end{example}", "  \\begin{theorem}[Cauchy]", "\\end{document}"):
            self.assertTrue(T._STRUCT_LINE.match(ln), ln)
        self.assertFalse(T._STRUCT_LINE.match("设 $x$ \\end{example} 之后还有字"))


class RescueDisplayTagsTest(unittest.TestCase):
    def test_single_line_tag_rescued(self):
        src = "$$N_1 \\sin \\theta = m_2 a_2. \\tag{1}$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out,
                         "\\begin{equation}N_1 \\sin \\theta = m_2 a_2.\\tag{1}\\end{equation}")

    def test_autohealed_tag_line_restored(self):
        src = "% [autoheal] $$a_2 = \\frac{g}{2}. \\tag{3}$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out, "\\begin{equation}a_2 = \\frac{g}{2}.\\tag{3}\\end{equation}")

    def test_plain_display_math_untouched(self):
        src = "$$x = y.$$\n正常文字 $$z$$ 行内不匹配"
        self.assertEqual(T._rescue_display_tags(src), src)

    def test_multiline_tag_rescued_without_align_conflict(self):
        src = "$$\nx^2 + y^2 = 1 \\tag{2}\n$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out, "\\begin{equation}\nx^2 + y^2 = 1 \\tag{2}\n\\end{equation}")

    def test_multiline_align_tag_not_touched(self):
        src = "$$\na \\\\\nb \\tag{2}\n$$"
        self.assertEqual(T._rescue_display_tags(src), src)


class ResourceErrorClassificationTest(unittest.TestCase):
    def test_missing_local_figure_is_not_tex_resource_error(self):
        out = "! LaTeX Error: File `pictures/fig_0001_vec.pdf' not found."
        self.assertFalse(T._is_tex_resource_error(out))

    def test_missing_sty_or_font_is_tex_resource_error(self):
        self.assertTrue(T._is_tex_resource_error("! LaTeX Error: File `extarrows.sty' not found."))
        self.assertTrue(T._is_tex_resource_error("Font \\TU/lmr/m/n/10=lmroman10-regular not loadable"))


class ResolvePdfNameTest(unittest.TestCase):
    def test_uses_date_dir_name_for_notes_tex(self):
        tex = Path("/tmp/course/2026-12-09/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "2026-12-09.pdf")

    def test_uses_parent_date_dir_for_audio_notes(self):
        tex = Path("/tmp/course/2026-12-09_2/audio-only/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "2026-12-09_2.pdf")

    def test_falls_back_to_today_for_non_date_dir(self):
        import datetime
        tex = Path("/tmp/course/1/notes.tex")
        today = datetime.date.today().strftime("%Y-%m-%d")
        self.assertEqual(T.resolve_pdf_name(tex), f"{today}.pdf")

    def test_keeps_non_notes_tex_stem(self):
        tex = Path("/tmp/course/2026-12-09/cheatsheet.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "cheatsheet.pdf")

    def test_explicit_pdf_name_overrides(self):
        tex = Path("/tmp/course/2026-12-09/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex, "custom_out"), "custom_out.pdf")

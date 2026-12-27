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
    def test_numeric_aligned_rows(self):
        body = r"""\begin{aligned}
&(12),\ (30),\ (6),
&(1),\ (4),\ (9).
\end{aligned}"""
        self.assertIn(r"(6),\\",T._wrap_numeric_rows(body))
        for bad in [body.replace("(1)","x"),body.replace("(6),","(6)"),body.replace("(6),",r"(6),\\")]:
            self.assertEqual(T._wrap_numeric_rows(bad),bad)

    def test_refit_wraps_only_chain_reported_at_display_end(self):
        body = ("\nv=\\sqrt{\\overline{x^2}}\n"
                "=\\sqrt{\\frac{\\sum_{i=1}^n a_i x_i^2}{\\sum_i a_i}}\n"
                "=\\sqrt{\\frac{2\\times1^2+4\\times2^2+6\\times3^2}{12}}\n"
                "=\\sqrt{\\frac{72}{12}}\n=\\sqrt{6}\\approx 2.45\\ \\text{m/s}.\n")
        head = "\\usepackage{amsmath,graphicx}\n\\begin{document}\n"
        display = r"\[" + body + "\\]\n"
        src = head + display + display
        line = len(src.splitlines())
        out = T._fit_review_copy(src, {line})
        self.assertEqual(out.count(r"\begin{aligned}{}&"), 1)
        self.assertEqual(out.count(r"\\ &\quad{}="), 2)
        self.assertEqual(out.count("\n"), src.count("\n"))
        self.assertIn(body, out)
        self.assertEqual(out.count(r"\sum_{i=1}^n"), 2)
        self.assertEqual(out.count(r"\approx 2.45\ \text{m/s}."), 2)
        self.assertNotIn(r"\begin{aligned}", T._fit_review_copy(src, {line - 1}))
        self.assertNotIn(r"\begin{aligned}", T._fit_review_copy(src.replace("amsmath,", ""), {line}))

    def test_chain_split_preserves_tokens_and_skips_nested_relations(self):
        body = r"f(x)=g(x=0)=\frac{\sum_{i=1}^n a_i}{n}"
        split = T._wrap_equality_chain(body)
        self.assertEqual(split, r"\begin{aligned}{}&f(x)=g(x=0)\\ &\quad{}=\frac{\sum_{i=1}^n a_i}{n}\end{aligned}")
        for body in (r"u=\sum_{k=1}^n u_k", r"x=f(a=b)", r"x=\left(a=b\right)=y",
                     r"x=\begin{matrix}a=b\end{matrix}=y", r"u=v\not=w",
                     r"a=b\stackrel{?}=c", r"x=y==z", r"x=\{a=b\}=z", r"x=y=z("):
            with self.subTest(body=body):
                self.assertEqual(T._wrap_equality_chain(body), body)

    def test_refit_preserves_markers_and_numbered_equations(self):
        src = (r"\usepackage{graphicx}" + "\n" + r"\begin{document}" + "\n" +
               r"\[a+b+c\]" + "\n" + r"\[x\tag{1}\]" + "\n" + r"\flag{2}")
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 1)
        self.assertIn(r"1.2\linewidth", out)
        self.assertIn(r"\[x\tag{1}\]", out)
        self.assertIn(r"\flag{2}", out)
        self.assertEqual(out.count("a+b+c"), 1)

    def test_refit_scales_display_math_with_inner_matrix_and_row_spacing(self):
        src = (
            "\\usepackage{amsmath,graphicx}\n"
            "\\begin{document}\n"
            "\\[\n"
            "U^*HU = \\begin{pmatrix}\n"
            "1 & 0\\\\[4pt]\n"
            "0 & T^*\n"
            "\\end{pmatrix}\n"
            "\\begin{pmatrix}\n"
            "\\lambda_1 & 0\\\\\n"
            "0 & B_1\n"
            "\\end{pmatrix}.\n"
            "\\]\n"
            "\\begin{equation*}\n"
            "f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\end{cases}\n"
            "\\end{equation*}\n"
            "\\end{document}\n"
        )
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 2)
        self.assertEqual(out.count(r"1.35\linewidth"), 2)
        self.assertIn(r"1 & 0\\[4pt]", out)
        self.assertIn(r"\begin{cases}", out)

    def test_refit_skips_unsafe_envs_loose_linebreaks_and_unbalanced_envs(self):
        src = (
            "\\usepackage{amsmath,graphicx}\n"
            "\\begin{document}\n"
            "\\[\n"
            "a \\\\\n"
            "b\n"
            "\\]\n"
            "\\[\n"
            "\\begin{split} a &= b \\\\ c &= d \\end{split}\n"
            "\\]\n"
            "\\[\n"
            "\\begin{pmatrix} 1 & 0 \\end{bmatrix}\n"
            "\\]\n"
            "\\[\n"
            "\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix} \\label{eq:m}\n"
            "\\]\n"
            "\\end{document}\n"
        )
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 0)
        self.assertIn(r"\begin{split}", out)
        self.assertIn(r"\label{eq:m}", out)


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


class ComparisonTableTests(unittest.TestCase):
    def test_wrapped_column_titles(self):
        header = " & 光行差" + " & 运动光源"*6 + r"\\"
        sub = " & 现象" + " & 与反射镜"*6 + r"\\"
        row = "理论" + r" & \(\times\)"*7 + r"\\"
        body = "\n".join([r"\toprule", header, sub, r"\midrule", row, row, r"\bottomrule"])
        result = T._comparison_table(body)
        self.assertIn("光行差现象", result)
        self.assertEqual(result.count("运动光源与反射镜"), 6)
        self.assertEqual(result.count(row), 2)
        self.assertFalse(T._comparison_table(body.replace(sub, "名字"+sub)))

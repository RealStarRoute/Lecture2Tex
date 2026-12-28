#!/usr/bin/env python3
"""pdf_check.py 确定性 PDF 质量检查单元测试。"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "steps/07_tex_to_pdf"))
import pdf_check as PC  # noqa: E402


class PdfCheckTest(unittest.TestCase):
    def test_flow_geometry_does_not_confuse_gallery_or_centered_figure_with_hole(self):
        page = mock.Mock()
        page.rect.width, page.rect.height = 600, 840
        page.get_xobjects.return_value = []
        page.get_text.return_value = [(42,y,156,y+10,"正文") for y in (70,84,98,112)]
        page.get_image_info.return_value = [{"bbox": (390,70,560,245)}]
        self.assertTrue(PC._layout_metrics(page)["beside_image"])
        page.get_image_info.return_value.append({"bbox": (35,140,300,242)})
        self.assertFalse(PC._layout_metrics(page)["beside_image"])
        page.get_image_info.return_value = [{"bbox": (200,70,400,245)}]
        self.assertFalse(PC._layout_metrics(page)["beside_image"])
        self.assertEqual(PC._layout_metrics(page)["largest_gap_pt"],563)

    def test_collision_needs_two_word_centers_and_ignores_touching_caption(self):
        page = mock.Mock()
        page.rect.width, page.rect.height = 600, 840
        page.get_xobjects.return_value = []
        page.get_image_info.return_value = [{"bbox": (390,70,560,245)}]
        page.get_text.return_value = [(400,243,530,258,"图注"),(372,75,392,88,"正文")]
        self.assertFalse(PC._layout_metrics(page)["overlap"])
        with mock.patch.object(PC,"_extract_pdf_pages") as extract:
            for count in (1,2):
                page.get_text.return_value.append((401,90+count*14,456,100+count*14,"重叠"))
                extract.return_value = [{"layout":PC._layout_metrics(page)}]
                self.assertEqual(PC.wrap_collision(None),count == 2)

    def test_dense_chemistry_table_wraps_only_between_formulas(self):
        from tex_to_pdf import _wrap_formula_lists
        cell = r"\(\mathrm{H^{+},\, Li^{+},\, Sn^{4+}}\)"
        table = "\\begin{tabular}{p{6cm}}\n" + cell + "\n\\end{tabular}"
        out = _wrap_formula_lists(table)
        self.assertEqual(out.count(r"\allowbreak"), 2)
        self.assertEqual(out.replace(r"}\)\allowbreak\(\mathrm{", ""), table)
        self.assertEqual(_wrap_formula_lists(out), out)
        self.assertEqual(_wrap_formula_lists(cell), cell)

    def test_styled_figure_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tex = root / "build/_styled_full-red_x.tex"
            tex.parent.mkdir()
            pic = root / "pictures/test.png"
            pic.parent.mkdir()
            fig = r"\includegraphics{pictures/test.png}"
            src = r"\graphicspath{{../}{./}}" + "\n" + fig
            with mock.patch.object(PC, "_extract_pdf_pages", return_value=[]):
                tex.write_text(src, "utf8")
                check = lambda: PC.check_compiled_pdf(tex, root/"out.pdf")["missing_figures"]
                self.assertEqual(check(), ["pictures/test.png"])
                pic.touch()
                self.assertEqual(check(), [])
                tex.write_text(fig, "utf8")
                self.assertEqual(check(), ["pictures/test.png"])

    def test_reader_accepts_packaged_module_or_legacy_name(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = pathlib.Path(td)/"course.pdf"
            pdf.touch()
            for installed in ("pymupdf","fitz"):
                reader = mock.MagicMock()
                page = mock.Mock()
                page.get_text.return_value = "内容"
                page.get_images.return_value = [1, 2]
                reader.open.return_value.__enter__.return_value = [page]
                modules = {"pymupdf":None,"fitz":None,installed:reader}
                with mock.patch.dict(sys.modules, modules):
                    self.assertEqual(PC._extract_pdf_pages(pdf), [dict(page=1,text="内容",images=2)])
                reader.open.assert_called_once()

    def test_missing_figure_reference_needs_rendered_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tex = root/"notes.tex"
            marker = r"图~\ref{03:fig:energy}"
            for src, rendered, failed in [
                (marker,"图 ??",True), (marker,"图 7",False),
                (marker+r"\label{03:fig:energy}","其他问题??",False),
                ("%"+marker,"其他问题??",False),
            ]:
                tex.write_text(src, encoding="utf8")
                pages=[dict(page=1,text=rendered,images=1)]
                with mock.patch.object(PC,"_extract_pdf_pages",return_value=pages):
                    report = PC.check_compiled_pdf(tex,root/"notes.pdf")
                    self.assertEqual(bool(report["unresolved_placeholders"]),failed)

    def test_unreadable_pdf_cannot_pass(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.object(PC, "_extract_pdf_pages", return_value=[]):
            root = pathlib.Path(tmp)
            report = PC.check_compiled_pdf(root/"notes.tex", root/"notes.pdf")
            self.assertFalse(report["ok"])
            self.assertEqual(report["page_count"], 0)

    def test_rejected_pdf_preserves_last_good_copy(self):
        import tex_to_pdf as cli
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tex = root / "notes.tex"
            tex.write_text("%%FIG123%%")
            accepted = root / "notes.pdf"
            accepted.write_bytes(b"previous")
            stage = root / "draft"
            stage.mkdir()
            candidate = stage / accepted.name
            candidate.write_bytes(b"candidate")
            args = mock.Mock(no_logs=True)
            with mock.patch.object(cli, "compile_tex", return_value=(0, candidate, "test")), \
                    mock.patch.object(PC, "_extract_pdf_pages", return_value=[
                        dict(page=1, text="paragraph of reasonable length", images=0)]):
                self.assertEqual(cli._compile_checked(tex, root, stage, args), 1)
            self.assertEqual(accepted.read_bytes(), b"previous")
            self.assertTrue((root/".quality-failed").is_file())

    def test_detects_all_six_issue_categories(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            tex = d / "notes.tex"
            pdf = d / "notes.pdf"
            log = d / "notes.log"
            (d / "pictures").mkdir()
            (d / "pictures/ok.png").write_bytes(b"PNG")
            pdf.write_bytes(b"%PDF-dummy")

            tex.write_text(
                "\\documentclass{ctexart}\n\\begin{document}\n"
                "\\tsmarkcopy{04:37}{\\maketitle}\n"
                "\\section{测试}\n"
                "\\includegraphics{pictures/ok.png}\n"
                "\\includegraphics{pictures/ok.png}\n"
                "\\includegraphics{pictures/missing.png}\n"
                "%%FIG9%%\n"
                "\\paragraph{本节小结}\n总结内容。\n"
                "\\end{document}\n",
                encoding="utf-8",
            )
            log.write_text(
                "Overfull \\hbox (42.5pt too wide) in paragraph at lines 10--12\n"
                "Overfull \\hbox (8.2pt too wide) in paragraph at lines 20--21\n",
                encoding="utf-8",
            )
            fake_pages = [
                {"page": 1, "text": "1\nLecture2Tex DSH Agent\n", "images": 0},
                {"page": 2, "text": "这是一页正常的数学讲义正文，包含定理与完整证明过程。", "images": 1},
                {"page": 3, "text": "3\n", "images": 0},
            ]
            with mock.patch.object(PC, "_extract_pdf_pages", return_value=fake_pages):
                rep = PC.check_compiled_pdf(tex, pdf, log_path=log)

            self.assertFalse(rep["ok"])
            self.assertTrue(rep["first_page_blank"])
            self.assertEqual(rep["blank_pages"], [1, 3])
            self.assertEqual(rep["missing_figures"], ["pictures/missing.png"])
            self.assertEqual(rep["duplicate_figures"], ["pictures/ok.png"])
            self.assertEqual(rep["unresolved_placeholders"], ["%%FIG9%%"])
            self.assertEqual(rep["wrapped_structure_commands"], ["\\maketitle"])
            self.assertGreaterEqual(len(rep["unexpected_summaries"]), 1)
            self.assertEqual(len(rep["severe_overfull_hboxes"]), 1)
            self.assertEqual(rep["severe_overfull_hboxes"][0]["pt"], 42.5)
            self.assertEqual(rep["severe_overfull_hboxes"][0]["lines"], "10--12")
            self.assertIn("10--12", " ".join(rep["warnings"]))

    def test_clean_document_passes(self):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            tex = d / "notes.tex"
            pdf = d / "notes.pdf"
            (d / "pictures").mkdir()
            (d / "pictures/a.png").write_bytes(b"PNG")
            pdf.write_bytes(b"%PDF-dummy")
            tex.write_text(
                "\\documentclass{ctexart}\n\\begin{document}\n"
                "\\maketitle\n"
                "\\section{多元多项式}\n"
                "\\tsmarkcopy{05:00}{设 $f \\in F[x_1,\\dots,x_n]$ 为多元多项式。}\n"
                "\\begin{center}\n"
                "\\includegraphics{pictures/a.png}\n"
                "\\\\[2pt]{\\small\\textbf{图 1}\\quad 示意图}\\label{fig:1}\n"
                "\\end{center}\n"
                "\\end{document}\n",
                encoding="utf-8",
            )
            fake_pages = [
                {"page": 1, "text": "高代讲义标题\n第一节 多元多项式\n设 f 为多元多项式。", "images": 1},
            ]
            with mock.patch.object(PC, "_extract_pdf_pages", return_value=fake_pages):
                rep = PC.check_compiled_pdf(tex, pdf)

            self.assertTrue(rep["ok"], msg=rep["warnings"])
            self.assertFalse(rep["first_page_blank"])
            self.assertEqual(rep["blank_pages"], [])
            self.assertEqual(rep["wrapped_structure_commands"], [])


if __name__ == "__main__":
    unittest.main()

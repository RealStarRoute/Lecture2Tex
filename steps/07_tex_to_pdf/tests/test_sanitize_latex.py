# -*- coding: utf-8 -*-
"""验证 tex_to_pdf._sanitize_known_latex 无损修复未加载命令与孤立 \\end{cases}。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tex_to_pdf


class SanitizeLatexTest(unittest.TestCase):
    def test_width_guard_keeps_source_rows_and_ignores_other_tables(self):
        from unittest.mock import patch
        src = r"""\usepackage{graphicx}
\begin{center}
\begin{tabular}{cc}
a & b\\
\end{tabular}
\end{center}"""
        with patch.dict(tex_to_pdf.os.environ, L2T_GPU_ECONOMY="1"):
            result = tex_to_pdf._fit_centered_tables(src)
            self.assertIn(r"\ifdim\wd0>\linewidth", result)
            self.assertIn(r"a & b\\",result)
            self.assertEqual(len(result.splitlines()),len(src.splitlines()))
            for other in (result,src.replace("graphicx","other"),src.replace("center","figure"),
                          src.replace("a & b",r"\begin{tabular}{c}x\end{tabular} & b")):
                self.assertEqual(tex_to_pdf._fit_centered_tables(other),other)
        with patch.dict(tex_to_pdf.os.environ, L2T_GPU_ECONOMY="0"):
            self.assertEqual(tex_to_pdf._fit_centered_tables(src),src)

    def test_single_bare_subscript_in_chinese_prose(self):
        source = r"第一列，即 e_2；下一列为 \(e_3\)。另见 fig_2 与 \url{file_2}。"
        out = tex_to_pdf._sanitize_known_latex(source)
        self.assertEqual(out,source.replace(" e_2",r" \ensuremath{e_2}"))
        self.assertEqual(tex_to_pdf._sanitize_known_latex(out),out)

    def test_orphan_unit_after_range(self):
        broken = r"约 \(10^{-7}\ \mathrm m\)，孔径 20--30\ \mathrm{nm}\)。"
        fixed = r"约 \(10^{-7}\ \mathrm m\)，孔径 20--30\ \(\mathrm{nm}\)。"
        self.assertEqual(tex_to_pdf._sanitize_known_latex(broken), fixed)
        for valid in [fixed, r"\(30\ \mathrm{nm}\)", "\\(x+\n" + r"30\ \mathrm{nm}\)"]:
            self.assertEqual(tex_to_pdf._sanitize_known_latex(valid), valid)

    def test_replaces_unloaded_textcomp_commands(self):
        src = r"室温 $25$\textcelsius（或 25℃），夹角 30\textdegree，精度 5\textmu m，电阻 10\textohm，误差 \textpm 1。"
        out = tex_to_pdf._sanitize_known_latex(src)
        self.assertIn(r"\ensuremath{^{\circ}\mathrm{C}}", out)
        self.assertIn(r"\ensuremath{^{\circ}}", out)
        self.assertIn(r"\ensuremath{\mu}", out)
        self.assertIn(r"\ensuremath{\Omega}", out)
        self.assertIn(r"\ensuremath{\pm}", out)
        self.assertNotIn(r"\textcelsius", out)
        self.assertNotIn("℃", out)

    def test_rescues_orphan_end_cases_and_keeps_valid_cases(self):
        src = "\n".join([
            r"\begin{cases}",
            r"x = 1 \\",
            r"\end{cases}",
            r"% [autoheal] \end{cases} \implies F=(m_1+m_2)g$",
        ])
        out = tex_to_pdf._sanitize_known_latex(src)
        lines = out.splitlines()
        self.assertEqual(lines[0], r"\begin{cases}")
        self.assertEqual(lines[2], r"\end{cases}")
        self.assertEqual(lines[3], r"$$\implies F=(m_1+m_2)g$$")


if __name__ == "__main__":
    unittest.main()

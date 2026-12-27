# -*- coding: utf-8 -*-
"""验证 tex_to_pdf._sanitize_known_latex 无损修复未加载命令与孤立 \\end{cases}。"""
from __future__ import annotations

import os
import sys
from unittest.mock import patch
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tex_to_pdf


class WideTableTest(unittest.TestCase):
    def test_float_table_fit_preserves_labels_and_escaped_ampersands(self):
        src = (r"\usepackage{graphicx}\begin{table}[htbp]\centering" + "\n"
               r"\begin{tabular}{llcccc}甲 \& 乙 & 1920 & 1 & 2 & 3 & 4 \\" + "\n"
               r"\end{tabular}\caption{数据}\label{tab:data}\end{table}")
        result = tex_to_pdf._fit_centered_tables(src)
        self.assertIn(r"\setlength{\tabcolsep}{3pt}", result)
        self.assertIn(r"\endgroup\caption{数据}\label{tab:data}", result)
        self.assertEqual(result.count(r"甲 \& 乙"),1)
        self.assertEqual(result.count("\n"),src.count("\n"))
        self.assertEqual(tex_to_pdf._fit_centered_tables(result),result)

    def test_index_is_lossless_and_stable(self):
        labels = ["第%d种实验条件" % n for n in range(13)]
        lines = [r"\toprule","理论 & " + " & ".join(labels) + r" \\",r"\midrule"]
        for n in range(6):
            lines.append("模型%d & " % n + " & ".join(
                [r"\(\checkmark\)",r"\(\times\)",r"\(\bigcirc\)"][(n+i)%3]
                for i in range(13)) + r" \\")
        lines.append(r"\bottomrule")
        src = (r"\usepackage{graphicx}\begin{center}\small\begin{tabular}{lccccccccccccc}"
               + "\n".join(lines) + r"\end{tabular}\end{center}")
        result = tex_to_pdf._fit_centered_tables(src)
        self.assertEqual(result, tex_to_pdf._fit_centered_tables(result))
        for i,label in enumerate(labels,1):
            self.assertIn(r"\textbf{"+str(i)+"}~"+label,result)
        for row in lines[3:-1]:
            self.assertEqual(result.count(row),1)
        for change in (r"\multicolumn{2}{c}{A}",r"\&","未知"):
            self.assertNotIn("minipage",tex_to_pdf._fit_centered_tables(
                src.replace(r"\(\times\)",change,1)))


class SanitizeLatexTest(unittest.TestCase):
    def test_display_fence_in_legacy_timestamp(self):
        head = r"\tsmarkcopy{14:37}{可得。}"
        body = "\n" + r"P_b=\frac{184}{365}" + "\n"
        old = head + r"\tsmarkcopy{14:37}{\[}" + body + r"\tsmark{a}{1:14:37}{\]}"
        expected = head + r"\[" + body + r"\]"
        clean = tex_to_pdf._sanitize_known_latex
        self.assertEqual(clean(old), expected)
        self.assertEqual(clean(expected), expected)
        for sample in (r"% \tsmarkcopy{14:37}{\[}", r"\tsmarkcopy{14:37}{\(x+y\)}",
                       r"\begin{verbatim}" + old + r"\end{verbatim}"):
            self.assertEqual(clean(sample), sample)

    def test_scientific_units_in_timed_text_keep_body_and_format(self):
        line = (r"\tsmarkcopy{1:45:21}{氢分子约 8×10^9 s^{-1}，氮气约 9.4×10^3 s^{-1}。}"
                r"\tsmarkcopy{1:45:21}{进入弹道区。}")
        source = r"\textcolor{jxAccent}{\small " + line + "}"
        expected = source.replace("8×10^9 s^{-1}", r"\ensuremath{8\times10^{9}\,\mathrm{s}^{-1}}")
        expected = expected.replace("9.4×10^3 s^{-1}", r"\ensuremath{9.4\times10^{3}\,\mathrm{s}^{-1}}")
        self.assertEqual(tex_to_pdf._sanitize_known_latex(source), expected)
        self.assertEqual(tex_to_pdf._sanitize_known_latex(expected), expected)
        self.assertEqual(tex_to_pdf._sanitize_known_latex("约−1.7 × 10^{−12} m。"),
                         r"约\ensuremath{-1.7\times10^{-12}\,\mathrm{m}}。")

    def test_scientific_notation_leaves_math_code_and_comments_intact(self):
        literal = "8×10^9 s^{-1}"
        for pattern in (r"$@$", r"$$@$$", r"\(@\)", r"\[@\]", r"\begin{align*}@\end{align*}",
                        r"\texttt{@}", r"\ensuremath{@}", r"\verb|@|", r"% @",
                        r"\begin{verbatim}@\end{verbatim}", r"\url{http://example/@}"):
            with self.subTest(pattern=pattern):
                src = pattern.replace("@", literal) + "\n" + r"下一行 3×10^2。"
                self.assertEqual(tex_to_pdf._sanitize_known_latex(src),
                                 src.replace("3×10^2", r"\ensuremath{3\times10^{2}}"))

    def test_width_guard_keeps_source_rows_and_ignores_other_tables(self):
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
            self.assertEqual(tex_to_pdf._fit_centered_tables(src), result)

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

    def test_texttt_arrows_inside_display_math_and_escaped_braces(self):
        src = r"\[\texttt{while (未完成) \{ 思考 \to 行动 \to 观察 \}}.\]"
        fixed = tex_to_pdf._repair_texttt_arrows(src)
        self.assertEqual(fixed, src.replace(r"\to", r"\ensuremath{\to}"))
        self.assertEqual(tex_to_pdf._repair_texttt_arrows(fixed), fixed)

    def test_texttt_mixed_math_macros_and_plain_arrows(self):
        prefix = (r"\texttt{a $\to$ b \(\to\) \ensuremath{\to} \textbf{x} "
                  r"\today \top \string\to \\to \% " + "\n")
        src = prefix + r"c \rightarrow d} $x\to y$"
        self.assertEqual(tex_to_pdf._repair_texttt_arrows(src),
                         prefix + r"c \ensuremath{\rightarrow} d} $x\to y$")

    def test_texttt_skips_literal_and_unbalanced_input(self):
        src = "\n".join([r"% \texttt{x \to y}",
                         r"\verb|\texttt{x \to y}|",
                         r"\begin{verbatim}\texttt{x \to y}\end{verbatim}",
                         r"\begin{lstlisting}", r"\texttt{x \to y}", r"\end{lstlisting}",
                         r"\texttt{x \to y"])
        self.assertEqual(tex_to_pdf._repair_texttt_arrows(src), src)

    def test_centered_tables_fit_in_both_modes_without_changing_rows(self):
        src = (r"\usepackage{graphicx}" + "\n" + r"\begin{center}\small" + "\n"
               r"\begin{tabular}{llll}" + "\n" + r"1 & 2 & 3 & $x\to y$ \\" + "\n"
               r"\end{tabular}\end{center}")
        for mode in ("0", "1"):
            with self.subTest(mode=mode), patch.dict(os.environ, L2T_GPU_ECONOMY=mode):
                fitted = tex_to_pdf._fit_centered_tables(src)
                self.assertIn(r"\ifdim\wd0>\linewidth", fitted)
                self.assertIn(r"1.35\linewidth", fitted)
                self.assertEqual(fitted.count(r"\resizebox"), 1)
                self.assertEqual(fitted.count(r"1 & 2 & 3 & $x\to y$"), 1)
                self.assertEqual(fitted.count("\n"), src.count("\n"))
                self.assertEqual(tex_to_pdf._fit_centered_tables(fitted), fitted)

    def test_skip_complex_wrapped_or_literal_tables_and_missing_package(self):
        tbl = r"\begin{tabular}{lr}x & y\end{tabular}"
        centered = r"\begin{center}" + tbl + r"\end{center}"
        pkg = "\\usepackage{graphicx}\n"
        for src in [centered, "% " + pkg + centered, pkg + "% " + centered,
                    pkg + r"\begin{verbatim}" + centered + r"\end{verbatim}",
                    pkg + centered.replace("{lr}", "{p{2cm}r}"),
                    pkg + centered.replace("x &", r"\footnote{x} &"),
                    pkg + centered.replace(tbl, r"\resizebox{\linewidth}{!}{" + tbl + "}"),
                    pkg + centered.replace("x &", tbl + " &")]:
            with self.subTest(src=src):
                self.assertEqual(tex_to_pdf._fit_centered_tables(src), src)

    def test_only_simple_text_flows_in_display_math_are_fitted(self):
        pre = "\\usepackage{adjustbox}\n"
        flow = r"\[\text{规划}\to\text{执行}\to\text{观察}.\]"
        self.assertEqual(tex_to_pdf._fit_text_flows(flow), flow)
        fixed = tex_to_pdf._fit_text_flows(pre + flow)
        self.assertIn(r"\adjustbox{max width=\linewidth}", fixed)
        self.assertIn(flow[2:-2], fixed)
        self.assertEqual(tex_to_pdf._fit_text_flows(fixed), fixed)
        for untouched in (r"\[x\to y\to z\]", "% " + flow, r"\verb|" + flow + "|",
                          flow.replace("观察", r"\textbf{观察}")):
            self.assertEqual(tex_to_pdf._fit_text_flows(pre + untouched), pre + untouched)

    def test_ctex_symbols_preserve_literal_examples_and_line_numbers(self):
        src = (r"\documentclass[11pt]{ctexart}\usepackage{amsmath,amssymb}" + "\n"
               r"\begin{document}① ② ✓ ⏸ \verb|✓ ⏸|\end{document}")
        fixed = tex_to_pdf._ctex_symbols(src)
        self.assertIn(r"\xeCJKDeclareCharClass{CJK}", fixed)
        self.assertIn(r"① ② \ensuremath{\checkmark}", fixed)
        self.assertIn(r"\verb|✓ ⏸|", fixed)
        self.assertIn(r"\rule", fixed)
        self.assertEqual(tex_to_pdf._ctex_symbols(fixed), fixed)
        self.assertEqual(fixed.count("\n"), src.count("\n"))
        other = src.replace("ctexart", "article")
        self.assertEqual(tex_to_pdf._ctex_symbols(other), other)


if __name__ == "__main__":
    unittest.main()

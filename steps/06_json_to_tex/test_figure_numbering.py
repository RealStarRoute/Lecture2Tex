# -*- coding: utf-8 -*-
"""验证插图全局顺排重编号与紧邻前文「如图 N / 见图 N」引用同步。"""
from __future__ import annotations

import unittest

import figure_numbering as fn


class FigureNumberingTest(unittest.TestCase):
    def test_renumber_out_of_order_and_sync_adjacent_refs(self):
        src = "\n".join([
            r"\section{弹簧系统}",
            r"加力 $F$ 时为初态，如图 3 所示。",
            "",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_a.png}",
            r"\\[2pt]{\small\textbf{图 9}\quad $PPT$：四幅示意图}",
            r"\end{center}",
            "",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_b.png}",
            r"\\[2pt]{\small\textbf{图 7}\quad $PPT$：受力分析}",
            r"\end{center}",
            "",
            r"撤去力 $F$ 后为末态，见图 5。",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_c.png}",
            r"\\[2pt]{\small\textbf{图 11}\quad $PPT$：末态形变}",
            r"\end{center}",
        ])
        before = fn.audit_figures(src)
        self.assertTrue(before["order_broken"])
        self.assertEqual(len(before["adjacent_mismatches"]), 2)

        fixed = fn.renumber_and_sync_figures(src)
        after = fn.audit_figures(fixed)
        self.assertFalse(after["order_broken"])
        self.assertEqual(after["adjacent_mismatches"], [])
        self.assertIn("如图 1 所示", fixed)
        self.assertIn(r"\textbf{图 1}\quad", fixed)
        self.assertIn(r"\textbf{图 2}\quad", fixed)
        self.assertIn("见图 3", fixed)
        self.assertIn(r"\textbf{图 3}\quad", fixed)

    def test_does_not_touch_cross_section_reference(self):
        src = "\n".join([
            r"前面回忆一下如图 99 所示的结论。",
            r"\section{新的一节}",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_a.png}",
            r"\\[2pt]{\small\textbf{图 1}\quad $PPT$：新图}",
            r"\end{center}",
        ])
        fixed = fn.renumber_and_sync_figures(src)
        self.assertIn("如图 99 所示", fixed)

    def test_syncs_post_figure_ref_tikz_and_adds_label(self):
        src = "\n".join([
            r"\section{刚体进动}",
            r"\begin{center}",
            r"\resizebox{.62\linewidth}{!}{\begin{tikzpicture}\end{tikzpicture}}",
            r"\\[2pt]{\small\textbf{图 8}\quad 陀螺示意图}",
            r"\end{center}",
            r"由图 5 可见，进动方向垂直于角动量。",
        ])
        fixed = fn.renumber_and_sync_figures(src)
        self.assertIn(r"\label{fig:1}", fixed)
        self.assertIn("由图 1 可见", fixed)
        self.assertEqual(fn.audit_figures(fixed)["adjacent_mismatches"], [])


if __name__ == "__main__":
    unittest.main()

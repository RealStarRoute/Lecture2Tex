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

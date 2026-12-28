"""Display fractions in ruled lecture tables should not meet the next row."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tex_to_pdf import _space_fraction_rows


SAMPLE = r"""\[
\begin{array}{c|c|c}
\text{气体} & i & \gamma\\ \hline
\text{单原子} & 3 & \dfrac{5}{3}\approx1.67\\[4pt]
\text{双原子} & 5 & \dfrac{7}{5}=1.40\\[4pt]
\text{多原子} & 6 & \dfrac{8}{6}\approx1.33
\end{array}
\]"""


class FractionTableTest(unittest.TestCase):
    def test_only_display_fraction_rows_gain_clearance(self):
        src = SAMPLE.replace(r"\dfrac{7}",r"\frac{7}")
        spaced = _space_fraction_rows(src)
        pad = r"\rule[-1.14em]{0pt}{2.60em}"
        self.assertEqual(spaced.count(pad),2)
        self.assertIn("\\hline\n"+pad,spaced)
        self.assertIn(pad+r"\text{多原子}",spaced)
        self.assertEqual(spaced.replace(pad,""),src)
        self.assertEqual(_space_fraction_rows(spaced),spaced)

    def test_no_change_to_special_layout_or_literals(self):
        for src in (SAMPLE.replace(r"\hline",""),
                    SAMPLE.replace("[4pt]","[-1pt]"),
                    SAMPLE.replace("气体",r"\begin{array}{c}x\end{array}"),
                    SAMPLE.replace(r"\text{气体}",r"\multicolumn{1}{c}{气体}"),
                    r"\begin{verbatim}"+SAMPLE+r"\end{verbatim}"):
            with self.subTest(src=src):
                self.assertEqual(_space_fraction_rows(src),src)

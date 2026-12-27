"""两次独立代入同一个正数加法和分式。"""
from decimal import localcontext
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import arithmetic_cues, repair_scientific_chains


FIRST = r"""\section{用乘积计算}
\[\bar F_{\mathrm N}=mg+\frac{m\sqrt{2gh}}{\tau}.\]
代入 \(m=0.3\,\mathrm t=300\,\mathrm{kg}\)、\(h=1.5\,\mathrm m\)，取 \(g=9.8\,\mathrm{m/s^2}\)，得
当 \(\tau=0.1\,\mathrm s\) 时，
\[
\bar F_{\mathrm N}\approx 2.94\times 10^3+\frac{300\times 5.42}{0.1}
\approx 1.92\times 10^4\,\mathrm N.
\]
当 \(\tau=0.01\,\mathrm s\) 时，
\[
\bar F_{\mathrm N}\approx 2.94\times 10^3+\frac{300\times 5.42}{0.01}
\approx 1.66\times 10^5\,\mathrm N.
\]"""

SECOND = r"""\section{先合并分子}
\[(\bar F_{\mathrm N}-mg)\tau=m\sqrt{2gh},\qquad
\bar F_{\mathrm N}=mg+\frac{m\sqrt{2gh}}{\tau}.\]
\tsmarkcopy{22:10}{代入 \(m=0.3\text{ t}=300\text{ kg}\)、\(h=1.5\text{ m}\)、\(g=9.8\text{ m/s}^2\)，得}
\tsmarkcopy{22:18}{当 \(\tau=0.1\text{ s}\) 时，}
\[
\bar F_{\mathrm N}=mg+\frac{m\sqrt{2gh}}{\tau}
\approx 2.94\times 10^3+\frac{1.63\times 10^3}{0.1}
\approx 1.92\times 10^5\text{ N}.
\]
\tsmarkcopy{22:26}{当 \(\tau=0.01\text{ s}\) 时，}
\[
\bar F_{\mathrm N}\approx 2.94\times 10^3+\frac{1.63\times 10^3}{0.01}
\approx 1.9\times 10^6\text{ N}.
\]"""

POWER = r"""\subsection{平均功率}
\[P=A+\frac{B}{t}.\]
代入 \(A=560\mathrm{W}\)、\(B=1200\mathrm{J}\)，得
当 \(t=0.4\mathrm s\) 时，
\[P=560+\frac{12\cdot 100}{0.4}\approx 3.56\cdot 10^{3}\mathrm W.\]
当 \(t=0.2\mathrm s\) 时，
\[P=560+\frac{12\cdot 100}{0.2}\approx 6.56\cdot 10^{3}\mathrm W.\]"""


class RepeatedSumsTest(unittest.TestCase):
    def test_recheck_both_figures_and_retain_source_results(self):
        for newline in ("\n", "\r\n"):
            text = (FIRST+"\n\n"+SECOND).replace("\n", newline)
            with localcontext() as ctx:
                ctx.prec = 3
                result, events = repair_scientific_chains(text)
            self.assertEqual([e["status"] for e in events], ["fixed","fixed"])
            self.assertEqual([e["line"] for e in events],
                             [i for i,s in enumerate(text.splitlines(), 1) if r"\text{ N}" in s])
            self.assertIn(r"1.92\times 10^4\text{ N}", result)
            self.assertIn(r"1.66\times 10^5\text{ N}", result)
            self.assertIn(r"原列数值分别为 \(1.92\times 10^5\text{ N}\)、\(1.9\times 10^6\text{ N}\)", result)
            self.assertIn(newline+r"\noindent ", result)
            self.assertEqual(result.count("tsmarkcopy"), text.count("tsmarkcopy"))
            self.assertEqual(repair_scientific_chains(result), (result, []))
            self.assertEqual(arithmetic_cues(result), "")

    def test_other_formula_variables_units_and_exponent_direction(self):
        other = POWER.replace(r"12\cdot 100", r"1.20\times 10^3").replace(r"\cdot 10^{3}", r"\cdot 10^{2}")
        text = POWER + "\n" + other
        out, events = repair_scientific_chains(text)
        self.assertEqual(len(events), 2)
        self.assertEqual(out.count(r"3.56\cdot 10^{3}"), 2)
        self.assertEqual(out.count(r"6.56\cdot 10^{3}"), 2)

    def test_only_cue_if_unconfirmed(self):
        result, events = repair_scientific_chains(SECOND)
        self.assertEqual(result, SECOND)
        self.assertEqual([e["status"] for e in events], ["pending","pending"])
        self.assertIn("1.9240E+4 N", arithmetic_cues(SECOND))
        self.assertIn("1.6594E+5 N", arithmetic_cues(SECOND))

    def test_ambiguous_or_untrusted_does_not_edit_either_row(self):
        for old, new in [
            (r"\tau=0.1",r"\tau=0.2"), ("0.01}", "0.02}"), ("1.63", "1.64"),
            (r"\text{ N}",r"\text{ kN}"), (r"\text{ s}",r"\text{ ms}"), ("2.94", "2.90"),
            ("1.5", "1.6"), ("300","310"),("9.8", "9.7"), ("2gh", "4gh"),
            (r"\bar F", r"\bar H"), ("先合并", "错误示范：先合并"), ("代入", "板书代入"),
            (r"\approx 1.92",r"\approx 9.94"), (r"\approx 1.9\times 10^6",r"\approx 1.66\times 10^5"),
            (r"1.63\times", r"\input{data}\times"), ("0.01}", "0}"), ("0.1}", r"0.1} + x"),
            (r"\approx 1.92", r"\sim 1.92"), (r"\approx 1.92", r"\approx -1.92")]:
            self.assertIn(old, SECOND)
            text = FIRST + "\n" + SECOND.replace(old, new, 1)
            with self.subTest(change=(old, new)):
                self.assertEqual(repair_scientific_chains(text)[0], text)
        for text in [FIRST.replace("1.66","1.67")+"\n"+SECOND, FIRST+"\n"+SECOND+"\n"+FIRST,
                     FIRST+"\n"+SECOND+"\n"+r"再用 \(1.9\times 10^6\) 计算。",
                     FIRST+"\n\\begin{exercise}\n"+SECOND+"\n\\end{exercise}"]:
            self.assertEqual(repair_scientific_chains(text)[0], text)


if __name__ == "__main__":
    unittest.main()

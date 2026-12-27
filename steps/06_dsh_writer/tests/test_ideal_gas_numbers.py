"""理想气体显式代入与下游独立佐证。"""
from decimal import localcontext
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import arithmetic_cues, repair_scientific_chains


MASS = r"""\section{理想气体}
\begin{example}
质量为 \(0.10\,\mathrm{kg}\)，压强为 \(10\times10^5\,\mathrm{Pa}\)，求体积及剩余质量。
\end{example}
\tsmarkcopy{12:02}{摩尔质量为 \(M=0.032\,\mathrm{kg/mol}\)。}
\[
V=\frac{mRT}{Mp}
=\frac{0.10\times8.31\times(273+47)}{0.032\times10\times10^5}
\approx 8.31\times10^{-2}\,\mathrm{m^3}.
\]
\tsmarkcopy{12:03}{随后 \(p'=\frac58 p\)，由状态方程}
\[
m'=\frac{Mp'V}{RT'}
=\frac{0.032\times\frac58\times10\times10^5\times8.31\times10^{-2}}{8.31\times300}
\approx 6.67\times10^{-2}\,\mathrm{kg}.
\]"""

MOLES = r"""由理想气体状态方程
\[
V_1=\dfrac{nRT}{p}
=\dfrac{0.5\cdot8.314\cdot300}{100000}
\simeq 1.2471\cdot10^{-3}\,\text{m}^{3}.
\]
另一状态的物质的量
\[
n_2=\dfrac{V_1 p_2}{R T_2}
=\dfrac{1.2471\cdot10^{-3}\cdot50000}{8.314\cdot300}
=2.50\cdot10^{-1}\,\mathrm{mol}.
\]"""


class IdealGasNumbers(unittest.TestCase):
    def test_explicit_volume_and_next_mass_only(self):
        for text in (MASS, MASS.replace(r"\frac58", r"\frac{5}{8}").replace("\n", "\r\n")):
            with self.subTest(), localcontext() as ctx:
                ctx.prec = 3
                out, events = repair_scientific_chains(text)
                self.assertEqual(out, text.replace(r"8.31\times10^{-2}", r"8.31\times10^{-3}"))
                self.assertEqual([(e["line"], e["status"]) for e in events], [(9,"fixed"),(14,"fixed")])
                self.assertEqual(repair_scientific_chains(out)[0], out)
                self.assertEqual(arithmetic_cues(out), "")

    def test_different_molar_form_factor_order_symbols_and_exponent_direction(self):
        out, events = repair_scientific_chains(MOLES)
        self.assertEqual(out, MOLES.replace("10^{-3}", "10^{-2}"))
        self.assertEqual(len(events), 2)

    def test_isolated_substitution_is_only_a_cue(self):
        source = MASS.split(r"\tsmarkcopy{12:03}")[0]
        self.assertEqual(repair_scientific_chains(source)[0], source)
        cue = arithmetic_cues(source)
        self.assertIn("L9", cue)
        self.assertIn("8.3100E-3", cue)
        self.assertNotIn("tsmarkcopy", cue)
        self.assertNotIn("8.3100E-3", arithmetic_cues(source.replace("Mp}", "MpV}")))

    def test_converted_volume_reused_in_text_is_not_a_safe_pair(self):
        for value in (r"0.0831\,\mathrm{m}^3", r"83.1\,\mathrm L", "83.1 升",
                      "83100 毫升", r"83100\,\mathrm{cm^{3}}"):
            with self.subTest(value=value):
                text = MASS + "\n" + r"故原容积为 \(" + value + r"\)。"
                self.assertEqual(repair_scientific_chains(text)[0], text)

    def test_abort_both_on_conflict_or_unsupported_input(self):
        for old, new in [
                ("6.67", "6.60"), ("6.67", "5.31"), ("0.10\\,", "0.20\\,"),
                (r"10\times10^5\,", r"10\times10^4\,"),
                ("M=0.032", "M=0.022"), ("mRT", "mRTT"), ("Mp'V","Mp'V'"),
                ("Mp'V","Mp'V_2"), ("m^3", "cm^3"), ("mathrm{kg}.", "mathrm{g}."),
                ("(273+47)", "(273-47)"), ("(273+47)", r"\input{file}"),
                (r"\frac58", r"\frac50"), (r"\frac58", r"\frac{3}{8}"),
                (r"\frac{0.032",r"\frac{0.021"), (r"\times300}",r"\times310}"),
                ("8.31", "8.41"), ("8.31\\times10", "8.30\\times10"),
                ("随后", "反例"), ("随后","实测"), ("随后","老师板书"),
                ("随后",r"\section{另一个算例}"), ("随后",r"\begin{example}"),
                ("理想气体","理想气体错解"), ("理想气体","理想气体估算")]:
            with self.subTest(modification=(old,new)):
                self.assertIn(old, MASS)
                tex = MASS.replace(old, new, 1)
                self.assertEqual(repair_scientific_chains(tex)[0], tex)
        for tex in (MASS + "\n" + r"复述 \(8.31\times10^{-2}\,\mathrm{m^3}\)。",
                    "\\begin{verbatim}\n" + MASS + "\n\\end{verbatim}",
                    MASS.replace("10^{-2}", "10^{-6}", 2)):
            self.assertEqual(repair_scientific_chains(tex)[0], tex)


if __name__ == "__main__":
    unittest.main()

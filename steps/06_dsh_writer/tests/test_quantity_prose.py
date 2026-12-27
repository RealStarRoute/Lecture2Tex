"""只在正文结论和相邻公式矛盾时更正物理量的描述。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import repair_scientific_chains


DYNAMICS = r"""\subsection{含外力矩的运动}
\tsmarkcopy{1:42:10}{所以}
\[
a=\frac{(m_2-m_1)g-\dfrac{M_r}{r}}
{m_1+m_2+\dfrac12 m},
\qquad
\alpha=\frac{a}{r}.
\]
相应的张力为
\[
F_{\mathrm T1}=m_1\left(g+a\right),\qquad F_{\mathrm T2}=m_2\left(g-a\right).
\]
\tsmarkcopy{1:42:20}{当 \(M_r=0\) 且 \(m=0\) 时，上式退化为忽略转动惯量的结果。}

\tsmarkcopy{1:42:30}{由结果可见，在给定质量、半径和阻力矩的条件下，加速度 \(a\) 与重力加速度 \(g\) 成正比。}\tsmarkcopy{1:42:31}{以下讨论测量。}"""

DISK = r"""\tsmarkcopy{1:43:20}{设圆盘面密度为 \(\rho\)，厚度为 \(\delta\)，则}
\[
m=\rho\delta\pi R^2.
\]
取半径为 \(r\)、宽度为 \(\mathrm{d}r\) 的细圆环，其质量为
\[
\mathrm{d}m=\rho\delta\,2\pi r\,\mathrm{d}r.
\]"""

SHEET = r"""设薄板的面密度为 \(\sigma\)，厚度为 \(h\)，则
\[m=S h\cdot\sigma.\]
取面积为 \(\mathrm dS\) 的薄层，其质量为
\[\mathrm dm=\sigma h\,\mathrm dS.\]"""


def relation(expr):
    return "\\[y=" + expr + ".\\]\n" + r"其余参数不变时，\(y\) 与 \(x\) 成正比。"


class QuantityProseTest(unittest.TestCase):
    def test_confirmed_prose_only_preserve_timestamps_and_special_cases(self):
        for newline in ("\n", "\r\n"):
            text = (DYNAMICS + "\n\n" + DISK).replace("\n", newline)
            result, events = repair_scientific_chains(text)
            self.assertEqual(result, text.replace("成正比", "呈仿射关系，只有截距为零时才成正比")
                             .replace("面密度", "体密度"))
            self.assertEqual([(e['line'], e['before']) for e in events], [(15, "成正比"), (17, "面密度")])
            self.assertEqual(repair_scientific_chains(result), (result, []))

    def test_other_linear_laws(self):
        for expr in [r"kx+b", r"\frac{c+\beta x}{k}", r"\dfrac{x}{q}-\frac{E}{q}",
                     r"(P-Q)\cdot x-\tau", r"b+x/5", r"\frac12 x-2"]:
            with self.subTest(expr=expr):
                result, events = repair_scientific_chains(relation(expr))
                self.assertIn("仿射关系", result)
                self.assertEqual(len(events), 1)
        self.assertIn("仿射关系", repair_scientific_chains(
            "\\[T_{2}=T_1+kt.\\]\n" + r"在其他量固定时，\(T_2\) 和 \(t\) 成正比。")[0])

    def test_homogeneous_nonlinear_cancellation_or_ambiguous(self):
        for expr in [r"kx", r"\frac{(a+b)x}{c+d}", r"kx+0", r"kx-b+b", r"kx-\frac{b}{x}",
                     r"ax^2+b", r"ax+bx+c", r"ax+b(x)", r"ax+\cos(x)", r"a\cdot x+y",
                     r"\sqrt{x}+c", r"\frac{x}{0}+a", r"x_2+b", r"c+x+\input{f}", "c+",
                     r"x + b,\quad b=0", r"x + b,\quad x=t", r"x+b,\qquad y=x"]:
            with self.subTest(expr=expr):
                self.unchanged(relation(expr))

    def test_guard_assumptions_and_scopes(self):
        for text in [DYNAMICS.replace("相应的张力为", "忽略阻力矩，张力为"),
                     DYNAMICS.replace("给定质量、半径和阻力矩", "忽略阻力矩"),
                     DYNAMICS.replace("给定质量、半径和阻力矩", "给定阻力矩随重力变化"),
                     DYNAMICS.replace("在给定质量、半径和阻力矩的条件下", "其他参数不变时"),
                     DYNAMICS.replace("所以", "当阻力矩为零时"),
                     DYNAMICS.replace("成正比", r"成}\tsmarkcopy{1:42:31}{正比"),
                     relation("kx+b").replace("其余参数不变时", "若取截距为零"),
                     relation("kx+b").replace("成正比", "近似成正比"),
                     relation("kx+b").replace("其余", r"\section{新条件}" + "\n其余"),
                     relation("kx+b").replace("其余", "老师说，其他"),
                     relation("kx+b") + r"这里取 \(b=0\)。",
                     r"其中 \(b\) 是 \(x\) 的函数。" + "\n" + relation("kx+b"),
                     r"令 \(b=0\)。" + "\n" + relation("kx+b")]:
            with self.subTest(text=text):
                self.unchanged(text)

    def test_alternate_area_and_symbols(self):
        for text in [SHEET, DISK.replace(r"\rho", "q").replace(r"\delta", "h")
                     .replace(r"\pi R^2", r"\pi a^{2}").replace(r"\mathrm{d}", "d")]:
            self.assertEqual(repair_scientific_chains(text)[0], text.replace("面密度", "体密度"))

    def test_missing_thickness_conflicting_units_or_unsupported_equation(self):
        for text in [DISK.replace(r"\rho\delta", r"\rho"),
                     DISK.replace(r"\rho\delta", r"\rho", 1),
                     DISK.replace(r"\delta\,2", r"\delta^2\,2"),
                     DISK.replace(r"\delta\,2", r"\delta\,3"),
                     DISK.replace(r"R^2", r"R^3"), DISK.replace("厚度", "厚度比"),
                     DISK.replace("面密度", "表面密度"), DISK.replace("半径", "面积").replace("质量", "体积"),
                     DISK.replace("}r.", "}z."), DISK.replace("取半径", "反例：取半径"),
                     DISK.replace("取半径", "\\subsection{另一例}\n取半径"),
                     DISK.split("取半径")[0], SHEET.replace("S h", "A h"), SHEET.replace("m=S", "M=S")]:
            with self.subTest(text=text):
                self.unchanged(text)

    def test_environment_and_quotation_guards(self):
        for text in [DYNAMICS, DISK]:
            self.unchanged("\\begin{example}\n" + text + "\n\\end{example}")
            self.unchanged("\\begin{verbatim}\n" + text + "\n\\end{verbatim}")
            self.unchanged("\\subsection{反例}\n" + text.replace(r"\subsection{含外力矩的运动}", ""))

    def unchanged(self, text):
        self.assertEqual(repair_scientific_chains(text), (text, []))


if __name__ == "__main__":
    unittest.main()

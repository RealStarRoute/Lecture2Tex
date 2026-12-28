import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


FARADAY = r"\item 1831年，法拉第发现电磁感应现象，电能转化为磁能；"
INTEGRAL = r"""\subsection{等体过程}
\tsmarkcopy{08:02}{于是}
\[
\mathrm{d}E=\frac{m}{M}C_{V,\mathrm{m}}\mathrm{d}T,\qquad
E=\frac{m}{M}C_{V,\mathrm{m}}T.
\]
由能量均分定理，理想气体内能为"""
KINETIC = r"""\[dE=\frac{m}{M}C_{V,m}dT\]
\tsmarkcopy{08:30}{理想气体分子间无势能，内能只计分子动能，因此一定量的理想气体其内能只是温度的单值函数：}
\[E=\frac{m}{M}\frac{i}{2}RT.\]"""
RATIOS = r"""\begin{array}{c|c|c}
\text{气体} & i & \gamma\\
\text{刚性双原子气体} & 5 & \dfrac{7}{5}=1.40\\
\text{刚性多原子气体} & 6 & \dfrac{8}{6}\approx1.33
\end{array}"""


class ClassicalHeatTest(unittest.TestCase):
    def test_induction_is_not_magnetic_energy_storage(self):
        self.assertIn("感应电动势", repair(FARADAY))
        self.assertIn("机械能转化为电能", repair(FARADAY))
        for other in ("指出问题：\n" + FARADAY, FARADAY.replace("电能", "机械能"),
                      FARADAY.replace("电能", "在充电线圈中电能")):
            self.assertEqual(repair(other), other)

    def test_constant_capacity_and_energy_reference(self):
        revised = repair(INTEGRAL)
        self.assertIn("定体摩尔热容可视为常数", revised)
        self.assertIn("积分常数为零", revised)
        for other in (INTEGRAL.replace("等体过程", "等体变热容过程"),
                      INTEGRAL.replace("}}T.", "}}T+E_0."), INTEGRAL.replace("等体", "等压")):
            self.assertEqual(repair(other), other)

    def test_internal_motion(self):
        revised = repair(KINETIC)
        self.assertIn("振动势能", revised)
        self.assertIn("经典刚性分子", revised)
        self.assertIn("内能只取决于温度", revised)
        for other in ("忽略振动。\n" + KINETIC, KINETIC.replace("C_{V,m}", "C_{p,m}"),
                      KINETIC.replace("RT.", "RT+E_0.")):
            self.assertEqual(repair(other), other)

    def test_rigid_polyatomic(self):
        self.assertIn("非线性刚性多原子", repair(RATIOS))
        for other in (RATIOS.replace("刚性多", "线性刚性多"), RATIOS.replace(" & 6", " & 5"),
                      RATIOS.replace("8", "7"), RATIOS.replace("gamma", "alpha")):
            self.assertEqual(repair(other), other)

    def test_guards_and_anchors(self):
        for sample in (FARADAY, INTEGRAL, KINETIC, RATIOS):
            result = repair(sample)
            self.assertEqual(result, repair(result))
            self.assertEqual(result.count("\n"), sample.count("\n"))
            self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}", result),
                             re.findall(r"\\tsmarkcopy\{[\d:]+\}", sample))
            quoted = "\\begin{verbatim}\n" + sample + "\n\\end{verbatim}"
            self.assertEqual(repair(quoted), quoted)

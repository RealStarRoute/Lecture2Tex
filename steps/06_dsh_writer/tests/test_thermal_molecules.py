"""Regression checks for molecular heat and coin-distribution comparisons."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


class ThermalMolecules(unittest.TestCase):
    degrees = r"刚性分子的自由度：双原子分子 \(i=5\)；多原子分子 \(i=6\)。"
    energy = "气体的内能是所有分子的热运动动能和分子间相互作用势能的总和。理想气体也可有振动。"
    heat = r"摩尔热容。非线性多原子刚性分子应为 \(3R\)，而 \(\mathrm{CO_{2}}\) 为 3.25。"
    coins = (r"横轴为正面朝上的硬币数目 \(N_1\)，纵轴按峰值归一化。峰宽变窄。"
             r"两曲线均以 \(N/2\) 为中心，宽度随硬币数增多而减小。")

    def test_preserve_observations_and_marks(self):
        original = "\r\n".join(r"\tsmarkcopy{1:23:45}{" + x + "}" for x in
                               [self.degrees, self.energy, self.heat, self.coins])
        result = repair(original)
        self.assertEqual(result.count(r"\tsmarkcopy{1:23:45}"), 4)
        self.assertEqual(result.count("\r\n"), 3)
        for text in (r"非线性多原子分子 \(i=6\)", "分子内振动势能", r"\(5R/2\)",
                     r"\(\mathrm{CO_{2}}\) 为 3.25", r"\(N_1/N\)", r"\(1/2\)", "相对宽度"):
            self.assertIn(text, result)
        self.assertEqual(repair(result), result)

    def test_preserve_restrictions(self):
        for line in (self.degrees.replace("；多", "；非线性多"),
                     self.degrees.replace("i=6", "i=5"), self.energy.replace("振动", "振动冻结"),
                     self.heat.replace("CO_", "SO_"), self.heat.replace("热容", "热容，假定"),
                     self.coins.replace("N_1", "N_1/N"), self.coins.replace("硬币", "有偏硬币"),
                     self.coins.replace("峰宽变窄", "峰宽并未变窄")):
            with self.subTest(line=line):
                self.assertEqual(repair(line), line)

    def test_preserve_nonclaims(self):
        for line in (self.degrees, self.energy, self.heat, self.coins):
            for wrapped in ("误区：" + line, "“" + line + "”", "% " + line,
                            "\\begin{verbatim}\n" + line + "\n\\end{verbatim}"):
                with self.subTest(wrapped=wrapped):
                    self.assertEqual(repair(wrapped), wrapped)

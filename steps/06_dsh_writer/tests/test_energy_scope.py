import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import statistical_language as sl


class EnergyScope(unittest.TestCase):
    def checked(self, source):
        out = sl.repair(source)
        self.assertNotEqual(out, source)
        self.assertEqual(sl._MARK.findall(out), sl._MARK.findall(source))
        self.assertEqual(sl.repair(out), out)
        return out

    def test_energy_measure(self):
        formula = r"""
\[
f_{MB}(E)=\frac{A e^{-E/kT}}{\displaystyle\int A e^{-E/kT}\,dE}
=\frac{1}{\displaystyle\int e^{-E/kT}\,dE}\,e^{-E/kT},
\]"""
        text = r'\tsmarkcopy{18:21}{能量连续时，分布函数写为}'
        recapped = r'\tsmarkcopy{23:14}{在温度为 \(T\) 的平衡态下，微观粒子按能量 \(E\) 的分布满足}'
        short = r"""
\[
f_{MB}(E)=\frac{Ae^{-E/(kT)}}{\displaystyle\int Ae^{-E/(kT)}\,dE}
=\frac{e^{-E/(kT)}}{\displaystyle\int e^{-E/(kT)}\,dE}.
\]"""
        result = self.checked(text + formula + "\n\\subsection{回顾}\n" + recapped + short)
        self.assertEqual(result.count("态密度"), 2)
        self.assertIn(formula, result)
        self.assertIn(short, result)
        for expr in (formula.replace("A e", "A g(E)e"), formula.replace("dE", "dv"),
                     formula.replace("kT","kT^2"), formula.replace(r"\]", "")):
            self.assertEqual(sl.repair(text + expr), text + expr)
        for prefix in ("假定态密度不变", "反例", "判断正误"):
            case = prefix + "\n" + text + formula
            self.assertEqual(sl.repair(case), case)

    def test_mean_occupancy(self):
        claim = r"\tsmarkcopy{13:16}{表示对某个粒子而言具有该能量值的概率；若该能级非简并，它也表示该能级被粒子占据（填充）的概率。}"
        formula = "\\[\n" + r"P_i=\frac{\overline{n_i}}{N}" + "\n\\]\n"
        fixed = self.checked(formula + claim)
        self.assertIn("随机选取一个粒子", fixed)
        self.assertIn("一般也不同", fixed)
        for guard in ("", formula.replace("{N}", "{M}"), "反例\n" + formula):
            self.assertEqual(sl.repair(guard + claim), guard + claim)

    def test_combinatorial_growth(self):
        text = r"\tsmarkcopy{23:10}{微观状态数是一个巨量，随粒子数按阶乘形式增长。}"
        self.assertIn("宏观约束", self.checked("在宏观约束下\n" + text))
        for guard in ("", "宏观条件指定排列", "反例：宏观约束"):
            self.assertEqual(sl.repair(guard + text), guard + text)

    def test_concentration_in_a_neighborhood(self):
        start = r"\tsmarkcopy{31:50}{在平衡态下，系统处于微观状态数最多的分布；即最概然分布。}"
        end = r"\tsmarkcopy{32:06}{粒子数越多，分布越集中，涨落越小，最概然分布的概率越接近于一，其他分布的概率可忽略。}"
        fixed = self.checked(start + end)
        self.assertIn("概率最大", fixed)
        self.assertIn("单个占据方案的概率未必接近一", fixed)
        for other in ("错误\n" + start + end, end,
                      start.replace("在平衡态下","不能说在平衡态下") + end):
            self.assertEqual(sl.repair(other), other)

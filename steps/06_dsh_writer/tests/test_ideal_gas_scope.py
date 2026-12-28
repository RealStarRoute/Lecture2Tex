from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ideal_gas_scope import repair


class IdealGasScope(unittest.TestCase):
    problem = r"""\begin{problem}
试求氮气分子的平均平动动能和方均根速率，设
\begin{enumerate}[label=（\arabic*）]
\item 在温度 \(t=100^\circ\mathrm{C}\) 时；
\item 在温度 \(t=0^\circ\mathrm{C}\) 时；
\item 在温度 \(t=-150^\circ\mathrm{C}\) 时。
\end{enumerate}
\end{problem}
\tsmarkcopy{08:11}{\noindent\textbf{解：}氮气摩尔质量 \(M=28\times10^{-3}\ \mathrm{kg/mol}\)，热力学温度 \(T=t+273\ \mathrm{K}\)。}
\tsmarkcopy{08:11}{（2）\(t=0^\circ\mathrm{C}\)，\(T=273\ \mathrm{K}\)：}
\[\frac32\times1.38\times10^{-23}\times273\]
\[\sqrt{\frac{3RT}{M}}=\sqrt{\frac{3\times8.31\times273}{28\times10^{-3}}}\]
\tsmarkcopy{08:13}{（3）\(t=-150^\circ\mathrm{C}\)，\(T=123\ \mathrm{K}\)：}"""

    def test_compute_from_question(self):
        for t, kelvin, mantissa, speed in [(100, 373, '7.72', 576), (27, 300, '6.21', 517)]:
            text = self.problem.replace("100", str(t)).replace("\n", "\r\n")
            out = repair(text)
            self.assertIn(f"T={kelvin}", out)
            self.assertIn(mantissa + r"\times10^{-21}", out)
            self.assertIn(str(speed) + r"\ \mathrm{m/s}", out)
            self.assertEqual(repair(out), out)
            self.assertEqual(out.count(r"\tsmarkcopy"), 3)
            self.assertNotIn("\n", out.replace("\r\n", ""))

    def test_insufficient_or_conflicting_evidence(self):
        for old, new in [("氮气", "氧气"), ("（2）", "（1）"), ("8.31", "8.32"),
                         ("273", "274"), ("T=123", "T=100"), ("100", "-273"),
                         ("（3）", "（4）"), ("28", "32")]:
            text = self.problem.replace(old, new)
            self.assertEqual(repair(text), text)

    def test_statements(self):
        for text, key in [
            (r"刚性分子；多原子分子（甲烷）\(i=6\)。", "非线性"),
            ("理想气体内能为气体中所有分子的平均动能的总和。", "振动势能"),
            ("在确定条件下，一个变量以确定的、不相同的概率取各种不同的值，称这个变量为随机变量。", "可测函数"),
            ("粒子数很多时，能量取分立值，对应一系列能级；", "若单粒子"),
        ]:
            self.assertIn(key, repair(text))
            self.assertEqual(repair(repair(text)), repair(text))
            self.assertEqual(repair("判断下列说法。" + text), "判断下列说法。" + text)
        text = r"刚性分子；多原子分子（CO₂、CO2）\(i=6\)。"
        self.assertEqual(repair(text), text)
    claims = (
        "系统状态变化时内能将发生变化。",
        "理想气体只有分子动能，内能只是温度的单值函数。",
        r"单原子气体 \(i=3\)；刚性多原子气体 \(i=6\)，\(\gamma=1.33\)。",
        "实际气体过程介于等温过程与绝热过程二者之间。",
    )

    def test_correct_preserve_links_and_repeat(self):
        text = "\r\n".join(r"\tsmarkcopy{1:13:30}{" + c + "}" for c in self.claims)
        result = repair(text, None)
        for word in ["内能未必改变", "分子内振动势能", "刚性非线性多原子气体", "等压吸热膨胀"]:
            self.assertIn(word, result)
        self.assertEqual(result.count(r"\tsmarkcopy{1:13:30}"), 4)
        self.assertEqual(result.count("\r\n"), 3)
        self.assertEqual(repair(result), result)

    def test_preserve_questions_and_nonmatches(self):
        for c in self.claims:
            for t in ["判断下列说法。\n" + c, c + "对吗？", "误区。" + c,
                      "% " + c, "这里特指绝热过程。" + "前提是" + c.split("；")[-1]]:
                self.assertEqual(repair(t), t)
        for t in [self.claims[2].replace("1.33", "1.40"), self.claims[2].replace("多原子", "非线性多原子"),
                  "系统状态变化时内能可能发生变化。"]:
            self.assertEqual(repair(t), t)

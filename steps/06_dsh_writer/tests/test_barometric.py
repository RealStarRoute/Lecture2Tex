import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


class ThermalScope(unittest.TestCase):
    def test_flat_minimum(self):
        line = r"\tsmarkcopy{1:29:03}{势能曲线 \(V(x)\) 在 \(x_0\) 处有极小值；在极小值附近可作平方项近似（抛物线近似），从而应用能量均分定理。}"
        self.assertIn("V''(x_0)>0", repair(line))
        self.assertEqual(repair(repair(line)), repair(line))
        self.assertEqual(repair("%"+line), "%"+line)

    def test_slide_reference(self):
        line = r"\tsmarkcopy{16:08}{图中横轴为能量，红色曲线为 \(f_{MB}\) 拟合。}"
        self.assertIn("课堂投影", repair(line))
        self.assertEqual(repair(repair(line)), repair(line))


HEIGHT = r"""\subsection{等温大气与气压}
\[
\frac{Mgz}{RT}
=\frac{29.0\times10^{-3}\times9.8\times8844}{8.31\times300}
\approx\frac{2512.5}{2493}\approx1.008.
\]
\[
z=\frac{RT}{Mg}\ln\frac{p_0}{p}
\]
\[
z\approx\frac{8.31\times300}{29.0\times10^{-3}\times9.8}\ln\frac{1}{0.36}
\approx8770\,\mathrm{m},
\]"""
TAIL = r"""若以 \(n_E\,dE\) 表示杂质原子数，则
\[
P(E>E_A)=\frac{\displaystyle\int_{E_A}^{\infty} n_E\,dE}{N}
=A\exp\!\left(-\frac{E_A}{k_BT}\right).
\]
\tsmarkcopy{01:48}{这里 \(A\) 为与能量分布归一化有关的常数。}\tsmarkcopy{02:09}{该式表明越过势垒的概率随激活能增大而指数减小，随温度升高而指数增大。}"""


class BarometricChecks(unittest.TestCase):
    def test_numeric_substitution_only(self):
        out = repair(HEIGHT)
        self.assertEqual(out,HEIGHT.replace("2512.5","2513.5").replace("8770","8962"))
        self.assertIn(r"\approx6080\,",repair(HEIGHT.replace("0.36","0.5")))
        self.assertEqual(repair(out),out)

    def test_preserve_different_or_uncertain_context(self):
        valid = HEIGHT.replace("2512.5","2513.5")
        for s in (HEIGHT.replace("等温大气与气压","错误的气压算例"),
                  valid.replace("0.36","0"),valid.replace("0.36","1.6"),
                  valid.replace("mathrm{m}","mathrm{km}"),
                  valid.replace("p_0","p_1"),valid.replace(r"\ln",r"\log"),
                  valid.replace("8770","8960"),r"\begin{verbatim}"+"\n"+HEIGHT+"\n"+r"\end{verbatim}"):
            self.assertEqual(repair(s),s)

    def test_activation_scope(self):
        out = repair(TAIL)
        self.assertIn("可依赖温度和势垒",out)
        self.assertIn(r"\(A=1\)",out)
        self.assertNotIn("随温度升高而指数增大",out)
        self.assertEqual(out.split(r"\tsmarkcopy")[0],TAIL.split(r"\tsmarkcopy")[0])
        self.assertIn(r"\tsmarkcopy{02:09}",out)
        self.assertEqual(repair(out),out)
        for other in (TAIL.replace("杂质原子","其他"),TAIL.replace("E_A","E_B"),
                      TAIL.replace("若以","假设纯指数分布，若以")):
            self.assertEqual(repair(other),other)

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


POWER = r"""\[E=\alpha q^n,\]
\tsmarkcopy{01:29}{能量均分定理要如何修改？}\tsmarkcopy{01:31}{改变系数 \(\alpha\) 不影响结果；改变幂次 \(n\) 会改变结果，但相应积分会变得复杂。}"""
OVERLAP = r"""\tsmarkcopy{12:34}{量子粒子因波粒二象性、波函数交叠而不可分辨：同种粒子不能靠标签区分。}
费米子遵循泡利不相容原理。"""
TAIL = r"""杂质原子能量超过激活能的概率为
\[
P(E>E_A)=\frac{\displaystyle\int_{E_A}^{\infty}n_E\,dE}{N}
=A\exp\!\left(-\frac{E_A}{k_{\mathrm B}T}\right).
\]
\tsmarkcopy{10:22}{这一概率正比于 \(e^{-E_A/(k_{\mathrm B}T)}\)。}"""
RATE = r"""\tsmarkcopy{10:23}{前已得到越过势垒的概率}
\[P(E>E_A)=A\exp(-\frac{E_A}{kT}),\]
杂质原子跳跃频率等于尝试频率乘成功概率：
\[f=f_0 P(E>E_A)=f_0 A\exp(-\frac{E_A}{kT}).\]"""


class ThermalScopeTest(unittest.TestCase):
    def test_power_requires_a_normalizable_domain(self):
        result = repair(POWER)
        for token in ("正偶数", r"q\ge 0", r"k_BT/n", "能量均分定理要如何修改？"):
            self.assertIn(token, result)
        for altered in (POWER.replace("q^n", "q^n+bq"), POWER.replace("q^n", "q^3"),
                        POWER.replace("能量均分", "代数"), "区间有界。\n" + POWER):
            self.assertEqual(repair(altered), altered)

    def test_activation_keeps_equations_and_separates_success_from_threshold(self):
        self.assertIn("前因子", repair(TAIL))
        self.assertIn("纯指数分布", repair(TAIL.replace(r"=A\exp", r"=\exp")))
        self.assertIn("能量超过势垒即成功", repair(RATE))
        for altered in (TAIL.replace("n_E", "g_E"), TAIL.replace("E_A}{k", "2E_A}{k"),
                        RATE.replace("f_0 A", "f_0"), RATE.replace("尝试频率", "外场频率")):
            self.assertEqual(repair(altered), altered)

    def test_indistinguishability(self):
        self.assertIn("即使波包分离", repair(OVERLAP))
        self.assertIn("交换效应", repair(OVERLAP.replace("交叠", "重叠")))
        self.assertEqual(repair(OVERLAP.splitlines()[0]), OVERLAP.splitlines()[0])

    def test_scoped_safe_and_repeatable(self):
        for sample in (OVERLAP, POWER, TAIL, RATE):
            result = repair(sample)
            self.assertEqual(repair(result), result)
            self.assertEqual(result.count("\n"), sample.count("\n"))
            for regex in (r"\\tsmarkcopy\{[\d:]+\}", r"\\\[.*?\\\]"):
                self.assertEqual(re.findall(regex, sample, re.S), re.findall(regex, result, re.S))
            for prefix in ("反例：\n", "判断正误：\n", "\\begin{verbatim}\n", "\\begin{quote}\n"):
                self.assertEqual(repair(prefix + sample), prefix + sample)
            separated = sample.replace("\n", "\n\\subsection{新问题}\n", 1)
            self.assertEqual(repair(separated), separated)

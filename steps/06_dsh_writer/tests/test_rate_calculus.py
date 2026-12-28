"""Maxwell distribution and its differential-count measure."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rate_calculus import repair


class RateCalculus(unittest.TestCase):
    def check(self, text, expected):
        self.assertEqual(repair(text), expected)
        self.assertEqual(repair(expected), expected)

    def test_density(self):
        prefix = r"速率分布函数 \(f(v)\,\mathrm{d}v=\frac{\mathrm{d}N}{N}\)。\tsmarkcopy{19:59}{"
        sentence = r"速率位于 \(v\) 附近单位速率区间内的分子数占总分子数的百分比。}"
        self.check(prefix+sentence,prefix+r"\(f(v)\) 是速率 \(v\) 处的概率密度，区间内的分子数占比为该区间上的密度积分。}")
        self.check(sentence,sentence)

    def test_count_integrals(self):
        start = r"速率分布与分子数。由 \(\mathrm{d}N=Nf(v)\,\mathrm{d}v\)。"
        intro = start.replace("}N=", "}N(v)=")
        counts = r"\int_{N(v_1)}^{N(v_2)}\mathrm{d}N=\Delta N"
        for formula in (r"\int_{v_3}^{v_4}\frac{\mathrm{d}N}{N}",
                        r"\int_{v_1}^{v_2}\frac12 m_0v^2\,\mathrm{d}N",
                        r"\int_{v_1}^{v_2}E_k\,\mathrm{d}N",
                        r"\frac{\int_{v_0}^{\infty}v\,\mathrm{d}N}{\int_{v_0}^{\infty}\mathrm{d}N}"):
            self.check(start+counts+formula,intro+counts+formula.replace("}N","}N(v)"))
            self.check(formula,formula)
        self.check(start+counts,start+counts)

    def test_scalar_normalization_only(self):
        lead = r"速率分布归一化\[\int_0^\infty f(v)\,dv=4\pi\left(\frac{m}{2\pi kT}\right)^{\frac32}\frac{\sqrt\pi}{4(m/(2kT))^{3/2}}"
        end = r"=4\pi\cdot\frac{1}{(2\pi)^{\frac32}}\cdot\frac{\sqrt\pi}{4}=1.\]"
        self.check(lead+end,lead+end.replace(r"(2\pi)", r"\pi"))
        for other in (end, "判断正误"+lead+end, lead+r"\subsection{其他}"+end, lead+end.replace("=1.", "=0.35355")):
            self.check(other,other)

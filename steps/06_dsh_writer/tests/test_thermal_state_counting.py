"""Thermal models: a quadratic expansion and two distinct probability spaces."""
from fractions import Fraction
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from thermal_checks import _spin_counts, repair


MODEL = r"""\subsection{粒子分配}
考虑 \(6\) 个粒子、总能量 \(8E\)、能级间距为 \(E\) 的分配问题。
满足 \(\sum_i n_i=6\)、\(\sum_i i\,n_i=8\)。
对费米子要求每个能级 \(n_i\le 2\)。
\subsection{概率}
\tsmarkcopy{22:15}{对费米子，满足泡利限制的 \(3\) 种方案中，能量为 \(0\) 的粒子数均为 \(2\)，故}
\[p(0)=1/3.\]
\tsmarkcopy{22:21}{能量为 \(1\) 的能级上平均粒子数为 \(5/3\)，对应概率 \(5/18\approx 0.278\)。}
"""
POTENTIAL = r"对任意势能曲线 \(V(x)\)，在极小值 \(x_0\) 附近可作抛物线近似，从而把势能写成平方项形式。"
SPIN = r"费米子遵循泡利不相容原理。若只计能量而忽略自旋，则一个能量 \(E\) 上最多有 \(2\) 个粒子，分别取自旋向上与自旋向下两个单粒子态。"


class ThermalStateCounting(unittest.TestCase):
    def test_spin_orbitals_and_uniform_patterns(self):
        rows = _spin_counts(6,8)
        self.assertEqual(rows, {(0,0,1,1,2,4):4,(0,0,1,1,3,3):1,(0,0,1,2,2,3):4})
        self.assertEqual(Fraction(sum(v.count(1) for v in rows),6*len(rows)),Fraction(5,18))
        self.assertEqual(Fraction(sum(v.count(1)*w for v,w in rows.items()),6*sum(rows.values())),
                         Fraction(7,27))
        self.assertEqual(_spin_counts(2,2), {(0,2):4,(1,1):1})
        self.assertIsNone(_spin_counts(9,2))

    def test_preserve_both_answers_and_timestamps(self):
        for text in (MODEL,MODEL.replace("\n","\r\n")):
            out = repair(text)
            self.assertIn("p(E)=5/18",out)
            self.assertIn("p(E)=7/27",out)
            self.assertIn("两个等能自旋态",out)
            self.assertIn(r"\(9\) 个微观态等可能",out)
            self.assertIn("p(0)=1/3",out)
            self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}|\r?\n",text),
                             re.findall(r"\\tsmarkcopy\{[\d:]+\}|\r?\n",out))
            self.assertEqual(repair(out),out)

    def test_declines_other_constraints(self):
        for a,b in (("8E","9E"),("n_i=8","n_i=7"),("5/18","7/27"),
                    ("对费米子要求","总自旋固定，对费米子要求"),("粒子分配","反例"),
                    (r"\le 2",r"\le 3"),(r"\(3\) 种",r"\(4\) 种"),("0.278","0.180"),
                    ("概率}",r"概率}"+"\n"+r"\subsection{其他}")):
            alt = MODEL.replace(a,b)
            self.assertEqual(repair(alt),alt)

    def test_scope_of_oscillator_and_fermion_claims(self):
        self.assertIn("V''(x_0)>0",repair(POTENTIAL))
        self.assertIn("一个空间轨道",repair(SPIN))
        for line in (POTENTIAL, SPIN):
            for alt in ("错误示范："+line,"% "+line,"“"+line+"”",
                        "\\begin{verbatim}\n"+line+"\n\\end{verbatim}"):
                self.assertEqual(repair(alt),alt)

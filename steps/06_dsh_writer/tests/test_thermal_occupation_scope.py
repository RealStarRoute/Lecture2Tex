import sys
import unittest
from itertools import combinations_with_replacement
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


ROWS = [tuple(a.count(i) for i in range(9))
        for a in combinations_with_replacement(range(9), 6) if sum(a) == 8]
MODEL = (6, 8, ROWS, [], 1287, True)
SUM = "+".join(rf"{a[0]}\cdot\frac1{{20}}" for a in ROWS)
TEX = r"""\subsection{分配}
考虑 \(6\) 个粒子分布在总能量为 \(8E\) 的能级上，能级间隔为 \(E\)。
对玻色子，每个能级上的粒子数没有限制。
\[\sum_i n_i=6,\qquad \sum_i n_i\varepsilon_i=8E\]
占据方案共有 \(20\) 种，每种方案等可能。
\[5,4,4,4,4;\quad 3,3,3,3,3;\quad 2,2,2,2,2;\quad 1,1,1,0,0.\]
\[\bar n_0=\frac1{20}\bigl[5+4\times4+5\times3+5\times2+2\times1\bigr]
=\frac{5+16+15+10+2}{20}=\frac{48}{20}=2.4.\]
\[\bar n_0=""" + SUM + r"""\]
\tsmarkcopy{1:11}{课堂给出的结果为 \(2.45\)，与逐项求和所得 \(2.4\) 不一致，此处数值待核。}
按课堂数值 \(\bar n_0=2.45\)，有 \(p(0)=2.45/6\approx0.408\)；按逐项求和所得 \(\bar n_0=2.4\)，则为 \(p(0)=2.4/6=0.4\)。
对费米子，每个能级最多允许 \(2\) 个粒子。占据方案只有 \(3\) 种。
对能量为 \(E\) 的能级，课堂给出 \(p(E)\approx0.278\)。
对可分辨粒子，同一总能量下的微观状态数为 \(1287\)；不可分辨的玻色子为 \(20\) 种；再要求泡利不相容的费米子为 \(3\) 种。
\subsection{能量}
上述计数例子的玻色–爱因斯坦分布。课堂给出的各能级概率数值为：能量 \(0,1,2,3,4,5,6,7,8\) 处依次为 \(0.4,0.258,0.150,0.075,0.050,0.025,0.0167,0.00833,0.00833\)。"""


class OccupationChecks(unittest.TestCase):
    @patch("occupation_validation._counting_source", return_value=MODEL)
    def test_counts(self, source):
        result = repair(TEX, lecture="mock")
        for part in (r"\frac{49}{20}=2.45", r"3\times1", "5/18", "7/27",
                     r"\(9\) 个微观态", "(49,31,18,9,6,3,2,1,1)/120", r"\tsmarkcopy{1:11}"):
            self.assertIn(part, result)
        self.assertNotIn("待核", result)
        self.assertNotIn("2.4/6", result)
        self.assertEqual(result.count("\n"), TEX.count("\n"))
        self.assertEqual(result, repair(result, lecture="mock"))

    @patch("occupation_validation._counting_source", return_value=MODEL)
    def test_scopes(self, source):
        self.assertEqual(repair(TEX), TEX)
        for old, new in (("8E", "7E"), ("分配", "反例"), ("分配", "自旋极化"),
                         ("每种方案等可能", "方案不等可能")):
            sample = TEX.replace(old, new)
            self.assertEqual(repair(sample, lecture="mock"), sample)
        for old, new, retained in (("1,1,1,0", "1,1,0,0", "待核"),
                                   ("0.258", "0.288", "0.288"),
                                   ("0.278", "0.259", "0.259")):
            self.assertIn(retained, repair(TEX.replace(old, new), lecture="mock"))
        for source.return_value in (None, MODEL[:-1]+(False,), (6, 8, ROWS[1:], [], 1287, True)):
            self.assertEqual(repair(TEX, lecture="mock"), TEX)

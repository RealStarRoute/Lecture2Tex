import re
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair


FLOW = r"""\subsection{热传导与熵增加原理}
\tsmarkcopy{1:01}{若温度随能量转移变化，总熵对时间的导数为}
由能量守恒
\frac{dE_1}{dt}+\frac{dE_2}{dt}=0,
\frac{dS}{dt}
=\left(\frac1{T_1}-\frac1{T_2}\right)\frac{dE_1}{dt}>0.
\tsmarkcopy{1:02}{温度定义为导数关系 \(1/T=dS/dE\)，才能符合温度高的地方向温度低的地方转移能量。}"""

LIST = r"""\subsection{熵增方式}
\tsmarkcopy{2:11}{\noindent\textbf{解：}包括：}
\begin{enumerate}
\item 增加粒子数；
\item 增加粒子能量；
\item 多原子分子分解；
\item 线性聚合物分子折叠；
\end{enumerate}
为什么能使得系统的熵增加？
\tsmarkcopy{2:20}{\noindent\textbf{解：}上述操作都使系统更加无序：粒子数增多、能量增多、体积变大、分子分解等，均导致熵增。}"""


class EntropyConditions(unittest.TestCase):
    def test_rate_and_constraints(self):
        tex = FLOW + "\n" + LIST
        result = repair(tex)
        for part in (r"\ge 0.", "等号成立", "负温体系熵减", "构象熵反而可减小",
                     "为什么能使得系统的熵增加？", "在相应条件下"):
            self.assertIn(part, result)
        self.assertEqual(result, repair(result))
        self.assertEqual(tex.count("\n"), result.count("\n"))
        stamps = r"\\tsmarkcopy\{[\d:]+\}"
        self.assertEqual(re.findall(stamps, tex), re.findall(stamps, result))

    def test_preserve_context(self):
        for sample in (FLOW.replace("热传导", "反例"), FLOW.replace("热传导", "强制传热"),
                       FLOW.replace("能量守恒","条件不足"), LIST.replace("熵增方式","辨析熵增方式"),
                       LIST.replace("聚合物", "结构")):
            self.assertEqual(sample, repair(sample))

    def test_inversion(self):
        sample = r"能级必须有上限。\frac{N_1}{N_0}=e^{-\frac{2\varepsilon}{kT}}结果与前述一致：粒子数反转态相当于负温度状态。"
        self.assertIn("内部达到统计平衡", repair(sample))
        other = sample.replace("上限", "下限")
        self.assertEqual(other, repair(other))

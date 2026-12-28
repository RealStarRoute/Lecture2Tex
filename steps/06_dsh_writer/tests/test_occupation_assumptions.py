"""Offline assertions for local statistical-mechanics evidence and abstention."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occupation_validation import repair


COUNT = r"""\subsection{微观态和宏观统计}
总能量和粒子数给定。
\tsmarkcopy{00:12}{微观态数目以阶乘形式增长，数量极其巨大。}
"""
ENERGY = r"""\subsection{玻尔兹曼因子}
态密度为常数时作归一化：
\[
f(E)=\frac{Ae^{-E/(k_BT)}}{\int Ae^{-E/(k_BT)}\,dE}
=\frac{e^{-E/(k_BT)}}{\int e^{-E/(k_BT)}\,dE}.
\]
归一化后含有
\[e^{-E/(k_BT)}\]
\tsmarkcopy{1:43:25}{积分计算使用高斯积分，可查表。}
"""
TRANSFER = r"""\subsection{思考题}
每人随机给另一个人两元，长期财富分布会怎样？
总人数守恒、总钱数守恒。
\tsmarkcopy{00:21}{按最概然分布的方法，以人数与钱数为两个约束条件，求对应微观状态数的极大值，即可得到平衡时的财富分布。}
"""


class StatisticalAssumptions(unittest.TestCase):
    def test_combined_repair_is_local_and_idempotent(self):
        for sep in ("\n", "\r\n"):
            src = (COUNT + ENERGY + TRANSFER).replace("\n", sep)
            result = repair(src)
            for phrase in ("增长速度取决于", "对能量的指数积分", "高斯积分，可查表", "个人余额分配等可能"):
                self.assertIn(phrase, result)
            anchors = r"\\tsmarkcopy\{[\d:]+\}|\\\[.*?\\\]"
            self.assertEqual(re.findall(anchors, src, re.S), re.findall(anchors, result, re.S))
            self.assertEqual(result.count(sep), src.count(sep))
            self.assertEqual(result.count("{"), result.count("}"))
            self.assertEqual(result, repair(result))

    def test_no_literal_course_or_formula_dependency(self):
        self.assertIn("常用到阶乘", repair(
            "宏观统计中有多种计数法。微观状态的总数呈阶乘级增长。"))
        alt = ENERGY.replace("k_B", "k_{B}").replace(r"\,dE", r"\,\mathrm{d} E")
        self.assertIn("指数积分", repair(alt.replace("积分计算使用高斯积分，可查表", "该积分采用高斯积分")))
        alt = TRANSFER.replace("两元", "十元").replace("的极大值，即可得到平衡时的", "的最大值，就能确定")
        self.assertIn("余额非负", repair(alt))

    def test_no_intervention_when_constraints_or_derivation_differ(self):
        examples = (
            COUNT.replace("给定", r"给定，每个粒子各占一格，\(W=N!\)"),
            COUNT.replace("给定", "给定，粒子作全排列"),
            COUNT.replace("微观态数目", "在本模型中微观态数目"),
            COUNT.replace("以阶乘形式", "不一定以阶乘形式"),
            ENERGY.replace("dE", "dv").replace("-E/", "-v^2/"),
            ENERGY.replace("归一化后", "换元后"),
            ENERGY.replace("归一化后", r"\[\int e^{-v^2}dv\]"),
            ENERGY.replace("归一化后", r"\subsection{计算技巧}"),
            TRANSFER.replace("两元", "两元，允许透支"),
            TRANSFER.replace("总人数", "各微观分配等可能，总人数"),
            TRANSFER.replace("总钱数守恒", "总钱数减少"),
            TRANSFER.replace("随机给", "指定给"),
            TRANSFER.replace("求对应", "不能简单求对应"),
        )
        for src in examples:
            with self.subTest(src=src):
                self.assertEqual(repair(src), src)

    def test_counterexamples_comments_and_verbatim_are_preserved(self):
        for src in (COUNT, ENERGY, TRANSFER):
            for guard in ("辨析", "反例", "错误示例", r"\begin{verbatim}", "% "):
                guarded = src.replace(r"\tsmarkcopy", guard + r"\tsmarkcopy")
                self.assertEqual(repair(guarded), guarded)

"""只在温标、热源次序和上下文均能独立验证时补齐卡诺循环。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transport_consistency import repair


EFFICIENCY = r"""\section{可逆热机}
\[
\eta_{\text{可逆}}=1-\frac{T_2}{T_1}.
\]
\tsmarkcopy{1:02:03}{热源 \(T_1\sim 600\,^{\circ}\mathrm{C}\)（约 \(900\,\mathrm{K}\)），\(T_2\sim 30\,^{\circ}\mathrm{C}\)（约 \(300\,\mathrm{K}\)），理论上卡诺效率可达约 \(50\%\)，实际一般不超过 \(40\%\)，原因是实际循环并非完全卡诺循环。}

% packets: 11-15
\section{下章}"""

SMALL_CYCLES = r"""\section{卡诺循环}
\[
\frac{Q_b}{Q_a}=-\frac{T_b}{T_a},\qquad
\frac{Q_a}{T_a}+\frac{Q_b}{T_b}=0.
\]
\subsection{克劳修斯定理}
\tsmarkcopy{12:34}{将有限个卡诺循环组成的可逆循环分割为无限个微小卡诺循环，对每个微小循环有}
\[
\frac{\delta Q_j}{T_j},
\]
\tsmarkcopy{12:35}{求和并取极限，得任意可逆循环满足}
\[
\oint_{\text{可逆}}\frac{\delta Q}{T}=0.
\]"""


class CarnotTest(unittest.TestCase):
    def test_rounding_and_measured_efficiency(self):
        out = repair(EFFICIENCY)
        self.assertEqual(out, EFFICIENCY.replace(r"50\%", r"65\%"))
        for value in ("65", "65.3", "67"):
            valid = EFFICIENCY.replace(r"50\%", value + r"\%")
            self.assertEqual(repair(valid), valid)

    def test_different_values_and_indices(self):
        sample = r"""\[
\eta_C = 1-\dfrac{T_{c}}{T_{h}}
\]
取 $T_h=520\,K$ 与 $T_c=390\,K$，卡诺热机效率约为 $40\%$。"""
        self.assertEqual(repair(sample), sample.replace(r"40\%", r"25\%"))

    def test_no_guessing(self):
        for item in (
            EFFICIENCY.replace("T_2}{T_1", "T_1}{T_2"),
            EFFICIENCY.replace("T_2}{T_1", "T_3}{T_1"),
            EFFICIENCY.replace("900", "720"),
            EFFICIENCY.replace("300", "0"),
            EFFICIENCY.replace("卡诺效率", "实际效率"),
            EFFICIENCY.replace("卡诺效率", "卡诺效率的"),
            EFFICIENCY.replace("热源 ", "有人声称 "),
            EFFICIENCY.replace("热源 ", "原话 "),
            EFFICIENCY.replace("热源 ", r"热源 \(T_3=300\,K\)，"),
            EFFICIENCY.replace("热源 ", "% 热源 "),
            EFFICIENCY.replace("热源 ", r"\begin{quote}热源 "),
            EFFICIENCY.replace("理论上", "是否"),
            EFFICIENCY.replace("可逆热机", "判断正误"),
        ):
            with self.subTest(item=item):
                self.assertEqual(repair(item), item)

    def test_restore_only_the_missing_two_bath_identity(self):
        expected = (SMALL_CYCLES.replace(
            "将有限个卡诺循环组成的可逆循环分割为无限个微小卡诺循环",
            "用一系列微小卡诺循环逼近任意可逆循环")
            .replace(r"\frac{\delta Q_j}{T_j},", r"\sum_{j=1}^{2}\frac{\delta Q_j}{T_j}=0,"))
        self.assertEqual(repair(SMALL_CYCLES), expected)
        self.assertEqual(repair(expected), expected)
        self.assertEqual(repair(SMALL_CYCLES.replace("\n", "\r\n")), expected.replace("\n", "\r\n"))

    def test_no_change_without_signed_pair_and_reversible_limit(self):
        for before, after in (
            ("卡诺循环}", "反例}"), ("对每个微小循环有", "记单次热交换的热温比"),
            ("求和并取极限", "再计算积分"), (r"\oint", r"\int"),
            ("Q_a}{T_a", "Q_a}{T_b"), (r"+\frac{Q_b}", r"-\frac{Q_b}"),
            ("Q_j}{T_j", "Q_j}{T_i"), ("Q_j}{T_j},", "Q_j}{T_j}=dS,"),
            ("{可逆}", "{不可逆}"), ("{T}=0", r"{T}\le0"),
            ("克劳修斯定理", "辨析"), ("对每个微小循环有", "是否对每个微小循环有"),
        ):
            item = SMALL_CYCLES.replace(before, after)
            with self.subTest(change=after):
                self.assertEqual(repair(item), item)

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occupation_validation import repair_distribution_limits as repair


LEVELS = r"""\subsection{最概然分布}
设可分辨粒子在能级上的粒子数为 \(N_i\)，
\[
W = \frac{N!}{N_1!N_2!\cdots N_n!} = \frac{N!}{\prod_{i=1}^{n} N_i!}.
\]
约束 \(N=\sum_i N_i,\ E=\sum_i \varepsilon_i N_i\)。
"""
MULTIPLIER = r"""\subsection{条件极值}
拉格朗日乘子法给出
\[
\frac{N_i}{N}=\frac{e^{-\beta\varepsilon_i}}{\sum_i e^{-\beta\varepsilon_i}}.
\]
取 \(\beta=\frac{1}{k_BT}\)，则
\[
\frac{N_i}{N}=\frac{e^{-\varepsilon_i/(k_BT)}}{\sum_i e^{-\varepsilon_i/(k_BT)}}.
\]
\tsmarkcopy{31:12}{这一结果与前面从麦克斯韦分布得到的能量分布一致；除“各微观状态等概率”这一假设外，其余均由推导得到。}
"""


class MBDistributionScopeTest(unittest.TestCase):
    def test_counts_use_local_notation(self):
        self.assertIn(r"\prod_i g_i^{N_i}", repair(LEVELS))
        self.assertIn(r"g_i e^{-\beta \varepsilon_i}", repair(LEVELS))
        other = LEVELS.replace("N_", "n_").replace(r"\varepsilon_i", "E_i")
        self.assertIn(r"g_i e^{-\beta E_i}", repair(other))
        self.assertIn(r"\prod_i g_i^{n_i}", repair(other))

    def test_identity_and_continuum(self):
        for text in (MULTIPLIER, LEVELS + MULTIPLIER, LEVELS + MULTIPLIER.split("\n", 1)[1]):
            revised = repair(text)
            self.assertIn(r"\tsmarkcopy{31:12}{这里得到的是单态", revised)
            self.assertIn("热力学", revised)
            self.assertIn(r"g(E)e^{-\beta E}", revised)
            self.assertIn(r"\sqrt{E}", revised)
            self.assertNotIn("均由推导", revised)
            self.assertEqual(repair(revised), revised)

    def test_avoid_counterexamples_partial_proofs_and_different_models(self):
        for text in (LEVELS.replace("可分辨", "不可分辨"), LEVELS + "按单态计数。",
                     LEVELS.replace("能级", "非简并能级"), LEVELS.replace("N_i!}.", "N_i!}g_i."),
                     LEVELS.replace("约束", "\\subsection{另一题}\n约束"),
                     LEVELS.replace(r"\varepsilon_i N_i", r"\varepsilon_i N_i+V"),
                     LEVELS.replace(r"E=\sum", r"U=\sum"), LEVELS + "判断正误",
                     MULTIPLIER.replace("取", "\\subsection{另一题}\n取"),
                     MULTIPLIER.replace("1}{k_BT", "-1}{k_BT"), MULTIPLIER + "二维气体",
                     MULTIPLIER.replace("这一结果", "有人质疑这一结果"), MULTIPLIER + "已知态密度"):
            self.assertEqual(repair(text), text)

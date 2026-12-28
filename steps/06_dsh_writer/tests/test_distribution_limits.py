import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occupation_validation import repair_distribution_limits as repair


BOSE = r"化学势满足 \(B=\exp(-\mu/k_BT)\)。对粒子数守恒的玻色系统，\(B<1\)，即 \(\mu<0\)。"
GAS = r"""MB 平均间距 \(\Delta x\ll d\)；高压或强关联气体不满足此条件。
\[\frac{N}{V}\frac{\hbar^3}{8(mk_BT)^{3/2}}\ll 1.\]"""
BINOMIAL = r"""可分辨 \(W=\frac{N!}{N_1!(N-N_1)!}\)，\(N_1=N/2\)。
\[
\ln W_{\max}\approx N\ln2,
\qquad W_{\max}\approx e^{N\ln2}.
\]"""
FLUCTUATION = r"""MB \(n_i=n_{i0}(1+\delta_i),|\delta_i|\ll1\)
\[\sum_i n_{i0}\delta_i=0,\sum_i\varepsilon_i n_{i0}\delta_i=0.\]
\tsmarkcopy{2:00}{取 \(N=10^{16}\)、\(\overline{|\delta|}=10^{-7}\)，则}
\[
\frac{W}{W_0}\sim e^{-100}\approx10^{-43}.
\]"""


class DistributionLimitsTest(unittest.TestCase):
    def test_sign_definitions(self):
        self.assertIn("B>1", repair(BOSE))
        wrong_convention = BOSE.replace(r"-\mu", r"\mu")
        self.assertEqual(repair(wrong_convention), wrong_convention)

    def test_dilute_context(self):
        self.assertIn("需另检验", repair(GAS))
        self.assertEqual(repair(GAS.splitlines()[0]), GAS.splitlines()[0])

    def test_binomial_prefactor(self):
        self.assertIn(r"\frac{2^N}{\sqrt{\pi N/2}}", repair(BINOMIAL))
        other = BINOMIAL.replace("N_1=N/2", "N_1=N/3")
        self.assertEqual(repair(other), other)

    def test_conditional_bound_depends_on_inputs(self):
        output = repair(FLUCTUATION)
        self.assertIn(r"\lesssim e^{-50}", output)
        self.assertIn(r"\tsmarkcopy{2:00}", output)
        for other in (FLUCTUATION.replace("100", "200"), FLUCTUATION.replace(r"\varepsilon_i", "a"),
                      FLUCTUATION.replace(r"\overline{|\delta|}", r"\delta_{\rm rms}")):
            self.assertEqual(repair(other), other)

    def test_scope_and_idempotence(self):
        for text in (BOSE, GAS, BINOMIAL, FLUCTUATION):
            self.assertEqual(repair(repair(text)), repair(text))
            for prefix in ("反例", "判断正误", "% ", r"\begin{verbatim}"):
                self.assertEqual(repair(prefix + text), prefix + text)
            separated = text.replace("\n", "\n\\subsection{另一题}\n", 1)
            if separated != text:
                self.assertEqual(repair(separated), separated)

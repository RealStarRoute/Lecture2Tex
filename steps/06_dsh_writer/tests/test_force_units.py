import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import energy_signs as es


ROD = r"""\subsection{排水}
\tsmarkcopy{10:20}{密度已知。设圆柱浸入液体的长度为 \(x\)，浮力为}
\[ F_b=\rho' x g. \]
质量为 \(m=\rho l\)，重力为 \(\rho l g\)。
\[ m\frac{dv}{dt}=g(\rho l-\rho' x) \]
\[ \rho l\frac{dv}{dt}=g(\rho l-\rho' x) \]
代入运动方程得
\[ \rho l v\frac{dv}{dx}=g(\rho l-\rho' x) \]
\[ v=\sqrt{gl} \]
根号内量纲为速度平方，与 \(v\) 的量纲一致。
"""
ROPE = r"""\subsection{张力}
绳子整体静止，静摩擦力沿切向。
\[ F_T-F_T'=\mu_s F_T\,d\theta \]
\tsmarkcopy{20:30}{记 \(dF_T=F_T-F_T'\) 为沿绳元张力的变化量。}
\[ dF_T=-\mu_s F_T\,d\theta \]
\[ F_{TB}=F_{TA}e^{-\mu_s\theta} \]
"""


class ForceUnitsTest(unittest.TestCase):
    def test_mass_and_pressure(self):
        fixed = es.repair(ROD)
        self.assertIn(r"重力为 \(\rho S l g\)", fixed)
        self.assertIn(r"F_b=\rho' S x g", fixed)
        self.assertIn("开方后", fixed)
        self.assertIn("约去", fixed)
        self.assertIn(ROD.splitlines()[7], fixed)
        partial = ROD.replace(r"m=\rho l", r"m=\rho S l").replace(r"\rho' x g", r"\rho' S x g")
        self.assertEqual(es.repair(partial), fixed)

    def test_sign_and_scope(self):
        for sample in (ROPE, ROPE.replace("F_T", r"F_{\mathrm{T}}")):
            fixed = es.repair(sample)
            self.assertIn("即将滑动", fixed)
            self.assertIn(r"dF_T=F_T'-F_T", es._mech_math(fixed))
            self.assertIn(sample.splitlines()[2], fixed)
        raw = (ROD + ROPE).replace("\n", "\r\n")
        fixed = es.repair(raw)
        self.assertEqual(fixed.count("\r\n"), raw.count("\r\n"))
        self.assertEqual(fixed.count("tsmarkcopy"), raw.count("tsmarkcopy"))
        self.assertEqual(es.repair(fixed), fixed)

    def test_insufficient_or_conflicting_evidence(self):
        for raw in (ROD.replace("密度", "线密度"), ROD.replace("dx", "dt"),
                    ROD.replace("圆柱", "变截面圆柱"), ROD.replace("排水", "反例"),
                    ROPE.replace("变化量", "减少量"), ROPE.replace("静止", "静止，若"),
                    ROPE.replace("=-", "="), ROPE.replace("e^{-", "e^{"),
                    ROPE.replace("记", r"\section{另一题}记")):
            self.assertEqual(es.repair(raw), raw)


if __name__ == "__main__":
    unittest.main()

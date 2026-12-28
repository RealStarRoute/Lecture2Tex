"""Only fix claims contradicted by the draft's own entropy identities."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_evidence import repair_signs
from energy_signs import repair


SLOPE = r"熵与温度定义 \(\frac{dS}{dE}=\frac{1}{T}\)。" + "\n"
CONTACT = SLOPE + r"""热平衡取最大熵分布，\(S=S_1(E_1)+S_2(E_2)\)，\(E_2=E-E_1\)。
考虑负热容。
"""
ANALOGY = CONTACT + r"""\(1/T\) 对应吝啬度；温度反映给出能量的意愿。
"""
CURVE = "“丙支”曲线斜率为负，斜率随能量增大而降低。\n"
WRONG = r"\tsmarkcopy{4:31}{对“丙支”，\(T\) 越小越愿意给予，即能量越少越愿意给出。}"


class ThermalSigns(unittest.TestCase):
    def test_negative_branch_is_named_and_local(self):
        other = "“乙支”能量越少越愿意给出。"
        tex = ANALOGY + CURVE + WRONG + other + "% " + WRONG + "\r\n"
        expected = tex.replace(r"越小越愿意给予，即能量越少", r"越接近 \(0^-\)，越愿意给予，即能量越多", 1)
        self.assertEqual(repair(tex), expected)
        self.assertEqual(repair(expected), expected)

    def test_slope_alone_does_not_prove_curvature(self):
        for evidence in ("“丙支”斜率为负。\n", "“丙支”斜率随能量增加而减小。\n",
                         CURVE.replace("降低", "递增"), CURVE.replace("丙支", "甲支"),
                         CURVE + "“丙支”斜率随能量增加而增大。\n",
                         CURVE + "\\section{光学}\n折射率。\n\\section{负温度}\n"):
            tex = ANALOGY + evidence + WRONG
            self.assertEqual(repair_signs(tex), tex)
        for bad in (ANALOGY.replace("E-E_1", "E-E_1+W"),
                    ANALOGY.replace("对应吝啬度", "对应慷慨度"), ANALOGY.replace(SLOPE, "")):
            tex = bad + CURVE + WRONG
            self.assertEqual(repair_signs(tex), tex)

    def test_questions_quotes_and_headings_remain_untouched(self):
        for claim in (r"\begin{problem}" + WRONG + r"\end{problem}",
                      "\\begin{quote}\n" + WRONG + "\n\\end{quote}",
                      "\\subsection{辨析}\n" + WRONG, "% " + WRONG,
                      "有人认为" + WRONG, WRONG + "是否正确？"):
            tex = ANALOGY + CURVE + claim
            self.assertEqual(repair_signs(tex), tex)

    def test_negative_capacity_and_contact(self):
        claim = "若两系统斜率相等，则一定形成稳定热平衡。"
        self.assertIn("总熵在此取局部极大", repair_signs(CONTACT + claim))
        for tex in (SLOPE + claim, CONTACT + "两条曲线均严格凹，" + claim,
                    CONTACT.replace("最大熵分布", "某种分布") + claim):
            self.assertEqual(repair_signs(tex), tex)

    def test_conventional_temperature_and_inverse_scale(self):
        usual = "能量从高温处流向低温处。"
        wrong = r"若把 \(1/T\) 换成 \(T\)，则能量从高温处流向低温处，与常识相反。"
        self.assertEqual(repair_signs(CONTACT + usual), CONTACT + usual)
        self.assertIn("新温标数值较小处流向较大处", repair_signs(CONTACT + wrong))

    def test_equal_slopes_on_strictly_convex_curves(self):
        claim = "两个“甲类”系统能否稳定平衡取决于具体曲线。"
        pos = "“甲类”曲线斜率随能量增加而增大。"
        self.assertIn("总熵极小点", repair_signs(ANALOGY + pos + "\n" + claim))
        for counter in ("“乙类”斜率随能量增加而增大。", pos.replace("增大", "减小"), "“甲类”斜率为负。"):
            tex = ANALOGY + counter + "\n" + claim
            self.assertEqual(repair_signs(tex), tex)

    def test_concrete_lifetime_measurements_are_not_overwritten(self):
        proof = SLOPE + r"负温度，两能级有上限，\(N_0<N_1,T<0\)，\(N_0>N_1,T>0\)。"
        claim = "负温度只出现在粒子数反转态，是一种亚稳平衡态。"
        self.assertIn("不能判断该状态的寿命", repair_signs(proof + claim))
        for tex in (SLOPE + claim, proof + "本实验中，" + claim, proof + "受环境耦合影响，" + claim):
            self.assertEqual(repair_signs(tex), tex)

    def test_endpoint_is_not_an_entropy_rate(self):
        claim = "末态熵大于初态熵，故总熵单调递增。"
        tex = CONTACT + claim
        self.assertEqual(repair_signs(tex), tex)
        rate = r"\frac{dS}{dt}=(1/T_2-1/T_1)\frac{dE_2}{dt}>0."
        self.assertIn("瞬时熵增率", repair_signs(tex + "\n" + rate))

    def test_rms_is_not_an_instantaneous_speed(self):
        claim = r"分子平均平动动能 \(\frac{1}{2}mv^2=\frac{3}{2}kT\)。"
        tex = SLOPE + r"每个自由度平均动能为 \(kT/2\)。" + claim
        self.assertIn(r"m\overline{v^2}", repair_signs(tex))
        rms = tex + r"\(v\) 是方均根速率。"
        self.assertEqual(repair_signs(rms), rms)


if __name__ == "__main__":
    unittest.main()

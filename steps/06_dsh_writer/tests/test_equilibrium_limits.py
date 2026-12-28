import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from equilibrium_limits import repair


LAW = r"""
f_i=\frac{1}{B\exp(\varepsilon_i/k_{\mathrm B}T)+\eta}
f_i=\frac{1}{\exp\!\left(\dfrac{\varepsilon_i-E_{\mathrm F}}{kT}\right)+\eta}
0 & (\mathrm{MB}),\\
-1 & (\mathrm{BE}).
"""
ZERO = r"BE 分布中若粒子数不守恒，则 \(E_{\mathrm F}=0\)。"
PAIR = (r"BE 曲线在 \(E=0\) 处取有限值 \(3\)；"
        r"MB 曲线在 \(E=0\) 处大于 \(3\)；FD 曲线保持原样。")
LEFT = r"BE 曲线在 \(\epsilon<E_{\mathrm F}\) 区域急剧上升并趋向无穷大。"
LEVELS = r"""
\subsection{两能级}
x=\frac{E}{N\epsilon}
S=Nk[\ln2-\tfrac12((1-x)\ln(1-x)+(1+x)\ln(1+x))]
\frac1T=\frac{k}{2\epsilon}\ln\frac{1-x}{1+x}
"""


class TestEquilibriumLimits(unittest.TestCase):
    def test_analogies_and_chemical_potentials(self):
        from equilibrium_limits import repair
        text = """负温度与热平衡：“守财奴”系统，若其温度始终低于对方则持续索取能量，直至把对方能量吸光，不能形成稳定平衡。
“觉者”能量越少越愿意给予，“正常人”能量越高越愿意给予。
FD 和 BE 分布，MB 分布介于两者之间。
费米子和玻色子。量子粒子不可分辨，原因是波粒二象性：波函数交叠时无法区分粒子。"""
        out = repair(text)
        for key in ("C_+","初始热流","x=(E-","全同量子粒子"):
            self.assertIn(key,out)
        self.assertEqual(repair(out),out)
        self.assertEqual(repair("反例："+text),"反例："+text)

    def test_temperature_and_moments(self):
        from equilibrium_limits import repair
        src = r"""负热容与负温度；它与上述类比中的负斜率情形不同。
\subsection{理想气体}
不确定性原理 \Delta p_x\,\Delta x
\frac{p_x^2}{2m}=E_k=\frac{1}{2}k_{\mathrm B}T
\subsection{温度}
分子动能的统计平均值，能量量纲
\frac{1}{2}mv^2=\frac{3}{2}kT."""
        updated = repair(src)
        for term in ("负斜率正对应负温度",r"\langle v^2",r"\langle p_x^2"):
            self.assertIn(term,updated)
        self.assertEqual(updated,repair(updated))
        self.assertNotIn("负斜率正对应负温度",repair("辨析："+src))

    def test_thermal_energy_scope(self):
        from equilibrium_limits import repair
        src = r"""等温大气的分子数密度：分子动能一定，只需考虑重力势能的变化。
\subsection{双势阱}
势垒高度为 \(U_{A^*}\)，\(E_A=U_{A^*}-U_A\)。
\int_{E_A}^{\infty}n_E\,dE=A\exp\!\left(-\frac{E_A}{kT}\right)
按能量分布的杂质原子数密度，\(A\) 为归一化常数。而不是单位时间的跳跃频率。"""
        updated = repair(src)
        for term in ("动能分布相同","顶部势能","前因子"):
            self.assertIn(term,updated)
        self.assertEqual(updated,repair(updated))
        self.assertNotIn("前因子",repair(src.replace("双势阱","其他")))

    def test_fermi_probability_is_per_state(self):
        from equilibrium_limits import repair
        tex = r"""f_{FD}(E)=\frac{1}{e^{(E-E_F)/(k_BT)}+1}
\overline n(E_F)=\frac{1}{e^{0}+1}=\frac12
在 \(E_F\) 处占据概率为一半，即该能级上的占据概率为一半。"""
        self.assertIn("单粒子态",repair(tex))
        self.assertEqual(repair(repair(tex)),repair(tex))
        altered = tex.replace("+1","-1")
        self.assertEqual(repair(altered),altered)

    def test_unified_law_has_dimensionless_occupancies(self):
        claim = (r"平均占据数统一写成含费米能级 \(E_{\mathrm F}\) 的式子" + LAW
                 + r"+1 & (\mathrm{FD}), 各分布均正比于玻尔兹曼因子："
                 r"f_{\mathrm{MB}}(E)=\frac{1}{\int e^{-E/kT}\,dE}\,e^{-E/kT}\propto e^{-E/kT}")
        fixed = repair(claim)
        self.assertIn("化学势",fixed)
        self.assertIn("乘态密度",fixed)
        self.assertNotIn(r"\int",fixed)
        self.assertEqual(repair(fixed),fixed)
        for alt in ("反例"+claim,claim.replace("FD","X")):
            self.assertEqual(repair(alt),alt)
        self.assertIn(r"\int",repair("概率密度："+claim))

    def test_nonconserved_origin(self):
        text = LAW + ZERO + "\n" + PAIR
        fixed = repair(text)
        self.assertIn(r"E\to 0^{+}", fixed)
        self.assertIn(r"1/B", fixed)
        self.assertIn("FD 曲线保持原样。", fixed)
        self.assertEqual(repair(fixed), fixed)
        for guard in ("", ZERO + r"\(B>1\)", ZERO + "\n\\subsection{新模型}"):
            text = LAW + guard + "\n" + PAIR
            self.assertEqual(repair(text), text)

    def test_positive_side_in_both_notations(self):
        for mu in (r"E_{\mathrm F}", r"\mu"):
            text = (LAW + r"\tsmarkcopy{00:40}{" + LEFT + "}" + "\n" +
                    r"玻色爱因斯坦分布在 \(\varepsilon_i<E_{\mathrm F}\) 时指数因子小于 \(1\)，"
                    r"分母可趋于零，故平均占据数可趋于无穷大，并非有限值。").replace(r"E_{\mathrm F}",mu)
            fixed = repair(text)
            self.assertEqual(fixed.count(r"\to " + mu + "^{+}"), 2)
            self.assertIn(r"\tsmarkcopy{00:40}{BE", fixed)
            self.assertEqual(repair(fixed), fixed)

    def test_guard_missing_or_conflicting_evidence(self):
        for text in (LEFT, LAW + "负温\n" + LEFT, LAW + "并非" + LEFT,
                     LAW.replace("-1", "+1") + LEFT, LAW + LEFT.replace("<", ">"),
                     LAW.replace(r"E_{\mathrm F}", r"\mu") + LEFT):
            self.assertEqual(repair(text), text)

    def test_high_energy_limit_requires_three_statistics(self):
        text = LAW + r"三条曲线在 \(\epsilon>E_{\mathrm F}+kT\) 的高能区趋于重合。"
        self.assertEqual(repair(text), text)
        self.assertIn(r"\gg kT", repair("+1&(FD)\n" + text))

    def test_existing_approach_directions_are_preserved(self):
        prior = LEVELS + r"\(T\to+\infty\)；\(T\to-\infty\)。"
        text = prior + r"因此 \(E=0\) 处对应“比正无穷大温度更高”的负无穷大温度。"
        fixed = repair(text)
        self.assertTrue(fixed.startswith(prior))
        self.assertIn("从高能侧逼近", fixed)

    def test_two_sided_temperature_and_caption(self):
        note = r"因此 \(E=0\) 处为负无穷大温度。"
        caption = r"PPT：熵 $S/Nk$ 随能量 $x$ 变化的倒抛物线，峰值在 $\ln 2$。"
        fixed = repair(LEVELS + note + "\n" + caption)
        self.assertIn("凹曲线", fixed)
        self.assertIn(r"\(1/T=0\)", fixed)
        self.assertIn(r"\(+\infty\) 和 \(-\infty\)", fixed)
        self.assertEqual(repair(fixed), fixed)
        for text in (LEVELS.replace("1-x", "x-1") + note, LEVELS + "误区\n" + note,
                     LEVELS + caption.replace("倒抛物线", "近似倒抛物线")):
            self.assertEqual(repair(text), text)

"""输运公式的正向、反向和缺证据场景。只依赖标准库。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transport_consistency import repair
from numeric_evidence import repair_scientific_chains


class SpeedMomentTests(unittest.TestCase):
    def test_require_a_separate_derivation_of_the_mean(self):
        item = r"""\tsmarkcopy{1:02:03}{取统计平均。}
\[
\overline{u^2}=2\overline{v^2},\qquad
\overline{u^2}=2\overline{v^2},\qquad \overline{u}\approx\sqrt{\overline{u^2}}=\sqrt{2}\sqrt{\overline{v^2}}.
\]
由相对速率分布得 \(\overline{u}=\sqrt{2}\,\overline{v}\)，与上式一致。"""
        out = repair(item)
        self.assertEqual(out.count(r"\overline{u^2}=2"), 1)
        self.assertNotIn(r"\approx", out)
        self.assertIn("均方根速率", out)
        self.assertEqual(repair(out), out)
        for guarded in [item.replace("统计平均", "判断正误"), item.replace("由相对速率分布", "由此"),
                        item.replace(r"\,\overline{v}",r"\,\overline{w}"),
                        r"\begin{example}" + "\n" + item]:
            self.assertEqual(repair(guarded), guarded)


LAWS = r"""热流密度为
\[
h=-\kappa\frac{\mathrm{d}T}{\mathrm{d}x}.
\]

扩散形成质量流，扩散定律为
\[
j_n=-D\frac{d\rho}{dx}.
\]

\tsmarkcopy{12:34}{电势差使电荷迁移，形成电流。}
\[
  \vec{j}=-\sigma\frac{\mathrm dU}{\mathrm dx}.
\]"""

PAIR = r"""扩散和电导的规律可作类比，扩散通量、电流密度分别为
\[
j_n=-D\frac{d\rho}{dz},\qquad
\vec j = -\sigma \dfrac{dU}{dz},
\]
电流密度向量记为 \(\vec j\)。"""

FLUX = r"""单位面积的能流密度为
\[
J=\frac{\overline{v}}{6}
\left[(n\overline{\varepsilon})_{x=x_0-\overline{\lambda}}
-(n\overline{\varepsilon})_{x=x_0+\overline{\lambda}}\right].
\]
\tsmarkcopy{01:23}{取左侧减右侧，作一阶展开。}
\[
J\approx\frac{\overline{v}}{6}
\frac{\mathrm{d}(n\overline{\varepsilon})}{\mathrm{d}x}\bigg|_{x=x_0}
\Delta x
=-\frac{\overline{v}}{6}
\frac{\mathrm{d}(n\overline{\varepsilon})}{\mathrm{d}x}\bigg|_{x=x_0}
2\overline{\lambda},
\]
\tsmarkcopy{01:24}{两点间距为 \(\Delta x=2\overline{\lambda}\)。}"""

OTHER = r"""通量的近似表达式
\[
Q=C[f_{y=y_0-a}-f_{y=y_0+a}]
\]
令 \(\Delta y=2a\)，在中心展开
\[
Q \approx C\frac{df}{dy}|_{y=y_0}\Delta y
= -C\frac{df}{dy}|_{y=y_0}2a.
\]"""


KINETIC = r"""\subsection{例题：碰撞过程}
\begin{example}
求氦在标准状态（\(273\text{ K}\) 和 \(1\) 个标准大气压）下 \(2\text{ s}\) 内分子的平均自由程和平均碰撞次数。已知分子直径 \(d=2.0\times10^{-10}\text{ m}\)。
\end{example}
\tsmarkcopy{20:00}{\noindent\textbf{解：}}
\[
\overline{v}=\sqrt{\frac{8RT}{\pi M}}
=\sqrt{\frac{8\times8.31\times273}{4\times10^{-3}\pi}}
=1.20\times10^{3}\ \text{m}\cdot\text{s}^{-1},
\]
\[
n=\frac{p}{k_BT}=\frac{1.013\times10^{5}}{1.38\times10^{-23}\times273}
=2.69\times10^{25}\ \text{m}^{-3},
\]
\[
\overline{\lambda}=\frac{1}{\sqrt{2}\pi d^2 n}
=\frac{1}{\sqrt{2}\pi(2.0\times10^{-10})^2\times2.69\times10^{25}}
=2.20\times10^{-7}\ \text{m},
\]
\[
\overline{Z}=\frac{\overline{v}}{\overline{\lambda}}
=\frac{1.20\times10^{3}}{2.20\times10^{-7}}
=5.45\times10^{9}\ \text{s}^{-1}.
\]
\tsmarkcopy{20:23}{故 \(2\text{ s}\) 内平均碰撞次数为 \(1.09\times10^{10}\) 次。}"""
DIFFUSION = r"""由
\[
D=\frac{1}{3}\bar v\,\bar\lambda,
\]
\tsmarkcopy{04:10}{同温下，分子质量小的气体 \(\bar v\) 较大，扩散更快。}"""
SCALING = r"""刚球模型
\[
D=\frac{1}{3}\bar v\,\bar\lambda.
\]
定温时，\(\bar\lambda\propto1/n\)，\(D\propto1/n\)。
理论预言
\[
D\propto T^{3/2}.
\]
实验给出
\[
D\propto T^{1.8}.
\]"""
SOLID = r"""固体的导热由晶格振动决定。绝缘晶体中声子散射起重要作用。"""


class KineticConditionsTest(unittest.TestCase):
    def test_restores_implicit_labels_but_keeps_numeric_checks_and_log(self):
        prepared = repair(KINETIC)
        self.assertIn("平均速率为", prepared)
        self.assertEqual(prepared.count("2.20"), 2)
        result, log = repair_scientific_chains(prepared)
        self.assertEqual([entry["after"] for entry in log if entry["status"] == "fixed"],
                         ["2.09", "2.09", "5.74", "1.15"])
        self.assertIn(r"\tsmarkcopy{20:23}{故 \(2\,\mathrm{s}\) 内平均碰撞次数为 \(1.15", result)
        self.assertEqual(repair(result), result)
        for old, new in (("273", "275"), ("2.0", "2.1"), (r"\text{ m}",r"\text{ cm}"),
                         ("1.09", "1.12"), ("2.20", "2.25"), ("5.45", "5.59")):
            with self.subTest(new=new):
                prepared = repair(KINETIC.replace(old, new, 1))
                self.assertEqual(repair_scientific_chains(prepared)[0], prepared)

    def test_excludes_unknown_scope_and_wall_limited_motion(self):
        for old, new in ((r"\overline",r"\tilde"), ("分子直径", "有效直径"), ("求氦","测量"),
                         ("例题", "判断正误"), (r"d^2", "d"), (r"n=\frac", r"N=\frac"),
                         (r"\end{example}", "\\end{example}\n容器限制不可忽略。")):
            raw = KINETIC.replace(old, new, 1)
            self.assertEqual(repair(raw), raw)

    def test_scope_conditions_only_affect_matching_theoretical_claim(self):
        for raw, expected in ((DIFFUSION, DIFFUSION.replace("同温下", "在温度和平均自由程都相同时")),
                              (SCALING, SCALING.replace("理论预言", "定压下，理论预言")),
                              (SOLID, SOLID.replace("固体的导热由晶格振动决定",
                                                  "在绝缘晶体中，热量主要通过晶格振动（声子）传递"))):
            self.assertEqual(repair(raw), expected)
            self.assertEqual(repair(expected), expected)
        for raw in (SCALING.replace("理论预言", "实验给出"), SCALING.replace("刚球模型", "量子模型"),
                    SCALING.replace("刚球模型", "定容的刚球模型"), SCALING.replace("D\\propto1/n", ""),
                    SCALING.replace("理论预言", "\\section{新模型}\n理论预言"),
                    SCALING.replace("1/n", "1/n^2"), SCALING.replace("刚球模型", "不满足刚球假设"),
                    DIFFUSION.replace("由", "两组碰撞截面不同，由"), DIFFUSION.replace("D=", "E="),
                    DIFFUSION.replace("同温下", "同温同压下"), SOLID.replace("绝缘晶体", "金属")):
            self.assertEqual(repair(raw), raw)

    def test_no_edits_in_disputes_or_quoted_material(self):
        for sample in (KINETIC, SOLID, SCALING, DIFFUSION, PAIR):
            for prefix in ("\\section{辨析题}\n\\subsection{分析}", "\\begin{quote}", "请判断以下说法。"):
                with self.subTest(prefix=prefix, sample=sample[:16]):
                    raw = prefix + "\n" + sample
                    self.assertEqual(repair(raw),raw)


class TransportConsistencyTest(unittest.TestCase):
    def test_siblings_require_matching_direction_and_electrical_context(self):
        for raw in (LAWS, LAWS.replace("}x}", "}y}").replace("dx}", "dy}")):
            axis = "y" if "{dy}" in raw else "x"
            self.assertEqual(repair(raw), raw.replace(r"\vec{j}", "j_"+axis))
        for old,new in (("电荷","介质"), ("电势","温度"), ("扩散形成质量流，扩散","传热"),
                        ("}x}", "}z}"), ("{dx}", "{dy}"), ("dU", "dT"),
                        ("电流", "三维电流"), ("电流", "电流沿 y 方向"), ("热流密度", "反例中的热流密度")):
            with self.subTest(new=new):
                raw = LAWS.replace(old, new, 1)
                self.assertEqual(repair(raw), raw)
        for raw in (LAWS.split("\n\n", 1)[1], LAWS.replace("扩散形成", "\\section{另一题}\n扩散形成")):
            self.assertEqual(repair(raw), raw)

    def test_pair_uses_axis_and_only_changes_left_hand_side(self):
        fixed = PAIR.replace(r"\vec j =", "j_z =")
        self.assertEqual(repair(PAIR), fixed)
        self.assertEqual(repair(fixed), fixed)
        for token in ("电导","扩散通量","电流密度","分别"):
            raw = PAIR.replace(token,"")
            self.assertEqual(repair(raw), raw)
        for old,new in (("{dz}","{dx}"),("dU",r"\partial U"),("dU","dT"),
                        ("电导","各向异性电导"),("分别","沿 x 方向分别"),
                        ("电导","反例中的电导"), ("向量","向量，此式有误，")):
            raw = PAIR.replace(old, new, 1)
            self.assertEqual(repair(raw), raw)

    def test_vectors_and_continuations_are_not_scalar_components(self):
        for rhs in (r"\nabla U",r"\frac{dU}{dz}\hat z",r"\frac{dU}{dz}+\vec b",
                    "\\frac{dU}{dz}\n\\vec e_z",r"\frac{\partial U}{\partial z}",r"\frac{dU}{dt}"):
            raw = PAIR.replace(r"\dfrac{dU}{dz}",rhs)
            self.assertEqual(repair(raw),raw)

    def test_symmetric_difference_preserves_formulas_and_markup(self):
        alias = (FLUX.replace(r"\overline{v}",r"\bar v").replace(r"\overline{\lambda}",r"\bar\lambda")
                 .replace(r"\overline{\varepsilon}",r"\bar\varepsilon").replace(r"\mathrm{d}", "d")
                 .replace(r"\left[",r"\Big[").replace(r"\right]",r"\Big]"))
        for raw in (FLUX, alias, FLUX.replace("\n","\r\n"), OTHER):
            fixed = (raw.replace(r"\approx\frac",r"\approx-\frac")
                     .replace(r"\approx C",r"\approx -C"))
            self.assertEqual(repair(raw),fixed)
            self.assertEqual(repair(fixed),fixed)

    def test_difference_requires_signed_span_sampling_order_and_endpoint(self):
        for old,new in (
            (r"\Delta y=2a",r"\Delta y=-2a"), (r"\Delta y=2a",r"\Delta y=2b"),
            (r"\Delta y=2a",r"\Delta y=2a^2"), (r"\Delta y=2a","相邻两点"),
            ("y_0-a","y_0+a"), ("y_0+a","y_0+b"), ("-f_","-g_"), ("-f_","+f_"),
            ("df","dg"), ("dy","dx"), ("C[","B["), ("-C","C"), ("-C","-K"),
            ("}2a.","}2b."), ("|_{y=y_0}", "|_{y=y_1}"), ("Q=","R="),
            ("展开","展开，右侧减左侧"), ("令","\\subsection{新问题}\n令"),
            ("通量","原式中的通量"), ("令","此式错误，令")):
            with self.subTest(new=new):
                raw = OTHER.replace(old,new,1)
                self.assertEqual(repair(raw),raw)
        self.assertEqual(repair(OTHER.split("\\]\n",1)[1]),OTHER.split("\\]\n",1)[1])

    def test_examples_and_unrelated_chapters(self):
        for env in ("quote", "problem", "exercise", "verbatim", "example"):
            raw = "\\begin{"+env+"}\n"+FLUX+"\n"+PAIR+"\n\\end{"+env+"}"
            self.assertEqual(repair(raw),raw)
        text = PAIR+"\n\n\\section{另一节}\n"+OTHER
        self.assertEqual(repair(text),repair(PAIR)+"\n\n\\section{另一节}\n"+repair(OTHER))



class HeatCapacityTests(unittest.TestCase):
    def test_total_capacity_requires_total_count_and_unscaled_formula(self):
        item = r"""\subsection{爱因斯坦晶格}
\tsmarkcopy{01:50}{可推导出单原子晶体的体积比热容为}
\[
C_V(T)=\frac{dU}{dT}=3N k_{B} f(T)
\]
其中 \(N\) 为总原子数。"""
        self.assertEqual(repair(item), item.replace("体积比热容", "总热容"))
        for sample in (item.replace("总原子数", "原子数密度"),
                       item.replace("3N", "3n"), item.replace("f(T)", "f(T)/V"),
                       item.replace("f(T)", r"\frac{f(T)}{V}"),
                       item.replace("推导出", "不能推导出"),
                       r"\section{辨析}" + "\n" + item,
                       r"\begin{exercise}" + "\n" + item + r"\end{exercise}"):
            with self.subTest(sample=sample):
                self.assertEqual(repair(sample), sample)

    def test_debye_number_density_with_limits_as_items(self):
        sample = r"""\subsection{德拜热容}
态密度以单位体积计，\(n\) 为粒子数密度。
\[
C_v=9nk_B(T/\theta_D)^3\int_0^{\theta_D/T}f(x)\,dx
\]
\begin{itemize}
\item 当 \(T\gg\theta_D\) 时，热容趋近于定值 \(3N k_B\)。
\item 当 \(T\ll\theta_D\) 时，
\[
C_v\approx\frac{12\pi^4N k_B}{5}(T/\theta_D)^3
\]
\end{itemize}"""
        expected = sample.replace("N k_B", "n k_B")
        self.assertEqual(repair(sample), expected)
        self.assertEqual(repair(expected), expected)
        for old, new in ((r"\ll",r"\gg"), ("9n","9N"), ("粒子数密度","总粒子数"),
                         ("热容趋近", "总热容趋近"), ("C_v\\approx","C_V\\approx"),
                         (r"\begin{itemize}",r"\begin{itemize}以下改用总粒子数。")):
            with self.subTest(new=new):
                raw = sample.replace(old, new)
                self.assertEqual(repair(raw), raw)

    def test_debye_modes_not_thermal_occupation(self):
        raw = r"""\section{德拜模型}
热容为
\[
C_v=\frac{\partial}{\partial T}\int_0^{\omega_D}\frac{\hbar\omega}{e^{\hbar\omega/(k_BT)}-1}D(\omega)\,d\omega
\]
\(D(\omega)\) 为态密度，即单位体积、单位频率内的声子数目；
\(D(\omega)\,d\omega\) 表示单位体积内频率在 \(\omega\sim\omega+d\omega\) 内的声子数。
另求声子数。
\[
C_v=9nk_B(T/\theta_D)^3\int_0^{\theta_D/T}f(x)\,dx
\]
\(n\) 是原子密度。"""
        expected = raw.replace("声子数目", "振动模式数").replace("内的声子数", "内的振动模式数")
        self.assertEqual(repair(raw), expected)
        self.assertEqual(repair(expected), expected)
        for sample in (raw.replace("D(", "g(", 1), raw.replace("-1", "+1"),
                       raw.replace("9nk", "9Nk"), raw.replace("另求", "乘以占据数后求"),
                       raw.replace("另求", "这段话有误。另求")):
            self.assertEqual(repair(sample), sample)

    def test_volume_density_limits_use_matching_count(self):
        item = r"""\subsection{德拜热容}
态密度以单位体积计，\(n\) 表示原子数密度。
\[
C_V=9nk_B (T/\theta_D)^3\int_0^a g(x)\,dx
\]
高温极限热容趋于 \(3Nk_B\)，低温极限时
\[
C_V\sim\frac{12\pi^4Nk_B}{5}(T/\theta_D)^3
\]"""
        out = repair(item)
        self.assertIn("3nk_B", out)
        self.assertIn("^4nk_B", out)
        self.assertEqual(repair(out), out)
        for guard in [item.replace("9nk", "9Nk"), item.replace("原子数密度", "总原子数"),
                      item.replace("高温极限", r"\section{其他模型}" + "\n高温极限"),
                      item.replace("高温极限", "换为总热容，高温极限"),
                      item.replace("高温极限", "判断正误，高温极限"),
                      item.replace(r"C_V\sim", r"C_v\sim"),
                      r"\begin{problem}" + "\n" + item + r"\end{problem}"]:
            self.assertEqual(repair(guard), guard)

    def test_total_and_per_atom(self):
        crystal = r"杜隆珀蒂定律。故所有晶体的分子热容为 \(3k_B\)，摩尔热容为 \(3R\)。"
        self.assertIn("一摩尔原子", repair(crystal))
        self.assertEqual(repair("错误：" + crystal), "错误：" + crystal)
        atom = r"由总内能推导单原子晶体的体积比热容。爱因斯坦模型 \(C(T)=3Nk_B f(T)\)，\(N\) 是总原子数。"
        self.assertIn("总热容", repair(atom))
        self.assertEqual(repair("改用单位体积，" + atom), "改用单位体积，" + atom)

if __name__ == "__main__":
    unittest.main()

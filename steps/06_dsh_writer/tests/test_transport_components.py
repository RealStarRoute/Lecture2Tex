"""输运公式修正只取本式、相邻推导和局部说明为依据。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import normalize_transport


CURRENT = r"\vec{j}=-\sigma\frac{\mathrm{d}U}{\mathrm{d}x}."
PAIR = r"""h=-\kappa\frac{\mathrm{d}T}{\mathrm{d}x},\qquad
j_n=-D\frac{\mathrm{d}\rho}{\mathrm{d}x},\qquad
"""


def display(body):
    return "\\[\n" + body + "\n\\]"


class SphericalFluxTest(unittest.TestCase):
    step = r"\rho_\infty-\rho=\frac{W}{4\pi D}\left(\frac{1}{R}-0\right),"
    derivation = "\n".join((
        r"\begin{proof}",
        "水蒸气沿径向向外扩散。由菲克定律，通过球面的质量流率为",
        display(r"W=-D\frac{\mathrm{d}\rho}{\mathrm{d}r}\,4\pi r^2."),
        r"准稳态下，任一时刻通过各球面的 \(W\) 相同。于是",
        display(r"\frac{\mathrm{d}\rho}{\mathrm{d}r}=-\frac{W}{4\pi D r^2}."),
        r"从水滴表面 \(r=R\) 积分到远处 \(r\to\infty\)，得",
        display(step),
        "即",
        display(r"W=4\pi D(\rho-\rho_\infty)R."),
        r"\end{proof}",
    ))
    chain = (r"\rho_\infty-\rho=\frac{W}{4\pi D}\left(\frac{1}{R}-\frac{1}{\infty}\right)"
             r"=\frac{W}{4\pi DR}.")
    mass_rate = "\n".join((
        r"\tsmarkcopy{1:16:43}{由菲克定律，通过半径 \(r\) 的球面的质量流为}",
        display(r"\frac{\mathrm{d}m}{\mathrm{d}t}=-D\frac{\mathrm{d}\rho}{\mathrm{d}r}\,4\pi r^2 ."),
        r"\tsmarkcopy{1:16:43}{稳态扩散时，通过各球面的质量流相同，记为 \(W\)，于是}",
        display(r"\frac{\mathrm{d}\rho}{\mathrm{d}r}=-\frac{W}{4\pi D r^2}."),
        r"\tsmarkcopy{1:16:43}{从水滴表面 \(r=R\) 积分到远处 \(r\to\infty\)，得}",
        display(chain),
        r"\tsmarkcopy{1:16:43}{由此解得}",
        display(r"W=4\pi D(\rho-\rho_\infty)R,"),
        r"\tsmarkcopy{1:16:43}{这里 \(\rho>\rho_\infty\)，故 \(W>0\)，表示水蒸气向外扩散。}",
    ))

    def test_mass_rate_needs_both_negative_signs_and_preserves_markup(self):
        fixed = self.mass_rate.replace(self.chain, self.chain.replace("=", "=-"))
        self.assertEqual(normalize_transport(self.mass_rate), fixed)
        self.assertEqual(normalize_transport(fixed), fixed)
        # 另一球半径、浓度与通量记号。保留换行、排版空隙和分式写法。
        raw = (self.mass_rate.replace(r"\rho", "c").replace("W", "J").replace("R", "a")
               .replace(r"4\pi D(c-c_\infty)a", r"4\pi Da(c-c_\infty)")
               .replace(r"\frac{1}{\infty}", "0").replace(r"\mathrm{d}", r"\mathrm d ")
               .replace(r"=\frac{J}", "\n =  " + r"\dfrac{J}").replace("\n", "\r\n"))
        self.assertEqual(normalize_transport(raw), raw.replace(r"=  \dfrac", r"=  -\dfrac"))

    def test_mass_rate_does_not_imply_outward_flux(self):
        for old, new in (
            ("质量流为", "水滴自身的质量变化率为"), (r"记为 \(W\)", r"记为 \(Q\)"),
            (r"\rho>\rho_\infty", r"\rho<\rho_\infty"), ("W>0", "W=0"), ("W>0", "H>0"),
            ("向外", "向内"), ("向外", "不向外"), ("这里", "\\subsection{新题}这里"),
            ("这里", "\n\n这里"), ("稳态", "非稳态"), ("稳态", r"\(D(r)\) 下的稳态"),
            (r"r=R", "r=a"), (r"r=R", "r=R/2"), (r"r\to\infty", "r=b"), (r"r^2", "r"),
            (r"\frac{1}{\infty}", r"\frac{1}{b}"), (r"\frac{1}{R}", r"\frac{1}{a}"),
            (r"\rho_\infty-\rho", r"\rho-\rho_\infty"),
            (r"\frac{W}{4\pi DR}", r"-\frac{W}{4\pi DR}"),
            (r"\frac{W}{4\pi DR}", r"\frac{J}{4\pi DR}"),
            (r"\frac{W}{4\pi DR}", r"\frac{W}{4\pi DR}+C"),
            (r"\frac{W}{4\pi D r^2}", r"\frac{W}{4\pi K r^2}"),
            (r"W=4\pi D", r"W=-4\pi D"),
        ):
            with self.subTest(old=old, new=new):
                raw = self.mass_rate.replace(old, new)
                self.assertNotEqual(raw, self.mass_rate)
                self.assertEqual(normalize_transport(raw), raw)
        question = (r"\begin{example}取随半径变化的扩散系数 \(D(r)\)。"
                    + display(r"W=4\pi D(\rho-\rho_\infty)R.") + r"\end{example}")
        self.assertEqual(normalize_transport(question + self.mass_rate), question + self.mass_rate)

    def test_chained_terms_must_have_the_same_order_and_sign(self):
        direct = self.derivation.replace(self.step, self.chain)
        fixed = direct.replace(self.chain, self.chain.replace("=", "=-"))
        self.assertEqual(normalize_transport(direct), fixed)
        reverse = direct.replace(r"\frac{1}{R}-\frac{1}{\infty}", r"\frac{1}{\infty}-\frac{1}{R}")
        for raw in (reverse, reverse.replace(r"=\frac{W}{4\pi DR}", r"=-\frac{W}{4\pi DR}"),
                    self.mass_rate + "以上推导不成立。", "检查以下错误推导。" + self.mass_rate):
            self.assertEqual(normalize_transport(raw), raw)

    def test_outward_integral_changes_a_single_sign_and_is_idempotent(self):
        fixed = self.derivation.replace(self.step, self.step.replace("=", "=-"))
        self.assertEqual(normalize_transport(self.derivation), fixed)
        self.assertEqual(normalize_transport(fixed), fixed)
        # 同一公式在题设中或另一节独立出现时不沿用本段证据。
        other = display(self.step) + "\n\\section{另一节}\n"
        self.assertEqual(normalize_transport(other + self.derivation + other), other + fixed + other)

    def test_same_integral_for_constant_thermal_conductivity(self):
        raw = self.derivation.replace(self.step, r"\rho_{\infty} - \rho = \dfrac{W}{4\pi D R}.")
        raw = (raw.replace("水蒸气沿径向向外扩散。由菲克定律，通过球面的质量流率为",
                           "热量径向向外传导。由傅里叶定律，通过球面的热流为")
               .replace("水滴", "球").replace(r"\rho", "T").replace("W", "H").replace("D", r"\kappa")
               .replace(r"\mathrm{d}", "d").replace("r^2", "r^{2}").replace("\n", "\r\n"))
        self.assertEqual(normalize_transport(raw), raw.replace(r"= \dfrac", r"= -\dfrac"))

    def test_preserve_other_directions_and_unconfirmed_equations(self):
        for old, new in (
            (r"\rho_\infty-\rho", r"\rho-\rho_\infty"),
            (r"\frac{1}{R}-0", r"0-\frac{1}{R}"),
            (r"r=R", r"r=R_1"), (r"r\to\infty", "r=b"),
            (r"r^2", "r"), ("向外", "向内"), ("准稳态", "非稳态"),
            ("W=-D", "W=D"), (r"=-\frac{W}", r"=\frac{W}"),
            (r"\frac{W}{4\pi D}", r"\frac{H}{4\pi D}"),
            (r"W=4\pi D", r"W=-4\pi D"), (r"W=4\pi D", r"W=4\pi D(r)"),
            (r"(\rho-\rho_\infty)R", r"(\rho-\rho_\infty)R^2"),
            ("即", r"\section{新的问题}即"), ("即", "即\n\n"),
        ):
            with self.subTest(new=new):
                raw = self.derivation.replace(old, new)
                self.assertNotEqual(raw, self.derivation)
                self.assertEqual(normalize_transport(raw), raw)
        for raw in (self.derivation.partition("即")[0], self.derivation.partition("准稳态")[2]):
            self.assertEqual(normalize_transport(raw), raw)

    def test_protect_variable_coefficients_quotes_and_error_examples(self):
        for lead in (r"扩散系数为 \(D(r)\)。", r"\(D\) 随位置改变。", r"\(D<0\)。",
                     "变系数扩散。", "原式照录。", "检查下式是否成立。", "错误推导如下。"):
            raw = lead + self.derivation
            self.assertEqual(normalize_transport(raw), raw)
        for env in ("quote", "verbatim", "example"):
            raw = rf"\begin{{{env}}}" + self.derivation + rf"\end{{{env}}}"
            self.assertEqual(normalize_transport(raw), raw)
        raw = self.derivation + "上面的积分漏了负号，等式不成立。"
        self.assertEqual(normalize_transport(raw), raw)


class TransportComponentsTest(unittest.TestCase):
    def test_parallel_laws_are_verified_in_each_chapter(self):
        shear = r"\tau=-\eta\frac{du}{dy},\qquad" + "\n"
        first = ("\\section{输运}\n将各现象写成统一形式：\n"
                 + display(shear + PAIR + CURRENT) + "\n电势梯度驱动电荷输运。")
        second = ("\\section{微观解释}\n热传导、扩散与电导的宏观规律为\n"
                  + display(PAIR + CURRENT) + "\n输运表示净迁移。单个分子不能代表整体。")
        for raw in (first, second, first + "\n" + second):
            fixed = raw.replace(r"\vec{j}", "j_x")
            self.assertEqual(normalize_transport(raw), fixed)
            self.assertEqual(normalize_transport(fixed), fixed)

    def test_component_tracks_coordinate_and_preserves_vector_definition(self):
        raw = (r"电流密度 \(\vec j\) 与电势的关系" + "\n"
               + display(r"  \vec j = -\sigma \frac{dU}{dz},"))
        self.assertEqual(normalize_transport(raw), raw.replace(r"  \vec j", "  j_z"))
        raw = "电流由电势分布不均匀引起。\n" + display(CURRENT) + "\n其中系数为电导率。"
        self.assertEqual(normalize_transport(raw), raw.replace(r"\vec{j}", "j_x"))

    def test_one_dimensional_axis_requires_explicit_local_definition(self):
        raw = (r"电流由电势差引起，沿 \(z\) 方向的一维形式为" + "\n"
               + display(PAIR.split("\n", 1)[1].replace("}x}", "}z}") + CURRENT.replace("}x}", "}z}"))
               + "\n" + r"其中 \(\vec j\) 是电流密度，电导率记作 \(\sigma\)。")
        self.assertEqual(normalize_transport(raw), raw.replace(r"\vec{j}", "j_z"))
        for token in ("一维", "方向", "电流密度", "电导率", "电势"):
            other = raw.replace(token, "")
            self.assertEqual(normalize_transport(other), other)
        other = raw.replace("}z}", "}x}", 1)
        self.assertEqual(normalize_transport(other), other)

    def test_unbraced_differential(self):
        raw = "导电规律\n" + display((PAIR+CURRENT).replace(r"\mathrm{d}", r"\mathrm d"))
        self.assertEqual(normalize_transport(raw),raw.replace(r"\vec{j}","j_x"))
        bad = raw.replace(" dx", " dy", 1)
        self.assertEqual(normalize_transport(bad),bad)

    def test_law_named_after_display(self):
        raw = "以下三个输运规律\n" + display(PAIR + CURRENT) + "\n分别表示传热、扩散和导电。"
        self.assertEqual(normalize_transport(raw),raw.replace(r"\vec{j}","j_x"))
        no = raw.replace("导电","对流")
        self.assertEqual(normalize_transport(no),no)

    def test_no_evidence_inheritance_across_chapters(self):
        raw = ("\\section{电流密度与电势}\n\\[j_x=0.\\]\n"
               "\\section{模型}\n" + display(PAIR + CURRENT))
        self.assertEqual(normalize_transport(raw), raw)
        for other in (display(CURRENT), display(PAIR + CURRENT)):
            raw = "物理量的类比为\n" + other + "\n\\section{电流密度与电势}"
            self.assertEqual(normalize_transport(raw), raw)

    def test_no_inference_from_mismatched_axes_or_one_other_law(self):
        for pair in (PAIR.replace("}x}", "}y}", 1), PAIR.split("\n", 1)[1], ""):
            raw = "热传导、扩散与电导\n" + display(pair + CURRENT)
            self.assertEqual(normalize_transport(raw), raw)
        raw = r"电流密度沿 \(y\) 方向的分量与电势的关系" + "\n" + display(CURRENT)
        self.assertEqual(normalize_transport(raw), raw)
        raw = "电流密度与电势\n" + display(r"\text{不要写成}" + PAIR + CURRENT)
        self.assertEqual(normalize_transport(raw), raw)

    def test_preserve_vector_rhs_continuations_and_unrelated_derivatives(self):
        for rhs in (r"\nabla U", r"\frac{dU}{dx}\hat{x}",
                    "\\frac{dU}{dx}\n\\vec e_x", r"\frac{\partial U}{\partial x}",
                    r"\frac{dU}{dt}", r"\frac{dT}{dx}", r"\frac{dU}{dx}+b"):
            raw = "电流密度与电势\n" + display(PAIR + r"\vec j=-\sigma" + rhs + ".")
            self.assertEqual(normalize_transport(raw), raw)

    def test_protect_negated_quoted_and_ambiguous_statements(self):
        for lead, tail in (("反例", ""), ("不能写成", ""), ("课件原式", ""),
                           ("各向异性张量", ""), ("三维", ""), ("省略方向", ""), ("不要写成", ""),
                           ("", "这一等式不成立。"), ("", "上式是否正确？")):
            raw = "电流密度与电势" + lead + "\n" + display(CURRENT) + "\n" + tail
            self.assertEqual(normalize_transport(raw), raw)

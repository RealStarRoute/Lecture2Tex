"""输运公式的正向、反向和缺证据场景。只依赖标准库。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transport_consistency import repair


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


if __name__ == "__main__":
    unittest.main()

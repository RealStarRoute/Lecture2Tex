"""Offline checks for vector geometry with conflicting visual readings."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class DifferenceTriangleTest(unittest.TestCase):
    source = r"""1 text ocr:B01L01 微粒从台面P落到斜面Q，$v_a=8$ m/s
2 text ocr:B01L02 碰后 $v_b=4$ m/s
3 speech asr:u01 在空中以速度 va 往下落
4 formula ocr:B02L01 $|\Delta(m\vec{v})|=m\sqrt{v_a^2+v_b^2-2v_av_b\cos80^\circ}$
5 formula ocr:B02L02 $\frac{|\Delta(m\vec{v})|}{\sin80^\circ}=\frac{|m\vec{v}_b|}{\sin\beta}\implies\beta=28^\circ$"""
    reading = r"""水平段（标记P）和斜段Q。$m\vec{v}_{a}$ 与竖直线夹角 25°。
标注 $m\vec{v}_{b}$ 与水平线夹角 15°。三角形标注 $\beta$。"""
    body = r"""\subsection{落下的微粒}
微粒离开 P 时的速度 \(v_a=8\text{ m/s}\) 与竖直方向成 \(25^\circ\)，斜面与水平成 \(15^\circ\)。
微粒以 \(\vec v_a\) 在空中运动，落到斜面 Q 后以 \(\vec v_b\) 运动，\(v_b=4\text{ m/s}\)。
\[
\Delta(m\vec v)=m\vec v_b-m\vec v_a .
\]
两条射线的夹角为
\[
25^\circ+15^\circ+40^\circ=80^\circ
\]
\[
\dfrac{|\Delta(m\vec v)|}{\sin 80^\circ}=\frac{|m\vec v_b|}{\sin\beta}
\]
式中 \(\beta\) 表示 \(\vec{v}_a\) 与 \(\Delta(m\vec v)\) 之间的夹角。
\[
\beta\approx28^\circ .
\]
%%FIG8%%"""

    def run_guard(self, source, body, reading=None):
        rows = [dict(placeholder="%%FIG8%%", evidence=reading or self.reading, caption="矢量差三角形")]
        proof = c._difference_triangle(rows, source)
        return c.restore_difference_triangle(body, proof, source), rows[0]

    def test_directed_edge_and_complement(self):
        out, row = self.run_guard(self.source, self.body)
        self.assertIn(r"\(-m\vec v_a\)", row["geometry_note"])
        self.assertIn(r"\(-\vec{v}_a\)", out)
        self.assertIn(r"(90^\circ-25^\circ)+15^\circ=80^\circ", out)
        self.assertIn(r"\beta\approx28^\circ", out)
        self.assertIn("落到 Q 前一瞬的速度", out)
        self.assertEqual(self.run_guard(self.source, out)[0], out)

    def test_other_letters_and_unrelated_topics(self):
        extra = "\n"+self.body.replace("%%FIG8%%", "%%FIG9%%")
        out, row = self.run_guard(self.source, self.body + extra)
        self.assertTrue(out.endswith(extra))
        change = lambda s: s.replace("v", "u").replace(r"\uec", r"\vec")
        out, row = self.run_guard(change(self.source), change(self.body), change(self.reading))
        self.assertIn(r"\(-\vec{u}_a\)", out)
        self.assertNotIn("前一瞬", out)

    def test_conflicting_or_missing_source_is_left_alone(self):
        for src in (self.source.replace(r"\sin80",r"\sin78"),
                    self.source.replace(r"\beta=28",r"\beta=152"),
                    self.source.replace(r"v_b=4",r"v_b=6"),
                    self.source.replace(r"\vec{v}_b",r"\vec{v}_a"),
                    self.source.replace("-2v", "+2v"),
                    self.source + "\n6 text ocr:B03L01 $v_a=3$"):
            with self.subTest(src=src):
                out, row = self.run_guard(src, self.body)
                self.assertEqual(out, self.body)
                self.assertNotIn("geometry_note", row)
        self.assertEqual(self.run_guard(self.source, self.body, "无角标")[0], self.body)

    def test_no_change_when_difference_or_answer_disagrees(self):
        for body in (self.body.replace("v_b-m", "v_b+m"),
                     self.body.replace("v_a .", "v_a + J ."),
                     self.body.replace("v_a=8", "v_a=5"),
                     self.body.replace("approx28", "approx152"),
                     self.body.replace(r"\sin\beta",r"\sin\theta"),
                     self.body.replace("%%FIG8%%", "")):
            self.assertEqual(self.run_guard(self.source, body)[0], body)

    def test_arrival_requires_independent_support(self):
        for src in (self.source.replace("在空中", "出发时"),
                    self.source + "\n6 speech asr:u02 离开 P 的初速度已知。"):
            out, _ = self.run_guard(src, self.body)
            self.assertIn("离开 P 时", out)
            self.assertIn(r"\(-\vec{v}_a\)", out)


class ProjectionTest(unittest.TestCase):
    reading = "轨迹为透视平面上的椭圆，带切线。\n角度β：标在速度与水平虚线之间。"
    body = r"""半径与切线互相垂直。
%%FIG5%%
图中圆心为 O，速度沿切线。图中还标出了速度与水平虚线之间的夹角 \(\beta\)，该角用于说明速度方向随位置改变。"""

    def project(self, body, material="", caption="圆周运动示意图", reading=None):
        rows = c.visual_rows([dict(id="FIG005", image="a", placeholder="%%FIG5%%", caption=caption)],
                             {"a": reading or self.reading}, material, {})
        return c.ground_figure_prose(body, rows)

    def test_projection_retains_label_and_true_geometry(self):
        out = self.project(self.body)
        self.assertIn(r"角 \(\beta\)", out)
        self.assertIn("半径与切向速度互相垂直", out)
        self.assertNotIn("水平虚线", out)
        self.assertEqual(self.project(out), out)

    def test_projection_requires_same_label_and_no_explicit_reference(self):
        for kw in (dict(material="以过该点的水平虚线作为参考方向"),
                   dict(caption="椭圆轨道"), dict(reading=self.reading.replace("透视","")),
                   dict(reading=self.reading.replace("β","θ"))):
            self.assertEqual(self.project(self.body, **kw), self.body)
        for body in (self.body.replace("垂直","平行"),self.body.replace("%%FIG5%%","")):
            self.assertEqual(self.project(body), body)

"""只修正有完整定义支持的两项正负号冲突。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from energy_signs import repair, restore_micro


PAIR = r"需要做的功要减去两项：一是排除环境所需的 \(pV\)，二是环境自发提供的 \(TS\)。"
SOURCE = (r"\tsmarkcopy{12:34}{对定压定温的环境，" + PAIR
          + r"}\tsmarkcopy{12:34}{于是定义}" + "\n\\[\nG=H-TS=E+pV-TS,\n\\]\n")


class GeometricEvidenceTest(unittest.TestCase):
    centroid = r"""\subsection{均匀圆弧的质心}
\begin{example}
求铁丝的质心。
\end{example}
%%FIG8%%
\tsmarkcopy{01:12}{半圆弧位于 \(y\) 轴右侧、圆心在原点。}
\[
x_C=\frac{2}{\pi}R.
\]
\tsmarkcopy{01:14}{由半圆弧关于 \(y\) 轴的对称性，\(y_C=0\)。}"""
    rotation = "地球表面随地球自转而做圆周运动，因而具有指向地心的加速度。"
    latitude = r"""\subsection{地球自转}
设地面物体纬度为 \(\phi\)，到自转轴的距离为
\[r=R\cos\phi.\]
\tsmarkcopy{10:00}{万有引力 \(F\) 指向地心，惯性离心力垂直于自转轴向外。}\tsmarkcopy{10:01}{两者的夹角为 \(\pi-\phi\)。}
\[g^2=a^2+b^2-2ab\cos\phi.\]
两极处 \(\phi=\pm\pi/2\)，离心力为零。物体重量随纬度增大而增大。"""

    def test_geometry_and_solved_component_identify_the_wrong_letter(self):
        expected = self.centroid.replace(r"关于 \(y\)", r"关于 \(x\)")
        for before in (self.centroid, expected.replace("y_C=0", "x_C=0"), expected):
            self.assertEqual(repair(before), expected)
        below = (self.centroid.replace(r"\(y\) 轴右侧", r"\(x\) 轴下方")
                 .replace(r"x_C=\frac{2}{\pi}R", r"y_{G}=-\dfrac{2r}{\pi}")
                 .replace(r"\(y_C=0\)", r"\(y_{G}=0\)"))
        self.assertEqual(repair(below), below.replace("y_{G}=0", "x_{G}=0"))
        triangle = r"""均质三角形的质心。以 $y$ 轴为对称轴。
\[y_c=\frac{h}{3}.\]
根据三角形关于 $x$ 轴的对称性，可知 $x_c=0$。"""
        self.assertEqual(repair(triangle), triangle.replace("关于 $x$", "关于 $y$"))

    def test_geometry_requires_independent_consistent_evidence(self):
        for old, new in (("均匀", "非均匀"), ("均匀", ""), ("圆心在原点", "圆心在第一象限"),
                         ("半圆弧位于", "曲线位于"), ("右侧", "左侧"), ("右侧", "上侧"),
                         (r"x_C=\frac{2}{\pi}R", "x_C=0"), ("x_C", "x_G"), ("x_C", "y_C"),
                         ("由半圆弧", r"\section{新题}由半圆弧"), ("由半圆弧", "有误，原文由半圆弧"),
                         ("圆心在原点", r"圆心在原点，另取 \(y\) 轴为对称轴"),
                         ("y_C=0", "y_C=1"), ("y_C=0", "y_D=0")):
            with self.subTest(change=new):
                before = self.centroid.replace(old, new)
                self.assertEqual(repair(before), before)

    def test_rotation_acceleration_points_to_the_axis_except_at_the_poles(self):
        source = (r"\tsmarkcopy{01:02}{从地球以外看，" + self.rotation
                  + r"}\tsmarkcopy{01:13}{课堂给出的量级如下。}")
        expected = source.replace(self.rotation,
            "地球表面除两极外的各点随地球自转而做圆周运动，向心加速度垂直指向自转轴，两极处由自转产生的加速度为零。")
        for old, new in ((source, expected), (source.replace("地球", "球体").replace("地心", "球心"),
                                            expected.replace("地球", "球体"))):
            self.assertEqual(repair(old), new)
            self.assertEqual(repair(new), new)
        for lead in ("赤道上，", "设纬度为零。", "老师说，", "有人误以为，", "思考：", "并非", "假设"):
            self.assertEqual(repair(lead+self.rotation), lead+self.rotation)
        for old, new in (("加速度", "万有引力"), ("自转", "公转"), ("圆周运动", "运动"),
                         ("指向地心", "指向自转轴"), ("指向地心", "并不指向地心")):
            before = self.rotation.replace(old, new)
            self.assertEqual(repair(before), before)

    def test_signed_latitude_needs_both_poles_and_force_geometry(self):
        for symbol in (r"\phi", r"\lambda", r"\varphi"):
            source = self.latitude.replace(r"\phi", symbol)
            expected = (source.replace("两者的夹角", "除两极外，两者的夹角")
                        .replace(r"\pi-"+symbol, r"\pi-\lvert"+symbol+r"\rvert")
                        .replace("随纬度增大", "随纬度的绝对值增大"))
            self.assertEqual(repair(source), expected)
            self.assertEqual(repair(expected), expected)
        for old, new in (("设地面", "只考虑北半球，设地面"), ("垂直于", "平行于"),
                         ("指向地心", "不指向地心"), ("夹角", "有向角"),
                         (r"\pm", ""), (r"\phi=\pm", r"\theta=\pm"), ("cos", "sin")):
            before = self.latitude.replace(old, new)
            self.assertEqual(repair(before), before)

    def test_geometry_protects_quotations_questions_and_teaching_examples(self):
        for source in (self.centroid, self.rotation, self.latitude):
            for before in ("老师说：\n"+source, "请判断：\n"+source, "误以为：\n"+source,
                           source+"这个叙述有误。", source+"\n这句话是否正确？"):
                self.assertEqual(repair(before), before)
            for tag in ("quote", "example", "exercise", "verbatim"):
                before = "\\begin{" + tag + "}\n" + source + "\n\\end{" + tag + "}"
                self.assertEqual(repair(before), before)


class BoundaryEvidenceTest(unittest.TestCase):
    lower = r"""\subsection{取值范围}
要求判别式为负。
\[\Delta=27-12(a_3-2)<0.\]
解得
\[a_3>\frac{17}{4}.\]
\tsmarkcopy{20:04}{若判别式为零将发生相切，按“避免相切”的要求，应取严格不等式。}\tsmarkcopy{20:05}{因此最小加速度为}
\[a_{3,\min}=\frac{17}{4}\,\mathrm{m/s^2}.\]"""

    paired = r"""\subsection{约束分析}
设 \(|V|\leq k U\)。
\[UP-VQ=z^2 D.\]
\[UQ+VP=H.\]
\[z^2=\frac{H(P-kQ)}{D(Q+kP)}.\]
\[z^2=\frac{H(P+kQ)}{D(Q-kP)}.\]
\[\sqrt{\frac{H(P-kQ)}{D(Q+kP)}}\le z\le\sqrt{\frac{H(P+kQ)}{D(Q-kP)}}.\]
\tsmarkcopy{01:09}{下界若 \(P-kQ<0\)，即 \(k>\frac{P}{Q}\)，则取零。上界若 \(Q-kP<0\)，即 \(k>\frac{Q}{P}\)，则上界不存在。}"""

    def test_strict_endpoint_verified_in_both_directions(self):
        expected = (self.lower.replace("最小加速度为", "加速度没有最小值，其下确界为")
                    .replace(r"a_{3,\min}", r"\inf a_3"))
        self.assertEqual(repair(self.lower), expected)
        self.assertEqual(repair(expected), expected)
        upper = r"""\[-2+4(x+0)<0.\]
解为
\[x<\frac{1}{2}.\]
等号不能取。最大长度为
\[x_{\max}=\frac{1}{2}\,\mathrm{m}.\]"""
        self.assertEqual(repair(upper), upper.replace("最大长度为", "长度没有最大值，其上确界为")
                         .replace(r"x_{\max}",r"\sup x"))

    def test_unproved_or_discrete_endpoint_retains_original_statement(self):
        for old, new in (("27-12", "28-12"), ("27-12", "27+12"), ("17", "18"),
                         ("a_3>", r"a_3\geq"), ("a_{3,", "a_{2,"), ("12(a_3", "12(x_3"),
                         ("严格不等式", "非严格不等式"), ("要求判别式", "取值为整数，要求判别式"),
                         ("要求判别式", "精度有限，要求判别式"), ("因此最小", "老师说，因此最小"),
                         ("因此最小", r"\section{下一步}因此最小"), ("<0", r"\le 0")):
            with self.subTest(change=new):
                text = self.lower.replace(old, new, 1)
                self.assertEqual(repair(text), text)

    def test_paired_bounds_derive_zero_case_before_division(self):
        for text in (self.paired, self.paired.replace("\n", "\r\n")):
            result = repair(text)
            self.assertIn(r"D(Q-k P)z^2\leq H(P+k Q)", result)
            self.assertIn(r"\(k=\frac{Q}{P}\) 时，上界分母为零", result)
            self.assertIn("故无有限上界", result)
            self.assertIn("分子为负、分母仍为正", result)
            self.assertTrue(result.startswith(text[:-1]))
            self.assertEqual(repair(result), result)
            self.assertEqual(text.count("\r\n"), result.count("\r\n"))

    def test_trig_projections_with_reversed_axes_and_other_names(self):
        text = (self.paired.replace(r"\frac{P}{Q}", r"\cot\beta").replace(r"\frac{Q}{P}", r"\tan\beta")
                .replace("P",r"\cos\beta").replace("Q",r"\sin\beta")
                .replace(r"设 \(|V|\leq k U\)。",r"最大静摩擦力为 \(kU\)，两侧分别取 \(V=kU\)、\(V=-kU\)。")
                .replace("=z^2 D", "=Mz^2 D").replace("=H.", "=MH."))
        result = repair(text)
        self.assertIn(r"\(k=\tan\beta\) 时，上界分母为零", result)
        self.assertIn(r"\(k>\cot\beta\) 时，下界", result)
        self.assertEqual(repair(result), result)

    def test_unsupported_denominator_or_missing_contact_evidence_is_not_used(self):
        for old, new in ((r"|V|\leq", r"|V|\geq"), ("UP-VQ", "UP+VQ"), ("UQ+VP", "UQ+VZ"),
                         ("z^2 D", "z^2 A"), ("D(Q-kP)", "D(Q+kP)"), ("H(P+kQ)", "H(P-kQ)"),
                         ("P-kQ<0", "P-kQ>0"), (r"\frac{Q}{P}", r"\frac{P}{Q}"),
                         ("上界不存在", "上界不存在是误解"), ("则上界", "老师说则上界"),
                         ("设", "反例：设"), ("上界若", r"\section{换元}上界若")):
            with self.subTest(change=new):
                text = self.paired.replace(old, new, 1)
                self.assertEqual(repair(text), text)
        for source in (self.paired, self.lower):
            text = "\\begin{exercise}\n"+source+"\n\\end{exercise}"
            self.assertEqual(repair(text), text)
            for intro in ("老师说：", "反例：", "误以为：", "请判断：", "原文如下："):
                text = intro+"\n"+source
                self.assertEqual(repair(text), text)


class MechanicalEnergyTest(unittest.TestCase):
    work = r"""\subsection{功能原理}
把内力功分为保守内力功和非保守内力功。
\[
A_{\mathrm{e}}+A_{\mathrm{id}}+A_{\mathrm{ic}}=\Delta E_{\mathrm{k}}.
\]
\tsmarkcopy{08:29}{由 \(A_{\mathrm{ic}}=-\Delta E_{\mathrm{p}}\)，移项得质点系的功能原理。}
\[
A_{\mathrm{e}}+A_{\mathrm{id}}
=\Delta E_{\mathrm{k}}-\Delta E_{\mathrm{p}}
=\Delta E_{\mathrm{k}}+\Delta E_{\mathrm{p}}
=\Delta E,
\]"""

    spring = r"""\subsection{弹簧的势能}
\tsmarkcopy{19:29}{设平衡位置时弹簧压缩量为 \(x_0\)，取平衡位置为零点。}\tsmarkcopy{19:31}{若向上位移 \(\Delta x\)，则重力势能为}
\[
E_{\mathrm{p}}^{\text{重}}=m_1g\Delta x
\]
\tsmarkcopy{19:35}{弹性势能按总压缩量 \(x_0+\Delta x\) 计算。}
\[
E_{\mathrm{p}}^{\text{弹}}
=\frac12k(x_0+\Delta x)^2-\frac12kx_0^2.
\]
因此系统总势能为
\[
E_{\mathrm{p}}
=m_1g\Delta x
+\frac12k(x_0+\Delta x)^2-\frac12kx_0^2.
\]
% packets: 7-12
\section{势能零点的选取}
\subsection{平衡位置}
在平衡处，
\[kx_0=m_1g.\]
故
\[E_p=\frac12 kx^2.\]
%%FIG4%%"""

    def test_use_moved_term_preserving_original_macros(self):
        before = r"=\Delta E_{\mathrm{k}}-\Delta E_{\mathrm{p}}"
        after = r"=\Delta E_{\mathrm{k}}-A_{\mathrm{ic}}"
        self.assertEqual(repair(self.work), self.work.replace(before, after))
        other = r"""由势能与保守力功的关系，
\[ W_c + W_1 + W_2 = \Delta T .\]
由 \(W_c=-\Delta U\)，移项得
\[ W_1 + W_2 = \Delta T - \Delta U = \Delta T + \Delta U .\]"""
        self.assertEqual(repair(other), other.replace(r" - \Delta U", " - W_c"))

    def test_incomplete_or_conflicting_work_definition_is_untouched(self):
        for old, new in [(r"=-\Delta", r"=\Delta"), ("{ic}", "{i}"), ("{p}", "{q}"),
                         ("{k}", "{t}"), (r"+\Delta E", r"-\Delta E"),
                         (r"=\Delta E,", r"=\Delta U+W,"), ("移项", "移项是否正确"),
                         ("移项", r"\section{另一体系}移项")]:
            with self.subTest(change=new):
                self.check_same(self.work.replace(old, new, 1))
        self.check_same(self.work + "\n上述推导有误。")

    def test_compression_sign_in_three_places_with_balance_and_total(self):
        for newline in ("\n", "\r\n"):
            text = self.spring.replace("\n", newline)
            result = repair(text)
            self.assertEqual(result, text.replace(r"x_0+\Delta x", r"x_0-\Delta x"))
            self.assertEqual(result.count(r"x_0-\Delta x"), 3)
            self.check_same(result)
        text = (self.spring.replace("x_0", "s_{0}").replace(r"\Delta x", "s")
                .replace("m_1", "M").replace(r"\frac12k", r"\dfrac{1}{2}K")
                .replace(" kx^2", " Ks^{2}").replace("ks_{0}=Mg", "Mg=Ks_{0}"))
        self.assertEqual(repair(text), text.replace("s_{0}+s", "s_{0}-s"))
        unsigned = self.spring.replace("向上位移", "有位移")
        self.assertIn("以竖直向上为正，重力势能为", repair(unsigned))

    def test_ambiguous_spring_or_changed_scope_is_untouched(self):
        for old, new in [("向上", "向下"), ("向上", "取向上为负，"), ("压缩量为", "伸长量为"),
                         ("kx_0=m_1g", "kx_0=m_2g"), ("kx_0=m_1g", "kx_0=m_1g+F"),
                         ("kx_0=m_1g", ""), ("kx^2", "ky^2"), ("平衡位置}", "另一例的平衡位置}"),
                         ("重}}=m_1", "重}}=-m_1"), ("x_0+", "x_0-"), ("总压缩量", "伸长量"),
                         ("系统总势能", "系统机械能"), ("^2.", "^2+F."), ("kx^2", "kx^2+C")]:
            with self.subTest(change=new):
                self.assertIn(old, self.spring)
                self.check_same(self.spring.replace(old, new, 1))

    def test_protected_examples_and_discussion(self):
        for text in (self.spring, self.work):
            for tag in ("quote", "exercise", "verbatim", "example"):
                self.check_same("\\begin{" + tag + "}\n" + text + "\n\\end{" + tag + "}")
            for phrase in ("板书", "老师说", "错误示例", "反例", "思考"):
                self.check_same(text.replace("\n", "\n" + phrase + "\n", 1))

    def check_same(self, text):
        self.assertEqual(repair(text), text)


class MechanicalEvidenceTest(unittest.TestCase):
    potential = r"""\subsection{保守力与势能}
从某一点到另一点有
\[W_{12}=-(U_2-U_1)=-\Delta U.\]
\tsmarkcopy{09:10}{此处势能之差取“初态减末态”的顺序，与“末态减初态”相反。}
\tsmarkcopy{09:14}{在保守力场中，\(1\)、\(2\) 两点的势能之差等于物体由 \(1\) 点运动到 \(2\) 点的过程中保守力所做的功的负值：}
\[U_1-U_2=W_{12}.\]"""

    moved = r"""\subsection{功能原理}
保守内力功等于相应势能变化的负值。
\[W_c=-\Delta U.\]
由动能定理，
\[ W_{\mathrm e}+W_c+W_d=\Delta T .\]
移项得
\[W_{\mathrm e}+W_d
=\Delta T + \Delta U
=\Delta T + \Delta U
=\Delta E.\]"""

    radial = r"""\subsection{有心力的功}
现在考察引力是否为保守力。
\[\mathbf{F}=-\frac{K}{R^{3}}\mathbf{R}.\]
%%FIG4%%
\tsmarkcopy{12:08}{设元位移 \(\mathrm{d}\mathbf{R}\)，其与位矢 \(\mathbf{R}\) 的夹角记为 \(\theta\)。}
\[
\mathrm{d}W=\mathbf{F}\cdot\mathrm{d}\mathbf{R}
=\frac{K}{R^2}\cos\theta |\mathrm{d}\mathbf{R}|.
\]
由于引力沿 \(-\mathbf{R}\) 方向，而 \(\mathrm{d}\mathbf{R}\) 与 \(\mathbf{R}\) 的夹角为 \(\theta\)，因此 \(\mathbf{F}\) 与 \(\mathrm{d}\mathbf{R}\) 的夹角为 \(\pi-\theta\)，于是
\[\cos(\pi-\theta)=-\cos\theta.\]
径向投影给出
\[dR=|d\mathbf{R}|\cos(\pi-\theta)=-|d\mathbf{R}|\cos\theta.\]
代入得
\[dW=-\frac{K}{R^2}dR.\]"""

    def unchanged(self, text, changes):
        for old, new in changes:
            with self.subTest(change=(old, new)):
                self.assertIn(old, text)
                other = text.replace(old, new, 1)
                self.assertEqual(repair(other), other)

    def test_difference_specifies_endpoints_and_order(self):
        alternate = (self.potential.replace("U_1",r"E_{\mathrm{p}1}").replace("U_2",r"E_{\mathrm{p}2}")
                     .replace(r"\Delta U",r"\Delta E_{\mathrm{p}}"))
        for source in (self.potential, alternate):
            corrected = source.replace("势能之差取", "计算保守力的功时，势能之差取").replace("的负值", "")
            self.assertEqual(repair(source), corrected)
            self.assertEqual(repair(corrected), corrected)
        self.unchanged(self.potential, [
            ("W_{12}", "W_{21}"), ("U_2-U_1", "U_1-U_2"), ("U_1-U_2", "U_2-U_1"),
            ("初态减末态", "末态减初态"), (r"\Delta U", r"\Delta V"), ("两点", "两个不同系统"),
            (r"\(1\) 点",r"\(2\) 点"), ("的负值",""), ("从某一点", "老师说从某一点"),
            ("在保守力场",r"\section{不同定义}在保守力场")])

    def test_display_work_definition_and_repeated_step(self):
        expected = self.moved.replace(r"\Delta T + \Delta U",r"\Delta T - W_c",1)
        self.assertEqual(repair(self.moved), expected)
        self.assertEqual(repair(expected), expected)
        self.unchanged(self.moved, [
            ("W_c=-", "W_c="), (r"-\Delta U",r"-\Delta P"), ("W_c+", "W_g+"),
            ("移项得", "移项是否正确"), ("移项得", r"\(W_c=\Delta U\)，移项得"),
            ("由动能定理",r"\section{另一题}由动能定理"), ("保守内力功", "教师说保守内力功"),
            (r"W_c=-\Delta U.",r"W_c=-\Delta U+V."), ("W_d=", "W_d+W_f=")])

    def test_radial_work_and_projection_fix_the_same_angle(self):
        result = repair(self.radial)
        expected = (self.radial.replace(r"位矢 \(\mathbf{R}\)",r"引力 \(\mathbf{F}\)")
                    .replace(r"与 \(\mathbf{R}\) 的夹角为",r"与 \(\mathbf{F}\) 的夹角为")
                    .replace(r"因此 \(\mathbf{F}\)",r"因此 \(\mathbf{R}\)"))
        self.assertEqual(result, expected)
        self.assertEqual(repair(result), result)
        self.unchanged(self.radial, [
            ("F}=-","F}="), ("{K}","{Q}"), ("R^{3}", "R^{2}"), ("=-|d", "=|d"),
            (r"=-\cos", r"=\cos"), (r"\cos\theta |",r"\cos\alpha |"),
            ("其与位矢","其与引力"), ("记为", "另记为"), ("=\\frac{K}", "=-\\frac{K}"),
            ("dW=-", "dW="), ("dW=-", "dZ=-"), ("由于引力", "假如老师说由于引力"),
            ("径向投影", r"\subsection{另一参考系}径向投影")])

    def test_dont_rewrite_quoted_or_hypothetical_chains(self):
        for source in (self.potential, self.moved, self.radial):
            text = source.replace("\n","\r\n")
            actual = repair(text)
            self.assertNotEqual(actual, text)
            self.assertEqual(actual.count("\r\n"),text.count("\r\n"))
            self.assertEqual(actual.count("tsmarkcopy"),text.count("tsmarkcopy"))
            self.assertEqual(repair(actual), actual)
            for header in ("错误：", "板书", "课件", "反例", "判断", "思考", "符号约定"):
                other = text.replace("\r\n", "\r\n"+header+"\r\n", 1)
                self.assertEqual(repair(other), other)
            for env in ("example","quote","exercise","verbatim"):
                other = "\\begin{"+env+"}\n"+text+"\n\\end{"+env+"}"
                self.assertEqual(repair(other), other)


class StateAndPathTest(unittest.TestCase):
    state = r"""\subsection{状态函数}
\tsmarkcopy{07:03}{机械能是物体状态的单值函数。}\tsmarkcopy{07:08}{状态发生变化，机械能也随之变化。}"""
    heat = r"""\section{热力学}
系统状态变化时，内能将发生变化。内能变化只与始末状态有关，与中间过程无关。"""
    closed = r"""\subsection{环路积分}
\[\oint_C \vec{F}\cdot\mathrm{d}\vec{x}=0.\]
\tsmarkcopy{03:25}{闭合路径的始末点相同，而保守力的功只与始末位置有关，始末状态没有变化，功自然为零。}"""
    friction = r"""\section{滑动摩擦力做功}
%%FIG7%%
\[W_f=\int_a^b -\mu Mg\,\mathrm dL=-\mu Mg L_{ab}.\]
轨迹的长度由弧长积分给出。
\tsmarkcopy{08:42}{起点和终点相同而路线不同时，弧长 \(L_{ab}\) 必然不同，滑动摩擦力做的功也一定不同。}"""

    def test_single_valued_does_not_imply_injective(self):
        for source, before, after in (
            (self.state, "机械能也随之变化", "机械能未必改变"),
            (self.heat, "内能将发生变化", "内能未必改变"),
            ("能量是体系状态的单值函数。状态不同，能量必定不同。", "必定不同", "未必不同"),
            ("内能是状态函数。只要状态变化，内能就会变化。", "只要状态变化，内能就会变化", "即使状态变化，内能未必改变"),
        ):
            result = repair(source)
            self.assertEqual(result, source.replace(before, after))
            self.assertEqual(repair(result), result)

    def test_changed_path_may_have_the_same_length(self):
        for source in (self.friction, self.friction.replace(r"\mu Mg", "F_f").replace("L_{ab}", "s")):
            result = repair(source)
            self.assertEqual(result, source.replace("必然不同","可能不同").replace("一定不同","可能不同"))
            self.assertEqual(repair(result), result)
        self.assertEqual(repair(self.closed), self.closed.replace("始末状态没有变化，", ""))

    def test_protect_specific_examples_quotes_and_questions(self):
        for sample in (self.state, self.heat, self.closed, self.friction):
            for tag in ("quote", "exercise", "example", "verbatim"):
                guarded = "\\begin{"+tag+"}\n"+sample+"\n\\end{"+tag+"}"
                self.assertEqual(repair(guarded), guarded)
            for warning in ("反例", "教师原话", "练习", "板书原文", "判断是否正确"):
                text = sample.replace("\n", "\n"+warning+"：\n", 1)
                self.assertEqual(repair(text), text)
            self.assertEqual(repair(sample+"\n上述推导有误。"), sample+"\n上述推导有误。")
        for text in (
            self.state.replace("状态函数}", "严格单调状态函数}"),
            self.state.replace("单值函数", "一一对应"),
            self.heat.replace("内能将", "内能可能"),
            self.heat.replace("系统状态", "固定体积的系统状态"),
            self.heat.replace("只与始末状态有关", "还与温度有关"),
            self.heat.replace("系统状态", "系统温度"),
            self.closed.replace("环路积分", "相空间中的闭合路径"),
            self.closed.replace("环路积分", "周期运动"),
            self.closed.replace("=0",r"=\Delta K"),
            self.closed.replace("保守力的功", "所有力的总功"),
            self.friction.replace("路线不同", "路程不同"),
            self.friction.replace("轨迹的长度", "这两条具体轨迹的长度"),
            self.friction.replace(r"-\mu Mg L_{ab}", r"-\mu Mg L_{cd}"),
            self.friction.replace("路线不同时", "路线不同时，已知两者不等长"),
            self.friction.replace("必然不同", "可能不同"),
            self.friction.replace("轨迹的长度", r"\subsection{另一节}轨迹的长度"),
        ):
            with self.subTest(text=text):
                self.assertEqual(repair(text), text)


class EnergySignsTest(unittest.TestCase):
    def test_dimensional_consistency_and_repeated_definitions(self):
        source = SOURCE.replace("自发提供", "可提供")
        wrong = r"\(TS\) 这一项，它是系统吸收的热量与熵的乘积。"
        fixed = repair(source + wrong + "\n" + source + wrong)
        self.assertEqual(fixed.count(r"热力学温度 \(T\)与熵的乘积"), 2)
        self.assertNotIn("减去两项", fixed)
        self.assertEqual(repair(fixed), fixed)
        for intro in ("反例：", "错误示例：\n", "原话如下。\n", r"\section{新问题}", r"\begin{quote}"):
            self.assertIn(wrong, repair(source + intro + wrong))
        self.assertEqual(repair(wrong), wrong)

    def test_third_term_is_internal_energy_and_the_corrections_have_opposite_signs(self):
        for internal, pressure in (("E", "pV"), ("U", "PV")):
            parts = [rf"系统自身的内能 \({internal}\)", rf"排开环境所需的 \({pressure}\) 功",
                     r"热浴提供的 \(TS\) 能量"]
            for ordering in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                terms = "，".join(f"{n}是{parts[j]}" for n, j in zip("一二三", ordering))
                line = "恒温恒压下，所需功要扣除两项：" + terms + "。"
                text = SOURCE.replace("对定压定温的环境，"+PAIR, line).replace("E+pV", internal+"+"+pressure)
                text = text.replace("于是定义", "由此定义吉布斯自由能（Gibbs free energy），或吉布斯函数（Gibbs function）：")
                result = repair(text)
                self.assertIn(parts[0], result)
                self.assertIn("加上" + parts[1], result)
                self.assertIn("减去" + parts[2], result)
                self.assertNotIn("扣除两项", result)
                self.assertEqual(text[text.index("。}"):], result[result.index("。}"):])
                self.assertEqual(repair(result), result)
                for change in ("反例。\n"+text, "教师原话。" + text, text.replace("恒温恒压", "定容"),
                               text.replace("恒温恒压", "非恒温恒压"), text.replace("恒温恒压", "不可逆恒温恒压"),
                               text.replace("恒温恒压", "初态有非零熵，恒温恒压"), text.replace("扣除两项", "计入三项"),
                               text.replace(parts[0], parts[1]), text.replace(parts[2], r"环境供给的 \(T\Delta S\)"),
                               text.replace(parts[0], r"内能 \(W\)"), text.replace("-TS,", "-TS+x,"),
                               text.replace(parts[1], r"热浴供给的 \(pV\)"), text.replace("要扣除", "不要扣除")):
                    self.assertEqual(repair(change), change)

    def test_older_volume_and_isothermal_reservoir_variants(self):
        text = SOURCE.replace("排除环境所需", "排开体积所需").replace("环境自发提供", "环境在定温条件下提供")
        changed = repair(text)
        self.assertIn("加上排开体积", changed)
        self.assertIn("减去环境在定温条件下", changed)
        self.assertEqual(repair(changed), changed)

    def test_neighboring_corrections_are_stable_even_with_a_new_conditional_sentence(self):
        three = (r"所需的功要减去两项：一是系统的内能 \(E\)，"
                 r"二是排除环境所需的 \(pV\) 功，三是环境所提供的 \(TS\) 能量。")
        first = SOURCE.replace(PAIR, three)
        note = (r"\tsmarkcopy{12:34}{吉布斯函数是焓与亥姆霍兹自由能的叠加："
                r"它等于焓减去 \(TS\)，而焓又等于 \(E+pV\)。}"
                r"\tsmarkcopy{12:40}{如果继续学习，还会看到很多实际应用。}")
        fixed = repair(first + note)
        self.assertIn("加上排除环境", fixed)
        self.assertIn("减去环境所提供", fixed)
        self.assertNotIn("的叠加", fixed)
        self.assertEqual(repair(fixed), fixed)
        for ending in ("这是否正确？", "如果以上说法不对，请更正。", "这只是一个反例。"):
            guarded = first + note[:note.index("如果")] + ending + "}"
            self.assertEqual(repair(guarded), guarded)

    def test_displacement_and_entropy_are_corrections_not_addition_of_two_potentials(self):
        before = r"\subsection{吉布斯自由能}" + "\n" + r"\[G=H-TS=U+PV-TS.\]" + "\n"
        phrase = "吉布斯自由能是焓与亥姆霍兹自由能的叠加"
        after = repair(before + phrase + "。")
        self.assertNotIn(phrase, after)
        self.assertTrue(after.startswith(before))
        self.assertEqual(repair(after), after)
        for safe in ("并非" + phrase + "。", phrase + "后再扣除内能。", "假如" + phrase + "。",
                     "吉布斯自由能是焓与亥姆霍兹自由能两种修正的叠加。",
                     "原话是" + phrase + "。", phrase + "。这句话是否正确？"):
            self.assertEqual(repair(before + safe), before + safe)

    def test_enthalpy_by_itself_is_not_recoverable_useful_work(self):
        header = r"\subsection{吉布斯自由能的含义}" + "\n" + r"\[G=H-TS=E+pV-TS.\]" + "\n"
        phrase = r"则 \(H\) 是可以恢复的、可资利用来做有用功的能量"
        tail = "，因此名称值得讨论。"
        line = (r"\tsmarkcopy{01:02}{关于名称，课堂作了两点讨论。}"
                r"\tsmarkcopy{01:03}{真正“免费”的只是 \(TS\) 这一项，它是环境所赋予的能量。}"
                r"\tsmarkcopy{01:04}{考虑其逆过程：消去该系统，" + phrase + tail + "}")
        for body in (line, "恒温恒压下，焓就是可用功。"):
            text = (header + body).replace("\n", "\r\n")
            fixed = repair(text)
            self.assertIn(r"\(-\Delta G\)", fixed)
            self.assertIn("非体积", fixed)
            self.assertIn("可逆", fixed)
            self.assertNotIn(phrase, fixed)
            self.assertEqual(fixed.count(r"\tsmarkcopy"), text.count(r"\tsmarkcopy"))
            self.assertEqual(fixed.count("\r\n"), text.count("\r\n"))
            self.assertEqual(repair(fixed), fixed)
            if body == line:
                self.assertIn("初态熵为零", fixed)
                self.assertTrue(fixed.endswith(tail + "}"))
        text = header + line
        for other in (line, "判断题。\n"+text, r"\begin{quote}"+"\n"+text, text.replace("E+pV","E-pV"),
                      r"\begin{quote}\begin{quote}\end{quote}"+"\n"+text, text.replace("则", "讲者称，"),
                      text.replace("逆过程", "定容过程"), text.replace("逆过程", "绝热逆过程"),
                      text.replace("逆过程", "不可逆过程"), text.replace("逆过程", "可逆过程"),
                      text.replace("逆过程", "逆过程且等熵"), text.replace("逆过程", "开口系统逆过程"),
                      text.replace("逆过程", "逆过程，若"), text.replace("逆过程", "逆过程，假如"),
                      text.replace("逆过程", "逆过程，设想老师说"),
                      text.replace(phrase, r"则 \(H\) 是可用功，前提是初末态熵相同"),
                      text.replace(phrase, r"则 \(H\) 是可用功，这一观点有误"),
                      text.replace(phrase, r"则 \(H\) 是可用功，这一观点并非事实"),
                      text.replace("则", "并非"), text.replace("则", "假设"), text.replace("则", "老师说，"),
                      text.replace(phrase, "“"+phrase+"”"), text.replace("逆过程", "逆过程中的反例"),
                      text.replace(phrase, r"则 \(\Delta H\) 是可用功"), text.replace("则", "仅当熵变为零，"),
                      text.replace(phrase, r"则 \(H\) 是恢复系统所需的总能量"),
                      text.replace(tail, "，这种说法并不正确。"),
                      text.replace(tail, "，这句话对吗？"),
                      header+r"\subsection{另一问题}"+"\n"+line):
            with self.subTest(other=other):
                self.assertEqual(repair(other), other)

    def test_timestamp_and_equation_are_untouched(self):
        result = repair(SOURCE)
        expected = r"需要做的功涉及两项修正：一是加上排除环境所需的 \(pV\)，二是减去环境自发提供的 \(TS\)。"
        self.assertEqual(result, SOURCE.replace(PAIR, expected))
        self.assertEqual(repair(result), result)

    def test_both_orderings_and_symbols_follow_the_equation(self):
        for before, after in (
            (r"所需功既要扣除排开环境所需的 $PV$ 功，又要扣除环境提供的 $TS$。",
             r"所需功既要加上排开环境所需的 $PV$ 功，又要减去环境提供的 $TS$。"),
            (r"需要做的功要同时减去两项：既要计入排开空气所需的 \(p\,V\) 功，又要减去热浴提供的 \(TS\)。",
             r"需要做的功涉及两项修正：既要加上排开空气所需的 \(p\,V\) 功，又要减去热浴提供的 \(TS\)。"),
            (r"需要做的功要加上两项：第一项是 \(TS\)，第二项是 \(PV\)。",
             r"需要做的功涉及两项修正：第一项是减去 \(TS\)，第二项是加上 \(PV\)。"),
        ):
            with self.subTest(statement=before):
                pressure = "PV" if "PV" in before else "pV"
                text = "在恒温恒压下，" + before + "\r\n$$ G = U - TS + " + pressure + " . $$\r\n"
                self.assertEqual(repair(text), text.replace(before, after))

    def test_named_definition_and_two_item_labels(self):
        for phrase, expected in (
            (r"一项是排开环境所需的 \(pV\)，另一项是环境提供的 \(TS\)",
             r"一项是加上排开环境所需的 \(pV\)，另一项是减去环境提供的 \(TS\)"),
            (r"其中一项为 \(TS\)，另一项为 \(pV\)",
             r"其中一项为减去 \(TS\)，另一项为加上 \(pV\)"),
        ):
            text = SOURCE.replace(PAIR, "需要做的功要减去两项：" + phrase + "。")
            text = text.replace("于是定义", "因此定义吉布斯自由能") + "它也称为吉布斯函数。下面讨论输出功。"
            result = repair(text)
            self.assertEqual(result, text.replace("要减去两项：" + phrase, "涉及两项修正：" + expected))
            self.assertEqual(repair(result), result)
            for guarded in ("老师说，" + text, "练习题。" + text, text.replace("因此定义", "推论有误，定义"),
                            text.replace("E+pV", "E-pV"), text.replace("它也称为", "这并非")):
                self.assertEqual(repair(guarded), guarded)

    def test_skip_exercises_quotations_contrast_and_inverse_process(self):
        for lead in ("反例。", "老师说，", "教师原话如下。", "请判断正误。", "课堂上说",
                     "逆过程中，", "求系统对外输出功。", "不是说", "若", "有人声称",
                     r"\subsection{练习}" + "\n", r"\begin{quote}" + "\n", "% "):
            with self.subTest(lead=lead):
                self.assertEqual(repair(lead + SOURCE), lead + SOURCE)
        for tail in ("上述说法是否正确？", "这是一种错误解读。", "这看似合理。其实是一个反例。"):
            self.assertEqual(repair(SOURCE + tail), SOURCE + tail)
        for lead in (r"\begin{exercise}", r"\section{练习题}", r"\subsection{课堂引述}"):
            protected = lead + "\n" + "背景说明。" * 60 + "\n" + SOURCE
            self.assertEqual(repair(protected), protected)

    def test_no_evidence_or_conflicting_definition(self):
        for formula in ("", "G=H-TS", "G=E-pV-TS", "G=E+pV+TS", "G=E+PV-TS", "dG=Vdp-SdT",
                        "G=E+pV-TS+x", "-W=E+pV-TS", "G=E+pV-TS=E-pV-TS"):
            with self.subTest(formula=formula):
                other = SOURCE.replace("G=H-TS=E+pV-TS", formula)
                self.assertEqual(repair(other), other)
        for between in ("\n另一个问题。\n", "\n\\section{新节}\n", "\n\\[H=E+pV\\]\n"):
            other = SOURCE.replace("\\[\n", between + "\\[\n")
            self.assertEqual(repair(other), other)

    def test_correct_ambiguous_or_unrelated_text_is_preserved(self):
        for phrase in (
            r"需要做的功既要加上 \(pV\)，又要减去 \(TS\)。",
            r"需要做的功要减去两项：一是排开环境所需的 \(TS\)，二是环境提供的 \(pV\)。",
            r"需要做的功要减去两项：一是 \(pV\)，二是 \(pV\)。",
            r"需要做的功要减去两项：一是 \(-pV\)，二是 \(TS\)。",
            r"需要做的功要减去两项：一是 \(p\Delta V\)，二是 \(T\Delta S\)。",
            r"需要做的功要减去两项：一是 \(pV\)，二是 \(TS\)，再加回 \(2pV\)。",
            r"需要同时考虑排开环境所需的 \(pV\) 功和热浴提供的 \(TS\) 能量。",
        ):
            with self.subTest(phrase=phrase):
                other = SOURCE.replace(PAIR, phrase)
                self.assertEqual(repair(other), other)


EVIDENCE = r"""本章完整证据
30 speech asr:u010 统计分布的变化。
31 text ocr:B009L001 与微观的联系
32 formula ocr:B009L002 $dE=\delta Q-\delta A$
34 speech asr:u011 那外界做功。
35 text ocr:B009L003 系统的内能： $E = \sum_i E_i \overline{n}_i = \sum_i E_i f_{MB/FD/BE}$
35 text ocr:B009L005 热量流入 $arrow$ 统计分布 $\uparrow$ 能级 $arrow$ 外界对系
35 formula ocr:B009L004 $dE = \sum_i E_i df + \sum_i f dE_i$
35 speech asr:u012 热量的流动。
48 text ocr:B042L001 讨论：能量传递的方向（*了解）
END"""
NEXT = r"\subsection{能量传递的方向}"
CHAPTER = "\\subsection{热传递}\n热量从高温物体流向低温物体。\n\n" + NEXT + "\n讨论方向。"


class MicroEnergyTest(unittest.TestCase):
    def test_interleaved_ocr_and_speech_restore_the_derivation_once(self):
        for source in (EVIDENCE, EVIDENCE.replace("\nEND", "\n36 text ocr:B009L006 系统 变化 变化 统做功\nEND")):
            result = restore_micro(CHAPTER, source)
            self.assertTrue(result.startswith(CHAPTER.split(NEXT)[0]))
            self.assertTrue(result.endswith(NEXT + "\n讨论方向。"))
            self.assertIn("平均占据数", result)
            self.assertIn(r"E = \sum_i E_i f_i.", result)
            self.assertIn(r"dE = \sum_i E_i df_i + \sum_i f_i dE_i.", result)
            self.assertIn("统计分布的变化，对应热量流入系统", result)
            self.assertIn("能级的变化，对应外界对系统做功", result)
            self.assertEqual(result.count("\\[\n"), 2)
            self.assertEqual(result.count("\n\\]"), 2)
            self.assertEqual(restore_micro(result, source), result)

    def test_changed_indices_and_notation_come_from_the_board(self):
        source = (EVIDENCE.replace(r"E = \sum_i E_i \overline{n}_i = \sum_i E_i f_{MB/FD/BE}",
                                   r"U = \sum_{j} E_{j} f_{j}")
                  .replace(r"dE = \sum_i E_i df + \sum_i f dE_i",
                           r"\mathrm{d}U = \sum_j E_j \mathrm{d}f_j + \sum_j f_j \mathrm{d}E_j")
                  .replace(r"热量流入 $arrow$ 统计分布 $\uparrow$ 能级 $arrow$ 外界对系",
                           "热量流入系统→统计分布变化 能级变化←外界对系统做功"))
        result = restore_micro(CHAPTER, source)
        self.assertIn(r"U = \sum_j E_j f_j.", result)
        self.assertIn(r"dU = \sum_j E_j df_j + \sum_j f_j dE_j.", result)
        self.assertNotIn("平均占据数", result)

    def test_missing_conflicting_or_untrusted_evidence_is_not_used(self):
        for old, new in (
            ("本章完整证据", ""), ("本章完整证据", "本章完整证据\nEND"), ("B009L003", "B008L003"),
            ("B009L004", "B010L004"), ("B009L005", "B010L005"), ("外界做功", "系统对外做功"),
            ("热量的流动", "热量不流动"), ("统计分布的变化", "统计数据的变化"),
            ("30 speech", "10 speech"), ("热量流入", "热量流出"), ("外界对系", "系统对外"),
            ("与微观的联系", "错误示范"), ("那外界做功", "并非外界做功"), ("那外界做功", "练习：外界做功"),
            ("dE =", "dU ="), (" dE_i$", " dE_j$"), (" dE_i$", " dE_i+X$"), ("df +", "df -"),
            ("E_i df", "E_i df_j"), (r"f_{MB/FD/BE}", r"f_i\input{bad}"),
            ("48 text", "110 text"), ("B042L001", "B042L004"),
            ("\nEND", "\n36 text ocr:B009L006 统不做功\nEND"),
            ("\nEND", "\n36 text ocr:B009L004 没有这个公式\nEND"),
            ("\nEND", "\n36 formula ocr:B009L010 $dE=\\sum_i E_i df$\nEND"),
        ):
            with self.subTest(old=old, new=new):
                other = EVIDENCE.replace(old, new)
                self.assertNotEqual(other, EVIDENCE)
                self.assertEqual(restore_micro(CHAPTER, other), CHAPTER)

    def test_do_not_duplicate_or_guess_location(self):
        for text in (CHAPTER.replace("热量", "能量"), CHAPTER.replace(NEXT, ""), CHAPTER + "\n" + NEXT,
                     "已有统计分布的讨论。\n" + CHAPTER, CHAPTER + r"\(E=\sum_i E_i f_i\)",
                     CHAPTER + "能级改变，对应做功。", CHAPTER.replace("热量", "练习：热量"),
                     r"\tsmarkcopy{01:13}{已对齐。}" + CHAPTER):
            self.assertEqual(restore_micro(text, EVIDENCE), text)


class ThermalEvidenceTest(unittest.TestCase):
    helmholtz = r"""\subsection{亥姆霍兹自由能}
将空系统放入定温环境，这个热量为 \(T\Delta S=TS\)。
\[F=U-TS.\]
\tsmarkcopy{03:02}{将系统置于恒温环境，所需的输入功最大。}"""
    entropy = r"""\subsection{绝对熵}
由 \(dS=\delta Q/T\)，以零温为零熵基准，得到绝对熵
\[S_{\text{绝对}}=\int_{T=0}^{T_f}\frac{\delta Q}{T}.\]
可逆积分适用于基态非简并的完美晶体。"""
    definition = r"""\subsection{吉布斯自由能}
定温定压下定义
\[G=U+PV-TS.\]
\subsection{关于“自由能”的名称}
\begin{itemize}
\item 术语。
\item \(TS\) 是系统吸收的热量和熵的乘积。
\item 等容下的用途。
\end{itemize}"""
    solid = r"""\subsection{固体热容}
\[C_V=3Nk_B\frac{\theta_E^2}{T^2}\frac{e^{\theta_E/T}}{(e^{\theta_E/T}-1)^2}\]
\[C_V=9Nk_B(\frac{T}{\theta_D})^3\int_0^{\theta_D/T}\frac{x^4e^x}{(e^x-1)^2}\,dx\]
%%FIG1%%
低温下，德拜曲线在爱因斯坦曲线之下。"""

    def test_thermal_relations_keep_tex_structure_and_are_idempotent(self):
        for source, terms in ((self.helmholtz, [r"\tsmarkcopy{03:02}", r"W_{\mathrm{in}}\geq\Delta F",
                                               "最小值", "等温可逆", "初态熵为零"]),
                              (self.entropy, [r"T\to0^+", "一级相变", r"Q_{\mathrm{rev,tr}}", "吸热为正"]),
                              (self.definition, [r"热力学温度 \(T\)和熵的乘积"]),
                              (self.solid, [r"充分低温", "指数衰减", "%%FIG1%%"])):
            for sep in ("\n", "\r\n"):
                raw = source.replace("\n", sep)
                result = repair(raw)
                for term in terms:
                    self.assertIn(term, result)
                self.assertEqual(result.count(sep), raw.count(sep))
                self.assertEqual(repair(result), result)

    def test_protected_discussions_and_quotes(self):
        for source in (self.helmholtz, self.entropy, self.definition, self.solid):
            for text in (source.replace("section{", "section{辨析："),
                         "\\section{判断题}\n" + source,
                         "\\begin{exercise}\n" + source + "\n\\end{exercise}",
                         "\\begin{quotation}\n" + source + "\n\\end{quotation}"):
                self.assertEqual(repair(text), text)

    def test_helmholtz_input_only(self):
        text = self.helmholtz.replace("这个热量为", "可逆时热量为")
        for orig, new in (("最大", "最小"), ("最大", "最大为三焦耳"), ("输入功", "输出功"),
                          ("最大。", "最大吗？"), ("最大。", "最大。\n此说法错误。"),
                          ("将系统", "老师说将系统"), ("恒温", "非等温"),
                          ("F=U-TS", "F=U+TS"), ("将系统", r"\subsection{其他情况}" + "\n将系统")):
            other = text.replace(orig, new)
            self.assertEqual(repair(other), other)

    def test_entropy_requires_supported_origin_and_path(self):
        for orig, new in (("T=0", "T=T_1"), ("非简并", "简并"), ("可逆积分", "一级相变潜热加入可逆积分"),
                          ("可逆积分", "积分"), ("可逆积分", "不可逆积分"), ("由 ", "反例：由 ")):
            text = self.entropy.replace(orig, new)
            self.assertEqual(repair(text), text)

    def test_dimension_requires_definition_and_non_question(self):
        for old, new in (("G=U+PV-TS", "G=U+PV"), ("术语。", "判断是否正确。"),
                         ("吸收的热量", "的温度"), ("的乘积。", "的乘积？"),
                         ("关于“自由能”的名称", "其他内容"), ("是系统", "不是系统")):
            text = self.definition.replace(old, new)
            self.assertEqual(repair(text), text)

    def test_no_inference_from_finite_temperature_or_partial_formula(self):
        for old, new in ((r"\theta_E", r"\theta"), (r"\theta_D", r"\theta"), ("热容", "态密度"),
                         ("低温下", "在 500 K 的低温下"), ("低温下", "若低温下"),
                         ("之下。", "之下，指 500 K 的测量值。"), ("之下。", "之上。")):
            text = self.solid.replace(old, new)
            self.assertEqual(repair(text), text)

    def test_prefix_and_suffix_signs_correct_inconsistent_summary(self):
        for clause in (r"既加上 \(pV\)，又减去 \(TS\)。", r"\(TS\) 要减去，\(pV\) 功要加上。"):
            raw = SOURCE.replace(PAIR, "所需功要减去两项：" + clause) + "这是定义。\n可以证明，化学势满足另一个关系。"
            self.assertEqual(repair(raw), raw.replace("要减去两项", "涉及两项修正"))
            for other in ("反例：" + raw, raw.replace("E+pV", "E-pV"), raw.replace("所需功", "输出功"),
                          raw.replace("减去两项", "减去三项"), raw.replace("这是定义", "上述错误")):
                self.assertEqual(repair(other), other)


if __name__ == "__main__":
    unittest.main()

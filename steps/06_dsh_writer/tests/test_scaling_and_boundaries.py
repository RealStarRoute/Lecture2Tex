import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer
from efficient_writer import reconcile_squared_scaling


class TestKinematicBranches(unittest.TestCase):
    def test_positive_root_repeated(self):
        from efficient_writer import reconcile_kinematic_branches as repair
        text = r"""抛体运动
v_0^2=\frac{gx^2}{2\cos^2\theta\,(x\tan\theta-y)},
v_0=x\sqrt{\frac{g}{2}}\,
\frac{1}{\cos\theta\sqrt{x\tan\theta-y}}.
回顾发射角
v_0=x\sqrt{\frac{g}{2}}\,
\frac{7}{\cos\theta_0\sqrt{x\tan\theta_0-y}}."""
        self.assertEqual(repair(text), text.replace("{7}", "{1}"))
        for wrong in (text.replace("gx^2", "2gx^2"), text.replace("回顾", "另一题")):
            self.assertEqual(repair(wrong), wrong)

    def test_axis_projection_independent_of_sign(self):
        from efficient_writer import reconcile_kinematic_branches as repair
        text = r"""a_t=-1, a_n=1
总加速度与法向的夹角
\[
\theta = \arctan \frac{a_t}{a_n}.
\]"""
        expected = text.replace(r"\arctan \frac{a_t}{a_n}",
                                r"\arccos\frac{a_n}{\sqrt{a_t^2+a_n^2}}\quad(\lVert\vec a\rVert>0)")
        self.assertEqual(repair(text), expected)
        self.assertEqual(repair(expected), expected)
        for other in (text.replace("夹角", "有向夹角"), text.replace("法向", "切向"),
                      text.replace("a_t=-1", "a_x=-1"), text.replace("a_t}{a_n", "a_n}{a_n")):
            self.assertEqual(repair(other), other)

    def test_limit_only_for_matching_difference(self):
        from efficient_writer import explicit_difference_limits as fix
        example = r"""导数
f'=\frac{df}{dx}
=\frac{f(x+dx)-f(x)}{dx}
=\tan\alpha"""
        self.assertIn(r"\lim_{dx\to0}", fix(example))
        self.assertEqual(fix(fix(example)), fix(example))
        for other in (example.replace("f(x)", "g(x)"), example.replace("+dx", "-dx"),
                      example.replace("df", "dy"), example.replace("dx}", "dt}")):
            self.assertEqual(fix(other), other)

    def test_signed_minor(self):
        from efficient_writer import clarify_index_conventions as fix
        sample = r"""代数余子式
A_{ij}=(-1)^{i+j}M_{ij}
按第一行
D=\sum_{i=1}^{n}(-1)^{i+1}a_{1i}A_{1i}^{(1)}."""
        self.assertTrue(fix(sample).endswith("M_{1i}."))
        for other in (sample.replace("第一行","第二行"), sample.replace("M_{ij}","N_{ij}"),
                      sample.replace("按第一行",r"按第一行，约定 A_{1i}^{(1)} 是子式")):
            self.assertEqual(fix(other), other)

    def test_repeated_indices(self):
        from efficient_writer import clarify_index_conventions as fix
        text = r"""A\times B
其中 \(\varepsilon_{ijk}=(-1)^{\sigma(ijk)}\)，指数为逆序数"""
        self.assertIn(r"\varepsilon_{ijk}=0", fix(text))
        self.assertEqual(fix(fix(text)), fix(text))
        self.assertEqual(fix("重复时为零"+text), "重复时为零"+text)

    def test_local_differential_convention(self):
        from efficient_writer import bridge_differential_notation as bridge
        raw = r"""函数增量
dy=y(x+dx)-y(x).
这里把 \(dy\) 定义为增量，不是通常的线性主部。
\tsmarkcopy{01:20}{下面讨论微商}
\frac{dy}{dx}"""
        fixed = bridge(raw)
        self.assertIn(r"\Delta y=dy+o(dx)", fixed)
        self.assertEqual(fixed.count("tsmarkcopy"), 1)
        self.assertEqual(bridge(fixed), fixed)
        for case in [raw.replace("这里", "反例"), raw.replace("微商", "积分"),
                     raw.replace("函数增量", "错误的函数增量"),
                     raw.replace("这里", r"\section{另一章}这里")]:
            self.assertEqual(bridge(case), case)

    def test_increment_label_scope(self):
        from efficient_writer import bridge_differential_notation as bridge
        text = r"""函数增量称为函数微分，记作 \(dy\)。
\[
dy=y(x+dx)-y(x).
\]
把 \(dy\) 定义为增量，不是线性主部。

得到相应的 \(dy\)。线性函数 \(dy=A\,dx\)。
\tsmarkcopy{01:20}{下面讨论微商}
\frac{dy}{dx}"""
        fixed = bridge(text)
        self.assertIn(r"dy_{\text{课}}=\Delta y", fixed)
        self.assertIn(r"线性函数 \(dy=A\,dx\)", fixed)
        self.assertEqual(fixed.splitlines()[-1], r"\frac{dy}{dx}")
        self.assertEqual(bridge(fixed), fixed)

    def test_unsigned_angle(self):
        from efficient_writer import reconcile_kinematic_branches as repair
        text = r"""半径 R，k 是正的常量。切向加速度
\[a_{\mathrm{t}}=-k.\]
\[a_{\mathrm{n}}=\frac{(u-kt)^2}{R}.\]
加速度的方向与速度的夹角
\alpha=\arctan\left[\frac{(u-kt)^2}{-Rk}\right]."""
        self.assertEqual(repair(text), text.replace(r"\arctan", r"\pi+\arctan"))
        for other in (text.replace("夹角", "有向夹角"), text.replace("=-k", "=k"),
                      text.replace("-Rk", "-Rb"), text.replace("正的常量", "常量")):
            self.assertEqual(repair(other), other)


class TestScaling(unittest.TestCase):
    def test_quotient(self):
        source = r"""P=\frac{2\pi m b^2\sqrt{1-e^2}}{L}.
L^2=GMm^2b(1-e^2),
\frac{P^2}{b^3}
=\frac{4\pi^2m^2b^2(1-e^2)}{L^2}
=\frac{4\pi^2m^2b(1-e^2)}{GMm^2b(1-e^2)}"""
        fixed = reconcile_squared_scaling(source)
        self.assertIn(r"m^2b(1-e^2)}{L^2}", fixed)
        self.assertEqual(reconcile_squared_scaling(fixed), fixed)
        for wrong in ("P=", "GM", "b^3"):
            variant = source.replace(wrong, "z", 1)
            self.assertEqual(reconcile_squared_scaling(variant), variant)
        expanded = source.replace("{L^2}\n", "{L^2}\\cdot\\frac{1}{b^3}\n")
        self.assertIn("m^2b^4(", reconcile_squared_scaling(expanded))
        self.assertIn("m^2b^4(", reconcile_squared_scaling(expanded.replace(r"\frac{1}", r"\frac1")))

    def test_speech_transition(self):
        items = [{"blocks": [{"kind":"speech","text":s.ljust(90)}]}
                 for s in ("", "", "接着看下一道题", "这个题还没完", "", "", "", "")]
        self.assertEqual(chapter_writer.plan(items,400), [(0,3),(3,8)])

    def test_reordered_speech_keeps_problem_together(self):
        rows = [dict(t=i*10, kind="speech", text="中间步骤") for i in range(40)]
        rows[18]["text"] = "然后下面是第七讲的这个作业讲解"
        rows[0]["text"] = "材料" * 6000
        rows[-1]["text"] = "结论" * 6000
        items = [{"blocks":rows[i::4]} for i in range(4)]
        packets, report = chapter_writer.chronological_packets(items, {"pending":[dict(section=2,block=4)]}, [])
        self.assertEqual([b for p in packets for b in p["blocks"]], rows)
        ref = report["pending"][0]
        self.assertEqual(ref["block"], 0)
        self.assertEqual(packets[ref["section"]]["blocks"][0], rows[18])

    def test_mechanical_checks_follow_evidence(self):
        from efficient_writer import mechanical_cross_checks
        text = "竖直放置的圆环上端 $P$，弹簧另一端在光滑圆环上。已知 $PQ$ 长为 $1.2R$，无初速下滑。"
        result = mechanical_cross_checks(text)
        self.assertIn("落差/R=1.28", result)
        self.assertIn("ma切=0.96mg−0.8T", result)
        for before, after in [("光滑","粗糙"),("竖直","水平"),("1.2","2.3"),("PQ","TQ"),("无初速","以初速")]:
            self.assertFalse(mechanical_cross_checks(text.replace(before, after)))

    def test_spring_uses_matching_board(self):
        from efficient_writer import mechanical_cross_checks
        data = ("ocr:B003L001 悬挂质量为m的重物时，弹簧长l=3l_0。\n"
                "ocr:B003L002 竖直圆环顶点A，半径R=l_0，光滑圆环，弹簧连接。已知AB长为1.2R，无初速下滑。\n"
                + "插入其他语音"*180 + "\nocr:B003L003 最低点")
        check = mechanical_cross_checks(data)
        self.assertIn("kR/mg=0.5", check)
        self.assertIn("a/g=0.88", check)
        self.assertIn("v²/(gR)=2.08", check)
        self.assertNotIn("kR/mg", mechanical_cross_checks(data.replace("B003L001","B004L001")))

    def test_orbit_relabels_all_or_none(self):
        from efficient_writer import reconcile_orbital_labels
        text = r"""椭圆轨道，设 \(P\) 为近心点，\(Q\) 为远心点。
r_P=a-c=a(1-e),\qquad r_Q=a+c=a(1+e).
L=m(a+c)v_P=m(a-c)v_Q,
E=\frac12 mv_P^2-\frac{GMm}{a+c}
=\frac12 mv_Q^2-\frac{GMm}{a-c}.
v_P=\frac{L}{m(a+c)},\qquad v_Q=\frac{L}{m(a-c)}."""
        result = reconcile_orbital_labels(text)
        self.assertEqual(result, text.replace("v_P","tmp").replace("v_Q","v_P").replace("tmp","v_Q"))
        self.assertEqual(reconcile_orbital_labels(result), result)
        for variant in (text.replace("近心点","远心点"), text.replace("mv_P","mv_Q"), text+"\nv_P=5"):
            self.assertEqual(reconcile_orbital_labels(variant), variant)

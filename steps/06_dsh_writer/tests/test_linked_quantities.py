"""相邻定义和单位约束。仅用合成的独立 TeX 片段。"""
from decimal import localcontext
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import repair_scientific_chains as repair


ARM = r"""\subsection{沿运动方向收缩}
\[d=d_{0}\sqrt{1-\frac{u^2}{c^2}}\]
\tsmarkcopy{02:01}{平行臂的光往返时间为}
\[
t_1+t_2=\dfrac{2d\sqrt{1-u^2/c^2}}{c\left(1-u^2/c^2\right)}
=\frac{2 d}{c\sqrt{1-\frac{u^2}{c^2}}}=2t_3.
\]
这等于垂直方向的往返时间。"""

FORCE = r"""\subsection{作用力}
\[\vec F=F_0\left[(1+2(\frac{u}{c})^2-\frac{3}{7}
\left(\frac{\vec u\cdot\vec x}{c^{2}}\right)^2)\frac{\vec x}{x}\right]\]
下一行介绍来源。"""

AXIS = r"""\section{质量的测定}
\begin{center}
图示质量随速度的变化，横轴为 $u/c$，纵轴为 $Mu/M_0$。
\end{center}
\tsmarkcopy{20:10}{质量随速度变化。横轴为 \(u/c\)，纵轴为 \(Mu/M_{0}\)。}
\subsection{质量的定义}
\[M(u)=M_0\gamma.\]
当 \(u=0\) 时，\(M=M_0\)。"""

SIGNAL = r"""\subsection{飞行通信}
甲乙均为 \(15\) 岁，甲以 \(u=0.6c\) 远离乙。各自在自己 \(23\) 岁时发报。
信号以光速传播。由 \(\gamma=1.25\) 知乙接到电报时的年龄为
\[25+6\approx31\text{岁}.\]
接到后即刻回信，追及方程为
\[cT=u\left(T_{0}+T\right).\]
\tsmarkcopy{24:07}{其中 \(T_0\) 为甲发报后到乙回信时甲已经飞行的时间。}\tsmarkcopy{24:30}{按课堂口述，甲收到回信时约为 \(53\) 岁。}"""


ECHO = r"""\subsection{飞行通信}
\tsmarkcopy{19:17}{两人在各自 \(15\) 岁时同时出发，约定在各自 \(23\) 岁时向对方发信，收到光信号后立即回信。}
设速度 \(u=0.6c\)，洛伦兹因子为
\[\gamma=\frac{1}{\sqrt{1-u^2/c^2}}=1.25.\]
信号以光速传播。首次抵达时的年龄为
\[25+6\approx31\text{岁}.\]
两人角色互换，乙在自己 \(23\) 岁时发信，光追上甲后立即反射。去程和回程时间相等，设单程为 \(\Delta t\)。
\[c\Delta t=0.6c\cdot 10\ \text{年}+0.6c\,\Delta t,\]
\tsmarkcopy{20:10}{解得}
\[\Delta t=\frac{0.6\times10}{1-0.6}\text{年}\approx15\text{年}.\]
收到回信时的年龄为
\[23+2\Delta t\approx23+30\approx53\text{岁}.\]
\tsmarkcopy{21:05}{课堂口述的数值为五十岁，仍待核。}\tsmarkcopy{21:06}{由对称性，甲收到回信的年龄相同，约为 \(53\) 岁。}"""


class LinkedQuantitiesTest(unittest.TestCase):
    def assert_guarded(self, sample, variants):
        for old, new in variants:
            with self.subTest(old=old, new=new):
                self.assertIn(old, sample)
                text = sample.replace(old, new)
                self.assertEqual(repair(text), (text, []))

    def test_arm_factor_is_only_applied_once(self):
        for source in (ARM, ARM.replace("d=", "L=").replace("d_", "L_").replace("2d", "2L").replace("2 d", "2 L"),
                       ARM.replace("d=",r"\ell=").replace("d_",r"\ell_")
                       .replace("2d",r"2\ell").replace("2 d",r"2 \ell")):
            out, events = repair(source)
            self.assertEqual(len(events), 2)
            self.assertEqual(out.count("_0"), 2)
            self.assertEqual(repair(out), (out, []))
        self.assert_guarded(ARM, [
            ("d_{0}", "a_{0}"), ("1-u^2", "1-v^2"), ("2 d", "2 d_0"), ("垂直", "平行"),
            ("平行臂", "课件原式中的平行臂"), ("平行臂", "下式中以 d 表示原长。平行臂"),
            (r"\tsmarkcopy", "\\subsection{另一例}\n\\tsmarkcopy"),
            ("平行臂", "再次收缩后的平行臂"), ("沿运动", "练习：沿运动")])

    def test_uncertain_force_is_kept_with_qualification(self):
        result, events = repair(FORCE)
        self.assertIn(FORCE.split("\n下一行")[0], result)
        self.assertIn("时间平方", result)
        self.assertEqual([e["status"] for e in events], ["pending"])
        self.assertEqual(repair(result), (result, []))
        self.assert_guarded(FORCE, [(r"{c^{2}}",r"{cx}"), ("1+2", "2+2"),
                                    (r"\vec x}{x}", r"\vec x}{r}"), ("作用力", "辨析"),
                                    ("下一行", "原式量纲不符。下一行")])

    def test_ratio_defined_elsewhere_in_section(self):
        result, events = repair(AXIS)
        self.assertEqual(result, AXIS.replace("Mu/", "M(u)/"))
        self.assertEqual([e["line"] for e in events], [3, 5])
        self.assert_guarded(AXIS, [
            ("M(u)", "M(v)"), ("u=0", "u=1"), ("M=M_0", "M=M_1"),
            ("质量随速度", "动量随速度"), ("u/c", "v/c"), (r"\gamma", r"\gamma^{-1}"),
            ("Mu/", "M_u/"), ("subsection", "section"), ("质量的测定", "反例")])

    def test_reply_uses_departure_time_and_preserves_attribution(self):
        result, events = repair(SIGNAL)
        self.assertEqual(len(events), 2)
        self.assertIn(r"按课堂口述，甲收到回信时约为 \(53\) 岁。", result)
        self.assertIn("从双方出发到发出回信", result)
        self.assertIn(r"15+(23-15)\frac{1+\beta}{1-\beta}\approx 47.0", result)
        self.assert_guarded(SIGNAL, [
            ("即刻", "两年后"), ("即刻", "等待后再"), ("远离", "加速远离"),
            ("u=0.6c", "u=0.8c"), ("u=0.6c", "u=1.0c"), ("1.25", "1.35"),
            ("25+6", "26+5"), ("31", "32"), ("即刻", r"等 \(3\text{天}\) 后"), ("按课堂口述", "按精确计算"),
            ("T_{0}+", "T_{0}-"), ("光速", "声速"), ("均为", "相距两光年且均为"),
            ("即刻", r"\(u=0.8c\) 即刻"),
        ])
        correct_age = SIGNAL.replace("53", "47")
        fixed, events = repair(correct_age)
        self.assertEqual(len(events), 1)
        self.assertNotIn("复算", fixed)
        self.assertNotIn("与上述口述估值不符", fixed)
        self.assertIn("从双方出发到发出回信", fixed)
        self.assertEqual(repair(fixed), (fixed, []))

    def test_environments_and_repeatability(self):
        for newline in ("\n", "\r\n"):
            text = newline.join(x.replace("\n", newline) for x in (ARM, FORCE, AXIS, SIGNAL))
            with localcontext() as ctx:
                ctx.prec = 3
                result, events = repair(text)
            self.assertEqual(len(events), 7)
            self.assertEqual([e["line"] for e in events], sorted(e["line"] for e in events))
            self.assertEqual(result.count("tsmarkcopy"), text.count("tsmarkcopy"))
            self.assertEqual(result.count(newline+r"\noindent"), 2)
            self.assertEqual(repair(result), (result, []))
            code = r"\begin{verbatim}" + newline + text + newline + r"\end{verbatim}"
            self.assertEqual(repair(code), (code, []))

    def test_sender_exchange_and_original_equations_agree(self):
        variants = [
            ECHO,
            ECHO.replace(r"\Delta t", r"\tau").replace(r"0.6c\cdot 10\ \text{年}+0.6c\,\tau",
                                                        r"u\left(10\,\mathrm{年}+\tau\right)"),
            ECHO.replace(r"\Delta t", "T").replace(r"\times",r"\cdot").replace(r"\text",r"\mathrm"),
        ]
        for text in variants:
            with self.subTest(text=text), localcontext() as ctx:
                ctx.prec = 4
                out, events = repair(text)
                self.assertEqual([e["line"] for e in events], [8, 10, 10, 12, 12, 13])
                self.assertIn("(23-15)", out)
                self.assertIn(r"\approx12", out)
                self.assertIn(r"\approx23+24\approx47", out)
                self.assertIn(r"收到回信的年龄相同，约为 \(47\) 岁", out)
                self.assertIn("课堂口述的数值为五十岁，仍待核", out)
                self.assertEqual(out.count("tsmarkcopy"), text.count("tsmarkcopy"))
                self.assertEqual(repair(out), (out, []))

    def test_corrected_leg_preserves_total_precision(self):
        # β=0.7，单程若先取 18.7 年，往返就会误写成 37.4 年。
        text = (ECHO.replace("0.6", "0.7").replace("1.25", "1.4")
                .replace("25+6", "26.2+7.84").replace("31", "34.04")
                .replace("10\\ ", "11.2\\ ").replace("times10", "times11.2")
                .replace("approx15", "approx26.1").replace("23+30", "23+52.2").replace("53", "75.2"))
        out, events = repair(text)
        self.assertEqual(len(events), 6)
        self.assertIn(r"\approx18.67", out)
        self.assertIn(r"23+37.3\approx60.3", out)

    def test_no_partial_correction_when_evidence_is_ambiguous(self):
        self.assert_guarded(ECHO, [
            ("23\\) 岁时发信", "25\\) 岁时发信"), ("立即回信", "延迟回信"),
            ("岁时同时出发", "岁时相距一光年"), ("角色互换", "各自计算"),
            ("光追上甲", "课件原式中光追上甲"), ("回程时间相等", "回程时间不等"),
            ("1-u^2", "1-v^2"), ("0.6c\\,", "0.7c\\,"), ("times10", "times8"), ("1-0.6", "1-0.8"),
            ("approx15", "approx16"), ("23+30", "23+31"), ("approx53", "approx52"),
            ("约为 \\(53", "按老师口述约为 \\(53"), ("约为 \\(53", "约为 \\(53.0\\) 岁，即 \\(53"),
            ("解得", "老师解得"), ("解得", "错误解得"), ("单程", "总时间"),
            ("数值为五十岁", r"数值为 \(15\) 年"), ("数值为五十岁", r"数值为 \(53\) 岁"),
            ("25+6", "24+7"), ("\\Delta t", "\\Deltat"), ("约为 \\(53", "约为 \\(54"),
        ])


if __name__ == "__main__":
    unittest.main()

"""独立代入式、数值衔接与保守拒绝的纯内存测试。"""
from decimal import localcontext
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import arithmetic_cues, repair_scientific_chains


class CountTests(unittest.TestCase):
    def test_exact_counts(self):
        line = r"N_1=53:\quad & W=\frac{100!}{53!\,47!}\approx 3\times 10^{27},\\"
        out, events = repair_scientific_chains(line)
        self.assertIn(r"8.441\times 10^{28}",out)
        self.assertEqual(len(events),1)
        for valid in [out,line.replace("47!","46!"),line[:-3]+"x",
                      line.replace("100!","1001!"),line.replace("3\\times 10^{27}","8\\times 10^{28}")]:
            self.assertEqual(repair_scientific_chains(valid),(valid,[]))


PATH = r"""\[
\overline\lambda=\frac{1}{\sqrt2\,\pi d^2 n}
=\frac{1}{\sqrt2\,\pi(2\times10^{-10})^2\times2.69\times10^{25}}
=2.14\times10^{-7}\,\mathrm m .
\]"""
RATE = r"""\[
\overline Z=\frac{\bar v}{\overline\lambda}
=\frac{1.70\times10^{3}}{2.14\times10^{-7}}
=7.95\times10^{9}\,\mathrm{s^{-1}}.
\]"""
CHAIN = PATH + "\n" + r"\tsmarkcopy{1:43:52}{平均碰撞次数}" + "\n" + RATE
FIRST = r"\[x=\frac{8.40\times10^{5}}{4}=2.14\times10^{5}\]"
SECOND = r"\[y=\frac{a}{x}=\frac{1.70\times10^{3}}{2.14\times10^{5}}=7.95\times10^{-3}\]"
INPUTS = r"""\begin{example}
已知直径 \(d=2\times10^{-10}\,\mathrm m\)，求平均自由程及碰撞频率。
\end{example}
\tsmarkcopy{1:43:09}{\noindent\textbf{解：}平均速率为}
\[
\overline v=\sqrt{\frac{8RT}{\pi M}}
=\sqrt{\frac{8\times8.31\times273}{2\times10^{-3}\pi}}
\approx1.70\times10^{3}\,\mathrm{m/s}.
\]
\tsmarkcopy{1:43:09}{数密度为}
\[
n=\frac{p}{k_BT}
=\frac{1.013\times10^{5}}{1.38\times10^{-23}\times273}
\approx2.69\times10^{25}\,\mathrm{m^{-3}}.
\]
\tsmarkcopy{1:43:09}{于是}
"""
APPROX = (CHAIN.replace(r"\bar v", r"\overline v").replace("=2.14", r"\approx2.14")
          .replace("=7.95", r"\approx7.95").replace(r"=\frac{1.70", r"\approx\frac{1.70"))
EXPLICIT = ((INPUTS + APPROX).replace("已知直径", "在参考状态下已知直径")
            .replace("平均碰撞次数", "平均碰撞频率为")
            .replace(r"\approx\frac{1.70", r"=\frac{1.70")
            .replace(r"^2\times2.69\times10^{25}", r"^2(2.69\times10^{25})")
            .replace(r"\mathrm{m/s}", r"\mathrm{m\,s^{-1}}")
            .replace("平均速率为}", r"""}
\tsmarkcopy{1:43:10}{气体的摩尔质量 \(M=2\times10^{-3}\,\mathrm{kg\,mol^{-1}}\)。}\tsmarkcopy{1:43:10}{平均热运动速率}"""))
COMPARISON = r"""
\subsection{另一种情形}
\begin{example}
求另一种气体的碰撞频率。
\end{example}
\tsmarkcopy{1:45:07}{与参考状态下的 \(7.95\times10^{9}\,\mathrm{s^{-1}}\) 相比，碰撞频率降低。}"""
ESTIMATE = r"""气体在 \(293\,\mathrm{K}\) 下的平均速率约为
\[
\overline{v}=1.60\sqrt{\frac{RT}{\mu}}
\approx1.60\sqrt{\frac{8.31\times293}{28\times10^{-3}}}
\approx5.0\times10^{2}\,\mathrm{m\,s^{-1}}.
\]"""
RATIO = r"""\tsmarkcopy{1:45:06}{课堂给出约 \(9.4\times10^{3}\,\mathrm{s^{-1}}\)。}\tsmarkcopy{1:45:07}{与参考状态下的 \(7.95\times10^{9}\,\mathrm{s^{-1}}\) 相比，碰撞频率降低了约五个数量级。}"""
SYMBOLIC = (r"""\subsection{例题：气体分子的平均自由程与碰撞频率}
\tsmarkcopy{1:42:58}{求气体在 \(273\,\mathrm K\) 下的平均自由程和平均碰撞次数。}\tsmarkcopy{1:43:01}{已知分子直径 \(d=2\times10^{-10}\,\mathrm m\)，摩尔质量 \(M=2\times10^{-3}\,\mathrm{kg/mol}\)。}
""" + INPUTS.split("\\end{example}\n", 1)[1].replace("于是", "于是平均自由程为")
            + "\n".join(line for line in APPROX.splitlines()
                         if not line.startswith((r"=\frac", r"\approx\frac")))
            .replace("平均碰撞次数", "平均碰撞频率为").replace(r"\mathrm m .", r"\mathrm m,"))


COMPACT = (SYMBOLIC.replace(r"\approx", "=").replace(r"\textbf{解：}", r"\textbf{解：} ")
           .replace(r"\,\mathrm{m/s}", r"\ \mathrm{m\cdot s^{-1}}")
           .replace("于是平均自由程为", "于是").replace(r"\tsmarkcopy{1:43:52}{平均碰撞频率为}" + "\n", "")
           + "\n" + r"\tsmarkcopy{1:43:51}{平均自由程约为 \(10^{-7}\,\mathrm{m}\) 量级。}")

TIMED = r"""\begin{example}
求氢在 \(273\,\mathrm{K}\) 和 \(1\) 个标准大气压下 \(1\,\mathrm{s}\) 内分子的平均自由程和平均碰撞次数。已知分子直径 \(d=2\times10^{-10}\,\mathrm{m}\)。
\end{example}
\tsmarkcopy{01:23}{\noindent\textbf{解：}氢的摩尔质量 \(M=2\times10^{-3}\,\mathrm{kg/mol}\)。}\tsmarkcopy{01:25}{平均速率}
\[
\overline{v}=\sqrt{\frac{8RT}{\pi M}}
=\sqrt{\frac{8\times8.31\times273}{2\times10^{-3}\pi}}
=1.70\times10^{3}\,\mathrm{m\,s^{-1}}.
\]
分子数密度
\[
n=\frac{p}{kT}
=\frac{1.013\times10^{5}}{1.38\times10^{-23}\times273}
=2.69\times10^{25}\,\mathrm{m^{-3}}.
\]
于是平均自由程
\[
\overline{\lambda}=\frac{1}{\sqrt{2}\pi d^2 n}
=2.14\times10^{-7}\,\mathrm{m},
\]
平均碰撞频率
\[
\overline{Z}=\frac{\overline{v}}{\overline{\lambda}}
=7.95\times10^{9}\,\mathrm{s^{-1}}.
\]
\tsmarkcopy{01:53}{即 \(1\,\mathrm{s}\) 内每个氢分子平均碰撞约 \(7.95\times10^{9}\) 次，属于高频碰撞。}"""


WITH_SUBSTITUTIONS = (TIMED.replace("=2.14", r"=\frac{1}{\sqrt{2}\pi(2\times10^{-10})^2\times2.69\times10^{25}}" + "\n=2.14")
                      .replace("=7.95", r"=\frac{1.70\times10^{3}}{2.14\times10^{-7}}" + "\n=7.95")
                      .replace("每个氢分子平均碰撞约", "的平均碰撞次数约为"))

MASS_IN_ROOT = (TIMED.rsplit("\n", 1)[0]
                .replace(r"氢的摩尔质量 \(M=2\times10^{-3}\,\mathrm{kg/mol}\)。}", "}\n")
                .replace("{平均速率}", "{氢分子的平均速率}")
                .replace("=1.70", r"\approx1.70").replace("=2.69", r"\approx2.69")
                .replace("=2.14", r"\approx2.14").replace("=7.95", r"\approx7.95")
                + "\n" + r"\tsmarkcopy{01:53}{可见氢分子的碰撞频率很高。}")


class ScientificChainsTest(unittest.TestCase):
    def test_mass_in_speed_substitution_suffices_for_symbolic_downstream_pair(self):
        for src in (MASS_IN_ROOT, MASS_IN_ROOT.replace("\n", "\r\n"),
                    MASS_IN_ROOT.replace("氢分子的平均速率", "平均速率")
                    .replace(r"\pi M", r"\mu\pi").replace(r"2\times10^{-3}\pi", r"\pi\cdot2\times10^{-3}")):
            with self.subTest(src=src):
                fixed, edits = repair_scientific_chains(src)
                self.assertEqual([m["after"] for m in edits], ["2.09", "8.13"])
                expected = src.replace("2.14", "2.09").replace("7.95", "8.13")
                self.assertEqual([row for row in fixed.splitlines() if "原列" not in row], expected.splitlines())
                self.assertEqual(fixed.count("原列"), 1)
                self.assertEqual(repair_scientific_chains(fixed)[0], fixed)
                self.assertIn("8.13×10^9", arithmetic_cues(src))
                self.assertFalse(arithmetic_cues(fixed))

    def test_implicit_mass_does_not_excuse_ambiguous_or_conflicting_inputs(self):
        for old, new in (("氢分子的平均速率", "氮分子的平均速率"), ("氢分子的平均速率", "氢分子的实测速率"),
                         ("求氢", "求混合气体中氢"), ("已知", "已知摩尔质量为 3 克，且"),
                         ("已知", r"已知 \(M=3\times10^{-3}\,\mathrm{kg/mol}\)，且"),
                         (r"\pi M", r"\pi m"), (r"\pi M", "M"), (r"\pi M", r"\pi d"),
                         (r"2\times10^{-3}\pi", r"2\times10^{-3}"),
                         (r"2\times10^{-3}\pi", r"3\times10^{-3}\pi"),
                         (r"2\times10^{-3}\pi", r"2\times10^{-3}\times1\pi"),
                         ("1.70", "1.71"), ("2.69", "2.68"), (r"\(1\) 个", r"\(2\) 个"),
                         (r"m\,s^{-1}", "km/s"), ("m^{-3}", "cm^{-3}"), ("d^2 n", "d^2 x")):
            with self.subTest(new=new):
                self.assertIn(old, MASS_IN_ROOT)
                self.assert_pending(MASS_IN_ROOT.replace(old, new, 1))
        no_substitution = "\n".join(s for s in MASS_IN_ROOT.splitlines() if not s.startswith(r"=\sqrt{"))
        self.assert_pending(no_substitution)

    def test_all_substitution_combinations_share_one_verified_chain(self):
        for length_step in (True, False):
            for rate_step in (True, False):
                with self.subTest(length=length_step, rate=rate_step):
                    rows = [row for row in WITH_SUBSTITUTIONS.splitlines()
                            if (length_step or not row.startswith(r"=\frac{1}{\sqrt"))
                            and (rate_step or not row.startswith(r"=\frac{1.70"))]
                    src = "\r\n".join(rows)
                    fixed, edits = repair_scientific_chains(src)
                    self.assertTrue(fixed.startswith(src.replace("2.14", "2.09").replace("7.95", "8.13")))
                    self.assertEqual([m["after"] for m in edits], ["2.09"] * (1 + rate_step) + ["8.13", "8.13"])
                    self.assertEqual(fixed.count("原列"), 1)
                    self.assertEqual(repair_scientific_chains(fixed)[0], fixed)
                    cue = arithmetic_cues(src)
                    self.assertEqual(cue.count("2.09×10^-7"), 1)
                    self.assertEqual(cue.count("8.13×10^9"), 2)
                    self.assertFalse(arithmetic_cues(fixed))

    def test_coarse_per_second_count_retains_its_precision_and_conditions(self):
        stem = WITH_SUBSTITUTIONS.rsplit("\n", 1)[0].replace("求氢在", "求氢在标准状态下")
        sentence = r"\tsmarkcopy{01:53}{即标准状态下每个氢分子每秒碰撞约 \(8\times10^{9}\) 次，属于高频碰撞。}"
        src = stem + "\n" + sentence
        fixed, edits = repair_scientific_chains(src)
        self.assertEqual([m["after"] for m in edits], ["2.09", "2.09", "8.13"])
        self.assertTrue(fixed.startswith(src.replace("2.14", "2.09").replace("7.95", "8.13")))
        self.assertEqual(fixed.count("原列"), 1)
        self.assertEqual(repair_scientific_chains(fixed)[0], fixed)
        for old, new in (("标准状态", "其他状态"), ("氢分子", "氮分子"), ("每秒", "每分钟"),
                         (r"8\times", r"9\times"), ("即标准状态下", r"即 \(1\,\mathrm{s}\) 内")):
            with self.subTest(new=new):
                self.assert_pending(stem + "\n" + sentence.replace(old, new))

    def test_verified_collision_count_with_qualitative_comment(self):
        stem = (WITH_SUBSTITUTIONS.rsplit("\n", 1)[0].replace("kg/mol", r"kg\,mol^{-1}")
                .replace(r"\mathrm{s}", r"\mathrm s").replace(r"\overline{v}", r"\overline v")
                .replace(r"\overline{\lambda}", r"\overline\lambda"))
        statement = r"\tsmarkcopy{01:53}{即 \(1\,\mathrm s\) 内平均碰撞约 \(7.95\times10^{9}\) 次"
        for comment in ("，碰撞十分频繁", "，可见分子碰撞很频繁", "，表明粒子间碰撞非常频繁",
                        r"。}\tsmarkcopy{01:54}{说明分子的碰撞频率极高"):
            with self.subTest(comment=comment):
                src = stem + "\n" + statement + comment + "。}"
                fixed, edits = repair_scientific_chains(src)
                self.assertEqual([m["after"] for m in edits], ["2.09", "2.09", "8.13", "8.13"])
                self.assertTrue(fixed.startswith(src.replace("2.14", "2.09").replace("7.95", "8.13")))
                self.assertEqual(fixed.count("原列"), 1)
                self.assertEqual(repair_scientific_chains(fixed)[0], fixed)
                self.assertEqual(arithmetic_cues(src).count("8.13×10^9"), 2)
        for comment in ("碰撞不频繁", "碰撞比前者频繁", "氮分子碰撞十分频繁", "碰撞十分频繁，见原图",
                        "实测碰撞频率很高", "在低压下碰撞十分频繁", r"碰撞频率高达 \(10^9\)"):
            with self.subTest(comment=comment):
                self.assert_pending(stem + "\n" + statement + "，" + comment + "。}")

    def test_converted_length_and_count_still_trigger_review_with_a_conversion_cue(self):
        src = WITH_SUBSTITUTIONS.replace(r"\mathrm{m},", r"\mathrm{m}.")
        src += "\n" + r"相当于 \(0.214\,\mu\mathrm{m}\)。"
        self.assert_pending(src)
        self.assertIn("0.209 μm", arithmetic_cues(src))

    def test_independent_gas_example_uses_its_own_parameters_and_duration(self):
        # 另设氧气题，使用独立的浮点运算逐步取三位有效数字，与 Decimal 校验器对照。
        src = r"""\subsection{氧气的分子碰撞}
\begin{example}
求氧气在 \(300\,\mathrm K\) 和 \(1\) 个标准大气压下 \(0.20\,\mathrm{s}\) 内每个分子的平均碰撞次数。已知直径 \(b=3.2\times10^{-10}\,\mathrm m\)。
\end{example}
\noindent\textbf{解答：}
氧气的摩尔质量 \(M=3.2\times10^{-2}\,\mathrm{kg/mol}\)。平均速率
\[
\bar u=\sqrt{\dfrac{8RT}{\pi M}}
=\sqrt{\dfrac{8\cdot8.31\cdot300}{\pi\cdot3.2\cdot10^{-2}}}
\approx4.45\cdot10^2\,\mathrm{m/s}.
\]
数密度为
\[
c=\dfrac{p}{k_BT}=\dfrac{1.013\cdot10^5}{1.38\cdot10^{-23}\cdot300}\approx2.45\cdot10^{25}\,\mathrm{m^{-3}}.
\]
因此
\[
\bar\ell=\dfrac{1}{\sqrt2\pi b^{2}c}
=\dfrac{1}{\sqrt2\pi(3.2\cdot10^{-10})^{2}(2.45\cdot10^{25})}
\approx9.24\cdot10^{-8}\,\mathrm m.
\]
\[
z=\dfrac{\bar u}{\bar\ell}
\approx\dfrac{4.45\cdot10^2}{9.24\cdot10^{-8}}
\approx4.82\cdot10^9\,\mathrm{s^{-1}}.
\]
因此 \(0.20\,\mathrm{s}\) 内的平均碰撞次数约为 \(9.64\cdot10^8\) 次。"""
        def rounded(value):
            return float(f"{value:.3g}")

        v = rounded(math.sqrt(8 * 8.31 * 300 / (math.pi * 0.032)))
        n = rounded(101300 / (1.38e-23 * 300))
        length = rounded(1 / (math.sqrt(2) * math.pi * (3.2e-10)**2 * n))
        rate = rounded(v / length)
        expected = [length, length, rate, rounded(rate * 0.20)]
        after, edits = repair_scientific_chains(src)
        self.assertEqual([m["after"] for m in edits], [f"{x:.2e}".split("e")[0] for x in expected])
        self.assertIn(r"原列碰撞次数为 \(9.64\cdot10^8\) 次", after)
        self.assertEqual(repair_scientific_chains(after)[0], after)
        # 同一组输入仅在速率根式中给出摩尔质量，后两式也省去数字代入。
        implicit = src.replace(r"氧气的摩尔质量 \(M=3.2\times10^{-2}\,\mathrm{kg/mol}\)。", "氧气的")
        implicit = "\n".join(s for s in implicit.splitlines() if not s.startswith(
            (r"=\dfrac{1}{\sqrt2", r"\approx\dfrac{4.45")))
        fixed, edits = repair_scientific_chains(implicit)
        self.assertEqual([m["after"] for m in edits], [f"{x:.2e}".split("e")[0] for x in expected[1:]])
        self.assertEqual(repair_scientific_chains(fixed)[0], fixed)

    def test_no_partial_correction_when_explicit_substitutions_or_count_conflict(self):
        for old, new in ((r"(2\times", r"(3\times"), (r"^2\times2.69", r"^2\times2.68"),
                         (r"\frac{1.70", r"\frac{1.72"), (r"{2.14\times", r"{2.140\times"),
                         ("内的平均", "内全部粒子的平均"), ("内的平均", "内每个氮分子的平均"),
                         ("约为 \\(7.95", "约为 \\(7.92"), ("即 \\(1", "即 \\(2"),
                         ("平均碰撞次数。已知", "总碰撞次数。已知"), ("约为 \\(7.95", "约为 \\(7.950"),
                         ("平均碰撞次数约为", "实测平均碰撞次数约为"), ("氢的摩尔", "氮的摩尔"),
                         ("2.69", "2.68"), ("1.70", "1.71"), ("kg/mol", "kg/mL")):
            with self.subTest(new=new):
                self.assertIn(old, WITH_SUBSTITUTIONS)
                self.assert_pending(WITH_SUBSTITUTIONS.replace(old, new, 1))
        self.assert_pending(WITH_SUBSTITUTIONS + "\n" + r"另见 \(7.95\times10^{9}\)。")

    def test_adjacent_equations_accept_equivalent_unit_notations(self):
        for unit in (r"\mathrm{m\cdot s^{-1}}", r"\mathrm{m\,s^{-1}}", r"\mathrm{m}\cdot\mathrm{s}^{-1}",
                     r"\text{m·s}^{-1}", r"\mathrm{m}\,\mathrm{s}^{-1}", r"\mathrm{m}/\mathrm{s}"):
            with self.subTest(unit=unit):
                src = (COMPACT.replace(r"\mathrm{m\cdot s^{-1}}", unit)
                       .replace("kg/mol", r"kg\cdot mol^{-1}")
                       .replace(r"\mathrm{s^{-1}}", r"\mathrm{s}^{-1}"))
                after, edits = repair_scientific_chains(src)
                self.assertEqual([m["after"] for m in edits], ["2.09", "8.13"])
                self.assertIn(unit, after)
                self.assertTrue(after.endswith(src.splitlines()[-1]))
                self.assertIn("8.13×10^9", arithmetic_cues(src))
                self.assertFalse(arithmetic_cues(after))
                self.assertEqual(repair_scientific_chains(after)[0], after)

    def test_nearest_example_scope_and_title_layout(self):
        prior = "\\begin{example}\n教师原文中的另一道题。\n\\end{example}\n"
        suffix = "\n\\paragraph{例题 4}\n另一题的实测结果。"
        for src in (COMPACT.split("\n", 1)[1], prior + COMPACT + suffix,
                    COMPACT.replace(r"\subsection{例题：", r"\paragraph{算例 3：")
                           .replace(r"\textbf{解：} ", r"\textbf{解答}：\quad "),
                    COMPACT.replace(r"\tsmarkcopy{1:43:09}{于是}" + "\n", "").replace("\n", "\r\n")):
            with self.subTest(first=src.splitlines()[0]):
                out, edits = repair_scientific_chains(src)
                self.assertEqual([e["before"] for e in edits], ["2.14", "7.95"])
                without_note = [row for row in out.splitlines() if "原列" not in row]
                self.assertEqual(without_note, src.replace("2.14", "2.09").replace("7.95", "8.13").splitlines())

    def test_misleading_scope_units_and_order_are_not_silently_normalized(self):
        for old, new in ((r"m\cdot s^{-1}", r"ms^{-1}"), (r"m\cdot s^{-1}", r"m\cdot s^{-2}"),
                         (r"m\cdot s^{-1}", r"m\cdot\cdot s^{-1}"), (r"m\cdot s^{-1}", r"km\cdot s^{-1}"),
                         (r"kg/mol", r"kg\cdot mol"), ("于是", "实测结果"), ("于是", "平均碰撞频率为"),
                         ("例题：", "课件摘录："), ("解：", "原解："), ("解：", "解：误读"),
                         ("于是", "于是}\n\\section{新的一题}\n\\tsmarkcopy{12:12}{于是"),
                         (r"10^{-7}\,\mathrm{m}", r"10^{-6}\,\mathrm{m}"),
                         (r"10^{-7}\,\mathrm{m}", r"10^{-7}\,\mathrm{s}"), ("量级。", "的精确值。")):
            with self.subTest(new=new):
                self.assertIn(old, COMPACT)
                self.assert_pending(COMPACT.replace(old, new, 1))

    def test_symbolic_equalities_and_timed_count_are_one_chain(self):
        for src in (TIMED, TIMED.replace("\n", "\r\n"),
                    "\\subsection{例题：平均自由程}\n\n" + TIMED + "\n\n\\section{下一章}",
                    TIMED.replace(r"\tsmarkcopy{01:23}{", "").replace(r"}\tsmarkcopy{01:25}{平均速率}", "平均速率")):
            out, edits = repair_scientific_chains(src)
            self.assertEqual([i["before"] for i in edits], ["2.14", "7.95", "7.95"])
            self.assertEqual([i["after"] for i in edits], ["2.09", "8.13", "8.13"])
            for i in edits:
                self.assertIn(i["before"], src.splitlines()[i["line"] - 1])
            clean = "\n".join(line for line in out.splitlines() if "原列" not in line)
            self.assertEqual(clean, src.replace("2.14", "2.09").replace("7.95", "8.13").replace("\r", ""))
            self.assertIn(r"原列结果分别为 \(2.14\times10^{-7}\,\mathrm{m}\) 和 \(7.95\times10^{9}\,\mathrm{s^{-1}}\)", out)
            self.assertEqual(out.count("原列"), 1)
            self.assertEqual(out.count("\r"), src.count("\r") + int("\r\n" in src))
            self.assertEqual(repair_scientific_chains(out)[0], out)
            self.assertIn("8.13×10^9", arithmetic_cues(src))
            self.assertFalse(arithmetic_cues(out))

    def test_alternate_symbols_powers_and_duration(self):
        body = (TIMED.replace("氢", "气体").replace(r"1\,\mathrm{s}", r"2\,\mathrm{s}")
                .replace("d=2", "b=3").replace(r"d^2 n", r"\cdot b^{2}\,c").replace("n=", "c=")
                .replace("M=", r"\mu=").replace(r"\pi M", r"\mu\pi")
                .replace(r"2\times10^{-3}\pi", r"\pi\times 2\times10^{-3}")
                .replace(r"\overline{v}", r"\bar u").replace(r"\lambda", r"\ell")
                .replace(r"2.14\times10^{-7}", r"9.50\times10^{-8}")
                .replace(r"=7.95\times10^{9}", r"=1.79\times10^{10}")
                .replace(r"7.95\times10^{9}", r"3.58\times10^{10}")
                .replace(r"\frac", r"\dfrac").replace(r"\times", r"\cdot"))
        for op in ("=", r"\approx", r"\simeq"):
            src = body.replace("=9.50", op + "9.50").replace("=1.79", op + "1.79")
            fixed, edits = repair_scientific_chains(src)
            self.assertEqual([i["after"] for i in edits], ["9.30", "1.83", "3.66"])
            self.assertTrue(fixed.startswith(src.replace("9.50", "9.30").replace("1.79", "1.83").replace("3.58", "3.66")))
            self.assertIn(r"原列碰撞次数为 \(3.58\cdot10^{10}\) 次", fixed)
            self.assertEqual(repair_scientific_chains(fixed)[0], fixed)

    def test_same_coarse_length_is_preserved_but_incompatible_conversion_blocks_the_chain(self):
        raw = SYMBOLIC + "\n" + r"\tsmarkcopy{01:53}{平均自由程约为 \(0.2\,\mu\mathrm m\) 量级。}"
        fixed, edits = repair_scientific_chains(raw)
        self.assertEqual([e["after"] for e in edits], ["2.09", "8.13"])
        self.assertTrue(fixed.endswith(raw.splitlines()[-1]))
        self.assert_pending(raw.replace("0.2", "0.214"))
        self.assert_pending(raw.replace("0.2", "0.22"))

    def test_conflicting_symbolic_inputs_leave_all_four_formulae_untouched(self):
        for old, new in (("8RT", "9RT"), ("kT", "kR"), ("2.69", "2.68"), ("1.70", "1.72"),
                         ("1.013", "1.025"), ("1.38", "1.28"), ("273\\,", "274\\,"),
                         (r"\(1\) 个", r"\(2\) 个"), ("M=2", "M=3"), ("氢的摩尔", "氮的摩尔"),
                         ("kg/mol", "g/mol"), ("分子直径", "实测分子直径"), ("d=2", "b=2"),
                         ("d^2 n", "d^2 x"), ("m^{-3}", "cm^{-3}"), ("s^{-1}", "s^{-2}"),
                         ("每个氢", "每个氮"), ("平均碰撞约", "实测平均碰撞约"),
                         ("即 \\(1", "即 \\(2"), ("即 \\(1", "原图给出 \\(1"),
                         (r"约 \(7.95", r"约 \(7.90"), ("于是平均", "\\section{别题}\n于是平均"),
                         (r"\end{example}", r"\end{quote}"), ("求氢", "判断正误，求氢")):
            with self.subTest(new=new):
                self.assertIn(old, TIMED)
                self.assert_pending(TIMED.replace(old, new, 1))
        self.assert_pending(TIMED + "\n" + r"复用 \(7.95\times10^9\)。")
        self.assert_pending(TIMED + "\n" + r"另一实测值为 \(0.214\,\mu\mathrm m\)。")

    def test_same_problem_can_supply_verified_symbolic_inputs(self):
        for body in (SYMBOLIC, SYMBOLIC.replace("\n", "\r\n"),
                     SYMBOLIC.replace(r"\overline v", r"\bar u").replace("d=", "b=")
                     .replace("d^2 n", "b^{2} c").replace("n=", "c=")
                     .replace(r"\lambda", r"\ell").replace("2.14", "2.13").replace("7.95", "7.98")):
            with self.subTest(body=body):
                after, events = repair_scientific_chains(body)
                self.assertEqual([(e["line"], e["after"]) for e in events if e["status"] == "fixed"],
                                 [(18, "2.09"), (23, "8.13")])
                self.assertTrue(after.startswith(body.replace("2.14", "2.09").replace("7.95", "8.13")
                                                .replace("2.13", "2.09").replace("7.98", "8.13")))
                self.assertEqual(after.count("原列"), 1)
                self.assertEqual(repair_scientific_chains(after)[0], after)
                self.assertIn("8.13", arithmetic_cues(body))
                self.assertFalse(arithmetic_cues(after))

    def test_symbolic_pair_needs_unambiguous_problem_units_and_formulae(self):
        for old, new in (("例题：", "摘录："), ("例题：", "例题：课件原文"),
                         ("求气体", "判断是否错误，求气体"),
                         ("已知", "实测"), ("已知", "课件原文已知"), ("已知", "已知另一组"),
                         ("已知", r"已知 \(d=3\times10^{-10}\,\mathrm m\)，"),
                         ("M=2", "M=3"), ("kg/mol", "g/mol"), ("273\\,", "274\\,"),
                         ("d=2", "q=2"), (r"\mathrm m\)", r"\mathrm{cm}\)"),
                         ("d^2 n", "d^3 n"), ("d^2 n", "d^2 x"), ("d^2 n", "d^2 d"),
                         (r"\sqrt2", r"\input{test}"), ("n=", "z="), ("2.69", "2.75"),
                         ("1.70", "1.80"), ("m^{-3}", "cm^{-3}"), ("m/s", "km/s"),
                         (r"\overline v=", r"\bar u="), (r"\overline Z", r"\overline v"),
                         ("平均碰撞频率为", "所测平均碰撞频率为"),
                         ("平均自由程为", "平均自由程估计为"), ("7.95", "7.50"),
                         (r"\mathrm m,", r"\mathrm s,"), ("s^{-1}", "s^{-2}"),
                         ("于是", r"\section{新题}" + "\n于是"), (r"\approx7.95", "=7.95")):
            with self.subTest(new=new):
                self.assertIn(old, SYMBOLIC)
                self.assert_pending(SYMBOLIC.replace(old, new, 1))
        for extra in ("另有 0.214 微米。", r"复用 \(7.95\times10^9\)", r"\[y=\frac{x}{\overline Z}\]"):
            self.assert_pending(SYMBOLIC + "\n" + extra)
        self.assert_pending(SYMBOLIC.replace("M=", "d=").replace(r"\pi M", r"\pi d"))

    def test_symbolic_recalculation_uses_the_given_length(self):
        text = (SYMBOLIC.replace("d=2", "d=3").replace(r"2.14\times10^{-7}", r"9.50\times10^{-8}")
                .replace(r"7.95\times10^{9}", r"1.79\times10^{10}"))
        after, _ = repair_scientific_chains(text)
        self.assertTrue(after.startswith(text.replace("9.50", "9.30").replace("1.79", "1.83")))
        self.assertEqual(repair_scientific_chains(after)[0], after)
        explicit = FIRST.replace("=2.14", r"\approx2.14")
        pair = explicit + "\n" + explicit
        self.assertIn("2.10×10^5", arithmetic_cues(pair))

    def test_round_estimates_and_ratio_are_conditional_cues_only(self):
        tex = ESTIMATE + "\n" + RATIO
        cue = arithmetic_cues(tex)
        self.assertIn("4.7×10^2", cue)
        self.assertIn("5.93", cue)
        self.assertIn("量级", cue)
        self.assertEqual(repair_scientific_chains(tex)[0], tex)
        for before, after in (("5.0", "4.7"), ("气体在", "实测气体在"),
                              (r"m\,s^{-1}", r"ms^{-1}"), ("1.60", "1.50"),
                              ("8.31", "8.31+1"), ("28", "0")):
            self.assertFalse(arithmetic_cues(ESTIMATE.replace(before, after, 1)))
        for before, after in (("s^{-1}", "m^{-1}"), ("相比", "相加"), ("数量级", "单位"),
                              ("五个", "六个"), ("五个", "6个"), ("约五个", "超过五个")):
            self.assertFalse(arithmetic_cues(RATIO.replace(before, after, 1)))

    def test_parenthesized_density_and_explicit_mass(self):
        for suffix in ("", COMPARISON):
            body = EXPLICIT + suffix
            after, events = repair_scientific_chains(body)
            self.assertTrue(after.startswith(EXPLICIT.replace("2.14", "2.09").replace("7.95", "8.13")))
            self.assertTrue(after.endswith(suffix))
            self.assertEqual(after.count("原列"), 1)
            self.assertEqual(len([e for e in events if e["status"] == "fixed"]), 3)
            self.assertEqual(repair_scientific_chains(after)[0], after)
            self.assertIn("8.13", arithmetic_cues(body))
            self.assertFalse(arithmetic_cues(after))

    def test_wall_speed_rounding_is_labelled_not_an_independent_measurement(self):
        data = r"""容器线度 \(l=4\,\mathrm{cm}=0.04\,\mathrm{m}\)。
\[
\overline{\lambda}_{\mathrm{eff}}\sim l=4\,\mathrm{cm}.
\]
主要与器壁碰撞，平均速率约为
\[
\overline{v}=1.60\sqrt{\frac{RT}{\mu}}\approx5.0\times10^{2}\,\mathrm{m\,s^{-1}},
\]
故碰撞频率
\[
\overline{Z}=\frac{\overline{v}}{l}\approx1.2\times10^{4}\,\mathrm{s^{-1}},
\]"""
        fixed = repair_scientific_chains(data)[0]
        self.assertIn(r"4.8\times",fixed)
        self.assertIn("一位有效数字",fixed)
        self.assertEqual(repair_scientific_chains(fixed)[0],fixed)
        for old,new in (("0.04","0.03"), ("1.2","2.7"), ("器壁","分子"),
                        ("4\\,","3\\,"), ("故","实测"), ("{l}", "{L}")):
            other = data.replace(old,new)
            self.assertEqual(repair_scientific_chains(other)[0], other)

    def test_speed_split_across_display_equations(self):
        text = (INPUTS + APPROX).replace("平均速率为}", "}\n先求平均速率。由").replace(
            "\n="+r"\sqrt{\frac{8\times", "\n\\]\n代入数据：\n\\[\n"+r"\overline v=\sqrt{\frac{8\times")
        fixed = repair_scientific_chains(text)[0]
        self.assertIn("8.13",fixed)
        self.assertEqual(repair_scientific_chains(fixed)[0], fixed)
        for other in (text.replace("代入数据", "另一例"),text.replace(r"\overline v", r"\overline w",1)):
            self.assertEqual(repair_scientific_chains(other)[0],other)

    def test_equivalent_mass_unit(self):
        data = EXPLICIT.replace(r"kg\,mol^{-1}", "kg/mol")
        self.assertIn("8.13", repair_scientific_chains(data)[0])
        for unit in ("kg/mL","g/mol", "kg/mol/K"):
            self.assert_pending(data.replace("kg/mol",unit))

    def test_different_input_or_ambiguous_external_comparison_does_not_authorize_edits(self):
        for old, new in (("M=2", "M=3"), ("M=2", "X=2"), (r"kg\,mol",r"g\,mol"),
                         (r"m\,s^{-1}",r"ms^{-1}"), ("平均热运动速率", "实验测得平均热运动速率"),
                         ("气体的摩尔质量", "另一组气体的摩尔质量")):
            with self.subTest(new=new):
                self.assert_pending(EXPLICIT.replace(old,new))
        for old, new in (("参考状态", "其他状态"), ("相比", "相减"),
                         ("碰撞频率降低", "交换频率降低"), ("s^{-1}", "s^{-2}")):
            with self.subTest(new=new):
                self.assert_pending(EXPLICIT + COMPARISON.replace(old,new))
        self.assert_pending(EXPLICIT + COMPARISON + COMPARISON)
        self.assert_pending(EXPLICIT + "\n" + r"校核 \(7.95\times10^{9}\)。")
        self.assert_pending(r"\[(2.14\times10^{-7})=2.09\times10^{-7}\]")

    def test_local_approximate_chain_retains_original_values_exactly_once(self):
        for newline in ("\n", "\r\n"):
            body = (INPUTS + APPROX).replace("\n", newline)
            after, events = repair_scientific_chains(body)
            self.assertTrue(after.startswith(body.replace("2.14", "2.09").replace("7.95", "8.13")))
            self.assertEqual([e["before"] for e in events if e["status"] == "fixed"], ["2.14", "2.14", "7.95"])
            self.assertIn("原列", after)
            self.assertIn("代入", after)
            self.assertEqual(after.count("2.14"), 1)
            self.assertEqual(after.count("7.95"), 1)
            self.assertEqual(repair_scientific_chains(after)[0], after)
            self.assertFalse(arithmetic_cues(after))
            self.assertEqual("\r\n" in after, newline == "\r\n")

    def test_alternative_inputs_and_symbols_use_the_local_chain(self):
        raw = ((INPUTS + APPROX).replace(r"\overline v", r"\overline u")
               .replace(r"\lambda", r"\ell").replace("d=2", "r=3").replace("d^2 n", "r^2 c")
               .replace(r"(2\times10", r"(3\times10").replace("n=", "c=")
               .replace(r"2.14\times10^{-7}", r"9.50\times10^{-8}")
               .replace(r"7.95\times10^{9}", r"1.79\times10^{10}"))
        after, _ = repair_scientific_chains(raw)
        self.assertTrue(after.startswith(raw.replace("9.50", "9.30").replace("1.79", "1.83")))
        self.assertEqual(after.count("原列"), 1)

    def test_approximate_edit_requires_the_same_verified_inputs_and_scope(self):
        raw = INPUTS + APPROX
        self.assert_pending(APPROX)
        for a,b in (("2.69", "2.68"), ("1.70", "1.71"), ("8.31", "9.31"),
                    ("d=2", "d=3"), ("d=2", "b=2"), ("n=", "z="), ("m/s", "km/s"),
                    (r"\overline v=", r"\bar w="), ("平均碰撞次数", "课件示例"),
                    ("平均速率", "教师原文"), ("于是", "实测结果"),
                    ("平均速率", "老师给出的结果"), ("平均碰撞次数", "别组平均碰撞次数"),
                    ("平均碰撞次数", "另一组平均碰撞次数"),
                    ("数密度为", "间隔一段推导。\n数密度为"),
                    (r"\sqrt2\,\pi d", r"\sqrt3\,\pi d"),
                    (r"\overline v=", r"\overline Z="),
                    ("于是", "于是\n" + r"\section{另一题}"),
                    (r"\approx7.95", r"\sim7.95")):
            with self.subTest(label=b):
                self.assert_pending(raw.replace(a,b,1))
        self.assert_pending(raw + "\n另一物体长 0.214 微米。")
        self.assert_pending(raw + "\n" + r"校核 \(7.95\times10^{9}\)。")

    def assert_pending(self, tex):
        after, events = repair_scientific_chains(tex)
        self.assertEqual(after, tex)
        self.assertTrue(events)
        self.assertTrue(all(e["status"] == "pending" and e["reason"] for e in events))

    def test_explicit_substitution_and_rounded_quotient(self):
        tex = CHAIN.replace("\n", "\r\n")
        with localcontext() as ctx:
            ctx.prec = 3
            changed, events = repair_scientific_chains(tex)
        expected = tex.replace("2.14", "2.09").replace("7.95", "8.13")
        self.assertEqual(changed, expected)
        self.assertEqual([(e["line"], e["status"]) for e in events],
                         [(4, "fixed"), (9, "fixed"), (10, "fixed")])
        self.assertEqual(repair_scientific_chains(changed), (expected, []))

    def test_equivalent_spacing_braces_and_separators(self):
        tex = (CHAIN.replace(r"\sqrt2", r"\sqrt{2}").replace("^2", "^{2}")
               .replace(r"\overline\lambda", r"\overline{\lambda}")
               .replace(r"\times", r" \cdot ").replace(r"\frac", r"\dfrac"))
        self.assertEqual(repair_scientific_chains(tex)[0],
                         tex.replace("2.14", "2.09").replace("7.95", "8.13"))

    def test_generic_chain_and_significant_trailing_zero(self):
        tex = FIRST + "\n" + SECOND
        expected = tex.replace("2.14", "2.10").replace("7.95", "8.10")
        self.assertEqual(repair_scientific_chains(tex)[0], expected)

    def test_standalone_only_replaces_result_not_input(self):
        tex = r"\[\frac{8.40\times10^5}{4}=2.14\times10^5\]"
        self.assertEqual(repair_scientific_chains(tex)[0], tex.replace("2.14", "2.10"))
        product = r"\[1.50\times10^{4}\times 2=3.10\times10^{4}\]"
        self.assertEqual(repair_scientific_chains(product)[0], product.replace("3.10", "3.00"))

    def test_symbolic_only_and_approximate_results_never_infer_inputs(self):
        self.assert_pending("\n".join(line for line in CHAIN.splitlines() if not line.startswith(r"=\frac")))
        self.assert_pending(PATH.replace("=2.14", r"\approx 2.14"))
        self.assert_pending(PATH.replace("=2.14", r"\sim 2.14"))

    def test_no_inline_comment_or_measurement_rewrite(self):
        for tex in (r"已知 \(x=2.14\times10^5\)", "% " + FIRST, "已知 " + FIRST,
                    r"\[x=2.14\times10^{5}\,\mathrm{m}.\]"):
            self.assertEqual(repair_scientific_chains(tex)[0], tex)
        for title in ("实测数据", "约为", "单位换算", "错误示范", "已知", r"\tsmarkcopy{0:05}{取值为}"):
            with self.subTest(title=title):
                self.assert_pending(title + "\n" + CHAIN)
        for env in ("example", "problem", "verbatim", "lstlisting"):
            self.assert_pending("\\begin{" + env + "}\n" + CHAIN + "\n\\end{" + env + "}")

    def test_incompatible_units_and_scale_change(self):
        self.assert_pending(CHAIN.replace(r"\mathrm m", r"\mathrm{cm}"))
        self.assert_pending(CHAIN.replace(r"\mathrm{s^{-1}}", r"\mathrm{kHz}"))
        self.assert_pending(FIRST.replace("2.14", "3.14"))
        self.assert_pending(FIRST.replace("8.40", "0.840"))

    def test_no_partial_chain_when_link_is_uncertain(self):
        for other in (SECOND.replace("{x}", "{b}"), SECOND.replace("2.14", "2.13"),
                      SECOND.replace("2.14", "2.140"), SECOND.replace("7.95", "7.81"),
                      SECOND.replace("{a}", "{x}"), SECOND.replace("=7.95", r"\approx7.95"),
                      SECOND.replace(r"\frac{a}{x}=", ""), SECOND + "\n" + SECOND):
            with self.subTest(other=other):
                self.assert_pending(FIRST + "\n" + other)
        self.assert_pending(CHAIN + "\n" + r"原始数据 \(2.14\times10^{-7}\)")
        self.assert_pending(CHAIN + "\n" + r"原始数据 \(7.95\times10^{9}\)")
        self.assert_pending(CHAIN.replace("平均碰撞次数", "另一次测量"))
        self.assert_pending(CHAIN.replace("平均碰撞次数", "另一个例题"))

    def test_refuse_when_intermediate_rounding_changes_final_answer(self):
        # 8.416/4 = 2.104，保留 2.10 后，1.70/2.104 和 1.70/2.10 的末位不一致。
        self.assert_pending(FIRST.replace("8.40", "8.416") + "\n" + SECOND)

    def test_approximate_chain_gets_one_conditional_witness_without_editing(self):
        tex = (CHAIN.replace("=2.14", r"\approx2.14").replace("=7.95", r"\approx7.95")
               .replace(r"=\frac{1.70", r"\approx\frac{1.70")
               .replace(r"\,\mathrm m", r"\ \mathrm{m}"))
        tex += "\n" + r"可见约为 \(0.214\ \mu\mathrm{m}\)。"
        after, events = repair_scientific_chains(tex)
        self.assertEqual(after, tex)
        hints = [e["hint"] for e in events if e.get("hint")]
        self.assertEqual(len(hints), 1)
        for text in ("L3", "L4", "L9", "L12", "2.09×10^-7", "8.13×10^9", "0.209 μm", "若同量"):
            self.assertIn(text, hints[0])
        correct = tex.replace("2.14", "2.09").replace("7.95", "8.13").replace("0.214", "0.209")
        self.assertFalse(any(e.get("hint") for e in repair_scientific_chains(correct)[1]))

    def test_chapter_cues_keep_teacher_values_and_show_direct_substitution(self):
        for source in (CHAIN, CHAIN.replace("=2.14", r"\approx2.14")):
            body = "平均自由程\n" + source + "\n可见约为 0.214 微米。"
            cue = arithmetic_cues(body)
            for phrase in ("L4", "L5", "L10", "L13", "教师", "课件", "注明", "按题设代入",
                           "2.09×10^-7", "8.13×10^9", "0.209 μm"):
                self.assertIn(phrase, cue)
            self.assertNotIn("tsmarkcopy", cue)
            self.assertEqual(cue, arithmetic_cues(body))
        self.assertEqual(arithmetic_cues(""), "")
        self.assertEqual(arithmetic_cues("实测结果\n" + CHAIN), "")
        self.assertEqual(arithmetic_cues(CHAIN.replace("2.14", "2.09").replace("7.95", "8.13")), "")

    def test_equivalent_length_blocks_partial_updates_even_for_strict_equalities(self):
        for measured in (r"0.214\ \mu\mathrm{m}", "0.214 μm", "0.214微米",
                         r"214\,\mathrm{nm}", "0.000214 毫米"):
            with self.subTest(measured=measured):
                self.assert_pending(CHAIN + "\n另一物体实测 " + measured)

    def test_no_inferred_link_on_mismatched_symbol_or_measurement(self):
        source = FIRST.replace("=2.14", r"\approx2.14")
        tex = source + "\n" + SECOND.replace("{x}", "{b}")
        self.assert_pending(tex)
        self.assertFalse(any("商应" in e.get("hint", "") for e in repair_scientific_chains(tex)[1]))
        for other in ("实测数据\n" + source, source.replace("8.40", "8.54")):
            self.assertFalse(any(e.get("hint") for e in repair_scientific_chains(other)[1]))

    def test_no_executable_or_ambiguous_math(self):
        for term in ("8.4+0", "8.4/2", r"8.4\pm0", "8.4 0", "-8.4", r"\input{abc}",
                     r"\sqrt{-2}", r"\sqrt2 2", r"8.40\cdot", r"\frac{8.4}{1}",
                     r"8.4\mathrm{m}", "0", "8.4^999", "8.4**1", "123456789012"):
            with self.subTest(term=term):
                self.assert_pending(FIRST.replace("8.40", term))
        self.assert_pending(FIRST.replace("{4}", "{0}"))
        self.assert_pending(FIRST.replace("8.40", "8.38"))  # 2.095，末位舍入规则不明。

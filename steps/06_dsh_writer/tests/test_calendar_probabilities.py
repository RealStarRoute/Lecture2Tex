"""日历概率只在事件、样本空间和错误等式都可确定时校正。"""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import reconcile_calendar_probabilities as reconcile


EXAMPLE = r"""\begin{enumerate}
\item 小陈的生日处于下半年；
\item 小陈的生日是某个月的 14 日。
\end{enumerate}
按非闰年 365 天等可能计算，概率分别为
\[
P_a=1,\qquad P_b=\frac{184}{365},\qquad P_c=\frac{12}{365}.
\]
b 与 c 同时成立的概率为
\[
P_b P_c=\frac{184}{365}\cdot\frac{12}{365}.
\]
这里 \(P_bP_c\) 是课堂给出的近似乘积；严格地说，下半年有 184 天，其中每月 14 日共 6 天，交集概率为 \(6/365\)，而边缘概率之积为 \(6/365\) 并不相等，实际 \(P_bP_c=(1/2)(12/365)=6/365\)，与直接计数一致。"""


SPLIT_NOTE = r"""\begin{enumerate}
\item 小林的生日是全年某一天；
\item 小林的生日落在下半年；
\item 小林的生日是某月的 13 日。
\end{enumerate}
\tsmarkcopy{09:40}{按非闰年、各天等可能计算，三者概率分别为}
\[
P_a=1,\qquad P_b=\frac{1}{2},\qquad P_c=\frac{12}{365}.
\]
\tsmarkcopy{09:41}{若同时知道 b 和 c，则两表述同时正确的概率为}
\[
P_bP_c=\frac{1}{2}\cdot\frac{12}{365}=\frac{6}{365}.
\]
\tsmarkcopy{09:42}{这里乘积给出近似值；严格地说，应直接数出下半年中某月 13 日的天数。}\tsmarkcopy{09:43}{下半年有 6 个月，每月各有一个 13 日，故交集恰有 6 天，概率为 \(6/365\)，与乘积一致。}"""


class CalendarTest(unittest.TestCase):
    def test_daily_count_before_and_after_timestamps(self):
        import re
        plain = re.sub(r"\\tsmarkcopy\{[\d:]+\}\{([^{}]*)\}", r"\1", SPLIT_NOTE)
        for source in (plain, SPLIT_NOTE):
            result = reconcile(source)
            changed = [i for i,(a,b) in enumerate(zip(source.splitlines(),result.splitlines())) if a != b]
            self.assertEqual(changed, [7,11,13])
            self.assertEqual(source.count("\n"), result.count("\n"))
            self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}", source),
                             re.findall(r"\\tsmarkcopy\{[\d:]+\}", result))
            self.assertIn(r"P_b=\frac{184}{365}", result)
            self.assertIn(r"P(b\cap c)=\frac{6}{365}\ne P_bP_c", result)
            self.assertIn(r"与边缘概率之积 \(184\times12/365^2\) 不相等。", result)
            self.assertIn("每月各有一个 13 日", result)
            self.assertEqual(reconcile(result), result)

    def test_fraction_notations_and_probabilities_are_consistent(self):
        for fmt,half,monthly,both,multiply in (
                ("P_{}", r"\frac12", r"\dfrac{12}{365}", r"\tfrac{6}{365}", r"\times"),
                ("P_{{{}}}", r"\tfrac1{2}", "12/365", r"\frac6{365}", r"\cdot"),
                ("p({})", "1 / 2", r"\tfrac{12}{365}", "6 / 365", "×"),
                ("P({})", r"\dfrac {1} 2", "12/365", "6/365", "·")):
            with self.subTest(fmt=fmt):
                source = SPLIT_NOTE.replace("非闰年、", "平年365天，").replace(r"\qquad",r"\quad")
                for letter in "abc":
                    source = source.replace("P_"+letter,fmt.format(letter))
                pb,pc = fmt.format("b"),fmt.format("c")
                source = source.replace(pb+pc, pb + r"\," + multiply + " " + pc)
                source = source.replace(r"\frac{1}{2}\cdot\frac{12}{365}",
                                        r"\left("+half+r"\right)"+multiply+"("+monthly+")")
                source = source.replace(r"\frac{1}{2}",half).replace(r"\frac{12}{365}",monthly)
                source = source.replace(r"\frac{6}{365}",both).replace(r"\(6/365\)",r"\("+both+r"\)")
                result = reconcile(source)
                self.assertIn(pb + r"=\frac{184}{365}", result)
                self.assertIn(pb[0]+r"(b\cap c)=\frac{6}{365}\ne "+pb+pc, result)
                self.assertEqual(reconcile(result), result)
        upper = SPLIT_NOTE.replace("b 和 c", "B 和 C")
        for name in "abc":
            upper = upper.replace("P_"+name,"P_"+name.upper())
        self.assertIn(r"P(B\cap C)=\frac{6}{365}\ne P_BP_C", reconcile(upper))

    def test_ambiguous_sample_space_and_inconsistent_equations_keep_all_lines(self):
        for old,new in (
            ("小林的生日是某月", "小何的生日是某月"), ("13 日", "30 日"),
            ("各天等可能", "各月份等可能"), ("各天等可能", "各天不等概率"),
            ("非闰年、各天等可能", "非闰年"), ("各天等可能", "各天等可能但按月抽样"),
            ("各天等可能", "各天等可能但另给权重"), ("非闰年", "闰年"),
            ("若同时知道 b 和 c", "只考虑条件概率"), ("同时正确的概率为", "同时正确的概率约为"),
            ("每月各有一个 13 日", "每月各有一个 17 日"), ("恰有 6 天", "恰有 5 天"),
            ("与乘积一致。", "与乘积一致。补充题意。"), ("与乘积一致", "假设与乘积一致"),
            (r"P_bP_c=",r"P_bP_d="), (r"P_bP_c=",r"P_BP_C="), ("P_c=", "p_c="),
            (r"\frac{12}{365}",r"\frac12365"), (r"\cdot", "+"),
            (r"\frac{6}{365}",r"\frac{7}{365}"), (r"\frac{1}{2}",r"\frac{3}{5}"),
            ("近似值；严格地说", "近似值；若按月份等可能"),
        ):
            with self.subTest(replacement=new):
                source = SPLIT_NOTE.replace(old,new)
                self.assertNotEqual(source, SPLIT_NOTE)
                self.assertEqual(reconcile(source),source)

    def test_contradictory_approximation_needs_explicit_conditional(self):
        text = EXAMPLE.replace("按非闰年 365 天等可能计算","按非闰年 365 天计算").replace(
            r"\frac{184}{365}", r"\frac12").replace("同时成立","同时正确")
        text = text.split("这里")[0].replace(r"\cdot\frac{12}{365}.",r"\cdot\frac{12}{365}=\frac{6}{365}.") + (
            r"这里将乘积作为课堂近似；严格地说，两个事件不独立，下半年中每月 14 日共有 6 天，"
            r"交集概率直接计数为 \(6/365\)，与乘积恰好一致。")
        fixed = reconcile(text)
        self.assertIn("若各日期等可能",fixed)
        self.assertIn(r"\ne P_bP_c",fixed)
        self.assertEqual(reconcile(fixed),fixed)
        for t in (text.replace("14 日","31 日"),"按月抽样。\n"+text,text.replace("不独立","独立")):
            self.assertEqual(reconcile(t),t)

    def test_equal_days_are_not_equal_months(self):
        self.assertEqual(Fraction(184, 365)*Fraction(12, 365) - Fraction(6, 365), Fraction(18, 365**2))
        for day in (1, 14, 28):
            example = EXAMPLE.replace("14 日", f"{day} 日")
            result = reconcile(example)
            self.assertEqual(result.splitlines()[:-3], example.splitlines()[:-3])
            self.assertIn(r"P(b\cap c)=\frac{6}{365}\ne P_bP_c=\frac{184}{365}\cdot\frac{12}{365}.", result)
            self.assertIn(f"其中每月 {day} 日共 6 天", result)
            self.assertIn(r"课堂将 \(P_b\) 近似取为 \(1/2\)", result)
            self.assertNotIn("与直接计数一致", result)
            self.assertEqual(result, reconcile(result))

    def test_preserve_timestamp_and_adjacent_text(self):
        body, note = EXAMPLE.rsplit("\n", 1)
        source = body + "\n" + r"\tsmarkcopy{01:02}{" + note + "}\n另一个问题。\n"
        result = reconcile(source)
        self.assertEqual(len(result.splitlines()), len(source.splitlines()))
        self.assertIn(r"\tsmarkcopy{01:02}{课堂将", result)
        self.assertTrue(result.endswith("两者并不相等。}\n另一个问题。\n"))

    def test_other_assumptions_and_contexts_unchanged(self):
        for old, new in (
            ("非闰年", "闰年"), ("365 天等可能", "月份等可能"),
            ("按非闰年", "已知两事件独立。按非闰年"),
            ("按非闰年", "先按月抽样。按非闰年"),
            ("按非闰年", "假定下半年概率为一半。按非闰年"),
            ("按非闰年", "辨析错误。按非闰年"),
            ("14 日", "29 日"), ("每月 14 日", "每月 12 日"),
            ("小陈的生日是", "小宋的生日是"), ("下半年", "上半年"),
            ("同时成立的概率为", "同时成立的概率近似为"),
            ("同时成立的概率为", "边缘概率之积为"),
            ("实际", "如果按月计数，实际"),
            ("与直接计数一致。", "与直接计数一致。另有补充。"),
            ("与直接计数一致。", "仅供近似估算。"),
            ("按非闰年", "\\subsection{另一题}\n按非闰年"),
        ):
            with self.subTest(new=new):
                source = EXAMPLE.replace(old, new)
                self.assertEqual(reconcile(source), source)
        for env in ("exercise", "verbatim", "problem"):
            source = "\\begin{" + env + "}\n" + EXAMPLE + "\n\\end{" + env + "}"
            self.assertEqual(reconcile(source), source)

    def test_intersection_and_dependent_sentence_change_together(self):
        body = EXAMPLE.rsplit("\n", 1)[0].replace("365 天等可能", "等可能日期")
        body = body.replace(r"\frac{184}{365}", r"\frac12").replace(
            r"\cdot\frac{12}{365}.", r"\cdot\frac{12}{365}=\frac{6}{365}.")
        source = body + "\n" + r"\tsmarkcopy{12:12}{按等可能日期直接计数，下半年中每月 14 日共有 6 天，交集概率为 \(6/365\)，与乘积一致。}"
        fixed = reconcile(source)
        self.assertIn(r"P_b=\frac{184}{365}", fixed)
        self.assertIn(r"P(b\cap c)", fixed)
        self.assertTrue(fixed.endswith(r"\(184\times12/365^2\) 不相等。}"))
        self.assertEqual(reconcile(fixed), fixed)
        for other in (source.replace("每月 14", "每月 13"), source.replace("日期", "月份"),
                      source.replace("与乘积一致", "假设与乘积一致")):
            self.assertEqual(reconcile(other), other)

    def test_exact_product_alone_is_not_wrong(self):
        formula, _ = EXAMPLE.rsplit("\n", 1)
        self.assertEqual(reconcile(formula + "\n"), formula + "\n")
        explanation = r"直接计数得到 \(6/365\)，与边缘概率之积不相等。"
        self.assertEqual(reconcile(formula + "\n" + explanation), formula + "\n" + explanation)


if __name__ == "__main__":
    unittest.main()

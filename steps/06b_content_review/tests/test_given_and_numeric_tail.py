"""只允许已复算的相邻数值修正送双验，给定值不得跨题。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import review_policy as policy


def scan(text):
    with patch.object(Path, "read_text", return_value=text):
        return cr.scan_notes(Path("notes.tex"))


def vote(proof):
    return Mock(return_value=json.dumps(dict(proof=proof,decision="fixed")))


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class NumericResultTests(unittest.TestCase):
    old = r"""\[
Q\approx 3.2\times 10^2+\frac{1.8\times 10^2}{0.5}
\approx 6.8\times 10^3\text{ J}.
\]"""
    new = old.replace(r"6.8\times 10^3", "3.2\\times 10^2+3.6\\times 10^2\n\\approx 6.8\\times 10^2")
    issue = dict(tex_line=2, quote=old.splitlines()[1][1:], category="formula_error",
                 check_type="algebraic_derivation", conclusion="L3 应为6.8×10^2 J，误写为6.8×10^3 J。",
                 defense=dict(proof="L3 按代入式重算，指数错误。",decision="error"))
    proof = "L4 按代入重算 320+360=680，指数为二。"

    def check(self, after, *, pure=False, proof=None, **extra):
        judge = vote(self.proof)
        judge.second_judge = vote(proof or self.proof)
        result = policy.acceptance(dict(self.issue, **extra), scan(after),1,len(after.splitlines()),
                                   judge,previous_body=self.old)
        if pure:
            judge.assert_not_called()
        return result

    def test_requires_both_votes_to_recompute_actual_changed_line(self):
        self.assertTrue(self.check(self.new)["accepted"])
        self.assertFalse(self.check(self.new, proof="L3 320+360=680，所以正确。")["accepted"])
        self.assertFalse(self.check(self.new, proof="L4 原来的错误已全部修正。")["accepted"])

    def test_stale_incorrect_ambiguous_or_other_display_stays_rejected(self):
        for bad in (self.old, self.new.replace("6.8", "6.4"), self.new.replace("3.6", "3.5"),
                    self.new.replace(" J", " W"), self.new.replace(r"Q\approx", r"Y\approx"),
                    self.new.replace("0.5", "0.4"), self.new.replace("3.6", "3.6z"),
                    self.new.replace("\n", "\n\\]\n\\[\n", 2),
                    self.old+"\n"+self.new):
            with self.subTest(bad=bad):
                self.assertFalse(self.check(bad,pure=True)["accepted"])
        for extra in (dict(conclusion="L3 结果算错"), dict(defense=dict(decision="unknown")),
                      dict(arbitration=dict(decision="error",proof="L2 实际是另一种错。"))):
            self.assertFalse(self.check(self.new,pure=True,**extra)["accepted"])
        with patch.dict(os.environ,L2T_GPU_ECONOMY="0"):
            self.assertFalse(self.check(self.new,pure=True)["accepted"])


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class GivenNumberTests(unittest.TestCase):
    def test_external_example_requires_a_link_or_a_shared_symbol(self):
        given = r"设随机变量 \(\xi\) 的可能值为 \(\xi_1,\ldots,\xi_n\)。"
        def context(body, gap=90, heading=True, legacy=False, premise=given):
            data = [r"\begin{document}",r"\section{离散变量}",premise]+[""]*gap
            data += [r"\section{热力学}" if heading else "",body]
            s = scan("\n".join(data))
            rows = [dict(line=len(data), text=body)] if not legacy else None
            return policy.context(s,len(data),rows=rows)
        self.assertNotIn(given,context("讨论气体温度。"))
        for opts in (dict(heading=False),dict(gap=10),dict(legacy=True)):
            self.assertIn(given,context("讨论气体温度。",**opts))
        for line in ("沿用前述结果。", r"改以 \(\xi_i\) 表示该态能量。","对随机变量作变换。"):
            self.assertIn(given,context(line))
        self.assertIn(given,context("讨论气体温度。",premise="下文均约定"+given))

    given = r"\tsmarkcopy{01:23}{已给出时间，设为 \(t=12\text{ s}\)。}"
    result = r"D=2.5t=2.5\times 12\approx 30\text{ m}."
    data = [r"\begin{document}",r"\section{应用}",r"\subsection{问题一}",
            r"给定 \(t=10\text{ s}\)。",r"\subsection{问题二}",given]+[""]*24+[r"\[",result,r"\]"]
    problem = dict(tex_line=len(data)-1, category="missing_condition", quote=result, verified_votes=1,
                   provenance="focus_review", agreement="focus", independent_votes=1, check_type="definition_violation",
                   verification="L32 代入 2.5×12=30 m", reason="缺 t=12 条件", check="t=12 s，代入得 30 m",
                   conclusion="使用 t=12 但前文未给时间数值。")

    def test_same_question_supplies_unit_and_exact_multiplication(self):
        s = scan("\n".join(self.data))
        self.assertIn("L6",policy.contextual_rebuttal(self.problem,s))
        self.assertIn(self.given,policy.context(s,self.problem["tex_line"]))
        model = vote("L5 已有 t=12，计算得到 2.5×12=30。")
        model.return_value = json.dumps(dict(decision="unknown",proof="L6 的条件目前尚无法识别。"))
        policy.challenge(dict(self.problem),{},model,scan=s)
        self.assertIn(self.given,json.loads(model.call_args.args[0][1]["content"])["同题已给量（只读）"])

    def test_cross_problem_redefinitions_and_other_defects_not_withdrawn(self):
        s = scan("\n".join(self.data))
        for text in (r"\subsection{另一题}", r"\item 新题", r"\begin{example}",
                     r"令 \(t=7\text{ s}\)。", "改用另一套计时方式。"):
            lines = list(self.data)
            lines[8] = text
            self.assertFalse(policy.contextual_rebuttal(self.problem,scan("\n".join(lines))))
        for extra in (dict(verified_votes=2), dict(independent_votes=2), dict(category="formula_error"),
                      dict(reason="缺 t=12 且量纲错误"), dict(reason="缺 t=12 且缺速度取值"),
                      dict(check="t=12 min，代入得 30 m"),
                      dict(verification="求得 2.5×12=300 m")):
            self.assertFalse(policy.contextual_rebuttal(dict(self.problem, **extra),s))
        for src in (self.given.replace("12", "13"),self.given.replace("设为", "若设为"),
                    self.given.replace(" s", " min")):
            self.assertFalse(policy.contextual_rebuttal(self.problem,
                             scan("\n".join(self.data).replace(self.given, src))))

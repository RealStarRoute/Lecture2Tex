import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


class OccupationCountTests(unittest.TestCase):
    def test_exact_count_only(self):
        for n,e,actual in [(6,8,3),(2,3,2),(3,2,2)]:
            quote = rf"占据方式共有 \({actual}\) 种"
            line = f"费米子每个能级最多占据两个粒子，总能量为{e}E与{n}个粒子，"+quote
            item = dict(quote=quote,check=f"sum(n_i)={n}, sum(i*n_i)={e}, n_i<=2 的所有解共 9 组")
            check = policy._occupation_count_rebuttal
            self.assertTrue(check(item,line))
            self.assertFalse(check(item,line+"，能级间距不等"))
            self.assertFalse(check(dict(item,check=item["check"].replace("<=2","<=1")),line))
            wrong = r"占据方式共有 \(9\) 种"
            self.assertFalse(check(dict(item,quote=wrong,check=item["check"].replace("9 组","8 组")),line.replace(quote,wrong)))


def report(issues):
    return dict(confirmed_errors=issues, pending=[], notes={"sha256": "old"},
                coverage={"review": {"status": "ok"}})


def scan(*rows):
    return dict(lines=list(rows), body_start=1, section_at=lambda n: {"line": 1, "title": "群"})


class PolicyTest(unittest.TestCase):
    def test_single_focus_vote_cannot_both_exonerate_and_convict(self):
        x = dict(category="formula_error", reason="不等号方向错误", check="代入 a=-12, b=-10, -12<-10",
                 agreement="focus", provenance="focus_review", independent_votes=1,
                 conclusion="首审理解有误，原文公式在代数定义下正确，无需修正。")
        self.assertEqual(policy.grade(x), "E")
        for extra in (dict(independent_votes=2), dict(agreement="strict"),
                      dict(conclusion="原式正确，无需修改，但推导中间的约分不成立。"),
                      dict(conclusion="改后的式子正确，无需修改。")):
            self.assertEqual(policy.grade(dict(x, **extra)), "A")

    def test_classroom_shortcuts_do_not_become_high_priority_repairs(self):
        for reason, check in (("跳过两个中间步骤", "取 x=1 代入即可得到该式"),
                              ("未再次说明前提", "前文取 n=2，此处沿用"),
                              ("推导过快", "将前式展开得 a=b+c"),
                              ("缺少证明", "代入定义即可")):
            item = dict(reason=reason, check=check, confidence="high")
            self.assertEqual(policy.challenge(item, {}, lambda *_: self.fail("不应仲裁普通跳步")), "C")
        for reason, check in (("省略中间步骤，结论错误", "代入 x=0 得 1=0"),
                              ("未给出条件", "反例为 x=-1，此时结论不成立"),
                              ("没有说明分母为零", "取 x=1 后无法定义该式")):
            self.assertIn(policy.grade(dict(reason=reason, check=check)), ("A", "B"))

    def test_omissions_keep_concrete_counterexamples_for_defense(self):
        for reason, check, verification in (
                ("未明确 x 非负的前提", "取 x=-2，左端=2，右端=-2", "2≠-2"),
                ("未给出 a 非零条件", "取 a=0 得 0/0，原式无定义", ""),
                ("未说明 x>1", "代入 x=1/2 得 1/4<1/2", "")):
            item = dict(reason=reason, check=check, verification=verification, check_type="counterexample")
            self.assertIn(policy.grade(item), ("A", "B"))
        for check in ("无反例，代入即得，推导无矛盾", "未找到有效反例，取 x=1 即得", "展开得等式，并无矛盾"):
            self.assertEqual(policy.grade(dict(reason="略去展开过程", check=check)), "C")

    def test_order_domain(self):
        def detect(text):
            return list(policy.rule_findings({"lines": [{"text": text, "line": 225}]}))
        raw = r"o(\alpha)=\min\{i\in\mathbb Z_{\geq 0}\mid\alpha^i=1\}"
        self.assertEqual(detect(raw)[0]["severity"], "A")
        self.assertFalse(detect(raw.replace(r"\geq", ">")))
        self.assertFalse(detect("错误写法：" + raw))
        self.assertFalse(detect(raw.replace(r"\alpha^i", r"\beta^i")))

    def test_finite_field_and_general_group(self):
        row = r"若 $\alpha,\beta\in F^*$，$\gcd(o(\alpha),o(\beta))=1$，则 $o(\alpha\beta)=o(\alpha)o(\beta)$"
        issue = dict(tex_line=2, reason="缺少交换性")
        self.assertTrue(policy.contextual_rebuttal(issue, scan("设 F 为有限域", row)))
        self.assertFalse(policy.contextual_rebuttal(issue, scan("设 F 为有限群", row)))
        issue["reason"] = "前面出现无衔接的公式"
        self.assertFalse(policy.contextual_rebuttal(issue, scan("设 F 为有限域", row)))

    def test_maximality_requires_selection(self):
        item = dict(tex_line=2, reason="未证明最大")
        row = r"o(\beta)=\max\{o(d_i)\}"
        self.assertFalse(policy.contextual_rebuttal(item, scan(r"与 \beta 阶最大矛盾", row)))
        self.assertTrue(policy.contextual_rebuttal(item, scan(r"取阶最大的元素 \beta", row)))

    def test_multiline_calculation_targets_formula(self):
        def rows(*parts):
            return [{"text": s, "line": i} for i,s in enumerate(parts, 40)]
        def findings(*parts):
            return list(policy.rule_findings({"lines": rows(*parts)}))
        for expr in [r"(x^3)'=2x^2", r"\int(x)dx=\dfrac{1}{3}x^2+C"]:
            hits = findings(r"\[",expr,r"\]")
            self.assertEqual(len(hits),1)
            self.assertEqual((hits[0]["tex_line"],hits[0]["tex_line_end"]),(41,41))
            self.assertEqual(hits[0]["quote"],expr)
            self.assertEqual(hits[0]["severity"],"A")
            self.assertFalse(findings("以下是错误写法",r"\[",expr,r"\]"))
            self.assertFalse(findings(r"\[",expr))
        m = [r"\[",r"\begin{pmatrix}1&2\end{pmatrix}",
             r"\begin{pmatrix}3\\4\end{pmatrix}",r"=\begin{pmatrix}12\end{pmatrix}",r"\]"]
        hit, = findings(*m)
        self.assertEqual((hit["tex_line"],hit["tex_line_end"]),(41,43))
        self.assertFalse(findings(*[s.replace("12","11") for s in m]))
        self.assertFalse(findings(r"\[",r"\int(x)dx=\tfrac{1}{2}x^2+C",r"\]"))
        self.assertFalse(findings(r"\[",r"(x)'=2\frac{1}{2}",r"\]"))
        self.assertFalse(findings(r"\[",r"(x)'=1 2",r"\]"))
        lines=rows(r"\[",r"(x^2)'=3x",r"\]")
        lines[1]["line"] += 10
        self.assertFalse(policy.display_at(lines,0))
        self.assertTrue(policy.display_at(rows(r"\[",r"\begin{cases}",r"a\\[2pt]",r"b",r"\end{cases}",r"\]"),0))

    def test_derivative_in_second_row(self):
        lines = [r"\[", r"(\sin x)'=\cos x,\qquad", r"(\cos x)'=\sin x.", r"\]"]
        block = {"lines":[dict(text=value,line=i) for i,value in enumerate(lines,1)]}
        hit, = policy.rule_findings(block)
        self.assertEqual((hit["tex_line"],hit["tex_line_end"],hit["quote"]),(3,3,lines[2]))

    def test_derivative_sign_and_factor(self):
        for expr in [r"\[(\sin x)'=\cos x,\qquad(\cos x)'=\sin x.\]",
                     r"\[(\sin(3x))'=2\cos(3x)\]",
                     r"\[(\cosh y)'=-\sinh y\]",
                     r"\[(\cot x)'=\csc^2 x\]"]:
            self.assertIn("链式法则",policy.calculation(expr))
        for expr in [r"\[(\sin x)'=\cos x,\qquad(\cos x)'=-\sin x.\]",
                     r"\[(\sin(-3x))'=-3\cos(-3x)\]",
                     r"\[(\cos(-x))'=\sin(-x)\]",
                     r"\[(\sin(2x))'=\cos(2y)\]",
                     r"\[(\cot x)'=-\csc^2 x\]",
                     r"\[(\sin x)'=\frac{2}{2}\cos x\]"]:
            self.assertFalse(policy.calculation(expr),expr)

    def test_arithmetic(self):
        for expr in [r"\[(x^3)'=2x^2\]", r"\[\int(x)dx=x^2+C\]",
                     r"\[\begin{pmatrix}1&2\end{pmatrix}\begin{pmatrix}3\\4\end{pmatrix}=\begin{pmatrix}12\end{pmatrix}\]"]:
            self.assertTrue(policy.calculation(expr), expr)
        for expr in [r"\[(x^3)'=3x^2\]", r"\[\int(x)dx=\frac{1}{2}x^2+C\]",
                     r"\[(\sin x)'=\cos x\]", r"\[(x)'=1\]"]:
            self.assertFalse(policy.calculation(expr))

    def test_style_and_omissions(self):
        for why, level in [("没有展开中间不等式", "C"), ("标点不统一", "D"), ("疑似识别有误", "E")]:
            cb = Mock()
            self.assertEqual(policy.challenge({"reason": why}, {}, cb), level)
            cb.assert_not_called()

    def test_disagreement_calls_arbiter(self):
        cb = Mock(side_effect=[json.dumps({"decision": d, "proof": "L12 已经说明全部前提且可代入验证"})
                               for d in ["defend", "valid"]])
        issue = dict(reason="条件不成立", check="反例：取 x=0，两边不等")
        self.assertEqual(policy.challenge(issue, {}, cb), "E")
        self.assertEqual(issue["state"], "withdrawn")
        self.assertEqual(cb.call_count, 2)

    def test_unknown_defense_needs_explicit_independent_recalculation(self):
        from unittest.mock import patch
        issue = dict(tex_line=1, quote="2+2=5", reason="加法结果错误", check="反例，代入 2+2=4",
                     category="formula_error", provenance="focus_review", confidence="high",
                     verification="原式两边不同", check_type="algebraic_derivation")
        with patch.dict("os.environ", {"L2T_GPU_ECONOMY": "1"}):
            for proof, level in (("L1，复算左边2+2=4，与右边5不等", "A"),
                                 ("L33，复算左边2+2=4，与右边5不等", "E"),
                                 ("L1，貌似有点问题，建议自己再看看", "E")):
                primary = Mock(return_value=json.dumps(dict(decision="unknown", proof="L1 条件可能不确定，目前无结论")))
                primary.second_judge = Mock(return_value=json.dumps(dict(decision="error", proof=proof)))
                actual = dict(issue)
                self.assertEqual(policy.challenge(actual, {}, primary, scan=scan("2+2=5")), level)
                sent = primary.second_judge.call_args[0][0][-1]["content"]
                self.assertNotIn("原式两边不同", sent)
                self.assertNotIn("加法结果错误", sent)
                primary.second_judge.reset_mock()
                self.assertEqual(policy.challenge(dict(issue, confidence="medium"), {}, primary, scan=scan("2+2=5")), "E")
                primary.second_judge.assert_not_called()

    def test_silence_does_not_resolve(self):
        issue = dict(quote="bad", tex_line=1, severity="A", category="formula")
        old, new = report([issue]), report([])
        policy.track(old, {})
        policy.carry(new, old, scan("bad"), None)
        self.assertEqual(new["status"], "errors")
        self.assertEqual(new["confirmed_errors"][0]["issue_id"], "ERR-0001")
        changed = report([])
        changed["notes"]["sha256"] = "new"
        ok = json.dumps({"decision": "fixed", "proof": "L1 取 a=b=1，改正后等式两边都为零"})
        policy.carry(changed, new, scan("fixed"), Mock(side_effect=[ok, "{}"]))
        self.assertEqual(changed["status"], "errors")
        self.assertTrue(changed["confirmed_errors"][0]["needs_relocation"])

    def test_qualified_unchanged_formula_still_needs_two_fresh_votes(self):
        from unittest.mock import patch
        good = json.dumps(dict(decision="fixed",proof="L1 已限定压强恒定，代入得到正比关系"))
        original = "平均自由程与温度成正比"
        condition = "在压强 p 恒定时，"
        issue = dict(quote=original, category="missing_condition", tex_line=1)
        with patch.dict(policy.os.environ, L2T_GPU_ECONOMY="1"):
            first = Mock(return_value=good)
            first.second_judge = Mock(return_value=good)
            runs = lambda text: policy.acceptance(issue, scan(text), 1, 1, first, previous_body=original)
            self.assertFalse(runs(original)["accepted"])
            self.assertTrue(runs(condition+original)["accepted"])
            first.second_judge.return_value = json.dumps(dict(decision="open", proof="L1 还缺其他物理前提"))
            self.assertFalse(runs(condition+original)["accepted"])
            self.assertEqual(first.second_judge.call_count,2)

    def test_first_judge_focus_goes_to_other_defender_and_preserves_arbitration(self):
        from unittest.mock import patch
        item = dict(tex_line=1,quote="2+2=4",reason="算术矛盾",check="2+2=5",
                    category="formula_error",provenance="focus_review",confidence="high",focus_reviewer="judge-1")
        primary = Mock(return_value=json.dumps(dict(decision="valid",proof="L1 独立验算，2+2=4 与原文一致")))
        primary.second_judge = Mock(return_value=json.dumps(dict(decision="defend",proof="L1 正确，因为 4-2=2 成立")))
        with patch.dict(policy.os.environ, L2T_GPU_ECONOMY="1"):
            self.assertEqual(policy.challenge(item, {}, primary,scan=scan("2+2=4")), "E")
        self.assertEqual(item["defense_reviewer"], "judge-2")
        self.assertEqual(item["arbitration"]["decision"],"valid")
        self.assertEqual(item["state"],"withdrawn")

    def test_candidate_separate(self):
        base = report([dict(quote="old", tex_line=1)])
        policy.track(base, {})
        policy.track(base, base, candidate={"sha256": "new", "findings": [dict(quote="new", tex_line=1)]})
        self.assertEqual([x["state"] for x in base["issue_history"]], ["confirmed", "candidate_rolled_back"])
        self.assertEqual(len(base["confirmed_errors"]), 1)

    def test_order_context_clue_deduplicated_without_losing_evidence(self):
        error = {"rule": "order_positive", "tex_line": 225}
        same = {"tex_line": 224, "reason": "阶应取最小正整数，若 i=0 则没有意义"}
        other = {"tex_line": 226, "reason": "乘积阶存在互素问题"}
        pending = [same, other]
        policy.link_order_evidence([error], pending)
        self.assertEqual(pending, [other])
        self.assertEqual(error["supporting_clues"], [same])

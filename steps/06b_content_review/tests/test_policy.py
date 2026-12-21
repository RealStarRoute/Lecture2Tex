import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


def report(issues):
    return dict(confirmed_errors=issues, pending=[], notes={"sha256": "old"},
                coverage={"review": {"status": "ok"}})


def scan(*rows):
    return dict(lines=list(rows), body_start=1, section_at=lambda n: {"line": 1, "title": "群"})


class PolicyTest(unittest.TestCase):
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

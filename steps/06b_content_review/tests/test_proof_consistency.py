"""离线校验同一数学对象的互斥判据，以及含多个算式的单句补丁。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import proofgrader_lite as pgl
import review_policy as policy


def scan(*rows):
    return dict(lines=list(rows), body_start=1, section_at=lambda _: dict(line=1, title="推导"))


def vote(proof, decision="fixed"):
    return json.dumps(dict(proof=proof, decision=decision), ensure_ascii=False)


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class ProofConsistencyTests(unittest.TestCase):
    def test_qualification_patch_does_not_add_an_unchecked_example(self):
        judge = Mock()
        issue = dict(category="missing_condition", quote="速率固定")
        result = policy.acceptance(issue, scan("定速运动时成立。例如任意单摆都满足。"),
                                   1, 1, judge, previous_body="速率固定。")
        self.assertFalse(result["accepted"])
        self.assertIn("例子",result["reason"])
        judge.assert_not_called()

    def test_prior_pending_moves_without_reinstating_high_confidence(self):
        rows = [dict(tex_line=n, quote=str(n), confirmed=False, confidence=c, severity=s)
                for n, (s, c) in enumerate([("C", "high"), ("D", "high"), ("E", "high"),
                                             ("E", "low")], 5)]
        target = dict(confirmed_errors=[], pending=[])
        review._carry_pending(dict(pending=rows), target, [dict(old_start=1, old_end=2, start=1, end=1)])
        self.assertEqual([x["confidence"] for x in target["pending"]], ["low","low","medium","low"])
        self.assertEqual([x["tex_line"] for x in target["pending"]], [4,5,6,7])
        self.assertEqual(rows[0]["confidence"], "high")
        self.assertTrue(all(x["confirmed"] is False for x in target["pending"]))

    def test_withdrawal_reclassifies_only_the_new_record(self):
        raw = dict(tex_line=1, quote="q", category="formula_error", reason="指控",
                   confirmed=True, confidence="high", severity="A")
        old = dict(confirmed_errors=[raw], notes=dict(sha256="same"))
        fresh = dict(confirmed_errors=[], pending=[], notes=dict(sha256="same"))
        with patch.object(policy, "contextual_rebuttal", return_value="L1 核算后原式成立"):
            policy.carry(fresh, old, scan("q"), None)
        item, = fresh["withdrawn"]
        self.assertEqual((item["confirmed"], item["confidence"], item["severity"]), (False, "medium", "E"))
        self.assertEqual(fresh["issue_history"][0]["events"][-1]["finding"], item)
        self.assertEqual((raw["confirmed"], raw["confidence"], raw["severity"]), (True, "high", "A"))

    def test_supporting_clue_cannot_inherit_the_rule_verdict(self):
        rule = dict(tex_line=3, rule="order_positive", confidence="high", confirmed=True)
        clue = dict(tex_line=2, reason="阶应取最小正整数，若 i=0 则没有意义",
                    confidence="high", confirmed=False, severity="C")
        pending = [clue]
        policy.link_order_evidence([rule], pending)
        self.assertEqual(pending, [])
        self.assertEqual((rule["confirmed"], rule["confidence"]), (True, "high"))
        support, = rule["supporting_clues"]
        self.assertEqual((support["confirmed"], support["confidence"]), (False, "low"))

    def test_both_reviewers_receive_relocation_constraints(self):
        issue = dict(tex_line=425, quote="原式", subsection="函数极限", reason="旧评语",
                     category="formula_error", evidence={"src": "ocr:4"}, needs_relocation=True)
        old = dict(notes=dict(sha256="old"), confirmed_errors=[issue])
        report = dict(notes=dict(sha256="new"), confirmed_errors=[], pending=[],
                      coverage=dict(review=dict(status="ok")))
        first = Mock(return_value=vote("L2 由极限定义代入，两端都收敛到零"))
        second = first.second_judge = Mock(return_value=vote("L2 没有原命题，无法核实", "unknown"))
        policy.carry(report, old, scan("标题", "结论为零"), first)
        self.assertTrue(report["confirmed_errors"][0]["needs_relocation"])
        for judge in (first, second):
            request = json.loads(judge.call_args.args[0][1]["content"])["原问题"]
            self.assertIn("整题缺失", request["relocation_instruction"])
            self.assertEqual(request["subsection"], issue["subsection"])
            self.assertEqual(request["evidence"], issue["evidence"])
            self.assertNotIn("tex_line", request)
            self.assertEqual("reason" in request, judge is first)

    def test_bound_lexer_preserves_scope_and_strictness(self):
        self.assertEqual(pgl.simple_bound(r"\delta M\geq p\,dx"), ("pdx", "δM", False))
        self.assertEqual(pgl.simple_bound(r"\(p\,dx < \delta M\)"), ("pdx", "δM", True))
        for text in (r"u\leq v\leq w", r"\deltax\geq y", r"u\leq v+1", r"|x|<y", "x≤x"):
            self.assertIsNone(pgl.simple_bound(text))

    def test_identical_additive_shift_is_required(self):
        for good in ("x=u+r；u<v；故x>v+r=y", "p≤q；p-r=x；因此y=q-r≤x"):
            self.assertTrue(pgl.reversed_translation(good, "x", "y"))
        for bad in ("x=u+r；u<v；故x>v-r=y", "x=r-u；u<v；故x>r-v=y",
                    "x=u+r；u>v；故x>v+r=y", "仅说两端方向错误", "x=u+r；u<v；故x<v+r=y"):
            self.assertFalse(pgl.reversed_translation(bad, "x", "y"))

    def test_verify_before_voting_and_keep_tex_in_evidence(self):
        clue = dict(tex_line=1, quote=r"z\ge a", reasons=[], checks=[], categories=[])
        system, prompt = pgl.build_focus_messages(dict(lines=[dict(line=1, text=clue["quote"])]), [clue])
        self.assertLess(system["content"].index('"verification"'), system["content"].index('"verdict"'))
        self.assertIn("同加同减", prompt["content"])
        value = json.loads(r'{"verification":"\rho\bar{x}","conclusion":"\frac12","replacement":"\rho"}')
        obj = pgl.restore_comment_tex(value)
        self.assertEqual(obj["verification"], r"\rho\bar{x}")
        self.assertEqual(obj["conclusion"], r"\frac12")
        self.assertEqual(obj["replacement"], value["replacement"])

    def test_opposing_corrections_do_not_confirm_an_inequality_reversal(self):
        issue = dict(tex_line=1, quote=r"\alpha\le b", category="formula_error",
                     reason="方向写反", check="α=y-z，y≤w，故α≥w-z=b",
                     verification="α=y-z；y≤w；故α≥w-z=b", check_type="algebraic_derivation",
                     conclusion="L1方向错误，应为α≥b", provenance="focus_review",
                     agreement="focus", verified_votes=1, independent_votes=1)
        line = r"x\le y,\qquad \alpha\le b ."

        def check(proof, text=line, **changes):
            actual = dict(issue, **changes)
            judge = Mock(return_value=vote(proof, "error"))
            result = policy.challenge(actual, {}, judge, scan=scan(text))
            judge.assert_called_once()
            self.assertNotIn("state", actual)
            return result, actual

        proof = r"L1 原不等式错误。由相同的条件独立推得，应为\(\alpha < b\)。"
        grade, item = check(proof)
        self.assertEqual(grade, "E")
        self.assertIn("冲突", item["reason"])
        self.assertEqual(item["defense"]["proof"], proof)
        self.assertEqual(check(proof.replace(r"\alpha < b", r"b > \alpha"))[0], "E")
        for extra in (dict(verified_votes=2), dict(independent_votes=2), dict(agreement="strict"),
                      dict(conclusion="另一个量应为x>y"), dict(category="missing_condition"),
                      dict(verification="α=y-z；y≤w；故α≥w+z=b"),
                      dict(text=line.replace("b .", "b+c .")), dict(text=line + line)):
            self.assertEqual(check(proof, **extra)[0], "A", extra)
        for changed in (proof.replace("L1", "L8"), proof.replace("<", ">"),
                        proof.replace("b", "b_1"), proof.replace("b", "b+c")):
            self.assertEqual(check(changed)[0], "A")

    def test_changed_sentence_needs_both_calculations_from_both_reviewers(self):
        old = r"两边的面积均为 \(a^2\)。"
        new = r"第一块面积为 \(a^2\) 乘边长；第二块面积为 \(b^2\)。"
        issue = dict(tex_line=1, quote=old, category="formula_error", check="第二块旧证据",
                     defense=dict(proof="旧投票错误地肯定了第一块"), reason="旧的解释",
                     evidence={"src": "ocr:2", "excerpt": "原图证据"})
        incomplete = "L1 第二块面积已改成 b²，按边长 b 复核为 b*b=b²。"
        valid = "L1 [1] a*a=a²，单位 m²；[2] b*b=b²，单位 m²。"

        def check(a, b, body=new):
            first = Mock(return_value=vote(a))
            second = first.second_judge = Mock(return_value=vote(b))
            result = policy.acceptance(issue, scan(body), 1, 1, first, previous_body=old)
            for judge in (first, second):
                judge.assert_called_once()
                payload = judge.call_args.args[0][1]["content"]
                self.assertIn("原图证据", payload)
                self.assertNotIn("旧投票错误地肯定了第一块", payload)
                self.assertIn("第一块面积", payload)
            self.assertIn("第二块旧证据", first.call_args.args[0][1]["content"])
            self.assertNotIn("第二块旧证据", second.call_args.args[0][1]["content"])
            self.assertNotIn("旧的解释", second.call_args.args[0][1]["content"])
            return result

        for bad in (incomplete, valid.replace("[2]", "[1]"), valid.replace("L1", "L7"),
                    valid.replace("a*a=a²", "检查无误")):
            result = check(bad, valid)
            self.assertFalse(result["accepted"])
            self.assertIn("分项", result["reason"])
            self.assertFalse(check(valid, bad)["accepted"])
        self.assertTrue(check(valid, valid, new.replace(" 乘边长", ""))["accepted"])
        self.assertTrue(check(incomplete, incomplete, r"第一块面积不变；第二块面积为 \(b^2\)。")["accepted"])

    def test_semicolon_inside_math_or_another_unchanged_sentence_is_not_a_second_target(self):
        old = r"\(p^2\)；\(q^2\)。这里为 \(x^3\)。"
        new = old.replace("x^3", r"x^2\;y^3")
        judge = Mock(return_value=vote("L1 两个幂次分别为 2 和 3，结论符合题意"))
        result = policy.acceptance(dict(quote="x^3"), scan(new), 1, 1, judge, previous_body=old)
        self.assertTrue(result["accepted"])
        self.assertEqual(judge.call_count, 2)

    def test_parallel_units_identified_without_domain_terms(self):
        sample = r"\tsmarkcopy{11:20}{甲为 \(\frac12 m v\) 乘以速度；而乙为 \(\frac12 m\)。}"
        parts = policy._parallel_calculations("原文", [sample], 18)
        self.assertEqual([n for n, _ in parts], [18,18])
        self.assertIn("乘以速度", parts[0][1])
        self.assertTrue(policy._check_parts("[1] L18 m*v*v=kg m²/s² [2] L18 m/2=0.5kg", parts))
        self.assertFalse(policy._check_parts("[1] L18 m*v*v=kg m²/s² [2] L19 m/2=0.5kg", parts))
        self.assertFalse(policy._parallel_calculations(sample, [sample], 18))


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class VerifiedDisagreements(unittest.TestCase):
    def check(self, body, quote, reason, check, proof, arb="", **fields):
        rows = body.splitlines()
        n = next(i for i, row in enumerate(rows, 1) if quote in row)
        votes = 1 if arb else 2
        item = dict(tex_line=n, quote=quote, category="formula_error", reason=reason, check=check,
                    verified_votes=votes, independent_votes=votes, confirmed=True)
        if arb:
            item.update(agreement="focus", provenance="focus_review")
        item.update(fields)
        replies = [vote(f"L{n} "+proof, "defend" if arb else "error")]
        if arb:
            replies.append(vote(f"L{n} "+arb, "error"))
        model = Mock(side_effect=replies)
        result = policy.challenge(item, {}, model, scan=scan(*rows))
        self.assertEqual(model.call_count, len(replies))
        self.assertNotIn("state", item)
        self.assertIn("defense", item)
        return result

    def test_strict_bound_requires_two_derivations_and_the_local_sign_convention(self):
        body = r"""\[
dU=\delta Q-\delta W,
\]
系统吸热时 \(\delta Q>0\)，系统对外作功时 \(\delta W>0\)。
\[
dU=T\,dS-p\,dV.
\]
第一定律 \(dU=\delta Q-\delta W\)。基本方程 \(dU=T\,dS-p\,dV\) 对初态和终态均为平衡态的无穷小过程成立。若过程不可逆，\(p\) 为对应可逆过程中的压强。
对不可逆过程，有
\[
\delta Q\le T\,dS,\qquad \delta W\le p\,dV,
\]"""
        q = r"\delta W\le p\,dV"
        claim = r"不可逆膨胀 $p_{ext}<p$，则 $\bar{d}W=p_{ext}dV<pdV$，故方向写反"
        proof = r"系统对外做功\delta W>0，外压 p_ext<p，实际功\delta W=p_ext dV<p dV，故原文错误。"
        def run(text=body, c=claim, p=proof, quote=q, **fields):
            return self.check(text, quote, "不等式方向错误", c, p, **fields)
        self.assertEqual(run(), "E")
        self.assertEqual(run(provenance="strict_consensus", agreement="strict"), "E")
        for old, new in ((r"\le T", r"\ge T"), ("dU=T", "dU=-T"), ("对外作功", "对内作功"),
                         ("应可逆", "应不可逆"), ("均为平衡态", "均不平衡"), ("无穷小", "有限"),
                         ("为对应", "不为对应"), ("系统吸热", "判断正误。系统吸热"),
                         ("对不可逆过程", r"\subsection{新题}对不可逆过程"), ("-p", "+p"),
                         ("dV,", "dV+X,"), ("-\\delta", "+\\delta")):
            self.assertEqual(run(body.replace(old,new)), "A", old)
        for extra in (dict(c=claim.replace("<pdV", ">pdV")), dict(c=claim.replace("d}W","d}A")),
                      dict(p=proof.replace("<p dV", ">p dV")), dict(p=proof+"还需考虑非体积功。"),
                      dict(p=proof+"另有反例。"), dict(independent_votes=1), dict(tex_line_end=12)):
            self.assertEqual(run(**extra), "A", extra)
        for op in ("<", r"\ge"):
            self.assertEqual(run(body.replace(q,q.replace(r"\le",op)), quote=q.replace(r"\le",op)), "A")

    def test_total_derivative_with_exchange_requires_the_constraint_and_zero_difference(self):
        body = r"""两室交换能量和粒子，分别具有能量、粒子数和熵 \((U_1,N_1,S_1)\) 与 \((U_2,N_2,S_2)\)。
平衡时总熵对可交换量的偏导数为零：
\[
\frac{\partial S}{\partial U_1}=0,
\qquad
\frac{\partial S}{\partial N_1}=0.
\]
在总能量与总粒子数守恒的约束下，粒子数交换的平衡条件为"""
        q = r"\frac{\partial S}{\partial U_1}=0"
        claim = r"总熵$S=S_1+S_2$，约束下$dS=(\partial S_1/\partial U_1-\partial S_2/\partial U_2)dU_1=0$，两项相等"
        proof = "由守恒约束 U_1+U_2=U，dU_2=-dU_1，极值条件为 dS/dU_1=∂S_1/∂U_1-∂S_2/∂U_2=0，漏减第二项。"
        def run(text=body, c=claim, p=proof, quote=q):
            return self.check(text, quote, "平衡条件错误，偏导数不为零", c, p)
        self.assertEqual(run(), "E")
        for old,new in (("总熵","子系统熵"), ("守恒", "不守恒"), ("平衡时","非平衡时"),
                        ("两室交换","两室不可交换"), ("平衡时","当且仅当平衡时"),
                        ("N_2,S_2","N_2,S_1"), ("总能量","总动量"), ("平衡时","边界平衡时"),
                        ("平衡时",r"\section{别题}平衡时")):
            self.assertEqual(run(body.replace(old,new)), "B", old)
        for old,new in (("-∂","+∂"), ("=0","=1"), ("-dU_1","dU_1"), ("∂U_2","∂U_1")):
            self.assertEqual(run(p=proof.replace(old,new)), "B", old)
        self.assertEqual(run(c=claim.replace("S_1+S_2","S_1-S_2")), "B")
        part = q.replace("S}", "S_1}")
        self.assertEqual(run(body.replace(q,part),quote=part), "B")

    def test_ratio_with_separate_exact_conversion_and_rms_notation(self):
        body = r"""当 \(m_1=m_2=m\) 时，\(m_r=m/2\)，于是 \(\overline x=\sqrt2\,\overline y\)。
\[
\overline{x^2}=2\overline{y^2}.
\]
由此得到均方根速率
\[
x_{\mathrm{rms}}=\sqrt{\overline{x^2}}=\sqrt2\,\sqrt{\overline{y^2}}
=\sqrt2\,y_{\mathrm{rms}}.
\]
课堂写出
\[
\overline x\approx\sqrt{\overline{x^2}}=\sqrt2\sqrt{\overline{y^2}}
\approx\sqrt2\,\overline y.
\]
这里两个近似号分别是用均方根速率代替平均速率、用平均速率代替均方根速率。对麦克斯韦分布，平均速率与均方根速率之比为
\[
\frac{\overline y}{y_{\mathrm{rms}}}=\sqrt{\frac{8}{3\pi}},
\]
同一比值在两端同时出现，在换算 \(\overline x\) 与 \(\overline y\) 时抵消，严格地有
\[
\overline x=\sqrt2\,\overline y .
\]"""
        q = r"\overline x\approx\sqrt{\overline{x^2}}"
        def run(text=body, **extra):
            return self.check(text, q, "均方根速率与平均速率不相等，近似错误",
                              "计算得均值与均方根之比约为0.921≠1，故原文有误",
                              "近似替代，两端比值抵消，最终结论严格成立。",
                              "两者相差约8%，非近似相等。", **extra)
        self.assertEqual(run(), "E")
        self.assertEqual(run(independent_votes=2), "A")
        for old,new in (("m/2","m/3"), ("m_1=m_2","m_1=2m_2"), ("}=2","}=3"),
                        ("=\\sqrt2\\sqrt","=\\sqrt3\\sqrt"), ("=\\sqrt2\\,y","=\\sqrt3\\,y"),
                        ("\\approx\\sqrt2", "=\\sqrt2"), ("{8}{3","{3}{8"),
                        ("同一比值","不同的比值"), ("时抵消","时不抵消"),
                        ("当 ", "要求精度1%。当 "), ("麦克斯韦", "非麦克斯韦"),
                        ("严格地有",r"严格地有\section{另题}"), ("课堂写出","要求精度1%时"),
                        (r"\overline x=\sqrt2", r"\overline x=\sqrt3")):
            self.assertEqual(run(body.replace(old,new)), "A", old)


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class PhysicsRebuttalTests(unittest.TestCase):
    pvt = r"""取系统对外作功为正。
\[dU=\delta Q-\delta W.\]
对可逆过程
\[dU=\delta Q-\delta W=T\,dS-p\,dV.\]
\[
dU=T\,dS-p\,dV.
\]
各变量为状态函数，\(pVT\) 系统的无穷小变化只要初末态均为平衡态即可。不可逆时 \(p\) 取对应可逆过程的压强。
\[
\delta Q\leq T\,dS,\qquad \delta W\leq p\,dV .
\]"""
    state = dict(category="missing_condition", quote="只要初末态均为平衡态",
                 reason="该式只有过程可逆才成立", verification="自由膨胀 dU=0，δW=0，TdS-pdV=TdS>0。")
    work = dict(category="formula_error", quote=r"\delta W\leq p\,dV",
                reason="压缩时方向应反转", verification="压缩时 δW=-2，p dV=-6，故原式错误。")

    def check(self, body, finding, **extra):
        lines = body.splitlines()
        n = next(j for j, line in enumerate(lines, 1) if finding["quote"] in line)
        item = dict(tex_line=n, verified_votes=1, independent_votes=1,
                    provenance="focus_review", agreement="focus", **finding)
        item.update(extra)
        return policy.contextual_rebuttal(item, scan(*lines))

    def test_pressure_in_equilibrium_identity_is_not_external_pressure(self):
        self.assertIn("不能推出 pdV=0", self.check(self.pvt, self.state))
        self.assertIn("δW−pdV=4>0", self.check(self.pvt, self.work))
        unsigned = "不可逆压缩：外压p_ext>p，δW=p_ext|dV|>p|dV|=p dV（dV<0）。"
        self.assertIn("有符号功", self.check(self.pvt, self.work, verification=unsigned))
        for old,new in (("=p dV","=−p dV"), ("dV<0","dV>0"), ("p_ext>p","p_ext<p")):
            self.assertFalse(self.check(self.pvt,self.work,verification=unsigned.replace(old,new)))
        self.assertFalse(self.check(self.pvt, self.state, verification="绝热膨胀时 dU=−p dV。"))
        for a, b in (("dU=0", "dU=0.1"), ("δW=0", "δW=0.5"), ("=TdS>", "=TdS-pdV>")):
            self.assertFalse(self.check(self.pvt, self.state, verification=self.state["verification"].replace(a, b)))
        reverse = self.pvt.replace(r"\delta W\leq", r"\delta W\geq")
        self.assertFalse(self.check(reverse, dict(self.work, quote=r"\delta W\geq p\,dV")))
        self.assertFalse(self.check(self.pvt, self.work, verification="δW=-7，pdV=-6，另有反例。"))
        self.assertFalse(self.check(self.pvt, self.work, verification="δW=-2，pdV=-6/10，单位不同。"))
        for item in (self.state, self.work):
            for a, b in (("对外作功为正", "对外作功为负"), ("无穷小", "有限"),
                         ("状态函数", "过程量"), ("pVT", "开放系统"), ("对应可逆过程的压强", "外压"),
                         (r"dU=\delta Q-\delta W.", r"dU=\delta Q+\delta W."),
                         (r"dU=T\,dS-p", r"dU=T\,dS+p"), ("各变量", r"\section{新节}各变量")):
                with self.subTest(item=item["quote"], a=a):
                    self.assertFalse(self.check(self.pvt.replace(a, b), item))
            for changed in (dict(verified_votes=2), dict(independent_votes=2), dict(agreement="strict"),
                            dict(rule=True), dict(tex_line_end=14), dict(reason="还需考虑边界温度")):
                self.assertFalse(self.check(self.pvt, item, **changed))
        for a, b in ((r"\delta Q\leq", r"\delta Q\geq"), ("均为平衡态", "可以不平衡"),
                     (r"\delta W\leq p\,dV .", r"\delta W\leq p\,dV - Y .")):
            self.assertFalse(self.check(self.pvt.replace(a, b), self.work))
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertFalse(self.check(self.pvt, self.work))

    def test_ratio_needs_two_independently_established_equalities(self):
        body = r"""同种分子满足麦克斯韦分布，\(m_1=m_2=m\)，\(m_r=\frac{m}{2}\)。
\[\overline{u}=(\frac{16k_B T}{\pi m})^{1/2}=\sqrt{2}(\frac{8k_B T}{\pi m})^{1/2}=\sqrt{2}\overline{v}.\]
\[\overline{u^2}=2\overline{v^2}.\]
\[
\overline{u}\approx\sqrt{\overline{u^2}}
=\sqrt{2}\sqrt{\overline{v^2}}
\approx\sqrt{2}\overline{v}.
\]
这里是近似，麦克斯韦分布的两个平均值不相等，均方根速率是平均速率的 \(\sqrt{3\pi/8}\) 倍。"""
        item = dict(quote=r"\approx\sqrt{2}\overline{v}", category="proof_gap",
                    reason="不能把均方根直接替换为平均速率")
        self.assertIn("相消", self.check(body, item))
        self.assertFalse(self.check(body.replace(r"\[\overline{u^2}", r"\subsubsection{别例}\[\overline{u^2}"), item))
        for a, b in ((r"u}\approx", "u}="), ("m_1=m_2", "m_1=2m_2"), ("16k", "8k"),
                     ("3\\pi/8", "8/3\\pi"), ("不相等", "相等"), ("}=2", "}=3"),
                     ("均方根速率是平均速率", "平均速率是均方根速率")):
            self.assertFalse(self.check(body.replace(a, b), item), a)

    def test_different_regime_needs_an_explicit_new_scope(self):
        body = r"""\subsection{器壁限制}
\begin{example}稀薄气体\end{example}
\[\overline{\lambda}\gg L.\]
\subsection{模型适用条件}
要求平均自由程远小于容器线度且远大于分子直径。单元尺度应满足
\[
(\Delta V)^{1/3}\gg\overline{\lambda}\gg d.
\]"""
        item = dict(quote=r"(\Delta V)^{1/3}\gg\overline{\lambda}", category="missing_condition",
                    reason="与 L2 算例的自由程条件相反")
        self.assertIn("适用范围外", self.check(body, item))
        for a, b in (("适用条件", "推导"), ("要求", "该容器要求"), ("远小于", "远大于"),
                     (r"\gg L", r"\ll L"), (r"\gg d", r"\ll d"), ("器壁限制", "另一个条件")):
            self.assertFalse(self.check(body.replace(a, b), item), a)
        self.assertFalse(self.check(body+"\n上例均适用。", item))
        self.assertFalse(self.check(body, item, reason="与 L6 算例的自由程条件相反"))
        self.assertFalse(self.check(body, item, reason="与 L2 算例的自由程条件相反，另有量纲错误"))

"""反例须针对原命题，补丁不得借重试引入相反的新命题。"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import review_policy as policy


def scan(*rows):
    return dict(lines=list(rows), body_start=1, section_at=lambda n: {"line": 1, "title": "例"})


def vote(decision, proof):
    return json.dumps(dict(decision=decision, proof=proof), ensure_ascii=False)


def judges():
    first = Mock(return_value=vote("fixed", "L2 逐项代入，两边数量和单位相同"))
    first.second_judge = Mock(return_value=vote("fixed", "L2 代入验证成立，前提未变"))
    return first


GRAD = r"J=-\frac{\bar v}{3}\lambda\frac{\mathrm{d}(n\overline{\varepsilon})}{\mathrm{d}x}."
SHEAR = r"\overline{\varepsilon}\to mv_y\ \longrightarrow\ \text{黏滞：动量流},\qquad"
MAX = r"熵达到极大值，即有 \(\Delta S=0\)"
STATIONARY = r"\tsmarkcopy{08:51}{达到平衡态时，" + MAX + "。}"
STRICT = STATIONARY.replace("即有", "即需满足").replace("。}", r" 且二阶变分 \(\Delta^2 S<0\)。}")


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class RepairInvariants(unittest.TestCase):
    def challenge(self, rows, quote, reason, check, defense, arb, **fields):
        item = dict(quote=quote, reason=reason, check=check, tex_line=2, category="formula_error",
                    provenance="focus_review", agreement="focus", independent_votes=1, verified_votes=1)
        item.update(fields)
        def judge(messages):
            return vote("defend", defense) if "辩护人" in messages[0]["content"] else vote("error", arb)
        result = policy.challenge(item, {}, judge, scan=scan(*rows))
        self.assertEqual(item["arbitration"]["decision"], "error")
        self.assertNotEqual(item.get("state"), "withdrawn")
        return result

    def test_counterexample_to_converse_does_not_prove_omission(self):
        def challenge(original=STATIONARY, quote=MAX, **fields):
            return self.challenge(["设系统内发生微小变化。", original], quote,
                                  "将驻点条件误作极大值充分条件，缺二阶变分检验。",
                                  "反例：一阶为零但 d²S > 0，非极大。",
                                  "L2 极大值推出 ΔS=0，只是在求必要条件。",
                                  "L2 取不稳定平衡，满足一阶项为零但非极大，缺二阶负定检验。",
                                  category="proof_gap", **fields)
        self.assertEqual(challenge(), "E")
        for other in (r"由 \(\Delta S=0\) 推出熵达到极大值",
                      MAX.replace("即有", "当且仅当"), "边界上" + MAX, "不可导时" + MAX,
                      MAX + "，因此只须一阶导数为零即可断定极大值"):
            with self.subTest(other=other):
                self.assertEqual(challenge(other, other), "B")
        self.assertEqual(challenge(independent_votes=2), "B")

    def test_shear_derivative_and_transported_component_are_distinct(self):
        def challenge(grad, row=SHEAR, **fields):
            return self.challenge([grad, row], row.split(r"\ ")[0],
                                  "动量输运的分量选取错误，混淆了流动方向与截面法向。",
                                  "取速度为 v，沿 x 携带动量为 mv_x，原式不成立。",
                                  "L2 替换为 mv_y，正是每分子携带的 y 向动量，量纲正确。",
                                  "L2 应输运 x 方向动量 mv_x，用 mv_y 在无剪切流时为零。", **fields)
        self.assertEqual(challenge(GRAD), "E")
        for other in (GRAD.replace("}x", "}y"), GRAD.replace("varepsilon", "psi"),
                      GRAD + "\n\\subsection{其他情形}", "任一方向的流"):
            self.assertEqual(challenge(other), "A")
        self.assertEqual(challenge(GRAD, independent_votes=2), "A")
        self.assertEqual(challenge(GRAD, SHEAR.replace("黏滞", "法向应力")), "A")

    def test_conditional_notation_requires_both_laws_and_the_area_conversion(self):
        rows = [r"设通量密度为 \(j\)，两侧的势差为 \(\Delta U_{XY}\)，则",
                r"\[", r"j=C\Delta U_{XY},\qquad", r"I=\frac{\Delta U}{Z}=C\Delta U .", r"\]",
                r"这里 \(C\) 和 \(Z\) 互为倒数。若 \(C\) 是单位面积的电导，则 \(j=C\Delta U_{XY}\)；"
                r"若 \(C\) 是总电导，则总电流为 \(I=C\Delta U\)，对应 \(j=(C/S)\Delta U\)。"
                r"下标与电流方向一致，\(\Delta U_{XY}\) 表示两侧的势差。"]
        def check(body, **fields):
            item = dict(tex_line=4, quote=body[3].strip(" ."), category="formula_error",
                        reason="无下标的势差未定义", check="I=CΔU 与前文方向约定矛盾",
                        provenance="focus_review", agreement="focus", independent_votes=1, verified_votes=1)
            item.update(fields)
            model = Mock(return_value=vote("error", "L4 用 L6 给出的互为倒数，代入等式成立。但总电流未乘面积。"))
            result = policy.challenge(item, {}, model, scan=scan(*body))
            self.assertNotEqual(item.get("state"), "withdrawn")
            return result
        self.assertEqual(check(rows), "E")
        for at, old, bad in ((2, "XY", "YX"), (3, "{Z}", "{S}"), (3, "=C", "=-C"),
                              (3, "Delta U}", "Delta V}"), (5, "互为倒数", "相等"), (5, "C/S", "C*S"),
                              (5, "若", "并非"), (5, "单位面积", "总"), (5, "总电流", "电流密度"),
                              (5, "XY", "YX"), (5, "I=C", "I=-C"), (5, "这里", r"\section{另一题}"),
                              (5, "这里", "C始终表示总电导。"), (5, "一致", "相反")):
            other = list(rows)
            other[at] = other[at].replace(old, bad)
            with self.subTest(change=(at, old, bad)):
                self.assertEqual(check(other), "A")
        self.assertEqual(check(rows, independent_votes=2), "A")
        self.assertEqual(check(rows, reason="反向代入符号错误"), "A")
        self.assertEqual(check(rows[:-1]+[rows[-1]+r"并且 \(\Delta U=-\Delta U_{XY}\)。"]), "A")

    def test_approximation_chain_requires_an_independent_exact_conversion(self):
        rows = [r"\[", r"\overline{x^2}=3\overline{y^2}.", r"\]",
                r"\[", r"\sqrt{\overline{x^2}}=\sqrt3\,\sqrt{\overline{y^2}}.", r"\]",
                r"对麦克斯韦分布，均方根速率与平均速率之比为常数，因此", r"\[",
                r"\overline x\approx\sqrt{\overline{x^2}}", r"=\sqrt3\,\sqrt{\overline{y^2}}",
                r"\approx\sqrt3\,\overline y.", r"\]",
                r"这里 \(\overline x\approx\sqrt{\overline{x^2}}\) 是课堂近似关系。"
                r"平均速率与均方根速率并不相等，但换算因子在两端相同，故 \(\overline x=\sqrt3\,\overline y\) 成立。"]
        def check(body, n=9, **fields):
            return self.challenge(body, body[n-1].rstrip("."), "均方根与平均速率不相等，近似错误。",
                                  "计算得两者之比约为 1.085≠1。",
                                  f"L{n} 仅为近似，L13 明确换算因子相同，故比例成立。",
                                  f"L{n} 两式之比为 1.085≠1，L13 虽有因子抵消，但中间步骤不能视为相等。",
                                  tex_line=n, **fields)
        for n in (9, 11):
            self.assertEqual(check(rows, n), "E")
            self.assertEqual(check(rows, n, independent_votes=2), "A")
            for at, old, bad in ((8, r"\approx", "="), (10, r"\approx", "="),
                                  (1, "3", "5"), (4, "3", "5"), (9, "3", "5"), (10, "3", "5"),
                                  (12, "3", "5"), (12, "两端相同", "两端不同"),
                                  (12, "并不相等", "完全相等"), (12, "这里", r"\section{别题}"),
                                  (12, "这里", "要求相对误差小于1%。"), (12, "这里", "假如"),
                                  (12, "故", "故不应有"), (12, "故", "故2"), (12, "成立", "+1成立")):
                other = list(rows)
                other[at] = other[at].replace(old, bad)
                with self.subTest(change=(at, old, bad)):
                    self.assertEqual(check(other, n), "A")

    def test_bad_subscript_cannot_pass_even_when_both_models_approve(self):
        for axis, tangent in [("x", "y"), ("y", "z"), ("z", "x")]:
            row = SHEAR.replace("v_y", "u_{" + tangent + "}")
            bad = row.replace("u_{" + tangent + "}", "u_" + axis)
            prior = GRAD.replace("}x", "}" + axis)
            first = judges()
            check = policy.acceptance({"quote": row}, scan(prior, bad), 2, 2, first, previous_body=row)
            self.assertFalse(check["accepted"])
            self.assertIn("切向", check["reason"])
            self.assertFalse(first.called)
            self.assertTrue(policy.acceptance({"quote": bad}, scan(prior, row), 2, 2, first,
                                              previous_body=bad)["accepted"])

    def test_extrema_do_not_require_a_strict_second_derivative(self):
        for old, new in ((STATIONARY, STRICT), ("设函数取极小值", r"取极小值时必须有 \(f''(x)>0\)"),
                         ("设函数取极大值", "取极大值的必要条件是 Hessian 负定。")):
            first = judges()
            check = policy.acceptance({"quote": old}, scan(new), 1, 1, first, previous_body=old)
            self.assertFalse(check["accepted"])
            self.assertIn("必要", check["reason"])
            self.assertFalse(first.called)
        for ok in ("在驻点二阶变分负定是局部极大的充分条件。",
                   "取极大值时，二阶变分不必严格负定。",
                   r"非退化极小值点必须有 \(f''(x)>0\)。",
                   r"极大值处需满足 \(\delta^2 S\le0\)。"):
            self.assertTrue(policy.acceptance({"quote": MAX}, scan(ok), 1, 1, judges(),
                                              previous_body=STATIONARY)["accepted"])

    def test_repeat_of_a_rejected_candidate_cannot_win_by_resampling(self):
        cache, first = {}, judges()
        first.second_judge.side_effect = [vote("open", "L2 代入 x=0，得到 1=2，不成立。"),
                                          vote("fixed", "L2 逐项验算已改正不等式")]
        def check(row):
            return policy.acceptance({"quote": "原句"}, scan("前提", row), 2, 2, first,
                                     previous_body="原句", verified=cache)
        self.assertFalse(check("x=0")["accepted"])
        retry = check("x=0")
        self.assertFalse(retry["accepted"])
        self.assertTrue(retry["repeated_rejection"])
        self.assertEqual(first.second_judge.call_count, 1)
        self.assertTrue(check("x=1")["accepted"])

    def test_expansion_and_unexpanded_derivative_have_the_same_endpoints(self):
        claim = r"\frac{\partial F}{\partial X_1}=0"
        source = r"当 \(F=F_1+F_2\)，且总量守恒，平衡时取极小值，故"
        item = dict(provenance="focus_review", agreement="focus", independent_votes=1, verified_votes=1,
                    category="formula_error", quote=claim, reason="偏导漏写链式项")
        proof = "L2 约束消元 F=F_1(X_1,Y_1)+F_2(X-X_1,Y-Y_1)，∂F/∂X_1=∂F_1/∂X_1-∂F_2/∂X_2=0。"
        def conflict(why=proof, header=source, lhs=claim, **fields):
            return policy._expanded_partial(dict(item, **fields), why, [header, lhs], 2)
        self.assertTrue(conflict())
        for wrong in (proof.replace("=0", "=1"), proof.replace("-∂", "+∂"),
                      proof.replace("X-X_1", "X+X_1"), proof.replace("X_2", "Y_2")):
            self.assertFalse(conflict(why=wrong))
        self.assertFalse(conflict(header=source.replace("守恒", "变化")))
        self.assertFalse(conflict(lhs=claim.replace("=0", "=1")))
        self.assertFalse(conflict(independent_votes=2))

    def test_reported_values_need_matching_original_equations_and_verified_arithmetic(self):
        rows = [r"\[", r"a=\frac{F}{b}=\frac{8.40\times10^5}{4}\approx2.10\times10^5\,\mathrm m.", r"\]",
                r"\[", r"z=\frac{a}{t}=\frac{2.10\times10^5}{2}\approx1.05\times10^5\,\mathrm s.", r"\]",
                r"\noindent 原列结果分别为 \(2.14\times10^5\,\mathrm m\) 和 \(1.07\times10^5\,\mathrm s\)。"
                r"上两式按所示数值逐步代入，中间量按显示精度取值。"]
        sources = [r"$a=\frac{F}{b}=2.14\times10^{5}\text{ m}$",
                   r"$z=\frac{a}{t}=1.07\times10^{5}\text{ s}$"]
        index = [dict(src=f"ocr:B008L00{i}", kind="formula", text=text, t=12,
                      clock="00:12", norm=review._norm(text)) for i, text in enumerate(sources, 1)]
        def attach(data=rows, source=index):
            block = dict(lines=[dict(line=i, text=r) for i, r in enumerate(data, 1)])
            return review.attach_evidence(block, source)
        self.assertEqual([r["src"] for r in attach()], [r["src"] for r in index])
        grouped = [line.replace(r"\mathrm m", r"\mathrm{m}").replace(r"\mathrm s", r"\mathrm{s}") for line in rows]
        self.assertEqual([r["src"] for r in attach(grouped)], [r["src"] for r in index])
        for old, new in (("8.40", "8.42"), ("2.14", "2.15"), ("1.05", "1.04"),
                         (r"\mathrm m", r"\mathrm s"), (r"\mathrm m", r"\mathrmm"),
                         ("原列", "计算"), ("按所示数值", "按另一组")):
            self.assertFalse(attach([line.replace(old,new) for line in rows]))
        for other in (index[:1], index+index, [index[0], dict(index[1], src="ocr:B009L002")],
                      [index[0], dict(index[1], text=sources[1].replace("{a}", "{c}"))]):
            self.assertFalse(attach(source=other))

    def test_only_complete_independent_transactions_can_survive(self):
        rows = ["a", "b", "c", "d"]
        text = "\n".join(rows) + "\n"
        applied = [dict(start=n, end=n, quote=rows[n-1], replacement=str(n), errors=ids, tx_group=group)
                   for n, (ids, group) in enumerate([([0, 1], ""), ([1], "g"), ([2], "g"), ([3], "")], 1)]
        checks = [dict(acceptance=dict(accepted=ok, votes=[dict(decision="fixed", proof="同一原题下重算成立")]*2))
                  for ok in [False, True, True, True]]
        with tempfile.TemporaryDirectory() as folder:
            staged = Path(folder)/"candidate.tex"
            prepared = dict(before_text=text, before_raw=text.encode(), staged=staged, applied=applied)
            subset = review._accepted_subset(prepared, checks)
            self.assertEqual(staged.read_text(), "a\nb\nc\n4\n")
            self.assertEqual([p["errors"] for p in subset["applied"]], [[3]])
            checks[-1]["acceptance"]["votes"] = [dict(decision="fixed"), dict(decision="open")]
            self.assertIsNone(review._accepted_subset(prepared, checks))

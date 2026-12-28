"""反例适用域和图释修补路由。保留独立辩护、仲裁和双路验收。"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class ScopeTests(unittest.TestCase):
    statement = r"BE 分布中若粒子数不守恒，则 \(B=1\)"
    formula = r"f_i=\frac{1}{B\exp(\epsilon_i/kT)+\eta}"
    bose = [formula, r"\(\eta=-1\) 对应 BE。" + statement + "。",
            r"\includegraphics{energy.png}", "图中 BE 曲线的零点读数为 3。"]
    defend = "L2 μ=0，故 B=1。"
    arbitrate = "L2 的 B=1 时低能极限发散，和 L4 的有限读数矛盾。"

    def check(self, lines, quote=None, defense=None, arbitration=None, **overrides):
        item = dict(category="formula_error", provenance="focus_review", agreement="focus",
                    independent_votes=1, verified_votes=1, quote=quote or self.statement)
        item.update(overrides)
        return policy._counterexample_conflict(item, lines, 2, defense or self.defend,
                                               arbitration or self.arbitrate, [])

    def test_protect_condition_not_graph(self):
        self.assertIn("另核图示", self.check(self.bose))
        self.assertIsNone(self.check(self.bose, independent_votes=2))
        self.assertIsNone(self.check(self.bose, arbitration="L2 不是该公式对 θ 的结果。"))
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertIsNone(self.check(self.bose))

    def test_real_counterexample_or_unmatched_context_must_not_be_dismissed(self):
        for idx, changed in [(0, self.formula.replace("kT", "-kT")),
                             (1, self.bose[1] + "零能级处仍有限。"),
                             (2, "另一句话。"), (3, "图中 B=1 时 BE 的读数为 3。")]:
            other = self.bose.copy()
            other[idx] = changed
            self.assertIsNone(self.check(other))

    def test_heat_capacity_scope(self):
        q = "斜率递增"
        row = "自引力体系负热容，S 对 E 的斜率为 1/T，斜率递增。"
        lines = ["", row, r"\subsection{例题：两能级系统}", "S=..."]
        args = (q, "L2 负热容使其递增。", "L4 计算斜率递减，与 L2 不符。")
        self.assertIn("−1/(T²C)", self.check(lines, *args))
        self.assertIsNone(self.check(lines[:2]+["同一个模型", lines[3]], *args))
        self.assertIsNone(self.check(lines[:2]+[lines[2], r"\section{另一例}", "S=..."], *args[:2],
                                     "L5 斜率递减，与 L2 不符。"))
        self.assertIsNone(self.check(["",row.replace("负热容","正热容")]+lines[2:], *args))

    def test_plot_disagreement_requires_independent_formula_comparison(self):
        scan = dict(lines=self.bose, heading_at=lambda _: 1)
        issue = dict(category="formula_error", tex_line=4, quote="BE 曲线", reason="读数似乎不对",
                     defense=dict(decision="error", proof="L4 与公式矛盾，B=1 时发散。"))
        self.assertEqual(policy.plot_dispute(scan, issue)["插图行"], 3)
        for decision, proof in [("defend", issue["defense"]["proof"]), ("error", "公式矛盾 B=1"),
                                ("error", "L4 曲线的推论尚无法核实")]:
            issue["defense"] = dict(decision=decision, proof=proof)
            self.assertIsNone(policy.plot_dispute(scan, issue))


if __name__ == "__main__":
    unittest.main()

"""原图读数与解析式不同时，两者各自需要依据。无需图像模型或网络。"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr

policy = cr.policy
OLD = r"曲线如图所示，\(s/a\) 较小时从上方开始；随 \(s/a\) 增大而下降；\(s/a\) 很大时与横轴重合。"
NEW = (r"由题设公式，\(s/a\) 为正时函数为负；随 \(s/a\) 增大而上升；"
       r"\(s/a\) 很大时从负侧趋向零。原稿图示说明从上方下降，与此不符。")
ISSUE = dict(tex_line=5, category="formula_error", quote="较小时从上方开始", reason="曲线趋势和计算相反")


def specimen(text=OLD):
    heading = dict(title="函数图像", line=1, level=2)
    return dict(lines=[r"\subsection{函数图像}", r"取 \(a=2\)，\(s>0\)。", r"\[y=-a/s\]", "",
                       text, "", r"\begin{center}", r"\includegraphics{figure.png}", r"\end{center}"],
                section_at=lambda _: heading, heading_at=lambda _: heading)


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class PlotDisputeTests(unittest.TestCase):
    def test_plot_context_requires_real_adjacent_graph_and_specific_problem(self):
        scan = specimen()
        self.assertEqual(policy.plot_dispute(scan, ISSUE)["插图行"], 8)
        for boundary in (r"\section{另一题}", "再考察另一个函数。", r"\begin{example}", r"\item"):
            other = specimen()
            other["lines"][5] = boundary
            self.assertIsNone(policy.plot_dispute(other, ISSUE))
        for other in (dict(reason="笔误"), dict(category="missing_condition"), dict(quote="不在原句")):
            self.assertIsNone(policy.plot_dispute(scan, dict(ISSUE, **other)))
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertIsNone(policy.plot_dispute(scan, ISSUE))

    def test_silent_reversal_and_collateral_edits_are_vetoed(self):
        issue = dict(ISSUE, plot_dispute=policy.plot_dispute(specimen(), ISSUE))
        dishonest = OLD.replace("上方", "下方").replace("下降", "上升")
        ans = policy.acceptance(issue, specimen(dishonest), 5, 5, None, previous_body=OLD)
        self.assertFalse(ans["accepted"])
        self.assertIn("原图", ans["reason"])
        candidate = specimen(NEW)
        candidate["lines"][1] = r"取 \(a=-2\)。"
        ans = policy.acceptance(issue, candidate, 1, 9, None, previous_body="\n".join(specimen()["lines"]))
        self.assertFalse(ans["accepted"])
        self.assertIn("题设", ans["reason"])

    def test_both_verifiers_must_address_calculation_and_figure(self):
        issue = dict(ISSUE, plot_dispute=policy.plot_dispute(specimen(), ISSUE))
        proof = "L5 y=-2/s<0，导数2/s²>0，趋于0。原图说明下降，与公式不符，已分开交代。"
        for decision, second, expected in (("fixed", proof, True), ("open", proof, False),
                ("fixed", "L5 公式 y=-2/s<0 且单调上升，符合题设。", False),
                ("fixed", "L5 图示与正文已分开，处理正确。", False)):
            calls = []
            def judge(msg):
                calls.append(json.loads(msg[-1]["content"]))
                return json.dumps(dict(decision="fixed", proof=proof))
            def other(msg):
                calls.append(json.loads(msg[-1]["content"]))
                return json.dumps(dict(decision=decision, proof=second))
            judge.second_judge = other
            result = policy.acceptance(issue, specimen(NEW), 5, 5, judge, previous_body=OLD)
            self.assertEqual(result["accepted"], expected)
            self.assertEqual(len(calls), 2)
            for request in calls:
                self.assertIn("图文验收", request)
                self.assertIn(OLD, request.values())
                self.assertNotIn("验算分项", request)

    def test_distinct_operations_still_require_itemized_verification(self):
        for text in (NEW.replace("s/a", "s/b", 1), NEW.replace("s/a", "s/a=3", 1),
                     NEW.replace("s/a", "s/a+1", 1)):
            self.assertEqual(len(policy._parallel_calculations(OLD, [text], 5, plot_line=5)), 3)
        self.assertEqual(len(policy._parallel_calculations(OLD, [NEW], 5)), 3)
        self.assertEqual(policy._parallel_calculations(OLD, [NEW], 5, plot_line=5), [])

    def test_retry_retains_actual_final_objection(self):
        proof = "[1] 正确" + "中间算式" * 200 + "[3] 原图仍有矛盾。"
        short = cr._proof_excerpt(proof, 240)
        self.assertLessEqual(len(short), 240)
        self.assertIn("[1]", short)
        self.assertIn("[3] 原图仍有矛盾。", short)


if __name__ == "__main__":
    unittest.main()

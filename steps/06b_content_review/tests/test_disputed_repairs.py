"""定向修补的同题复算、改后定位和分歧隔离。均用本地回调。"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr


def document():
    rows = [r"\subsection{总量}", r"\tsmarkcopy{10:20}{已知初值 \(x=7\)。}",
            r"\begin{enumerate}", r"\item 变化量是多少？", r"\item 末值是多少？",
            r"\end{enumerate}", r"增加 \(2\) 次，每次 \(5\)。", r"\[d=2\times5=10.\]"]
    rows += [""] * 10 + ["故合计为 17。", r"\subsection{另题}"] + [""] * 10 + ["另题已知 x=88。"]

    def heading(n):
        return dict(title="总量" if n < 20 else "另题", line=1 if n < 20 else 20, level=2)

    return dict(lines=rows, section_at=lambda _: dict(title="应用", line=1), heading_at=heading)


def issue():
    return dict(tex_line=19, issue_id="ERR-a", category="formula_error", quote="合计为 10", section="应用",
                check="重算变化量与初值", reason="末值错误")


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class DisputedRepairs(unittest.TestCase):
    def test_earlier_inputs_reach_both_independent_verifiers_without_prior_votes(self):
        calls = []

        def judge(msg):
            calls.append(json.loads(msg[-1]["content"]))
            return json.dumps(dict(proof="L19 初值加上增量，7+10=17。", decision="fixed"))

        judge.second_judge = lambda msg: judge(msg)
        item = issue()
        verdict = cr.policy.acceptance(item, document(), 19, 19, judge, previous_body="故合计为 10。")
        self.assertTrue(verdict["accepted"])
        self.assertEqual(len(calls), 2)
        for ballot in calls:
            body = str(ballot)
            self.assertIn("L2 {已知初值", body)
            self.assertIn("L8 ", body)
            self.assertIn("改后定位", ballot)
            self.assertNotIn("x=88", body)
        self.assertIn(item["check"], str(calls[0]))
        self.assertNotIn(item["check"], str(calls[1]))

    def test_do_not_cross_new_problems_or_guess_an_unmarked_scope(self):
        for text in (r"\item 若另有 \(x=25\) 呢？", r"\begin{problem}", r"另设一个样本。"):
            scan = document()
            scan["lines"][4] = text
            self.assertEqual(cr.policy.review_context(issue(), scan, 19, 19), [])
        scan = document()
        scan.pop("heading_at")
        self.assertEqual(cr.policy.review_context(issue(), scan, 19, 19), [])
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertEqual(cr.policy.review_context(issue(), document(), 19, 19), [])

    def test_cross_subsection_cited_facts_are_visible_but_distinct(self):
        scan = document()
        ref = dict(line=31, sha256=cr.policy._reference_hash(scan, 31, 19))
        ctx = cr.policy.review_context(dict(issue(), review_refs=[ref]), scan, 19, 19)
        self.assertIn("跨小节", ctx[0])
        self.assertIn("x=88", ctx[0])
        self.assertNotIn("x=88", ctx[1])
        scan["lines"][-1] = "x=19"
        self.assertNotIn("x=19", str(cr.policy.review_context(dict(issue(), review_refs=[ref]), scan, 19, 19)))

    def test_split_decision_stays_rejected_and_both_proofs_survive_retry(self):
        votes = [dict(decision="open", proof="L19 合计为 10，仍误用 10 代替总量。"),
                 dict(decision="fixed", proof="L19 初值7+增量10=17，已纠正。")]
        item = issue()
        replies = iter(votes)
        judge = lambda msg: json.dumps(next(replies))
        judge.second_judge = lambda msg: judge(msg)
        verdict = cr.policy.acceptance(item, document(), 19, 19, judge, previous_body="故合计为 10。")
        self.assertFalse(verdict["accepted"])
        self.assertTrue(verdict["removed_quote_cited"])
        report = dict(confirmed_errors=[item], patch=dict(acceptance=[dict(item, acceptance=verdict)]))
        for order in (votes, list(reversed(votes))):
            verdict["votes"] = order
            cue = cr._retry_guidance(report, dict(errors=[0]), "另一题的数据", scan=document())
            self.assertIn("验收分歧", cue)
            self.assertIn("旧引文", cue)
            for vote in votes:
                self.assertIn(vote["proof"], cue)
            self.assertNotIn("另一题的数据", cue)
        for change in (dict(issue_id="ERR-b"), dict(quote="另一处"), dict(section="附录")):
            report["confirmed_errors"] = [dict(item, **change)]
            self.assertFalse(cr._retry_guidance(report, dict(errors=[0]), "全局反馈", scan=document()))

    def test_unchanged_error_is_still_vetoed_before_model_calls(self):
        scan = document()
        scan["lines"][18] = "故合计为 10。不再讨论。"
        verdict = cr.policy.acceptance(issue(), scan, 19, 19, None, previous_body="故合计为 10。")
        self.assertFalse(verdict["accepted"])
        self.assertIn("错误引文仍在", verdict["reason"])


if __name__ == "__main__":
    unittest.main()

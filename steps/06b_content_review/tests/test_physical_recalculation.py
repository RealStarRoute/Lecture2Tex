"""复算提示和板书分歧只作为审稿输入，不创建新裁决。"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import pgl_prompts as prompts
import review_policy as policy


def block_with(text=r"$=\mp\left[a\pm b(1-z)\right]$", t=125, *, sep="", grouped=False):
    fragments = [r"\tsmarkcopy{2:01}{按定义展开。}", sep, r"\[",
                 r"q=\mp [a" if grouped else r"q=\mp a",
                 r"\pm b(1-z)]." if grouped else r"\pm b(1-z).", r"\]"]
    lines = [dict(line=n, text=v) for n, v in enumerate(fragments, 31)]
    block = dict(lines=lines, title="分支")
    ev = dict(src="ocr:any", t=t, clock="2:05", text=text, kind="formula", norm=cr._norm(text))
    block["evidence"] = cr.attach_evidence(block, [ev])
    return block


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class RecalculationTests(unittest.TestCase):
    def test_one_blind_one_reference_no_new_judgements(self):
        calls = [[], []]

        def lane(i):
            def judge(msg):
                calls[i].append(msg[-1]["content"])
                return '{"score":7,"summary":"ok","findings":[]}'
            judge.is_remote_http = True
            return judge

        first = lane(0)
        first.second_judge = lane(1)
        block = block_with()
        self.assertEqual(block["evidence"][0]["grouping_lines"], [34, 35])
        report = cr.PGL.review(block, complete=first, workflow="repeat-and-aggregate", runs=2, focus=True)
        self.assertEqual(report["status"], "ok")
        self.assertEqual([len(log) for log in calls], [1, 1])
        for log in calls:
            self.assertIn("L34–L35 下支为 q=+ a - b(1-z)", log[0])
            self.assertIn(r"L34| q=\mp a", log[0])
        self.assertNotIn("ocr:any", calls[0][0])
        self.assertIn("ocr:any", calls[1][0])
        self.assertIn("仅有转写差异不报错", calls[1][0])
        self.assertIn(r"\mp\left[a\pm b(1-z)\right]", calls[1][0])

    def test_reverse_grouping_is_an_observation_too(self):
        refs = block_with(r"$q=\mp a\pm b(1-z)$", grouped=True)["evidence"]
        self.assertEqual(refs[0]["grouping_lines"], [34, 35])

    def test_no_cross_section_late_other_quantity_or_local_grouping(self):
        for changes in (dict(t=550), dict(sep=r"\subsection{下一题}"),
                        dict(text=r"$h=\mp[a\pm b(1-z)]$"),
                        dict(text=r"$q=\mp[a\mp b(1-z)]$"),
                        dict(text=r"$q=\mp(a)\pm b(1-z)$"),
                        dict(text=r"$=\mp [a\pm b(1-z)]$", grouped=True)):
            with self.subTest(changes=changes):
                self.assertFalse(any("grouping_lines" in r for r in block_with(**changes)["evidence"]))
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertFalse(any("grouping_lines" in r for r in block_with()["evidence"]))

    def test_a_single_uncertainty_is_not_a_sign_chain(self):
        self.assertEqual(prompts._derivation_checks(r"L2| \[x=6\pm 1\]"), "")
        self.assertEqual(prompts._derivation_checks(r"L3| \[z=\pmatrix{a&b}\pmatrix{b&a}\]"), "")

    def test_substitute_both_original_and_reported_forms_without_choosing_an_answer(self):
        body = "\n".join([r"L2| \[w=\pm r\mp u\]", r"L3| \[k=\pm m\mp u\]",
                          r"L6| \[w=\pm(r\mp u)\]"])
        cue = prompts._derivation_checks(body)
        self.assertIn("L2 下支为 w=- r+ u", cue)
        self.assertIn("L6 下支为 w=-(r+ u)", cue)
        self.assertNotIn("k=-", cue)

    def test_recompute_elapsed_times_without_assuming_an_adjustment(self):
        row = r"L7| 同步两台仪器时，往返耗时 \(8\) 毫秒，单程 \(4\) 毫秒，接收仪器归零。"
        cue = prompts._derivation_checks(row)
        self.assertIn("L7 若为等时往返，8/2=4毫秒", cue)
        self.assertIn("区分算出偏移与实际调整", cue)
        self.assertNotIn("8/2", prompts._derivation_checks(row.replace("毫秒", "分钟", 1)))
        self.assertNotIn("8/2", prompts._derivation_checks(row.replace("8", "9")))
        self.assertEqual(prompts._derivation_checks("L1| 往返用时八小时，单程四小时。"), "")

    def test_distinguish_stated_results_from_inputs(self):
        cue = prompts._derivation_checks(r"L6| 按课件估算，最终体积约为 \(12.4\) 升。")
        self.assertIn("L6 仅用题设和上游等式复算", cue)
        self.assertIn("明确更正", cue)
        self.assertEqual(prompts._derivation_checks(r"L1| 课堂给定底面积 \(9\) 平方米。"), "")

    def test_distinguish_a_true_observation_from_its_explanation(self):
        row = "L5| 课堂概括为两者同时升高，因此前者导致后者。"
        self.assertIn("勿只引正确前提", prompts._derivation_checks(row))
        issue = dict(category="proof_gap", reason="因果方向错误", quote="时间同步")
        self.assertTrue(policy.causal_diagnosis(issue))
        self.assertFalse(policy.causal_diagnosis(dict(issue, category="missing_condition")))
        self.assertIn("即便同行", prompts.GPU_FOCUS)
        original = "时间同步，因此前者导致后者。"
        new = "时间同步，因此前者导致后者。例如另外的测量结果。"
        check = policy.acceptance(issue, {"lines": [new]}, 1, 1, None, previous_body=original)
        self.assertFalse(check["accepted"])
        self.assertIn("新增", check["reason"])


if __name__ == "__main__":
    unittest.main()

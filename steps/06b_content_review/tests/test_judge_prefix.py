"""端点前缀缓存布局。只使用本地回调，逐行核对双审输入。"""
from copy import deepcopy
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proofgrader_lite as pgl


def sample(start=500):
    premises = [f"L{i} " + ("[假设，节起 L1] " if i == 2 else "") +
                rf"设 \(x_{{{i}}}\) 属于闭区间，以下均采用同一记号。"
                for i in range(2, 25)]
    context = "\n".join(["仅作只读背景，不得移用本节以外的假设。",
                         f"前接：L{start-1} 前一行", f"后接：L{start+1} 后一行",
                         "- L10 [记号/前提] 定义", *premises, "补充核对方法。",
                         "L31 另一条单独引用。"])
    return dict(title=f"命题 {start}", context=context,
                lines=[dict(line=start, text=r"\(u^2+v^2\geq0\)。")],
                evidence=[dict(src="ocr:example", kind="formula", text="来源正文")])


def review(block, *, remote=True, economy=True, runs=2, fail_once=False):
    calls = {1: [], 2: []}

    def lane(number):
        def judge(messages):
            calls[number].append(deepcopy(messages))
            if fail_once and number == 2 and len(calls[2]) == 1:
                raise pgl.OutputTruncated("truncated", finish_reason="length")
            return '{"score":7,"summary":"ok","findings":[]}'
        judge.is_remote_http = remote
        return judge

    first = lane(1)
    first.second_judge = lane(2)
    with patch.dict(os.environ, L2T_GPU_ECONOMY="1" if economy else "0"):
        result = pgl.review(block, complete=first, workflow="repeat-and-aggregate",
                            runs=runs, focus=True, reference="独立参考", rubric="评分标准")
    return result, calls


class JudgePrefixTests(unittest.TestCase):
    def test_permutation_preserves_all_lines_and_entire_body_and_separate_judges(self):
        block = sample()
        saved = deepcopy(block)
        with patch.object(pgl, "_shared_judge_prefix", side_effect=lambda b, text: text):
            baseline, old = review(block)
        result, new = review(block)
        self.assertEqual(block, saved)
        self.assertEqual(result, baseline)
        self.assertEqual(result["status"], "ok")
        self.assertNotEqual(new[1][0][0], new[2][0][0])
        self.assertEqual(new[1][0][1], new[2][0][1])
        for n in (1, 2):
            self.assertEqual(len(new[n]), 1)
            self.assertEqual(old[n][0][0], new[n][0][0])
            before, after = old[n][0][1]["content"], new[n][0][1]["content"]
            self.assertNotEqual(before, after)
            self.assertCountEqual(before.split("\n"), after.split("\n"))
            self.assertEqual(before.partition("【讲义原文")[2], after.partition("【讲义原文")[2])
            self.assertLess(after.index("L2 [假设"), after.index("前接："))
            self.assertLess(after.index("前接："), after.index("后接："))
            self.assertIn("补充核对方法。\nL31 另一条单独引用。", after)
            self.assertLess(after.index("【就近标题】"), after.index("【讲义原文"))

    def test_common_prefix_does_not_reuse_a_vote_or_change_retry_routing(self):
        _, calls_a = review(sample(500))
        result, calls_b = review(sample(800), fail_once=True)
        self.assertEqual(result["status"], "ok")
        self.assertEqual([len(calls_b[n]) for n in (1, 2)], [1, 2])
        self.assertEqual(calls_b[2][0], calls_b[2][1])
        a, b = (calls[1][0][1]["content"] for calls in (calls_a, calls_b))
        self.assertGreater(len(os.path.commonprefix([a, b])), 512)
        self.assertIn("L500| ", a)
        self.assertIn("L800| ", b)
        self.assertNotIn("L500| ", b)

    def test_no_change_for_unsupported_layouts_or_ambiguous_references(self):
        context = sample()["context"]
        for value in ("", "L1 前文", context.replace("后接：", ""),
                      context.replace("L20 ", "L500 "), context.replace("L20 ", "L3 "),
                      context.replace("，节起 L1", ""), "\n".join(context.splitlines()[:6])):
            with self.subTest(prefix=value[:30]):
                _, calls = review(dict(sample(), context=value))
                self.assertTrue(calls[1][0][1]["content"].startswith("【片段位置】"))

    def test_default_local_or_single_lane_prompts_unchanged(self):
        for options in (dict(remote=False), dict(economy=False), dict(runs=1)):
            with self.subTest(options=options), patch.object(pgl, "_shared_judge_prefix") as hook:
                _, calls = review(sample(), **options)
                hook.assert_not_called()
                text = calls[1][0][1]["content"]
                self.assertTrue(text.startswith("【片段位置】"))
                if options.get("remote") is False:
                    self.assertIn("来源正文", text)


if __name__ == "__main__":
    unittest.main()

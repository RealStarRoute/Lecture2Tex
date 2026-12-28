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

    def test_only_remote_gpu_focus_moves_premises_and_preserves_all_clues(self):
        calls = []
        def complete(messages):
            calls.append(messages)
            return '{"judgements":[{"id":1,"verdict":"reject","why":"平方和非负"}],"summary":"ok"}'

        for remote, gpu in [(False, True), (True, False), (True, True)]:
            complete.is_remote_http = remote
            for start in (500, 800):
                block = pgl.normalize_block(sample(start))
                clues = [dict(tex_line=start, quote=block["lines"][0]["text"],
                              categories=["formula_error"], reasons=["检验符号"], checks=["代入"])]
                with patch.dict(os.environ, L2T_GPU_ECONOMY="1" if gpu else "0"):
                    old = pgl.build_focus_messages(block, clues, evidence_text="复核证据")
                    result = pgl.focus_review(complete, block, clues, evidence_text="复核证据")
                self.assertEqual(result["status"], "ok")
                if not remote or not gpu:
                    self.assertEqual(calls[-1], old)
                    continue
                before, after = (messages[-1]["content"] for messages in (old, calls[-1]))
                self.assertEqual(old[0], calls[-1][0])
                self.assertNotEqual(before, after)
                self.assertCountEqual(before.split("\n"), after.split("\n"))
                self.assertEqual(before.partition("【讲义原文")[2], after.partition("【讲义原文")[2])
                self.assertIn("复核证据", after)
                self.assertIn("候选#1", after)
        self.assertEqual(len(calls), 6)
        self.assertGreater(len(os.path.commonprefix([m[-1]["content"] for m in calls[-2:]])), 512)

    @patch.dict(os.environ, L2T_GPU_ECONOMY="1")
    def test_shared_source_different_tasks_and_independent_verdicts(self):
        calls = []
        def primary(messages):
            return '{"score":7,"summary":"ok","findings":[]}'
        def second(messages):
            calls.append(messages)
            if len(calls) == 1:
                return primary(messages)
            return '{"judgements":[{"id":1,"verdict":"reject","why":"平方和非负"}]}'
        primary.is_remote_http = second.is_remote_http = second.share_review_input = True
        primary.second_judge = second
        block = sample()
        pgl.review(block, complete=primary, workflow="repeat-and-aggregate", runs=2)
        clue = dict(tex_line=500, quote="u^2", categories=[], reasons=["线索正文"], checks=[])
        result = pgl.focus_review(primary, block, [clue], prefer_other=True, evidence_text="对照来源")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0], calls[1][0])
        a,b = [x[-1]["content"] for x in calls]
        self.assertIn("L500| " + block["lines"][0]["text"], os.path.commonprefix([a,b]))
        self.assertNotIn("线索正文", a)
        self.assertIn("线索正文", b)
        self.assertIn("对照来源", b)
        self.assertIn(pgl.GPU_JUDGE, a)
        self.assertNotIn(pgl.GPU_JUDGE, b)
        self.assertIn(pgl.GPU_FOCUS, b)
        self.assertNotIn(pgl.GPU_FOCUS, a)

    def test_short_ledger_can_share_symbols_without_losing_overlapping_lines(self):
        block = sample()
        # 前提表只有两行，记号表和前提表可能引用同一行。
        symbols = "\n".join(f"- L{i} [记号/前提] " + "记号说明" * 12 for i in range(2, 12))
        context = "\n".join(block["context"].splitlines()[:6] + ["补充核对方法。"])
        context = context.replace("- L10 [记号/前提] 定义", symbols)
        _, calls = review(dict(block, context=context))
        user = calls[1][0][-1]["content"]
        self.assertLess(user.index("L2 [假设"), user.index(symbols))
        self.assertLess(user.index(symbols), user.index("前接："))
        for invalid in ("L500 ", "L2 ", "L1 "):
            _, calls = review(dict(block, context=context.replace("- L10 ", "- " + invalid)))
            self.assertTrue(calls[1][0][-1]["content"].startswith("【片段位置】"))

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

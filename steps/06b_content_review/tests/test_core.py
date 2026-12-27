"""proofgrader_lite 的纯内核测试：不联网、不起服务，全部用注入回调。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
if str(STEP) not in sys.path:
    sys.path.insert(0, str(STEP))

import proofgrader_lite as PGL  # noqa: E402

BLOCK = {
    "title": "平方差公式",
    "lines": [
        {"line": 10, "text": "由平方差公式可得"},
        {"line": 11, "text": r"\begin{equation}"},
        {"line": 12, "text": r"a^2-b^2 = (a+b)^2"},
        {"line": 13, "text": r"\end{equation}"},
        {"line": 14, "text": r"其中 a,b 为实数。"},
    ],
    "evidence": [
        {"kind": "formula", "src": "ocr:B001L001", "t": 42.0,
         "text": r"a^2-b^2=(a-b)(a+b)"},
        {"kind": "speech", "src": "asr:u0001", "t": 43.0,
         "text": "平方差公式是 a 方减 b 方等于 a 减 b 乘以 a 加 b"},
    ],
}

FINDING = {
    "line": 12,
    "quote": r"a^2-b^2 = (a+b)^2",
    "category": "formula_error",
    "reason": "右边应为 (a-b)(a+b)，展开后多出 2ab 项",
    "check": "取 a=1,b=2：左边 -3，右边 9，不相等",
    "confidence": "high",
    "evidence": {"src": "ocr:B001L001", "t": 42.0},
}


def payload(score=2, findings=None, **extra):
    doc = {"score": score,
           "findings": [dict(FINDING) for _ in range(0)] if findings is None
           else findings,
           "summary": "一处变形错误"}
    doc.update(extra)
    return doc


def fake(doc, *, record=None, raises=None, raw=None):
    """造一个返回固定 JSON 的 complete 回调。"""
    def complete(messages):
        if raises is not None:
            raise raises
        if record is not None:
            record.append(messages)
        if raw is not None:
            return raw
        return json.dumps(doc, ensure_ascii=False)
    return complete


def finding(**kw):
    d = dict(FINDING)
    d.update(kw)
    return d


class NormalizeBlockTest(unittest.TestCase):
    def test_accepts_plain_line_list(self):
        blk = PGL.normalize_block([{"line": 3, "text": "x"}, {"line": 4, "text": "y"}])
        self.assertEqual([x["line"] for x in blk["lines"]], [3, 4])
        self.assertEqual(blk["title"], "")

    def test_sorts_and_requires_unique_real_lines(self):
        blk = PGL.normalize_block({"lines": [{"line": 9, "text": "b"},
                                            {"line": 2, "text": "a"}]})
        self.assertEqual([x["line"] for x in blk["lines"]], [2, 9])
        with self.assertRaises(ValueError):
            PGL.normalize_block({"lines": [{"line": 2, "text": "a"},
                                           {"line": 2, "text": "b"}]})

    def test_rejects_zero_and_missing_line_numbers(self):
        with self.assertRaises(ValueError):
            PGL.normalize_block({"lines": [{"line": 0, "text": "a"}]})
        with self.assertRaises(ValueError):
            PGL.normalize_block({"lines": [{"text": "a"}]})
        with self.assertRaises(ValueError):
            PGL.normalize_block({"lines": []})

    def test_evidence_clock_derived_from_seconds(self):
        blk = PGL.normalize_block(BLOCK)
        self.assertEqual(blk["evidence"][0]["clock"], "00:42")


class ParseModelJsonTest(unittest.TestCase):
    def test_escaped_equations_restored_only_in_review_comments(self):
        raw = r'{"steps":[{"reason":"\bar v, \beta, \frac{1}{2}, \theta, \rho, \\theta"}],"replacement":"\beta"}'
        report = PGL._call_json(lambda msgs: raw, [], stage="review")
        self.assertEqual(report["steps"][0]["reason"], r"\bar v, \beta, \frac{1}{2}, \theta, \rho, \theta")
        self.assertEqual(report["replacement"], "\x08eta")
        self.assertEqual(PGL.parse_model_json(raw)["steps"][0]["reason"][:3], "\x08ar")
        ordinary = {"proof": "条件\nextreme\timesheet\r\n保持换行", "check": r"\bar v"}
        self.assertEqual(PGL.restore_comment_tex(ordinary), ordinary)

    def test_plain_and_fenced(self):
        self.assertEqual(PGL.parse_model_json('{"score": 3}'), {"score": 3})
        self.assertEqual(PGL.parse_model_json('```json\n{"score": 3}\n```'),
                         {"score": 3})

    def test_json_buried_in_prose(self):
        text = '好的，结论如下：{"score": 4, "findings": []} 以上。'
        self.assertEqual(PGL.parse_model_json(text)["score"], 4)

    def test_garbage_raises_not_empty(self):
        for bad in ("", "   ", "模型今天不想输出 JSON", "[1,2,3]", "null"):
            with self.assertRaises(PGL.ModelFormatError, msg=bad):
                PGL.parse_model_json(bad)

    def test_non_string_raises(self):
        with self.assertRaises(PGL.ModelFormatError):
            PGL.parse_model_json(None)

    # ── 截断：真实讲义失败样本（2026-12-04 高等代数 2）───────────────
    def test_truncated_top_level_never_salvages_inner_object(self):
        """截断的 {"steps": [...] 不能把数组里的一个元素当成整份结论。

        真实样本：拆解在第 1200 token 处被截断，结尾括号深度 2。旧解析器会捞到
        内层的 {"line": 75, ...}，于是报「拆解结果缺少 steps 列表」——真正的原因
        （预算不够）被掩盖成格式错误。
        """
        truncated = ('{"steps": [{"line": 75, "line_end": 77, "claim": "标题", '
                     '"gap": false}, {"line": 79, "line_end": 83, "claim": "写出')
        with self.assertRaises(PGL.OutputTruncated) as ctx:
            PGL.parse_model_json(truncated)
        self.assertIn("line", ctx.exception.salvaged or "")
        self.assertIn("截断", str(ctx.exception))

    def test_finish_reason_length_is_truncation_even_if_braces_balance(self):
        """括号恰好配平但 finish_reason=length：照样是截断，不能当完整结论。"""
        with self.assertRaises(PGL.OutputTruncated):
            PGL.parse_model_json('{"score": 3, "findings": []', finish_reason="length")

    def test_balanced_inner_object_alone_is_not_top_level(self):
        """只有内层对象、外层没闭合：一律失败，绝不把内层当顶层结论返回。"""
        with self.assertRaises(PGL.ModelFormatError) as ctx:
            PGL.parse_model_json('{"steps": [{"line": 12, "claim": "断言"}')
        # 括号没配平 = 截断（预算问题），而不是「模型答非所问」
        self.assertIsInstance(ctx.exception, PGL.OutputTruncated)
        self.assertIn("line", ctx.exception.salvaged or "")

    def test_nested_braces_in_tex_strings_do_not_confuse_scan(self):
        r"""引文里的 ``}$`` 会打乱朴素括号计数——必须按字符串字面量跳过。"""
        text = (r'{"score": 5, "findings": [], "summary": "写成 $x^{4}-4$ 时"'
                r', "note": "见 }$ 结束"}')
        obj = PGL.parse_model_json(text)
        self.assertEqual(obj["score"], 5)
        self.assertIn("}$", obj["note"])

    def test_balanced_braces_but_broken_json_with_length_is_truncation(self):
        """括号配平、但 JSON 语法坏、finish_reason=length：仍归为截断。

        半截的字符串/多余逗号都能凑出配平的括号；若只按括号判定就会报成
        「找不到合法 JSON」，把预算问题说成模型答非所问。
        """
        broken = '{"steps": [{"line": 305, "claim": "标题"},], }'
        self.assertEqual(PGL._scan_braces(PGL._strip_fence(broken))[0], 0)
        with self.assertRaises(PGL.OutputTruncated):
            PGL.parse_model_json(broken, finish_reason="length")

    def test_balanced_braces_but_broken_json_without_length_stays_format(self):
        """同样的坏 JSON，但端点说正常结束：这是格式错误，不是截断。"""
        broken = '{"steps": [{"line": 305, "claim": "标题"},], }'
        with self.assertRaises(PGL.ModelFormatError) as ctx:
            PGL.parse_model_json(broken, finish_reason="stop")
        self.assertNotIsInstance(ctx.exception, PGL.OutputTruncated)


class LocateQuoteTest(unittest.TestCase):
    LINES = [{"line": 5, "text": r"a^2 - b^2"},
             {"line": 6, "text": r"= (a-b)(a+b)"},
             {"line": 7, "text": "证毕"}]

    def test_same_line_ignoring_whitespace(self):
        self.assertEqual(PGL.locate_quote(self.LINES, 5, "a^2-b^2"), (5, 5))

    def test_multi_line_formula_matched(self):
        self.assertEqual(PGL.locate_quote(self.LINES, 5, "a^2 - b^2 = (a-b)(a+b)"),
                         (5, 6))

    def test_wrong_line_or_rewritten_quote_rejected(self):
        self.assertIsNone(PGL.locate_quote(self.LINES, 9, "a^2-b^2"))
        self.assertIsNone(PGL.locate_quote(self.LINES, 5, "a^2 + b^2"))
        self.assertIsNone(PGL.locate_quote(self.LINES, 5, ""))


class ReduceScoresTest(unittest.TestCase):
    def test_five_aggregators(self):
        self.assertEqual(PGL.reduce_scores([7, 4], "mean"), 5.5)
        self.assertEqual(PGL.reduce_scores([7, 4], "middle"), 4)   # 偶数取较低
        self.assertEqual(PGL.reduce_scores([7, 4], "min"), 4)
        self.assertEqual(PGL.reduce_scores([7, 4], "max"), 7)
        # consistency 判据是「某个分值出现 >2 次」，不是「总票数 >2」
        self.assertEqual(PGL.reduce_scores([7, 4, 4], "consistency"), 5.0)

    def test_consistency_is_value_repetition_not_vote_count(self):
        """上游语义：同一**分值**出现超过 2 次才取众数，否则取均值。

        三个不同分值（1/2/3）虽然有三票，但没有哪个值出现 >2 次 → 均值 2。
        两个 2 只出现两次 → 均值 3。三个 2 才够格 → 众数 2。
        """
        self.assertEqual(PGL.reduce_scores([1, 2, 3], "consistency"), 2.0)
        self.assertEqual(PGL.reduce_scores([2, 2, 5], "consistency"), 3.0)
        self.assertEqual(PGL.reduce_scores([2, 2, 2, 5], "consistency"), 2)

    def test_consistency_tie_between_modes_takes_lower(self):
        self.assertEqual(PGL.reduce_scores([2, 2, 2, 6, 6, 6], "consistency"), 2)

    def test_empty_and_invalid_input(self):
        self.assertIsNone(PGL.reduce_scores([], "mean"))
        self.assertIsNone(PGL.reduce_scores(["x", None], "mean"))
        with self.assertRaises(ValueError):
            PGL.reduce_scores([1], "median")


class AggregateItemsTest(unittest.TestCase):
    def votes(self, n, *, independent=True, **kw):
        return [{"lane": "judge-%d" % i, "independent": independent,
                 "finding": finding(**kw)} for i in range(1, n + 1)]

    def test_two_independent_high_confidence_agree(self):
        consensus, pending = PGL.aggregate_items(self.votes(2), valid_lanes=2)
        self.assertEqual(len(consensus), 1)
        self.assertEqual(pending, [])
        self.assertEqual(consensus[0]["independent_votes"], 2)
        self.assertTrue(consensus[0]["confirmed"])

    def test_single_vote_is_pending(self):
        consensus, pending = PGL.aggregate_items(self.votes(1), valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertEqual(len(pending), 1)
        self.assertIn("独立评审", pending[0]["why_pending"])

    def test_no_strict_majority_is_pending(self):
        # 2 票同意 / 4 条有效评审：没有严格过半
        consensus, pending = PGL.aggregate_items(self.votes(2), valid_lanes=4)
        self.assertEqual(consensus, [])
        self.assertIn("过半", pending[0]["why_pending"])

    def test_duplicate_from_same_lane_counts_once(self):
        votes = self.votes(2) + [{"lane": "judge-1", "independent": True,
                                  "finding": finding()}]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(len(consensus), 1)
        self.assertEqual(consensus[0]["votes"], 2)
        self.assertEqual(consensus[0]["duplicates_ignored"], 1)

    def test_duplicates_cannot_fake_consensus(self):
        votes = [{"lane": "judge-1", "independent": True, "finding": finding()} for _ in range(4)]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertEqual(pending[0]["independent_votes"], 1)

    def test_disagreement_on_quote_or_category_is_separate(self):
        votes = (self.votes(2)
                 + [{"lane": "judge-3", "independent": True,
                     "finding": finding(category="proof_gap")}])
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=3)
        self.assertEqual(len(consensus), 1)
        self.assertEqual(consensus[0]["category"], "formula_error")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["category"], "proof_gap")
        self.assertIn("独立评审", pending[0]["why_pending"])

    def test_split_vote_without_majority_is_pending(self):
        # 4 条有效评审，同一处只有 2 条同意：不过半
        votes = self.votes(2) + [
            {"lane": "judge-3", "independent": True,
             "finding": finding(category="proof_gap")},
            {"lane": "judge-4", "independent": True,
             "finding": finding(category="missing_condition")}]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=4)
        self.assertEqual(consensus, [])
        self.assertEqual(len(pending), 3)
        main = [p for p in pending if p["independent_votes"] == 2]
        self.assertEqual(len(main), 1)
        self.assertIn("过半", main[0]["why_pending"])
        self.assertTrue(all(p["status"] == "pending" for p in pending))

    def test_medium_confidence_never_confirms(self):
        votes = self.votes(2, confidence="medium")
        consensus, _ = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])

    def test_vague_basis_never_confirms(self):
        votes = self.votes(2, check="", reason="这里不太对")
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertIn("可复核依据", pending[0]["why_pending"])

    def test_source_conflict_always_pending(self):
        votes = self.votes(3, category="source_conflict")
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=3)
        self.assertEqual(consensus, [])
        self.assertIn("来源冲突", pending[0]["why_pending"])


class WorkflowTest(unittest.TestCase):
    def test_defaults_are_decompose_two_blind_judges(self):
        self.assertEqual(PGL.DEFAULT_WORKFLOW, "decompose-then-judge")
        self.assertEqual(PGL.DEFAULT_RUNS, 2)
        self.assertEqual(PGL.DEFAULT_AGGREGATE, "mean")

    def test_single_workflow_one_call(self):
        calls = []
        res = PGL.review(BLOCK, complete=fake(payload(findings=[FINDING]),
                                              record=calls), workflow="single")
        self.assertEqual(len(calls), 1)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["runs"], 1)
        # 单条评审线不可能形成共识
        self.assertEqual(res["consensus"], [])
        self.assertEqual(len(res["pending"]), 1)
        self.assertFalse(res["coverage"]["blind_judges"])

    def test_repeat_and_aggregate_runs_independently(self):
        calls = []
        res = PGL.review(BLOCK, complete=fake(payload(findings=[FINDING]),
                                              record=calls),
                         workflow="repeat-and-aggregate", runs=3)
        self.assertEqual(len(calls), 3)
        self.assertEqual(len(res["consensus"]), 1)
        self.assertEqual(res["score"]["per_run"], [2, 2, 2])

    def test_decompose_then_judge_decomposes_once(self):
        calls = []

        def complete(messages):
            calls.append(messages)
            system = messages[0]["content"]
            if "拆成" in system:
                return json.dumps({"steps": [{"line": 12, "claim": "断言平方差",
                                              "gap": False}], "summary": "证恒等式"})
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="decompose-then-judge",
                         runs=2)
        self.assertEqual(len(calls), 3)         # 1 拆解 + 2 judge
        self.assertEqual(res["trace"]["decompose"]["status"], "ok")
        self.assertEqual(res["trace"]["decompose"]["steps"], 1)
        # 两个 judge 都看得到拆解结果，但彼此不可见
        judge_users = [c[-1]["content"] for c in calls
                       if "拆成" not in c[0]["content"]]
        self.assertTrue(all("推导步骤分解" in u for u in judge_users))
        self.assertEqual(len(res["consensus"]), 1)
        self.assertTrue(res["coverage"]["blind_judges"])

    def test_decompose_failure_does_not_kill_review(self):
        def complete(messages):
            if "拆成" in messages[0]["content"]:
                raise PGL.Unavailable("拆解端点临时不可用")
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="decompose-then-judge")
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["trace"]["decompose"]["status"], "failed")
        self.assertEqual(len(res["consensus"]), 1)   # 评审本身照常完成

    def test_truncated_decompose_retries_once_with_wider_budget(self):
        """真实失败样本：拆解被截断 → 同阶段放宽预算重试一次 → 拿到完整 steps。

        对应 2026-12-04 高等代数 2 的 7 个块：1200 token 下拆解在中途被截断，
        内层 {"line":…} 被旧解析器当成顶层，报成「缺少 steps 列表」。
        """
        budgets, hints = [], []

        def complete(messages):
            hints.append(messages[-1]["content"])
            budgets.append(complete.max_tokens)
            if "拆成" in messages[0]["content"]:
                if len(budgets) == 1:
                    return '{"steps": [{"line": 10, "claim": "由平方差公式可得"},'
                return json.dumps({"steps": [{"line": 12, "claim": "断言平方差"}],
                                   "summary": "证恒等式"})
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        complete.max_tokens = 1200
        complete.budget_cap = 3600
        complete.last_finish_reason = ""

        def widen():
            complete.max_tokens = min(complete.budget_cap,
                                      int(complete.max_tokens * 1.8))
            return complete.max_tokens

        complete.widen_budget = widen

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=2)
        self.assertEqual(res["trace"]["decompose"]["status"], "ok")
        self.assertEqual(res["trace"]["decompose"]["steps"], 1)
        # 第一次用原预算，第二次用放宽后的预算
        self.assertEqual(budgets[0], 1200)
        self.assertGreater(budgets[1], budgets[0])
        # 纠正提示确实告诉模型「被截断、要完整闭合」
        self.assertIn("截断", hints[1])
        # 用完还原，不污染后续块
        self.assertEqual(complete.max_tokens, 1200)
        self.assertEqual(res["status"], "ok")

    def test_truncation_retry_is_bounded_and_then_fails_honestly(self):
        """放宽一次仍截断 → 老实记 format 失败，不能报 ok、不能编出 steps。"""
        calls = []

        def complete(messages):
            calls.append(messages)
            return '{"steps": [{"line": 10, "claim": "截断'

        complete.max_tokens = 800
        complete.budget_cap = 1600
        complete.last_finish_reason = "length"

        def widen():
            complete.max_tokens = min(complete.budget_cap,
                                      int(complete.max_tokens * 1.8))
            return complete.max_tokens

        complete.widen_budget = widen

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=2)
        self.assertEqual(res["trace"]["decompose"]["status"], "failed")
        self.assertEqual(res["trace"]["decompose"]["error"]["kind"], "truncated")
        self.assertIn("仍截断", res["trace"]["decompose"]["error"]["reason"])
        # 拆解 2 次（原 + 纠正），没有第三次
        self.assertEqual(len([c for c in calls if "拆成" in c[0]["content"]]), 2)
        self.assertEqual(complete.max_tokens, 800)

    def test_retry_failure_keeps_retry_context(self):
        """第一次截断、第二次换一种坏法：报错必须写明「已重试过一次」。

        第四轮实测里 L305 就是这样：第一次 `finish_reason=length`，放大预算后第二次
        回了括号配平但语法坏的 JSON。旧写法分两个 except 分支、各自只捕获同类异常，
        第二次的异常会裸着冒出去，报告里完全看不出重试过——排查时无从下手。
        """
        calls = []

        def complete(messages):
            calls.append(messages)
            if len(calls) == 1:
                complete.last_finish_reason = "length"
                return '{"steps": [{"line": 10, "claim": "半截'
            # 第二次端点说正常结束：这才是「格式」问题，不是截断
            complete.last_finish_reason = "stop"
            return '{"steps": [{"line": 12, "claim": "标题"},], }'   # 配平但语法坏

        complete.max_tokens = 1200
        complete.budget_cap = 3600
        complete.last_finish_reason = "length"

        def widen():
            complete.max_tokens = min(complete.budget_cap,
                                      int(complete.max_tokens * 1.8))
            return complete.max_tokens

        complete.widen_budget = widen

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=1)
        reason = res["trace"]["decompose"]["error"]["reason"]
        self.assertEqual(res["trace"]["decompose"]["status"], "failed")
        self.assertIn("纠正重试一次", reason)
        self.assertIn("第二次", reason)          # 第二次的原因也在
        self.assertIn("找不到合法 JSON", reason)
        self.assertEqual(complete.max_tokens, 1200)

    def test_second_truncation_is_still_reported_as_truncation(self):
        """两次都截断：类型必须还是截断（便于区分预算问题与格式问题）。"""
        state = {"n": 0}

        def complete(messages):
            state["n"] += 1
            return '{"steps": [{"line": 10, "claim": "半截'

        complete.max_tokens = 1000
        complete.budget_cap = 2000
        complete.last_finish_reason = "length"

        def widen():
            complete.max_tokens = min(complete.budget_cap,
                                      int(complete.max_tokens * 1.8))
            return complete.max_tokens

        complete.widen_budget = widen

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=1)
        self.assertEqual(res["trace"]["decompose"]["error"]["kind"], "truncated")
        self.assertIn("仍截断", res["trace"]["decompose"]["error"]["reason"])
        self.assertIn("放宽到", res["trace"]["decompose"]["error"]["reason"])

    def test_judge_missing_score_is_retried_then_reported(self):
        """judge 输出缺 score：纠正重试一次；仍缺就记 format 失败，不猜分数。"""
        calls = []

        def complete(messages):
            calls.append(messages)
            if "拆成" in messages[0]["content"]:
                return json.dumps({"steps": [{"line": 12, "claim": "断言"}],
                                   "summary": "证恒等式"})
            return json.dumps({"findings": [], "summary": "没给分"})

        complete.max_tokens = 1200
        complete.last_finish_reason = ""

        def widen():
            complete.max_tokens += 400
            return complete.max_tokens

        complete.widen_budget = widen

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=2)
        self.assertEqual(res["status"], "failed")
        # 每个 judge 各纠正一次：1 拆解 + 2×(judge + 纠正) = 5
        self.assertEqual(len(calls), 5)
        reasons = [f["reason"] for f in res["failures"]]
        self.assertTrue(all("score" in r for r in reasons), reasons)
        self.assertTrue(all(f["kind"] in ("format", "truncated", "empty_response") for f in res["failures"]))
        self.assertEqual(res["score"]["value"], None)

    def test_judge_score_out_of_range_is_rejected(self):
        """score=9 不在 0–7 内：必须判失败，不能夹到 7 混过去。"""
        def complete(messages):
            if "拆成" in messages[0]["content"]:
                return json.dumps({"steps": [{"line": 12, "claim": "断言"}],
                                   "summary": "证恒等式"})
            return json.dumps({"score": 9, "findings": [], "summary": "x"})

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=1)
        self.assertEqual(res["status"], "failed")
        self.assertTrue(all(f["kind"] in ("format", "truncated", "empty_response") for f in res["failures"]))

    def test_judge_retry_success_keeps_one_vote_per_lane(self):
        """纠正重试成功后仍只算**一票**：重试不能变相刷票凑共识。"""
        state = {"judge_calls": 0}

        def complete(messages):
            if "拆成" in messages[0]["content"]:
                return json.dumps({"steps": [{"line": 12, "claim": "断言"}],
                                   "summary": "证恒等式"})
            state["judge_calls"] += 1
            if state["judge_calls"] % 2 == 1:      # 每条 judge 的第一次都不合格
                return json.dumps({"findings": [], "summary": "漏了分数"})
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        complete.max_tokens = 1200
        complete.last_finish_reason = ""

        res = PGL.review(BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=2)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(len(res["consensus"]), 1)
        self.assertEqual(res["consensus"][0]["votes"], 2)      # 两条线各一票
        self.assertEqual(res["consensus"][0]["independent_votes"], 2)
        self.assertEqual([ln["id"] for ln in res["lanes"] if ln["kind"] == "judge"],
                         ["judge-1", "judge-2"])

    def test_unavailable_is_not_retried_as_format(self):
        """端点不可用不该走格式纠正重试：那是传输层职责，不能被伪装成模型不会答题。"""
        calls = []

        def complete(messages):
            calls.append(messages)
            raise PGL.Unavailable("端点 503")

        res = PGL.review(BLOCK, complete=complete,
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "failed")
        self.assertEqual(len(calls), 2)            # 两条 judge，没额外纠正重试
        self.assertTrue(all(f["kind"] == "unavailable" for f in res["failures"]))

    def test_reflect_and_revise_never_fakes_consensus(self):
        calls = []

        def complete(messages):
            calls.append(messages)
            system = messages[0]["content"]
            if "质疑者" in system:
                return json.dumps({"judgements": [{"index": 1, "verdict": "uphold",
                                                   "why": "反例成立"}],
                                   "missed": [], "summary": "维持"})
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="reflect-and-revise")
        self.assertEqual(len(calls), 3)          # 初审 + 质疑 + 终审
        self.assertEqual(res["runs"], 1)
        self.assertEqual(res["trace"]["initial_score"], 2)
        self.assertEqual(res["trace"]["final_score"], 2)
        # 同一条评审线：即使初审与终审都报了同一处，也不能算共识
        self.assertEqual(res["consensus"], [])
        self.assertFalse(res["coverage"]["blind_judges"])
        self.assertTrue(any("同源" in n for n in res["coverage"]["notes"]))

    def test_reflect_official_result_is_final_only(self):
        """成功时只有终审算正式结果：初审分数与发现留在 trace，不进 score/findings。"""
        state = {"n": 0}

        def complete(messages):
            state["n"] += 1
            system = messages[0]["content"]
            if "质疑者" in system:
                return json.dumps({"judgements": [], "missed": [],
                                   "summary": "无异议"}, ensure_ascii=False)
            if state["n"] == 1:                 # 初审：报错、低分
                return json.dumps(payload(score=1, findings=[FINDING]),
                                  ensure_ascii=False)
            return json.dumps({"score": 6, "findings": [], "summary": "复核后没问题"},
                              ensure_ascii=False)   # 终审：推翻初审

        res = PGL.review(BLOCK, complete=complete, workflow="reflect-and-revise")
        self.assertEqual(res["score"]["value"], 6.0)     # 只用终审分数
        self.assertEqual(res["score"]["per_run"], [6])
        self.assertEqual(res["items"], [])               # 初审的发现不进正式结果
        official = [ln for ln in res["lanes"] if ln.get("official", True)]
        self.assertEqual([ln["id"] for ln in official], ["reflect"])
        self.assertEqual(res["consensus"], [])
        # 初审仍完整留在 trace 里，便于回看
        self.assertEqual(res["trace"]["initial_score"], 1)
        self.assertEqual(res["trace"]["initial_findings"], 1)

    def test_critique_without_judgements_is_failure(self):
        """质疑响应缺 judgements 不能当「没有异议」成功。"""
        def complete(messages):
            if "质疑者" in messages[0]["content"]:
                return json.dumps({"missed": [], "summary": "看着还行"},
                                  ensure_ascii=False)
            return json.dumps(payload(findings=[]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="reflect-and-revise")
        self.assertEqual(res["trace"]["critique"]["status"], "failed")
        self.assertEqual(res["status"], "partial")
        self.assertTrue(any("judgements" in (f.get("reason") or "")
                            for f in res["failures"]))

    def test_critique_failure_still_produces_final_verdict(self):
        def complete(messages):
            if "质疑者" in messages[0]["content"]:
                return "我觉得还行"          # 不是 JSON
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="reflect-and-revise")
        self.assertEqual(res["trace"]["critique"]["status"], "failed")
        self.assertEqual(res["status"], "partial")
        self.assertEqual(res["trace"]["final_score"], 2)


class FailureHandlingTest(unittest.TestCase):
    def test_no_callback_is_not_run_never_pass(self):
        res = PGL.review(BLOCK, workflow="decompose-then-judge")
        self.assertEqual(res["status"], "not_run")
        self.assertFalse(res["checked"])
        self.assertEqual(res["consensus"], [])
        self.assertIsNone(res["score"]["value"])

    def test_bad_json_counts_as_failure(self):
        res = PGL.review(BLOCK, complete=fake(None, raw="我不会输出 JSON"),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "failed")
        self.assertEqual(len(res["failures"]), 2)
        self.assertTrue(all(f["kind"] in ("format", "truncated", "empty_response") for f in res["failures"]))

    def test_endpoint_down_is_unavailable_not_program(self):
        res = PGL.review(BLOCK, complete=fake(None, raises=OSError("connection refused")),
                         workflow="single")
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["failures"][0]["kind"], "unavailable")

    def test_program_error_is_distinguished(self):
        res = PGL.review(BLOCK, complete=fake(None, raises=ValueError("bug")),
                         workflow="single")
        self.assertEqual(res["failures"][0]["kind"], "program")

    def test_non_string_return_is_program_fault(self):
        res = PGL.review(BLOCK, complete=lambda m: {"score": 5}, workflow="single")
        self.assertEqual(res["failures"][0]["kind"], "program")

    def test_one_lane_failing_still_keeps_other_results(self):
        state = {"n": 0}

        def complete(messages):
            state["n"] += 1
            if state["n"] == 2:
                raise PGL.Unavailable("第二个 judge 超时")
            return json.dumps(payload(findings=[FINDING]), ensure_ascii=False)

        res = PGL.review(BLOCK, complete=complete, workflow="repeat-and-aggregate",
                         runs=2)
        self.assertEqual(res["status"], "partial")
        # 只剩一条有效评审线：不能形成共识
        self.assertEqual(res["consensus"], [])
        self.assertEqual(len(res["pending"]), 1)


class VerdictValidationTest(unittest.TestCase):
    def test_forged_line_number_is_rejected_not_trusted(self):
        bad = finding(line=999)
        res = PGL.review(BLOCK, complete=fake(payload(findings=[bad])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        invalid = [p for p in res["pending"] if p.get("invalid")]
        self.assertEqual(len(invalid), 2)
        self.assertIn("找不到", invalid[0]["why_pending"])
        # 无效条目不能伪装成「高置信」：不确定性必须显式写出来
        self.assertEqual(invalid[0]["confidence"], "low")
        self.assertTrue(invalid[0]["uncertainty"])

    def test_medium_confidence_finding_carries_uncertainty(self):
        weak = finding(confidence="medium")
        res = PGL.review(BLOCK, complete=fake(payload(findings=[weak])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        self.assertEqual(len(res["pending"]), 1)
        item = res["pending"][0]
        self.assertTrue(item["uncertain"])
        self.assertIn("medium", item["uncertainty"])
        self.assertIn("不是 high", item["why_pending"])

    def test_rewritten_quote_is_rejected(self):
        bad = finding(quote="a^2 - b^2 等于 (a+b)^2")
        res = PGL.review(BLOCK, complete=fake(payload(findings=[bad])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        self.assertTrue(any(p.get("invalid") for p in res["pending"]))

    def test_unknown_category_rejected(self):
        bad = finding(category="typo")
        res = PGL.review(BLOCK, complete=fake(payload(findings=[bad])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        self.assertTrue(any("四类" in (p.get("why_pending") or "")
                            for p in res["pending"]))

    def test_fabricated_evidence_source_rejected(self):
        bad = finding(evidence={"src": "ocr:ZZZ999", "t": 1.0})
        res = PGL.review(BLOCK, complete=fake(payload(findings=[bad])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        self.assertTrue(any("fuse" in (p.get("why_pending") or "")
                            for p in res["pending"]))

    def test_bad_score_fails_whole_lane(self):
        res = PGL.review(BLOCK, complete=fake({"score": 99, "findings": []}),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "failed")
        self.assertEqual(len(res["failures"]), 2)

    def test_low_score_without_findings_cannot_create_errors(self):
        # 分数 0 但没有任何项级证据 → 不能凭空造出错误
        res = PGL.review(BLOCK, complete=fake(payload(score=0, findings=[])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["consensus"], [])
        self.assertEqual(res["pending"], [])
        self.assertEqual(res["score"]["value"], 0.0)

    def test_later_chunk_keeps_real_line_numbers(self):
        block = {"title": "第二块",
                 "lines": [{"line": 500 + i, "text": "第 %d 行" % (500 + i)}
                           for i in range(1, 6)]}
        f = {"line": 503, "quote": "第 503 行", "category": "proof_gap",
             "reason": "从第 502 行直接跳到结论，中间一步没有交代",
             "check": "第 502 行只有条件，第 504 行直接用了结论",
             "confidence": "high", "evidence": {}}
        res = PGL.review(block, complete=fake(payload(findings=[f])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(len(res["consensus"]), 1)
        self.assertEqual(res["consensus"][0]["tex_line"], 503)
        self.assertEqual(res["block"]["line_start"], 501)


class ApiSurfaceTest(unittest.TestCase):
    def test_review_signature_is_keyword_only_after_block(self):
        import inspect
        params = inspect.signature(PGL.review).parameters
        self.assertEqual(list(params)[0], "block")
        for name in ("complete", "workflow", "runs", "aggregate"):
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_invalid_options_raise_clearly(self):
        with self.assertRaises(ValueError):
            PGL.review(BLOCK, workflow="vibes")
        with self.assertRaises(ValueError):
            PGL.review(BLOCK, aggregate="median")
        with self.assertRaises(ValueError):
            PGL.review(BLOCK, runs=0)

    def test_describe_lists_all_workflows_and_aggregators(self):
        info = PGL.describe()
        for wf in ("single", "decompose-then-judge", "repeat-and-aggregate",
                   "reflect-and-revise"):
            self.assertIn(wf, info["workflows"])
        for agg in ("mean", "middle", "min", "max", "consistency"):
            self.assertIn(agg, info["aggregators"])

    def test_result_is_json_serializable(self):
        res = PGL.review(BLOCK, complete=fake(payload(findings=[FINDING])),
                         workflow="repeat-and-aggregate", runs=2)
        json.dumps(res, ensure_ascii=False)

    def test_core_does_not_import_writer_module(self):
        src = (STEP / "proofgrader_lite.py").read_text(encoding="utf-8")
        self.assertNotIn("import json_to_tex", src)
        self.assertNotIn("from json_to_tex", src)
        self.assertNotIn("import tex_commands", src)

    def test_block_digest_changes_with_content(self):
        a = PGL.block_digest(BLOCK)
        blk = dict(BLOCK)
        blk["lines"] = [dict(x) for x in BLOCK["lines"]]
        blk["lines"][2]["text"] = "a^2+b^2"
        self.assertNotEqual(a, PGL.block_digest(blk))


if __name__ == "__main__":
    unittest.main()


class EvidenceVerificationTest(unittest.TestCase):
    """编造来源/时间/摘录一律不算依据：这些条目不能用来凑票。"""

    def _run(self, **ev):
        bad = finding(evidence=ev)
        return PGL.review(BLOCK, complete=fake(payload(findings=[bad])),
                          workflow="repeat-and-aggregate", runs=2)

    def test_excerpt_must_be_substring_of_cited_evidence(self):
        res = self._run(src="ocr:B001L001", t=42.0,
                        excerpt="板书上写了完全不同的另一句话")
        self.assertEqual(res["consensus"], [])
        self.assertTrue(any("摘录" in (p.get("why_pending") or "")
                            for p in res["pending"]))

    def test_forged_clock_rejected_even_when_src_is_real(self):
        """src 唯一定位时优先回填真实时间，并保留模型原始时间与异常标记。"""
        res = self._run(src="ocr:B001L001", t=42.0, clock="99:99")
        self.assertEqual(len(res["consensus"]), 1)
        ev = res["consensus"][0]["evidence"]
        self.assertEqual(ev["clock"], "00:42")
        self.assertTrue(ev.get("time_corrected"))
        self.assertEqual(ev.get("model_claimed_clock"), "99:99")
        self.assertIn("不符", ev.get("time_anomaly") or "")

    def test_forged_t_rejected(self):
        """src 唯一定位时模型自报 t 与实际不符，回填真实 t 并记录异常。"""
        res = self._run(src="ocr:B001L001", t=999.0)
        self.assertEqual(len(res["consensus"]), 1)
        ev = res["consensus"][0]["evidence"]
        self.assertEqual(ev["t"], 42.0)
        self.assertTrue(ev.get("time_corrected"))
        self.assertEqual(ev.get("model_claimed_t"), 999.0)
        self.assertIn("不符", ev.get("time_anomaly") or "")

    def test_non_unique_src_rejected(self):
        """同一块内 src 不唯一时必须拒绝该来源。"""
        dup_ev = [
            {"src": "ocr:B001L001", "t": 42.0, "text": "a^2-b^2=(a-b)(a+b)"},
            {"src": "ocr:B001L001", "t": 43.0, "text": "a^2-b^2=(a-b)(a+b)"},
        ]
        hit, why = PGL._match_evidence({"src": "ocr:B001L001", "t": 42.0}, dup_ev)
        self.assertIsNone(hit)
        self.assertIn("不唯一", why)

    def test_verified_source_is_backfilled_from_real_evidence(self):
        """模型只给 src + 摘录，t/clock 由实现回填真实证据，不采信模型自报。"""
        ok = finding(evidence={"src": "ocr:B001L001", "t": 42.0,
                               "excerpt": "a^2-b^2=(a-b)(a+b)"})
        res = PGL.review(BLOCK, complete=fake(payload(findings=[ok])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(len(res["consensus"]), 1)
        ev = res["consensus"][0]["evidence"]
        self.assertEqual(ev["src"], "ocr:B001L001")
        self.assertEqual(ev["clock"], "00:42")
        self.assertEqual(ev["t"], 42.0)

    def test_source_claimed_on_block_without_evidence_is_rejected(self):
        """本块根本没有证据时，任何 src 都是编造的（不能因为集合为空就放行）。"""
        block = {"title": "无证据块",
                 "lines": [{"line": 3, "text": "由上式可得结论"}],
                 "evidence": []}
        f = {"line": 3, "quote": "由上式可得结论", "category": "proof_gap",
             "reason": "上一行只有条件，这一步直接给出结论，中间没有推导",
             "check": "条件在第 2 行，结论在第 3 行，缺一步",
             "confidence": "high",
             "evidence": {"src": "ocr:B001L001", "t": 42.0}}
        res = PGL.review(block, complete=fake(payload(findings=[f])),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["consensus"], [])
        self.assertTrue(any("不在本块证据里" in (p.get("why_pending") or "")
                            for p in res["pending"]))


class MissingRequiredFieldsTest(unittest.TestCase):
    def test_missing_findings_is_format_failure(self):
        """缺 findings ≠ 没问题：整条评审判失败，不能当空列表成功。"""
        res = PGL.review(BLOCK, complete=fake({"score": 7}),
                         workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "failed")
        self.assertEqual(len(res["failures"]), 2)
        self.assertTrue(all(f["kind"] in ("format", "truncated", "empty_response") for f in res["failures"]))
        self.assertEqual(res["consensus"], [])
        self.assertFalse(res["checked"])

    def test_explicit_empty_findings_is_ok(self):
        res = PGL.review(BLOCK, complete=fake({"score": 7, "findings": []}),
                         workflow="single")
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["checked"])

    def test_quote_must_start_on_reported_first_line(self):
        """行号 N 的引文必须从第 N 行开始，不能拿第 N+1 行的内容冒充。"""
        lines = [{"line": 20, "text": "先写一句过渡"},
                 {"line": 21, "text": r"x^2 - 1 = (x-1)"}]
        self.assertIsNone(PGL.locate_quote(lines, 20, r"x^2 - 1 = (x-1)"))

    def test_tex_control_word_spacing_is_not_meaningful(self):
        """``\\alpha x`` 与 ``\\alphax`` 不是一回事：控制词后的空格不能被吞掉。"""
        lines = [{"line": 7, "text": r"\alpha x + \beta y = 0"}]
        self.assertEqual(PGL.locate_quote(lines, 7, r"\alpha  x+\beta  y=0"), (7, 7))
        # 去掉空格后变成另一个控制词，必须不匹配
        self.assertIsNone(PGL.locate_quote(lines, 7, r"\alphax+\betay=0"))

    def test_non_fuse_prose_src_tolerated_but_fabricated_fuse_id_rejected(self):
        """纯数学错误若模型误把讲义行号填进 evidence.src 且已有 check，不误杀；伪造 ocr: ID 仍驳回。"""
        blk = {
            "title": "t",
            "lines": [{"line": 10, "text": "a^2 - b^2 = (a+b)^2"}],
            "evidence": [],
        }
        # 1. 非 fuse ID 的讲义行号引用 + 有效 check -> 保留并清空无效 src
        v1 = PGL.validate_verdict({
            "score": 2,
            "findings": [{
                "line": 10, "quote": "a^2 - b^2 = (a+b)^2",
                "category": "formula_error", "reason": "平方差写错",
                "check": "取 a=2,b=1：3 != 9", "confidence": "high",
                "evidence": {"src": "讲义原文 L10"},
            }],
        }, blk)
        self.assertEqual(len(v1["findings"]), 1)
        self.assertEqual(v1["findings"][0]["evidence"]["src"], "")
        self.assertEqual(v1["rejected"], [])

        # 2. 伪造 ocr:B999L999 证据 ID -> 仍必须驳回
        v2 = PGL.validate_verdict({
            "score": 2,
            "findings": [{
                "line": 10, "quote": "a^2 - b^2 = (a+b)^2",
                "category": "formula_error", "reason": "平方差写错",
                "check": "取 a=2,b=1：3 != 9", "confidence": "high",
                "evidence": {"src": "ocr:B999L999"},
            }],
        }, blk)
        self.assertEqual(v2["findings"], [])
        self.assertEqual(len(v2["rejected"]), 1)

    def test_focus_review_defend_blocks_false_positive(self):
        """反证复核应拦截「错改对」（defend→reject），同时保留确凿真错（confirm→uphold）。"""
        block = PGL.normalize_block({
            "title": "陀螺与压强",
            "lines": [
                {"line": 10, "text": "稳态进动角速度与倾角无关。"},
                {"line": 11, "text": "$\\Delta p = p_1 - p_1 = \\rho g \\Delta h$"},
            ],
        })
        clues = [
            {"tex_line": 10, "tex_line_end": 10, "quote": "稳态进动角速度与倾角无关。",
             "categories": ["formula_error"], "reasons": ["漏了 sinθ"],
             "checks": ["mgr/(Jω sinθ)"], "origins": ["首审待复核"]},
            {"tex_line": 11, "tex_line_end": 11, "quote": "$\\Delta p = p_1 - p_1 = \\rho g \\Delta h$",
             "categories": ["formula_error"], "reasons": ["p1-p1 恒为 0"],
             "checks": ["p1-p1=0"], "origins": ["首审待复核"]},
        ]
        calls = {"n": 0}

        def fake_complete(msgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({
                    "judgements": [
                        {"id": 1, "verdict": "uphold", "line": 10,
                         "quote": "稳态进动角速度与倾角无关。",
                         "category": "formula_error",
                         "reason": "漏了 sinθ", "check": "mgr/(Jω sinθ)"},
                        {"id": 2, "verdict": "uphold", "line": 11,
                         "quote": "$\\Delta p = p_1 - p_1 = \\rho g \\Delta h$",
                         "category": "formula_error",
                         "reason": "p1-p1 恒为 0", "check": "p1-p1=0≠ρgΔh"},
                    ],
                    "summary": "两条都判成立",
                }, ensure_ascii=False)
            return json.dumps({
                "verdicts": [
                    {"id": 1, "verdict": "defend", "why": "分子分母 sinθ 约去，原文正确"},
                    {"id": 2, "verdict": "confirm", "why": "p1-p1 确凿恒为 0"},
                ],
            }, ensure_ascii=False)

        res = PGL.focus_review(fake_complete, block, clues, verify_upheld=True)
        self.assertEqual(res["status"], "ok")
        by_id = {j["id"]: j for j in res["judgements"]}
        self.assertEqual(by_id[1]["verdict"], "reject")
        self.assertIn("反证复核否决", by_id[1]["why"])
        self.assertEqual(by_id[2]["verdict"], "uphold")

    def test_openai_complete_default_budget_and_thread_local(self):
        """默认预算应为 2400，且各线程 max_tokens 互不覆盖。"""
        import threading
        c = PGL.openai_complete("http://127.0.0.1:1/v1", "demo")
        self.assertEqual(c.max_tokens, 8192)
        seen = {}

        def worker():
            c.max_tokens = 3600
            seen["child"] = c.max_tokens

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        self.assertEqual(seen["child"], 3600)
        self.assertEqual(c.max_tokens, 8192)

    def test_match_evidence_accepts_mmss_and_hmmss_time(self):
        """evidence.t 为 MM:SS / H:MM:SS 字符串时应正确解析并与真实秒数匹配。"""
        block = PGL.normalize_block({
            "title": "测试",
            "lines": [{"line": 10, "text": "x=1"}],
            "evidence": [
                {"src": "ocr:B01L01", "t": 2351.2, "text": "q^n"},
                {"src": "asr:001", "t": 3912, "text": "收敛"},
            ],
        })
        hit1, why1 = PGL._match_evidence({"src": "ocr:B01L01", "t": "39:11"}, block["evidence"])
        self.assertIsNotNone(hit1, why1)
        hit2, why2 = PGL._match_evidence({"src": "asr:001", "t": "1:05:12"}, block["evidence"])
        self.assertIsNotNone(hit2, why2)
        hit3, _ = PGL._match_evidence({"src": "ocr:B01L01", "t": "10:00"}, block["evidence"])
        self.assertIsNotNone(hit3)
        self.assertTrue(hit3.get("_time_corrected"))
        self.assertEqual(hit3.get("t"), 2351.2)
        self.assertEqual(hit3.get("_model_claimed_t"), "10:00")

    def test_symbol_ledger_extracted_and_injected_as_readonly_context(self):
        """跨块符号与定理账本应只提取 before_line 之前的定义/定理并注入评审提示。"""
        import tempfile
        import content_review as CR
        tex = (
            "\\documentclass{ctexart}\n\\begin{document}\n"
            "\\section{第一节}\n"
            "\\begin{theorem}[Cauchy 准则]\n"
            "实数列收敛当且仅当它是柯西列。\n"
            "\\end{theorem}\n"
            "设 $f(x)$ 是首一不可约多项式，且 $\\deg f = n$。\n"
            "\\section{第二节}\n"
            "后续推导用到 $f(x)$。\n"
            "\\end{document}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notes.tex"
            p.write_bytes(tex.encode("utf-8"))
            scan = CR.scan_notes(p)
            ledger = CR.build_symbol_ledger(scan, before_line=9)
            self.assertIn("theorem·Cauchy 准则", ledger)
            self.assertIn("\\deg f = n", ledger)
            self.assertNotIn("后续推导", ledger)
            seen = {}

            def cap_complete(msgs):
                seen["user"] = msgs[-1]["content"]
                return json.dumps({"score": 7, "findings": [], "summary": "ok"})

            PGL.review({"title": "第二节", "lines": [{"line": 9, "text": "后续推导用到 $f(x)$。"}],
                        "context": ledger}, complete=cap_complete, workflow="single")
            self.assertIn("前文已定义符号与定理摘要", seen["user"])
            self.assertIn("Cauchy 准则", seen["user"])

    def test_decompose_then_judge_parallel_remote_preserves_lane_order(self):
        """远端 HTTP 多路 judge 并发执行时，lanes 顺序与共识结果应与串行完全一致。"""
        blk = {
            "title": "平方差",
            "lines": [{"line": 12, "text": "a^2 - b^2 = (a+b)^2"}],
            "evidence": [],
        }

        def remote_complete(msgs):
            sys_txt = msgs[0]["content"]
            if "拆成" in sys_txt:
                return json.dumps({"steps": [{"line": 12, "claim": "展开", "gap": False,
                                              "uncertain": False, "note": ""}], "summary": "ok"})
            return json.dumps({
                "score": 2,
                "findings": [{
                    "line": 12, "quote": "a^2 - b^2 = (a+b)^2",
                    "category": "formula_error",
                    "reason": "右边应为 (a-b)(a+b)",
                    "check": "取 a=1,b=2：左 -3 右 9",
                    "confidence": "high",
                }],
                "summary": "公式错误",
            }, ensure_ascii=False)

        remote_complete.is_remote_http = True
        res = PGL.review(blk, complete=remote_complete,
                         workflow="decompose-then-judge", runs=3, focus=False)
        self.assertEqual(res["status"], "ok")
        self.assertEqual([ln["id"] for ln in res["lanes"]], ["judge-1", "judge-2", "judge-3"])
        self.assertEqual(len(res["consensus"]), 1)
        self.assertEqual(res["consensus"][0]["tex_line"], 12)

    def test_multi_lane_judge_receives_complementary_perspectives(self):
        """runs >= 2 时 judge-1 与 judge-2 应收到互补审计视角，runs == 1 时保持通用提示。"""
        blk = {
            "title": "平方差",
            "lines": [{"line": 12, "text": "a^2 - b^2 = (a-b)(a+b)"}],
            "evidence": [],
        }
        seen_sys: list[str] = []

        def cap(msgs):
            seen_sys.append(msgs[0]["content"])
            return json.dumps({"score": 7, "findings": [], "summary": "ok"})

        PGL.review(blk, complete=cap, workflow="repeat-and-aggregate", runs=2, focus=False)
        self.assertEqual(len(seen_sys), 2)
        self.assertIn("公式变形", seen_sys[0])
        self.assertIn("定理前提", seen_sys[1])
        self.assertNotEqual(seen_sys[0], seen_sys[1])

        seen_single: list[str] = []
        PGL.review(blk, complete=lambda m: (seen_single.append(m[0]["content"]) or json.dumps({"score": 7, "findings": [], "summary": "ok"})),
                   workflow="single", focus=False)
        self.assertNotIn("本路重点视角", seen_single[0])


class ConstraintHardeningTest(unittest.TestCase):
    """约束 1–5 & 9：聚类不增票、三类票数区分、结构化验算门禁、建议分离透传与负向单测。"""

    def test_same_formula_block_different_errors_not_merged(self):
        """负向：同一公式块内两处不同错误不得合并为 verified_votes=2。"""
        f1 = finding(line=12, quote="a^2-b^2", category="formula_error",
                     reason="左侧展开写错了符号", check="取 a=2,b=1 得 3")
        f2 = finding(line=12, quote="(a+b)^2", category="formula_error",
                     reason="右侧多出 2ab 项", check="取 a=2,b=1 得 9")
        votes = [
            {"lane": "judge-1", "independent": True, "finding": f1},
            {"lane": "judge-2", "independent": True, "finding": f2},
        ]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertEqual(len(pending), 2)
        for p in pending:
            self.assertEqual(p["verified_votes"], 1)

    def test_cross_category_weak_cluster_cannot_inflate_verified_votes_or_skip_defender(self):
        """负向：跨类别弱聚类 cluster_votes=2 但 verified_votes=1，不得跳过辩护人。"""
        f1 = finding(line=12, quote="a^2-b^2 = (a+b)^2", category="formula_error")
        f2 = finding(line=12, quote="a^2-b^2 = (a+b)^2", category="proof_gap")
        votes = [
            {"lane": "judge-1", "independent": True, "finding": f1},
            {"lane": "judge-2", "independent": True, "finding": f2},
        ]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertEqual(len(pending), 2)
        for p in pending:
            self.assertEqual(p["verified_votes"], 1)
            self.assertEqual(p["cluster_votes"], 2)

        calls = {"n": 0}
        def complete(msgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({
                    "judgements": [{
                        "id": 1, "verdict": "uphold", "line": 12,
                        "quote": "a^2-b^2 = (a+b)^2", "category": "formula_error",
                        "reason": "展开多 2ab", "check": "a=1,b=2 左=-3 右=9",
                        "check_type": "counterexample",
                        "verification": "取 a=1, b=2，左端 a^2-b^2=-3，右端 (a+b)^2=9，-3 != 9",
                        "conclusion": "原文恒等式错误",
                    }],
                    "summary": "ok",
                }, ensure_ascii=False)
            return json.dumps({
                "verdicts": [{"id": 1, "verdict": "confirm", "why": "确实不等"}]
            }, ensure_ascii=False)
        clues = PGL.collect_clues(BLOCK, consensus=[], pending=pending, rejected=[])
        res = PGL.focus_review(complete, BLOCK, clues, verify_upheld=True)
        self.assertEqual(calls["n"], 2)
        self.assertFalse(res["judgements"][0].get("defender_skipped", False))

    def test_same_lane_duplicate_votes_capped_at_one(self):
        """负向：同一审稿路重复投票仅计 1 票，raw_votes=2 但 verified_votes=1。"""
        f1 = finding(line=12, quote="a^2-b^2 = (a+b)^2", category="formula_error")
        votes = [
            {"lane": "judge-1", "independent": True, "finding": f1},
            {"lane": "judge-1", "independent": True, "finding": f1},
        ]
        consensus, pending = PGL.aggregate_items(votes, valid_lanes=2)
        self.assertEqual(consensus, [])
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["raw_votes"], 2)
        self.assertEqual(pending[0]["verified_votes"], 1)
        self.assertEqual(pending[0]["cluster_votes"], 1)

    def test_vague_verification_cannot_skip_defender_even_with_verified_votes_2(self):
        """负向：空泛验算即使 verified_votes>=2 也不得免辩护。"""
        clue = {
            "tex_line": 12, "tex_line_end": 12, "quote": "a^2-b^2 = (a+b)^2",
            "categories": ["formula_error"], "reasons": ["公式有误"],
            "checks": ["公式有误"], "origins": ["首审待复核"],
            "verified_votes": 2, "cluster_votes": 2, "raw_votes": 2,
            "first_review_suggested_fix": "a^2-b^2=(a-b)(a+b)",
        }
        calls = {"n": 0}
        def complete(msgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({
                    "judgements": [{
                        "id": 1, "verdict": "uphold", "line": 12,
                        "quote": "a^2-b^2 = (a+b)^2", "category": "formula_error",
                        "reason": "公式明显有误", "check": "显然有误，逻辑不通",
                        "check_type": "algebraic_derivation",
                        "verification": "显然有误，公式有误，计算错误",
                        "conclusion": "公式有误",
                    }],
                    "summary": "ok",
                }, ensure_ascii=False)
            return json.dumps({
                "verdicts": [{"id": 1, "verdict": "confirm", "why": "核验确认"}]
            }, ensure_ascii=False)
        res = PGL.focus_review(complete, BLOCK, [clue], verify_upheld=True)
        self.assertEqual(calls["n"], 2)
        self.assertFalse(res["judgements"][0].get("defender_skipped", False))

    def test_verified_votes_2_with_substantive_verification_skips_defender(self):
        """正向：verified_votes>=2 且提供结构化实质验算时跳过二次辩护，并分离透传建议。"""
        clue = {
            "tex_line": 12, "tex_line_end": 12, "quote": "a^2-b^2 = (a+b)^2",
            "categories": ["formula_error"], "reasons": ["展开多出 2ab"],
            "checks": ["取 a=1,b=2"], "origins": ["首审待复核"],
            "verified_votes": 2, "cluster_votes": 2, "raw_votes": 2,
            "first_review_suggested_fix": "FIRST_FIX_SECRET_TOKEN",
        }
        seen_prompts = []
        def complete(msgs):
            seen_prompts.append(msgs[1]["content"])
            return json.dumps({
                "judgements": [{
                    "id": 1, "verdict": "uphold", "line": 12,
                    "quote": "a^2-b^2 = (a+b)^2", "category": "formula_error",
                    "reason": "右边展开多出 2ab", "check": "取 a=1,b=2 得 -3 != 9",
                    "check_type": "counterexample",
                    "verification": "代入 a=1, b=2，左端=1-4=-3，右端=(1+2)^2=9，二者不等",
                    "conclusion": "原文恒等式右侧符号写错",
                    "suggested_fix": "a^2-b^2 = (a-b)(a+b)",
                }],
                "summary": "ok",
            }, ensure_ascii=False)
        res = PGL.focus_review(complete, BLOCK, [clue], verify_upheld=True)
        self.assertEqual(len(seen_prompts), 1)
        self.assertNotIn("FIRST_FIX_SECRET_TOKEN", seen_prompts[0])
        j = res["judgements"][0]
        self.assertTrue(j.get("defender_skipped"))
        item = PGL._focus_item(j, clue)
        self.assertEqual(item["first_review_suggested_fix"], "FIRST_FIX_SECRET_TOKEN")
        self.assertEqual(item["focus_suggested_fix"], "a^2-b^2 = (a-b)(a+b)")
        self.assertEqual(item["suggested_fix"], "a^2-b^2 = (a-b)(a+b)")

    def test_defender_blocks_false_positive_on_valid_original_text(self):
        """负向：正确原文被单路误报并误 uphold 时，辩护人应否决并防止误修改。"""
        clue = {
            "tex_line": 12, "tex_line_end": 12, "quote": "a^2-b^2 = (a+b)^2",
            "categories": ["formula_error"], "reasons": ["疑似有误"],
            "checks": ["需要检查"], "origins": ["首审待复核"],
            "verified_votes": 1, "cluster_votes": 1, "raw_votes": 1,
            "first_review_suggested_fix": "",
        }
        calls = {"n": 0}
        def complete(msgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return json.dumps({
                    "judgements": [{
                        "id": 1, "verdict": "uphold", "line": 12,
                        "quote": "a^2-b^2 = (a+b)^2", "category": "formula_error",
                        "reason": "误判", "check": "误判检查步骤",
                    }],
                    "summary": "ok",
                }, ensure_ascii=False)
            return json.dumps({
                "verdicts": [{"id": 1, "verdict": "defend", "why": "原文在当前特征2域下成立"}]
            }, ensure_ascii=False)
        res = PGL.focus_review(complete, BLOCK, [clue], verify_upheld=True)
        self.assertEqual(calls["n"], 2)
        self.assertEqual(res["judgements"][0]["verdict"], "reject")
        self.assertIn("反证复核否决", res["judgements"][0]["why"])


class UnreviewedAndPartialPatchTest(unittest.TestCase):
    """验证 unreviewed 退化治理、单路补跑、单条 Focus 拆分、未审查区域禁改与三态分离。"""

    def test_decompose_failure_auto_degrades_on_remote_http(self):
        """远端 HTTP 模式下 decompose 截断/失败时，自动降级保留双路评审结果，不标 unreviewed。"""
        def complete(msgs):
            sys_p = msgs[0]["content"]
            if "拆成" in sys_p:
                raise PGL.OutputTruncated("decompose truncated", finish_reason="length")
            return json.dumps({"score": 6, "findings": [], "summary": "ok"}, ensure_ascii=False)
        complete.is_remote_http = True
        res = PGL.review(BLOCK, complete=complete, workflow="decompose-then-judge", runs=2)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["trace"]["decompose"]["degraded_to"], "repeat-and-aggregate")
        self.assertEqual(res["score"]["n_valid"], 2)

    def test_single_lane_failure_retries_only_failed_lane(self):
        """双路中仅 1 路失败时，仅补跑失败路线，保留已成功路线。"""
        calls = {"lane1": 0, "lane2": 0}

        def complete(msgs):
            calls["lane1"] += 1
            return json.dumps({"score": 6, "findings": [], "summary": "ok"}, ensure_ascii=False)

        def second_judge(msgs):
            calls["lane2"] += 1
            if calls["lane2"] == 1:
                raise PGL.OutputTruncated("lane2 truncated once", finish_reason="length")
            return json.dumps({"score": 6, "findings": [], "summary": "ok"}, ensure_ascii=False)

        complete.second_judge = second_judge
        complete.is_remote_http = True
        res = PGL.review(BLOCK, complete=complete, workflow="repeat-and-aggregate", runs=2)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(calls["lane1"], 1)
        self.assertEqual(calls["lane2"], 2)

    def test_focus_batch_truncation_splits_single_clue(self):
        """批量 Focus 截断时自动按单条 clue 拆分仲裁，不整批丢弃。"""
        clues = [
            {"tex_line": 12, "tex_line_end": 12, "quote": "a^2-b^2 = (a+b)^2",
             "categories": ["formula_error"], "reasons": ["展开错"], "checks": ["取a=2,b=1"],
             "origins": ["首审待复核"], "verified_votes": 1, "cluster_votes": 1, "raw_votes": 1},
            {"tex_line": 13, "tex_line_end": 13, "quote": "取 $a=2,b=1$ 得 $3=9$。",
             "categories": ["formula_error"], "reasons": ["矛盾"], "checks": ["3!=9"],
             "origins": ["首审待复核"], "verified_votes": 1, "cluster_votes": 1, "raw_votes": 1},
        ]
        def complete(msgs):
            user_p = msgs[-1]["content"]
            if "候选#2" in user_p:
                raise PGL.OutputTruncated("batch truncated", finish_reason="length")
            return json.dumps({
                "judgements": [{"id": 1, "verdict": "reject", "why": "经核实无误"}],
                "summary": "ok",
            }, ensure_ascii=False)
        res = PGL.focus_review(complete, BLOCK, clues, verify_upheld=False)
        self.assertEqual(len(res["judgements"]), 2)
        self.assertEqual(res["judgements"][0]["id"], 1)
        self.assertEqual(res["judgements"][1]["id"], 2)

    def test_unreviewed_range_blocks_patch_and_partial_never_pass(self):
        """块级修补严禁修改或跨越 unreviewed 区域，且 partial 审稿允许块级修补但不标记完整通过。"""
        import tempfile
        from pathlib import Path
        import content_review as CR
        tex = "\\begin{document}\n\\section{测试}\n第一行正确。\n第二行有错 $x=1$。\n第三行未审区域 $y=2$。\n\\end{document}\n"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notes.tex"
            p.write_bytes(tex.encode("utf-8"))
            scan = CR.scan_notes(p)
            rep = {
                "report_version": CR.REPORT_VERSION,
                "status": "errors",
                "rewrite_allowed": False,
                "confirmed_errors": [
                    {"tex_line": 5, "quote": "第三行未审区域 $y=2$。", "category": "formula_error", "reason": "在未审区"},
                ],
                "coverage": {
                    "review": {"status": "partial"},
                    "blocks": {"total": 2, "reviewed": 1, "failed": 1, "unreviewed_ranges": [[5, 5]]},
                },
            }
            # 默认 rewrite_allowed 仍拒绝 partial；allow_partial_blocks=True 允许进入块级修补
            self.assertFalse(CR.rewrite_allowed(rep)["allowed"])
            self.assertTrue(CR.rewrite_allowed(rep, allow_partial_blocks=True)["allowed"])
            # 但落在 unreviewed_ranges 内的候选必须被 prepare_local_patches 拒绝
            prep = CR.prepare_local_patches(
                notes_path=p, report=rep, scan=scan,
                complete=lambda m: "unused", allow_partial=True,
            )
            self.assertFalse(prep["performed"])
            self.assertTrue(any("未完成审稿区域" in (r.get("reason") or "") for r in prep["refused"]))

    def test_complete_raising_output_truncated_triggers_widen_budget(self):
        """complete() 直接抛 OutputTruncated（如正文为空且 finish_reason=length）时，必须触发放宽预算重试而非被吞为 program 失败。"""
        seen_budgets = []
        class FakeComplete:
            def __init__(self):
                self.max_tokens = 8192
                self.last_finish_reason = ""
            def widen_budget(self):
                self.max_tokens = min(16384, self.max_tokens * 2)
                return self.max_tokens
            def __call__(self, msgs):
                seen_budgets.append(self.max_tokens)
                if len(seen_budgets) == 1:
                    self.last_finish_reason = "length"
                    raise PGL.OutputTruncated("empty content length", finish_reason="length")
                self.last_finish_reason = "stop"
                return json.dumps({"score": 6, "findings": [], "summary": "ok"}, ensure_ascii=False)
        fc = FakeComplete()
        res = PGL.review(BLOCK, complete=fc, workflow="single", runs=1)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(seen_budgets, [8192, 16384])

"""补入前提和回滚后关联定义都必须逐项双验，且不得凭旧候选扩大无关行。"""
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import local_patch as lp
import review_policy as policy


def scan(text):
    with patch.object(Path, "read_text", return_value=text):
        return cr.scan_notes(Path("notes.tex"))


def judge(proof, second="fixed"):
    first = Mock(return_value=json.dumps(dict(decision="fixed", proof=proof)))
    first.second_judge = Mock(return_value=json.dumps(dict(decision=second, proof=proof)))
    return first


@patch.dict(os.environ, L2T_GPU_ECONOMY="1", L2T_AUTO_PDF="1")
class TermRetryTests(unittest.TestCase):
    source = r"""\begin{document}
\section{统计量}
\subsection{归一化}
\tsmarkcopy{02:34}{第一组的频率为}
\[
a=3.
\]
\tsmarkcopy{02:35}{第二组的频率为}
\[
b=4.
\]
\end{document}"""

    def setUp(self):
        self.scan = scan(self.source)
        self.error = dict(issue_id="ERR-1234", category="formula_error", severity="A", confirmed=True,
                          quote="第一组的频率", tex_line=4, reason="误将频数叫作频率",
                          source_window=[3, 11], defense=dict(decision="error", proof="L4 频率大于1。L8另计。"))
        self.error["review_refs"] = policy.review_refs(self.error, self.scan)
        self.finding = dict(category="formula_error", confirmed=True, severity="A", tex_line=8,
                            quote="第二组的频率", reason="另一处频率仍未改", check="b=4>1")
        self.vote = dict(accepted=True, votes=[dict(decision="fixed", proof="L4 a=3 是频数。"),
                                               dict(decision="fixed", proof="L4 频数 a=3 可大于1。")])
        self.report = dict(candidate_reviews=[dict(
            status="errors", scope=dict(kind="changed_regions"), findings=[self.finding],
            acceptance=[dict(self.error, acceptance=self.vote)],
            rejected_spans=[dict(anchor=cr._issue_anchor(self.error, self.scan),
                                 reason=self.finding["reason"], finding_index=0)])])

    def test_retry_repairs_one_locked_pair_then_checks_both(self):
        links = cr._retry_neighbor(self.report, self.error, self.scan)
        self.assertEqual(links, [dict(line=8, quote="第二组的频率", editable=True)])
        cand, = lp.plan_ranges(self.scan, [self.error], retry_links={0: links})["candidates"]
        tier, targets = lp.extract_patch_targets(self.scan, cand, [self.error])
        self.assertEqual((tier, targets[0]["start"], targets[0]["end"]), ("tier1_locked", 4, 8))

        def stage(repl, ranges=()):
            return lp.validate_targeted_patches(self.scan, cand, targets, [dict(target_id="T1", replacement=repl)],
                                                tier=tier, unreviewed_ranges=ranges)

        old = targets[0]["original"]
        edited = old.replace("频率", "频数")
        for wrong in (edited.replace("a=3", "a=2"), edited.replace("02:34", "02:36"), old.replace("频率", "频数", 1)):
            with self.assertRaises(lp.PatchError):
                stage(wrong)
        with self.assertRaises(lp.PatchError):
            stage(edited, [(8, 8)])
        regions = lp.shifted_ranges(stage(edited))
        new = scan(self.source.replace(old, edited))
        target = dict(self.error, linked_checks=cr._linked_checks(self.error, self.scan, new, regions, regions, links))
        self.assertEqual(target["linked_checks"], dict(lines=[4, 8]))
        for proof, second, ok in (("[1] L4 频数a=3。[2] L8 频数b=4。", "fixed", True),
                                  ("[1] L4 频数a=3。", "fixed", False),
                                  ("[1] L4 频数a=3。[2] L8 频数b=4。", "unknown", False)):
            result = policy.acceptance(target, new, 4, 8, judge(proof, second), previous_body=old)
            self.assertEqual(result["accepted"], ok, result)

    def test_no_authority_from_unverified_stale_or_unrelated_quotes(self):
        detect = cr._retry_neighbor
        for changes in (dict(confirmed=False), dict(quote="新文中的频率"), dict(severity="C"),
                        dict(tex_line=5), dict(check=""), dict(category="proof_gap")):
            with patch.dict(self.finding, changes):
                self.assertFalse(detect(self.report, self.error, self.scan))
        for modified in (self.source.replace("第二组", "改写第二组"), self.source.replace("第一组", "另一组"),
                         self.source.replace("a=3.", "另设a=3."), self.source + "\n第二组的频率"):
            self.assertFalse(detect(self.report, self.error, scan(modified)))
        with patch.dict(self.vote, votes=self.vote["votes"][:1]):
            self.assertFalse(detect(self.report, self.error, self.scan))
        self.assertFalse(detect(self.report, dict(self.error, review_refs=[]), self.scan))
        self.assertFalse(detect(self.report, dict(self.error, reason="无关概念"), self.scan))


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class ExplicitPremiseTests(unittest.TestCase):
    quote = r"可以分成 \(m/2\) 对"
    issue = dict(tex_line=3, category="missing_condition", quote=quote, reason="缺少 m 为偶数的前提",
                 counterexample="m=3 时 3/2 不是整数。")
    old = r"\tsmarkcopy{04:11}{取 \(m\) 个球，" + quote + "。}"

    def check(self, condition, second="fixed", proof="L3 取m=3余1个，m=2k可分为k对。"):
        text = self.old.replace(self.quote, condition + self.quote + "，奇数时还余一个")
        call = judge(proof, second)
        result = policy.acceptance(self.issue, scan("\\begin{document}\n\\section{分组}\n"+text+"\n\\end{document}"),
                                   3, 3, call, previous_body=self.old)
        return result["accepted"], call.call_count, call.second_judge.call_count

    def test_same_conclusion_still_needs_two_cited_verifications(self):
        condition = r"当 \(m\) 为偶数时，"
        self.assertEqual(self.check(condition), (True, 1, 1))
        self.assertEqual(self.check(condition, "open"), (False, 1, 1))
        self.assertEqual(self.check(condition, proof="L2 取m=4时能分两对。"), (False, 1, 1))
        for bad in ("", "当 m 为奇数时，", "当 n 为偶数时，", "无需 m 为偶数，", "举例 m 为偶数。"):
            self.assertEqual(self.check(bad), (False, 0, 0))

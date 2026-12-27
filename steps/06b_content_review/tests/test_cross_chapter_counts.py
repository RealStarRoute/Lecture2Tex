"""跨章计数复核只读，不能向另一节授予写权限。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import review_policy as policy


def scan(text):
    with patch.object(Path, "read_text", return_value=text):
        return review.scan_notes(Path("notes.tex"))


def judge(proof, decision="fixed"):
    return Mock(return_value=json.dumps(dict(proof=proof, decision=decision), ensure_ascii=False))


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class CrossChapterCounts(unittest.TestCase):
    source = r"""\begin{document}
\section{参数计数}
\tsmarkcopy{0:11}{若矩阵的秩等于一，则消去一列，此时自由度为 \(1\)。}
% packets: 3-6
\section{求解}
\subsection{参数个数}
\tsmarkcopy{0:11}{仍有三个未知量。}
\tsmarkcopy{0:13}{设线性方程组相容。}
\tsmarkcopy{0:14}{当矩阵的秩等于一时，只有一个自由度。}
\tsmarkcopy{0:15}{当矩阵的秩等于二时，余下一个变量。}
\end{document}"""
    edited = source.replace(r"\(1\)", r"\(2\)")
    resolved = edited.replace("只有一个", "只有两个")
    issue = dict(tex_line=3, quote=r"自由度为 \(1\)", category="formula_error", reason="计数有误")
    complete = "[1] L3 三个未知量消去一列，3-1=2。[2] L9 变量数减秩，3-1=2。"

    def verify(self, text, primary, cache=None):
        return policy.acceptance(self.issue, scan(text), 3, 3, primary,
                                 previous_body=self.source.splitlines()[2], verified=cache)

    def test_both_blocks_see_the_counterpart_but_not_as_a_local_reference(self):
        s = scan(self.source)
        def context(start, end):
            return review._review_context(s, [dict(line=n, text=s["lines"][n-1])
                                               for n in range(start, end+1)])
        self.assertIn("L3", context(5, 10))
        for ref in ("L8", "L9", "L10"):
            self.assertIn(ref, context(2, 3))
        row = dict(self.issue, check="3-1=2", confirmed=True)
        model = judge("L3 有 3-1=2 个参数，和 L9 的说明冲突。", "error")
        policy.challenge(row, {}, model, scan=s)
        self.assertLess(row["source_window"][1], 5)
        self.assertNotIn("L9", json.loads(model.call_args.args[0][1]["content"])["原稿逐行复核"])
        row["review_refs"] = policy.review_refs(row, s)
        self.assertEqual(row["review_refs"], [])
        self.assertEqual(policy.linked_faults(row, s), [])

    def test_independent_scopes_stay_separate(self):
        for old, new in [("{0:11}{仍", "{0:12}{仍"), ("求解", "例题"),
                         ("矩阵的秩等于一时", "矩阵的秩不等于一时"),
                         ("矩阵的秩等于一时", "变量取正值时"),
                         ("一个自由度", "一个约束"), ("设线性方程组相容。", "另设另一题。"),
                         ("设线性方程组相容。", r"\begin{itemize}")]:
            with self.subTest(new=new):
                self.assertEqual(policy._chapter_counts(scan(self.source.replace(old, new)), 3, 3), [])
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertEqual(policy._chapter_counts(scan(self.source), 3, 3), [])

    def test_both_independent_votes_must_address_the_comparison(self):
        primary = judge(self.complete)
        primary.second_judge = judge("L3 有 3-1=2，所以修订正确。")
        denied = self.verify(self.resolved, primary)
        self.assertFalse(denied["accepted"])
        self.assertEqual(denied["comparison_lines"], [3, 9])
        self.assertIn("L9", denied["reason"])
        primary.second_judge = judge(self.complete)
        cache = {}
        self.assertTrue(self.verify(self.resolved, primary, cache)["accepted"])
        self.assertTrue(self.verify(self.resolved, primary, cache)["reused"])
        self.assertFalse(self.verify(self.edited, primary, cache)["accepted"])
        self.assertEqual(primary.second_judge.call_count, 2)
        self.assertFalse(self.verify(self.edited.replace("此时自由度", "现存的自由度"), primary)["accepted"])
        for bad in ("自由度=2", "3-2=2", "3-2=1"):
            primary.second_judge = judge(self.complete.replace("3-1=2", bad))
            self.assertFalse(self.verify(self.resolved, primary)["accepted"])

    def test_two_distinct_results_need_an_explicit_scope_distinction(self):
        proof = "[1] L3 变量个数减秩，3-1=2。[2] L9 变量个数减秩，2-1=1。"
        for suffix, expected in (("", False), ("条件不同：此处有两个变量，前一章有三个。", True)):
            primary = judge(proof + suffix)
            primary.second_judge = judge(proof + suffix)
            self.assertEqual(self.verify(self.edited.replace("三个未知量", "两个未知量"),
                                         primary)["accepted"], expected)

    def test_no_pending_vote_promotion_or_unverified_arithmetic(self):
        item = dict(tex_line=9, quote="只有一个自由度", category="proof_gap", check_type="logical_gap",
                    check="仅考察一个变量", reason="未论证为何只有一个变量", confirmed=True, confidence="high",
                    verification="L9 自由度算成 1 而非 2", conclusion="自由度结论错误", agreement="focus",
                    provenance="focus_review", independent_votes=1, verified_votes=1, focus_reviewer="judge-1")
        self.assertEqual(policy.grade(item), "E")
        primary = Mock(side_effect=AssertionError("须使用独立复核员"))
        primary.second_judge = judge("L9 三个未知量，自由度 3-1=2。", "error")
        s = scan(self.edited)
        for overrides in (dict(confirmed=False), dict(confidence="medium"), dict(focus_reviewer=None),
                          dict(verification="L9 自由度算成 1 而非 4")):
            self.assertEqual(policy.challenge(dict(item, **overrides), {}, primary, scan=s), "E")
        primary.second_judge.assert_not_called()
        self.assertEqual(policy.challenge(dict(item), {}, primary, scan=s), "B")
        for proof in ("L9 自由度 3-2=1。", "L3 自由度 3-1=2。", "L9 自由度 4-1=2。", "L9 自由度取隔章的数字 2。"):
            primary.second_judge = judge(proof, "error")
            self.assertEqual(policy.challenge(dict(item), {}, primary, scan=s), "E")

    def test_different_explicit_recounts_do_not_corroborate_one_another(self):
        s = scan(self.source.replace(self.source.splitlines()[2],
                                     r"\tsmarkcopy{0:11}{不同模型的自由度依次为 \(7,4,1\)。}"))
        item = dict(tex_line=3, quote=r"自由度依次为 \(7,4,1", category="formula_error",
                    check_type="algebraic_derivation", check="3+2=5，7≠5", reason="额外引入参数",
                    conclusion="自由度误计为 7，实际应为 5。", agreement="focus",
                    provenance="focus_review", independent_votes=1, verified_votes=1)
        proof = "L3 自由度为7，但按两组相加，1+2=3，共3个自由度，非7。"
        reviewed = dict(item)
        self.assertEqual(policy.challenge(reviewed, {}, judge(proof, "error"), scan=s), "E")
        self.assertIn("两路验算冲突", reviewed["reason"])
        for edits, evidence in ((dict(independent_votes=2), proof), ({}, proof.replace("共3", "共5")),
                                ({}, proof.replace("L3", "L9")), ({}, proof.replace("个自由度", "个约束"))):
            self.assertEqual(policy.challenge(dict(item, **edits), {}, judge(evidence, "error"), scan=s), "A")

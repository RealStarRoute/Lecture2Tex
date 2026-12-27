"""同一复核明确指向多处原句时，保证候选、验收与复查的覆盖一致。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import local_patch as lp
import review_policy as policy


def scan(text):
    with patch.object(Path, "read_text", return_value=text):
        return review.scan_notes(Path("notes.tex"))


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class LinkedClaimTests(unittest.TestCase):
    source = r"""\begin{document}
\section{两个表达式}
\subsection{大小比较}
\tsmarkcopy{0:01}{右端就是 \(s\)：}
\[
s=x^2+1
=1+x^2.
\]
\tsmarkcopy{0:02}{而}
\[
r=x^2-1
=-1+x^2.
\]
\tsmarkcopy{0:03}{二式相等，故可互换。}
\end{document}"""
    proof = "L4 若 x=1，s=2 而 r=0，L14“二式相等”亦错。"
    vote = "[1] L4 s-r=2>0，右端小于s。[2] L14 两式之差恒为2，s≠r，不能互换。"

    def plan(self, text=None, proof=None, **overrides):
        s = scan(text or self.source)
        err = dict(tex_line=4, quote="右端就是", category="formula_error", severity="A",
                   confirmed=True, reason="两式不等", check="x=1 两侧为 2 和 0",
                   source_window=[3,14], defense=dict(decision="error", proof=proof or self.proof))
        err["review_refs"] = policy.review_refs(err,s)
        err.update(overrides)
        cand, = lp.plan_ranges(s,[err])["candidates"]
        return s, err, cand

    def changed(self, text):
        return text.replace("右端就是","右端小于").replace("二式相等，故可互换","二式不相等，不能互换")

    def test_local_and_wide_reject_the_actual_one_sided_edit(self):
        s, err, cand = self.plan()
        tier, targets = lp.extract_patch_targets(s,cand,[err])
        self.assertEqual((tier, targets[0]["start"],targets[0]["end"]), ("tier1_locked",4,14))
        self.assertIn("L4 与 L14", lp.build_tiered_messages(cand,targets,[err],tier=tier)[1]["content"])
        def validate(text, unreviewed=()):
            return lp.validate_targeted_patches(s,cand,targets,[dict(target_id="T1",replacement=text)],
                                                tier=tier, unreviewed_ranges=unreviewed)
        original = targets[0]["original"]
        corrected = self.changed(original)
        patches = validate(corrected)
        rows = lp.shifted_ranges(patches)
        self.assertEqual((rows[0]["start"],rows[0]["end"]), (4,14))
        self.assertEqual(review._linked_checks(err,s,scan(self.changed(self.source)),rows,rows),
                         dict(lines=[4,14]))
        old_fix = original.replace("右端就是","右端小于")
        for bad in (old_fix, corrected.replace("x^2+1","x^2+2"),corrected.replace("0:01","0:02"),
                    corrected.replace("二式不相等，不能互换。",""), corrected + "\n其他"):
            with self.assertRaises(lp.PatchError):
                validate(bad)
        with self.assertRaises(lp.PatchError):
            validate(corrected, [(14,14)])
        wide, = lp.rewrite_ranges(s,[err])["candidates"]
        with self.assertRaises(lp.PatchError):
            lp.validate(s,wide,dict(start_line=4,end_line=14,quote=original,replacement=old_fix))

    def test_citations_alone_cannot_trigger_edits(self):
        for change in (dict(proof="L4 代入 x=0 后不成立。L14“二式相等”说明其意图。"),
                       dict(proof="L4 有笔误，L14“二式相等”亦错吗？"),
                       dict(defense=dict(decision="defend",proof=self.proof)),
                       dict(arbitration=dict(decision="valid",proof=self.proof)),
                       dict(confirmed=False), dict(review_refs=[dict(line=14,sha256="other")]),
                       dict(text=self.source.replace(r"\tsmarkcopy{0:02}{而}",r"\subsection{新题}")),
                       dict(text=self.source.replace("二式相等，","二式相等，二式相等，")),
                       dict(text=self.source.replace("二式相等，","两个表达式是相等的，"))):
            s, issue, cand = self.plan(**change)
            self.assertEqual((cand["start"],cand["end"]), (4,4))
            self.assertFalse(any(x["editable"] for x in policy.linked_faults(issue,s)))
        with patch.dict(os.environ,L2T_GPU_ECONOMY="0"):
            self.assertEqual(self.plan()[2]["end"],4)

    def test_read_only_paraphrase_and_shifted_line_numbers(self):
        s, err, _ = self.plan(proof=self.proof.replace("二式相等","两个表达式是相等的"))
        shift = dict(old_start=3,old_end=3,start=3,end=5,errors=[1])
        edit = dict(old_start=4,old_end=4,start=6,end=6,errors=[0])
        new = self.source.replace("右端就是","右端小于").replace("大小比较}","大小比较}\n\n")
        self.assertEqual(review._linked_checks(err,s,scan(new),[shift,edit],[edit]),dict(lines=[6,16]))
        span = lp.re_review_regions(scan(new),[edit],linked_lines=[6,16])[0]
        self.assertTrue(span["start"] <= 6 < 16 <= span["end"])
        remaining, = review._remaining_issues([err],[shift])
        linked, = policy.linked_faults(remaining,scan(new))
        self.assertEqual((linked["line"],linked["editable"]), (16, False))
        s, err, _ = self.plan()
        reason = review._linked_checks(err,s,scan(new),[shift,edit],[edit])["reason"]
        self.assertIn("L14", reason)

    def test_both_judges_must_recompute_both_assertions(self):
        s, err, cand = self.plan()
        staged = scan(self.changed(self.source))
        region = dict(old_start=4,old_end=14,start=4,end=14,errors=[0])
        check = review._acceptance_issue(err)
        check["linked_checks"] = review._linked_checks(err,s,staged,[region],[region])
        def run(second,decision="fixed"):
            a = Mock(return_value=json.dumps(dict(decision="fixed",proof=self.vote)))
            b = a.second_judge = Mock(return_value=json.dumps(dict(decision=decision,proof=second)))
            outcome = policy.acceptance(check,staged,4,14,a,previous_body=cand["quote"])
            for judge in (a,b):
                self.assertEqual(judge.call_count,1)
                data = json.loads(judge.call_args.args[0][1]["content"])
                self.assertIn("关联推导",data)
                self.assertEqual(len(data["验算分项"]),2)
            return outcome
        self.assertTrue(run(self.vote)["accepted"])
        self.assertFalse(run(self.vote,decision="open")["accepted"])
        for bad in ("L4 代入 x=1 得 2>0，修改正确。",self.vote.replace("L14","L4"),
                    "[1] L4 s-r=2>0。[2] L14 正确。"):
            self.assertFalse(run(bad)["accepted"])

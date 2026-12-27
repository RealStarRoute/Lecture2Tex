"""离线回放连等式末步、重复极限条件及保留原句的前提补充。"""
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
class ChainReview(unittest.TestCase):
    chain = r"""\begin{document}
\section{代换}
\[
u\,\mathrm{d}x+x\,\mathrm{d}u=\frac{a}{b}k\,\mathrm{d}y.
\]
将上式两边乘以 \(h\)，并利用 \(u\,\mathrm{d}x=-\frac{a}{b}h\,\mathrm{d}y\)，得
\[
(u\,\mathrm{d}x+x\,\mathrm{d}u)h
=\frac{a}{b}k\,\mathrm{d}y\cdot h
=-ku\,\mathrm{d}x.
\]
\end{document}"""
    proof = "L10 错误。代入前式后右边=-k u dx。原文未将含 du 的项移项。"

    def check_chain(self, text, proof=None, **fields):
        item = dict(quote=r"= -ku\,\mathrm{d}x.", category="formula_error", tex_line=10,
                    provenance="focus_review", agreement="focus", independent_votes=1, verified_votes=1,
                    check_type="algebraic_derivation", reason="未保留原系数因子。", check="取 a/b=2，结果不等")
        item.update(fields)
        judge = Mock(return_value=json.dumps(dict(decision="error", proof=proof or self.proof)))
        verdict = policy.challenge(item, {}, judge, scan=scan(text))
        self.assertEqual(judge.call_count, 1)
        self.assertNotIn("state", item)
        return verdict, item

    def test_exact_substitution_checks_both_equalities(self):
        verdict, item = self.check_chain(self.chain)
        self.assertEqual(verdict, "E")
        self.assertIn("余下因子 k", item["reason"])
        for changed in (
            self.chain.replace(")h", ")k"),
            self.chain.replace(r"x\,\mathrm{d}u", r"x\,\mathrm{d}x", 1),
            self.chain.replace(r"}k\,", r"}kk\,", 1),
            self.chain.replace(r"}h\,", r"}g\,"),
            self.chain.replace(r"\cdot h", r"\cdot k"),
            self.chain.replace(r"=-\frac", r"=\frac"),
            self.chain.replace(r"\frac{a}{b}", r"\frac{a}{z}", 1),
            self.chain.replace(r"\cdot h", r"\cdot h^2"),
        ):
            self.assertIn(self.check_chain(changed)[0], ("A", "B"))
        for fields in (dict(quote=r"-ku\,\mathrm{d}x."), dict(agreement="strict", independent_votes=2),
                       dict(reason="缺少系数且量纲错误"), dict(proof="L10 逐项代入得 -2k u dx，和原文不同。")):
            self.assertIn(self.check_chain(self.chain, **fields)[0], ("A", "B"))

    limits = r"""\begin{document}
\section{收敛}
\tsmarkcopy{1:10}{先看两列数。}\tsmarkcopy{1:11}{这里的极限只要求下标趋于无穷。}

两个结论如下。
\[
\lim_{\substack{i\to\infty\\ j>0}}a_{ij}=1.
\]
另一列满足
\[
\lim_{\substack{i\to\infty\\ j>0}}b_{ij}=0.
\]
\end{document}"""
    old = r"\substack{i\to\infty\\ j>0}"
    new = r"\substack{i\to\infty\\ j=i}"

    def plan(self, text, **kwargs):
        source = scan(text)
        item = dict(quote="这里的极限只要求下标趋于无穷。", category="missing_condition", tex_line=3,
                    source_window=[2,12], defense=dict(proof="L7，L11 均只要求正数。"))
        item["review_refs"] = policy.review_refs(item, source)
        item.update(kwargs)
        cand, = lp.plan_ranges(source,[item])["candidates"]
        tier, targets = lp.extract_patch_targets(source, cand,[item])
        return source, item, cand, tier, targets

    def test_repeat_condition_locked_and_rechecked(self):
        src, item, cand, tier, targets = self.plan(self.limits)
        self.assertEqual((tier,targets[0]["start"],targets[0]["end"]), ("tier1_locked",3,12))
        self.assertIn("同一极限条件", lp.build_tiered_messages(cand, targets, [item], tier=tier)[1]["content"])
        def validate(repl, unreviewed=()):
            return lp.validate_targeted_patches(src, cand, targets, [dict(target_id="T1", replacement=repl)],
                                                tier=tier, unreviewed_ranges=unreviewed)
        fixed = targets[0]["original"].replace(self.old,self.new).replace("只要求","要求两下标相等，且")
        region, = lp.shifted_ranges(validate(fixed))
        self.assertEqual((region["start"],region["end"]), (3,12))
        for invalid in (fixed.replace(self.new,self.old,1), fixed.replace("=1.","=2."),
                        fixed.replace("先看两列数","另设条件"), fixed.replace("另一列满足","又假设"),
                        fixed.replace("1:11","1:18"), fixed.replace("\n\n","\n")):
            with self.assertRaises(lp.PatchError):
                validate(invalid)
        with self.assertRaises(lp.PatchError):
            validate(fixed,[(10,10)])

    def test_no_crossing_or_stale_linkage(self):
        for text in (self.limits.replace("另一列满足", r"\paragraph{另题}"),
                     self.limits.replace("另一列满足", r"\subsection{另题}"),
                     self.limits.replace(self.old,self.new,1)):
            self.assertEqual(self.plan(text)[2]["end"], 3)
        for fields in (dict(category="formula_error"),dict(review_refs=[]),
                       dict(review_refs=[dict(line=7,sha256="无效")])):
            self.assertEqual(self.plan(self.limits, **fields)[2]["end"],3)

    def test_named_premise_requires_two_checks(self):
        old = "结论：逆元唯一。"
        item = dict(category="missing_condition",reason="缺少'交换群'这一关键前提条件。",quote="逆元唯一。")
        def verify(sentence, second="fixed", same=False):
            a = Mock(return_value=json.dumps(dict(decision="fixed",proof="L1 在交换群中代入群公理有 x=y。")))
            b = a.second_judge = a if same else Mock(return_value=json.dumps(dict(
                decision=second,proof="L1 交换群可用结合律证明唯一性，代入得到 x=y。")))
            return policy.acceptance(item,scan(sentence),1,1,a,previous_body=old)["accepted"], a, b
        fixed = "结论：对交换群而言，逆元唯一。"
        ok, a, b = verify(fixed)
        self.assertTrue(ok)
        self.assertEqual((a.call_count,b.call_count),(1,1))
        self.assertFalse(verify(fixed,second="open")[0])
        self.assertFalse(verify(fixed,same=True)[0])
        for s in (old, fixed.replace("交换群","集合"), fixed.replace("对","不对"), old+"另对交换群而言。"):
            ok, a, b = verify(s)
            self.assertFalse(ok)
            self.assertEqual((a.call_count,b.call_count),(0,0))

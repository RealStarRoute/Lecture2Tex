"""证明条件的可编辑范围、双路独立复算与非公式文字的送审覆盖。"""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import local_patch as lp
import review_policy as policy


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class LinkedHypothesisTests(unittest.TestCase):
    text = r"""\begin{document}
\section{估计}
\tsmarkcopy{5:01}{已知函数定义。}\tsmarkcopy{5:02}{若 \(x>y\)，则}
\[
1/y-1/x>0.
\]
\section{另题}
若 \(x>0\)，则按定义验算。
\end{document}"""
    item = dict(category="proof_gap",tex_line=5,quote="1/y-1/x>0",
                reason="未限定变量为正",counterexample="取 x=1,y=-1 得 -2<0",
                check_type="counterexample",source_window=[3,6],arbitration=dict(proof="L3 未排除 y<0"))

    def scan(self, text):
        with patch.object(Path,"read_text",return_value=text):
            return cr.scan_notes(Path("notes.tex"))

    def test_adjacent_cited_sentence_and_formula_are_one_unit(self):
        scan = self.scan(self.text)
        item = dict(self.item,review_refs=policy.review_refs(self.item,scan))
        cand, = lp.plan_ranges(scan,[item])["candidates"]
        tier, targets = lp.extract_patch_targets(scan,cand,[item])
        self.assertEqual((tier,targets[0]["start"],targets[0]["end"]),("tier1_locked",3,6))
        self.assertIn("条件与结论",lp.build_tiered_messages(cand,targets,[item],tier=tier)[1]["content"])
        fixed = targets[0]["original"].replace("x>y","x>y>0")
        def apply(repl, unreviewed=None):
            return lp.validate_targeted_patches(scan,cand,targets,
                    [dict(target_id="T1",replacement=repl)],tier=tier,unreviewed_ranges=unreviewed)
        changed, = lp.shifted_ranges(apply(fixed))
        self.assertEqual((changed["start"],changed["end"]),(3,6))
        for stale in (fixed.replace("函数","映射"),fixed.replace("5:02","6:02")):
            with self.assertRaises(lp.PatchError):
                apply(stale)
        with self.assertRaises(lp.PatchError):
            apply(fixed,[(3,3)])
        for other in (self.item,dict(item,category="formula_error"),
                      dict(item,review_refs=[dict(line=3,sha256="其他稿件")])):
            narrow, = lp.plan_ranges(scan,[other])["candidates"]
            self.assertEqual((narrow["start"],narrow["end"]),(4,6))
        short, = lp.plan_ranges(scan,[item],max_lines=3)["candidates"]
        self.assertEqual(short["start"],4)

    def check(self, text, *, item=None, second="fixed", line=3, same=False):
        old = "\n".join(self.text.splitlines()[2:6])
        a = Mock(return_value=json.dumps(dict(decision="fixed",proof="L3 x>y>0，通分后 (x-y)/(xy)>0。")))
        b = a.second_judge = a if same else Mock(return_value=json.dumps(dict(
                    decision=second,proof=f"L{line} 因 y>0，负值反例不适用，故 1/y>1/x。")))
        result = policy.acceptance(item or self.item,self.scan(text),3,6,a,previous_body=old)
        return result,a,b

    def test_both_proofs_must_identify_verified_condition(self):
        fixed = self.text.replace("x>y","x>y>0")
        answer,a,b = self.check(fixed)
        self.assertTrue(answer["accepted"],answer)
        for judge in (a,b):
            self.assertEqual(judge.call_count,1)
            self.assertIn("前提复算",judge.call_args.args[0][1]["content"])
        for options in (dict(second="open"),dict(second="unknown"),dict(line=5),dict(same=True)):
            self.assertFalse(self.check(fixed,**options)[0]["accepted"])

    def test_no_generic_unlock_for_same_quote(self):
        for text in (self.text,self.text.replace("若","假设"),
                     self.text.replace("若","例如若"),self.text.replace("x>y","x>y，且z>0"),
                     self.text.replace("1/y-1/x>0.","1/y-1/x>0. 若 x>0")):
            result,a,b = self.check(text)
            self.assertFalse(result["accepted"])
            self.assertEqual((a.call_count,b.call_count),(0,0))
        fixed = self.text.replace("x>y","x>y>0")
        for item in (dict(self.item,category="formula_error"),dict(self.item,counterexample=""),
                     dict(self.item,reason="等式代入错误")):
            result,a,b = self.check(fixed,item=item)
            self.assertFalse(result["accepted"])
            self.assertEqual((a.call_count,b.call_count),(0,0))

    def test_both_lanes_see_complete_text_and_neutral_checks(self):
        lines = [dict(line=40,text="当指数特别大时，分母中常数可忽略。"),
                 dict(line=41,text="给出事件概率与样本平均数。"),
                 dict(line=42,text=r"损耗率为 \(3.75\%\)，检验剩余成本。"),
                 dict(line=43,text="这是必要条件。"),
                 dict(line=44,text="还要检查这项发现的归属。")]
        calls = []
        def vote(messages):
            calls.append(messages)
            return '{"score":7,"findings":[],"summary":"无"}'
        def second(messages):
            return vote(messages)
        vote.second_judge = second
        payload = dict(lines=lines,title="例子")
        res = cr.PGL.review(payload,complete=vote,workflow="repeat-and-aggregate",runs=2)
        self.assertEqual((len(calls),res["consensus"],res["pending"]),(2,[],[]))
        for system,user in calls:
            self.assertIn("禁止用省略号",system["content"])
            self.assertIn("补量为0.9625",user["content"])
            cues = user["content"].split("文字验算提醒")[-1]
            for row in lines:
                self.assertIn(row["text"],user["content"])
                self.assertIn("L%d"%row["line"],cues)

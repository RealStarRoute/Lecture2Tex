"""Only identical repair inputs may replay a complete, explicitly refuted clue."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr


class RepairRefutations(unittest.TestCase):
    def test_equilibrium_witnesses_are_scoped(self):
        def context(text):
            return cr._review_context(self.scan, [dict(line=3, text=text)])
        for src,expected in [("费米分布","均值恰等于被占概率"),
                             ("热容和负温度","负热容看曲率"),
                             ("等温时分子动能一定","均方根或均值")]:
            self.assertIn(expected,context(src))
            self.assertNotIn(expected,context("方阵的行列式"))

    def test_count_is_conditional_on_distinguishable_particles(self):
        def context(n, q):
            text = rf"{n}个可分辨粒子分布在总能量 \({q}E\) 下，各能级对应不同微观态。"
            return cr._review_context(self.scan, [dict(line=3, text=text)])
        self.assertIn("C(13,5)=1287", context(6, 8))
        self.assertIn("C(6,2)=15", context(3, 4))
        for n,q in [(12,8),(4,0),(4,19)]:
            self.assertNotIn("隔板法计", context(n,q))

    def setUp(self):
        env = patch.dict(os.environ, L2T_GPU_ECONOMY="1")
        env.start()
        self.addCleanup(env.stop)
        self.cfg = dict(mode="model", workflow="repeat-and-aggregate", runs=2, aggregate="mean",
                        id="test", model="primary", second_judge="secondary",
                        block_lines=80, block_chars=6000, focus_review=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.tex"
            path.write_text("\\begin{document}\n\\section{计算}\n整数相加：$2+3=5$。\n\\end{document}\n",
                            encoding="utf-8")
            self.scan = cr.scan_notes(path)
        self.blocks = cr.build_blocks(self.scan)
        self.calls, self.votes = [], {}
        self.finding = dict(line=3, quote="$2+3=5$", category="formula_error", confidence="high",
                            reason="求和有误", check="按整数加法算得 2+3=4")

        def first(messages):
            self.calls.append(1)
            return json.dumps(dict(score=6, findings=[self.finding]))

        def second(messages):
            self.calls.append(2)
            return json.dumps(dict(score=7, findings=[], judgements=[
                dict(id=1, verdict="reject", why="整数相加确有 2+3=5，原文无误。")]))

        first.second_judge = second
        self.first = first

    def check(self, **kwargs):
        options = dict(complete=self.first, cfg=self.cfg, blocks=self.blocks, repair_votes=self.votes)
        options.update(kwargs)
        return cr.run_review(self.scan, [], **options)

    def test_only_isolated_generated_markup_avoids_remote_votes(self):
        toc = r"\begingroup\setcounter{tocdepth}{1}\small\tableofcontents\endgroup\medskip"
        metadata = dict(self.blocks[0],lines=[dict(line=1,text=toc),dict(line=2,text="% packets: 1-8")])
        for other in [toc+"正文", "% packets: 1-8 $a=b$", "% custom", r"\tableofcontents"]:
            self.assertFalse(cr._generated_metadata(dict(lines=[dict(text=other)])))
        with patch.dict(os.environ,L2T_AUTO_PDF="1"), \
                patch.object(cr,"build_blocks",return_value=[metadata]+self.blocks):
            result = cr.run_review(self.scan,[],cfg=self.cfg,complete=self.first)
            self.assertEqual(result["generated_metadata_lines"],[1,2])
            self.assertEqual(result["blocks"],self.blocks)
            self.assertEqual(len(result["per_block"]),1)
            self.assertTrue(self.calls)
            self.assertTrue(cr._full_dual_coverage(self.scan,result,self.cfg))
            for fake in ([],[1,2,3],[2]):
                self.assertFalse(cr._full_dual_coverage(
                    self.scan,dict(result,generated_metadata_lines=fake),self.cfg))
            with patch.object(cr.policy,"rule_findings",return_value=[{"line":1}]):
                self.assertFalse(cr._full_dual_coverage(self.scan,result,self.cfg))
            with patch.object(cr,"build_blocks",return_value=[dict(metadata,lines=[
                    dict(line=1,text=toc),dict(line=2,text="仅有正文")])]+self.blocks):
                self.assertFalse(cr._full_dual_coverage(self.scan,result,self.cfg))
            local = self.check(blocks=[metadata])
            self.assertEqual(local["generated_metadata_lines"],[])
            with patch.object(cr,"build_blocks",return_value=[metadata]):
                empty = cr.run_review(self.scan,[],cfg=self.cfg,complete=self.first)
                self.assertEqual(empty["blocks"],[metadata])

    def test_replay_preserves_pending_focus_and_both_votes_without_clean_promotion(self):
        actual = self.check()
        self.assertEqual(len(self.calls), 3)
        entry = copy.deepcopy(actual["pending"])
        self.assertEqual(entry[0]["focus_verdict"], "reject")
        self.assertTrue(entry[0]["focus_why"])
        actual["pending"][0]["lanes"].clear()
        actual["per_block"][0]["focus"].clear()
        actual["per_block"][0]["per_run"].clear()
        replay = self.check()
        row = replay["per_block"][0]
        self.assertTrue(row["reused"])
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(replay["pending"], entry)
        self.assertEqual(row["focus"]["refused"], 1)
        self.assertEqual(row["per_run"], [6, 7])
        self.assertEqual(row["fingerprint"], "")
        self.assertEqual(self.votes["records"], {})
        replay["pending"][0]["lanes"].clear()
        self.assertEqual(self.check()["pending"], entry)

    def test_never_cross_context_evidence_model_scope_or_task(self):
        self.check()
        self.assertTrue(self.check()["per_block"][0]["reused"])
        def fresh(**kwargs):
            count = len(self.calls)
            self.assertFalse(self.check(**kwargs)["per_block"][0]["reused"])
            self.assertGreater(len(self.calls), count)

        with patch.object(cr, "_review_context", return_value="前接：改后条件"):
            fresh()
        with patch.object(cr, "attach_evidence", return_value=[dict(kind="text", text="证据", src="ocr:q")]):
            fresh()
        fresh(cfg=dict(self.cfg, model="changed"))
        fresh(reference="参考文献")
        fresh(rubric="新评分标准")
        fresh(blocks=None)
        fresh(repair_votes={})
        changed = copy.deepcopy(self.blocks)
        changed[0]["lines"][-1]["text"] += " 新命题"
        fresh(blocks=changed)
        judge = self.first.second_judge
        self.first.second_judge = lambda messages: judge(messages)
        fresh()
        self.assertTrue(self.check()["per_block"][0]["reused"])
        with patch.object(cr.policy, "rule_findings", return_value=[{"rule": "changed"}]):
            fresh()

    def test_no_reuse_for_partial_invalid_or_mixed_verdicts(self):
        self.check()
        original = next(iter(self.votes["refuted"].values()))
        self.assertTrue(cr._all_clues_refuted(original))
        for key, value in (
            ("focus", dict(original["focus"], promoted=1)),
            ("focus", dict(original["focus"], candidates=2)),
            ("focus", dict(original["focus"], status="failed")),
            ("failures", [{"kind": "format"}]),
            ("score", dict(original["score"], n_valid=1)),
            ("lanes", original["lanes"][:1]),
            ("consensus", [{"severity": "A"}]),
            ("coverage", dict(independent_lanes=1)),
        ):
            self.assertFalse(cr._all_clues_refuted(dict(original, **{key: value})), key)
        for change in (dict(invalid=True), dict(focus_why=""), dict(focus_verdict="")):
            item = dict(original["pending"][0], **change)
            self.assertFalse(cr._all_clues_refuted(dict(original, pending=[item], items=[item])))

    def test_identical_unanimous_objections_must_still_face_current_defense(self):
        self.finding["reason"] = "本条计算与评审所用的运算规则有冲突"

        def second(messages):
            self.calls.append(2)
            return json.dumps(dict(score=7, findings=[self.finding]))

        self.first.second_judge = second
        with patch.object(cr.policy, "contextual_rebuttal", side_effect=[False, True, False, False]) as defend, \
                patch.object(cr.policy, "challenge", return_value="A") as challenge:
            first = self.check()
            self.assertEqual(len(first["confirmed"]), 1)
            first["confirmed"][0]["lanes"].clear()
            later = self.check()
            self.assertTrue(later["per_block"][0]["reused"])
            self.assertFalse(later["confirmed"])
            self.assertEqual(later["pending"][0]["severity"], "E")
            self.assertFalse(later["per_block"][0]["fingerprint"])
            self.assertFalse(self.votes["records"])
            again = self.check()
            self.assertEqual(again["confirmed"][0]["lanes"], ["judge-1", "judge-2"])
            self.assertCountEqual(self.calls, [1, 2])
            with patch.object(cr, "_review_context", return_value="L1 重写了前提"):
                self.assertFalse(self.check()["per_block"][0]["reused"])
            self.assertEqual(len(self.calls), 4)
            self.assertEqual(defend.call_count, 4)
            self.assertEqual(challenge.call_count, 3)

        raw = next(iter(self.votes["unanimous"].values()))
        self.assertNotIn("severity", raw["consensus"][0])
        for key, value in (("lanes",raw["lanes"][:1]), ("failures", [{}]), ("pending", [{}]),
                           ("focus", dict(raw["focus"], candidates=1)), ("checked", False)):
            self.assertFalse(cr._unanimous_findings(dict(raw, **{key: value})))
        for changes in (dict(provenance="focus_review"), dict(independent_votes=1),
                        dict(independent_lanes=["judge-2","judge-2"])):
            findings = [dict(raw["consensus"][0], **changes)]
            self.assertFalse(cr._unanimous_findings(dict(raw, consensus=findings,items=findings)))


if __name__ == "__main__":
    unittest.main()

"""多个候选复用同一组变量时，不能在验收失败后只提交同一推导中的一半。"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import review_policy as policy


@patch.dict(os.environ, L2T_GPU_ECONOMY="1", L2T_AUTO_PDF="1")
class RelatedRepairs(unittest.TestCase):
    formula = r"\left. F &= kx_1,\ m_1g &= kx_0\right\}\implies F=(m_1+m_2)g"
    source = [r"\begin{document}", r"\section{同一个推导}",
              r"\tsmarkcopy{12:00}{设平衡点下移量为 \(x_1\)。}",
              r"\[", r"x_1=\frac{(m_1+m_2)g}{k}.", r"\]",
              r"\tsmarkcopy{12:06}{由平衡位置再计算所求量。}"] + [""]*9 + [
              r"\tsmarkcopy{12:09}{若换用总量，则 \(x_1=x_0+x_2\)，得 \(F=(m_1+m_2)g\)。}",
              r"\tsmarkcopy{12:11}{另一量 \(y_1=a_1+a_2\)。}", r"\end{document}"]
    errors = [dict(tex_line=i, category="formula_error", confirmed=True) for i in (5,17,18)]

    def scan(self, lines=None):
        with patch.object(Path, "read_text", return_value="\n".join(lines or self.source)):
            return cr.scan_notes(Path("notes.tex"))

    def test_scope(self):
        self.assertEqual(cr._calculation_pairs(self.scan(), self.errors), [[0,1]])
        for new in (r"\subsection{另一情形}", r"\begin{example}", r"\item 另一题", "例题："):
            lines = self.source.copy()
            lines[9] = new
            self.assertEqual(cr._calculation_pairs(self.scan(lines), self.errors), [])
        lines = self.source.copy()
        lines[16] = r"\tsmarkcopy{12:09}{由 \(y_2=x_1+b_2\) 可知。}"
        self.assertEqual(cr._calculation_pairs(self.scan(lines), self.errors), [])
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertEqual(cr._calculation_pairs(self.scan(), self.errors), [])

    def test_related_half_cannot_survive_or_block_a_separate_fix(self):
        source = "\n".join(self.source)
        edits = [dict(start=n, end=n, errors=[i], quote=self.source[n-1],
                      replacement=self.source[n-1]+"修", tx_group=str(i))
                 for i, n in enumerate((5,17,18))]
        good = dict(accepted=True, votes=[dict(decision="fixed", proof="代入成立。")]*2)
        checks = [dict(e, acceptance=good if i else dict(accepted=False)) for i,e in enumerate(self.errors)]
        with tempfile.TemporaryDirectory() as wd:
            staged = Path(wd)/"staged.tex"
            plan = dict(applied=edits, before_text=source, before_raw=source.encode(), staged=staged,
                        calculation_pairs=[[0,1]])
            remaining = cr._accepted_subset(plan, checks)
            self.assertEqual(remaining["applied"], [edits[-1]])
            checks[0]["acceptance"] = good
            self.assertEqual(cr._accepted_subset(plan, checks, excluded={1})["applied"], [edits[-1]])

    def test_matching_equation_without_a_verbatim_ocr_hit(self):
        row = dict(kind="formula", text=self.formula, norm=cr._norm(self.formula),
                   clock="12:35", src="ocr:1", t=755, section="另一种标题")
        scan = self.scan()
        for n in (5, 17):
            cand = dict(start=n, quote=self.source[n-1], context_before=[dict(line=3,text=self.source[2])])
            out = cr._patch_evidence_for_cand(cand, scan, [row])
            self.assertEqual([s["src"] for s in out], ["ocr:1"])
            for other in (dict(row,t=1020), dict(row,text=r"z_1=x_1+y_1"), dict(row,t=None)):
                self.assertFalse(cr._patch_evidence_for_cand(cand, scan, [other]))

    def test_votes_must_recompute_both_parts_and_receive_evidence(self):
        current = self.source.copy()
        current[16] = current[16].replace("(m_1", "(2m_1")
        refs = cr._calculation_checks([[0,1]], self.errors, 1, [
            dict(old_start=4,old_end=6,start=4,end=6,errors=[0]),
            dict(old_start=17,old_end=17,start=17,end=17,errors=[1])])
        self.assertEqual(refs["lines"], [5,17])
        problem = dict(self.errors[1], linked_checks=refs, source_equations=[dict(text=self.formula)])
        vote = json.dumps(dict(decision="fixed", proof="L17 代入 A=B+C，故公式是正确的。"))
        judge = Mock(return_value=vote)
        judge.second_judge = Mock(return_value=vote)
        result = policy.acceptance(problem, self.scan(current),17,17,judge,previous_body=self.source[16])
        self.assertFalse(result["accepted"])
        for j in (judge, judge.second_judge):
            payload = json.loads(j.call_args.args[0][1]["content"])
            self.assertIn(self.formula, str(payload["同题原始算式"][0]["text"]))
            self.assertEqual(len(payload["验算分项"]), 2)
        self.assertIn("reason", cr._calculation_checks([[0,1]], self.errors, 1, [
            dict(old_start=17,old_end=17,start=17,end=17,errors=[1])]))

    def test_partial_commit_survives_later_report_refusal(self):
        with tempfile.TemporaryDirectory() as wd:
            path = Path(wd) / "notes.tex"
            report = Path(wd) / "report.json"
            path.write_text("初稿", encoding="utf8")
            initial = cr._sha256(path)
            doc = dict(status="errors", notes=dict(sha256=initial), confirmed_errors=[self.errors[0]])
            def attempt(args, **kw):
                n = kw["repair_round_no"]
                before = cr._sha256(path)
                if n == 1:
                    path.write_text("合入独立修复", encoding="utf8")
                after = cr._sha256(path)
                doc["notes"]["sha256"] = after
                doc["patch"] = dict(committed=(n == 1), partial_commit=(n == 1),
                                    applied=[dict(start=18, end=18)] if n==1 else [],
                                    before_sha256=before,after_sha256=after)
                return 1 if n == 1 else 5
            with patch.object(cr, "_load_report", return_value=doc), patch.object(
                    cr, "rewrite_allowed", return_value=dict(allowed=True)), patch.object(
                    cr, "_patch_main", side_effect=attempt), patch.object(cr, "_write_report"):
                self.assertEqual(cr._repair_rounds(None, notes_path=path, out_path=report,
                                                  cfg={}, notes_sha=initial, fuse_sha="", fuse_found=False),5)
            history = doc["repair_rounds"]
            self.assertEqual([r["committed"] for r in history], [True,False,False])
            self.assertEqual(history[0]["committed_ranges"], [[18,18]])
            self.assertEqual(history[-1]["notes_sha256"],cr._sha256(path))
            self.assertEqual(history[0]["before_sha256"],initial)
            self.assertFalse(doc["patch"]["committed"])

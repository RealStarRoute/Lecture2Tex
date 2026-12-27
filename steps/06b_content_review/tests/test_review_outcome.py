"""正式稿、候选复查与编译策略须分别呈现。"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr


def entry(n, before, after, private=False):
    changed = before != after
    return dict(round=n, before_sha256=before, notes_sha256=after, committed=changed,
                committed_ranges=[[7, 8]] if changed else [], private_draft=private)


def report():
    issue = dict(tex_line=42, quote="图示说明", reason="图文冲突", verification="独立复核的推导",
                 check="原始候选的计算", provenance="focus_review")
    votes = [dict(decision="fixed", proof="第一位验收通过"),
             dict(decision="open", proof="第二位发现原题假设未解决")]
    return dict(generated_at="now", status="errors", review_status="ok", repair_status="failed",
                compile_status="blocked", attempt_count=1, pending=[], confirmed_errors=[issue],
                next_action="停止本次 PDF 编译", notes=dict(sha256="a", path="notes.tex", lines=70),
                fuse=dict(found=False), coverage=dict(engine="mock",
                    review=dict(status="ok", reason="", mode="model", workflow="mock", runs=2,
                                aggregate="mean", model="test", config_id="cfg"),
                    blocks=dict(total=1, reviewed=1, failed=0, lines=68, lecture_lines=70,
                                chunking=dict(max_lines=80, max_chars=1000)),
                    evidence=dict(available=False, note="测试"), not_covered=[]),
                repair_rounds=[entry(i,"a","a") for i in range(1,4)],
                patch=dict(scope="local_patch", performed=True, committed=False, reason="暂存待提交",
                           commit_reason="定向验收未通过", re_review=None,
                           applied=[dict(start=42, end=42)], before_sha256="a", after_sha256="c",
                           acceptance=[dict(issue, acceptance=dict(accepted=False, votes=votes))]))


@patch.dict(os.environ, L2T_AUTO_PDF="1")
class OutcomeTests(unittest.TestCase):
    def test_failed_acceptance_is_not_a_commit_and_automatic_compile_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"content_review.json"
            cr._write_report(report(), path)
            doc = json.loads(path.read_bytes())
            text = (path.parent / cr.MARKDOWN_NAME).read_text("utf8")
            self.assertFalse(doc["patch"]["committed"])
            self.assertEqual(doc["status"], "errors")
            self.assertEqual(doc["compile_status"], "blocked")
            self.assertTrue(doc["review_outcome"]["continue_with_warnings"])
            self.assertNotIn("停止", doc["next_action"])
            self.assertIn("未向正式稿写入", doc["patch"]["commit_reason"])
            for phrase in ("自动纠错 3 轮", "L42", "未提交候选", "未向正式稿写入",
                           "经定点复核确认", "独立复核的推导", "第二位发现原题假设未解决"):
                self.assertIn(phrase, text)
            for stale in ("暂存待提交", "原始候选的计算", "独立评审同时指出"):
                self.assertNotIn(stale, text)
            self.assertEqual(cr._reported_copy(doc), doc)

    def test_earlier_partial_commit_survives_latest_refusal(self):
        doc = report()
        doc["repair_rounds"] = [entry(1,"x","y"), entry(2,"y","a"), entry(3,"a","a")]
        result = cr._reported_copy(doc)
        self.assertEqual(result["review_outcome"]["written_units"], 2)
        self.assertIn("写入 2 处", result["patch"]["commit_reason"])
        self.assertFalse(result["patch"]["committed"])
        self.assertEqual(result["repair_status"], "failed")
        doc["repair_rounds"][1]["before_sha256"] = "wrong"
        self.assertIsNone(cr._written_units(doc))

    def test_candidate_review_pass_does_not_mean_approved_for_publication(self):
        doc = report()
        doc["patch"]["re_review"] = dict(status="pass")
        with patch.dict(os.environ, L2T_AUTO_PDF="0"):
            result = cr._reported_copy(doc)
        self.assertIn("复查通过，但未提交", result["patch"]["commit_reason"])
        self.assertFalse(result["review_outcome"]["continue_with_warnings"])
        self.assertIn("停止", result["next_action"])

    def test_unpromoted_private_candidate_does_not_count(self):
        doc = report()
        doc["repair_rounds"] = [entry(1,"a","b",True)]
        self.assertEqual(cr._written_units(doc), 0)
        doc.update(draft_promoted=True, notes=dict(sha256="b"))
        self.assertEqual(cr._written_units(doc), 1)

    def test_incomplete_review_is_not_a_pass(self):
        doc = report()
        doc.update(confirmed_errors=[], status="unavailable", review_status="unavailable",
                   compile_status="degraded", repair_status="not_needed", repair_rounds=[], patch={})
        result = cr._reported_copy(doc)
        self.assertTrue(result["review_outcome"]["continue_with_warnings"])
        self.assertIn("未完成", result["review_outcome"]["summary"])
        self.assertEqual(result["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()

class OpticalPathTest(unittest.TestCase):
    def test_swap_and_absolute_difference_distinguished(self):
        given = r"单次光程差 L\approx\frac{dv^2}{c^2}。旋转90度两臂互换，由条纹移动估计。"
        old = r"\Delta L=\frac{2dv^2}{c^2}"
        patch = dict(start=2,end=2,quote=old,replacement=old.replace("2d","d"))
        self.assertTrue(cr._swapped_arms_conflict(patch,[given,old]))
        self.assertFalse(cr._swapped_arms_conflict(patch,[given.replace("90","45"),old]))
        self.assertFalse(cr._swapped_arms_conflict(dict(patch,replacement=old),[given,old]))

"""⑥ 的反馈重写入入口：只认报告里的「确认错误」，并只注入到对应节。"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
sys.path.insert(0, str(STEP))

import json_to_tex as J  # noqa: E402


def _report(errors, sections=None):
    return {
        "status": "errors" if errors else "pass",
        "notes": {"sha256": "abc", "lines": 20,
                  "sections": sections or [{"title": "第一节", "line": 5},
                                           {"title": "第二节", "line": 15}]},
        "confirmed_errors": errors,
        "pending": [{"tex_line": 99, "reason": "只是疑点", "quote": "x"}],
    }


def _err(line, reason="等式不恒等", section="第一节"):
    return {"source": "math", "kind": "equation_mismatch", "tex_line": line,
            "section": section, "quote": "(a+b)^2 = a^2+b^2",
            "reason": reason, "counterexample": "a=1, b=1 时左−右 = 2",
            "evidence": {"src": "ocr:B001L001", "t": 42.0, "clock": "00:42",
                         "excerpt": "a^2-b^2=(a-b)(a+b)"},
            "confirmed": True}


class FeedbackLoadTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.root = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def _write(self, doc):
        p = self.root / "content_review.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        return p

    def test_no_report_means_no_feedback(self):
        self.assertEqual(J.load_feedback(None), {})
        self.assertEqual(J.load_feedback(self.root / "nope.json"), {})

    def test_pass_report_does_not_trigger_rewrite(self):
        p = self._write(_report([]))
        self.assertEqual(J.load_feedback(p), {})

    def test_corrupt_report_is_ignored(self):
        p = self.root / "content_review.json"
        p.write_text("{broken", encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(J.load_feedback(p), {})

    def test_confirmed_errors_become_structured_feedback(self):
        p = self._write(_report([_err(10)]))
        fb = J.load_feedback(p)
        self.assertEqual(fb["n"], 1)
        text = fb["summary"]
        self.assertIn("第 10 行", text)
        self.assertIn("第一条", text.replace("第一节", "第一条"))
        self.assertIn("a=1, b=1", text)
        self.assertIn("ocr:B001L001", text)
        self.assertIn("00:42", text)
        # 反馈不能把疑点也塞进去
        self.assertNotIn("只是疑点", text)
        # 提醒模型别把校验过程写进正文
        self.assertIn("不要引用行号", text)

    def test_unconfirmed_errors_are_ignored(self):
        bad = _err(10)
        bad["confirmed"] = False
        p = self._write(_report([bad]))
        self.assertEqual(J.load_feedback(p), {})

    def test_section_table_is_exposed(self):
        p = self._write(_report([_err(10)]))
        fb = J.load_feedback(p)
        self.assertEqual([t["title"] for t in fb["titles"]], ["第一节", "第二节"])


class PromptInjectionTest(unittest.TestCase):
    def _seg(self, title="第一节"):
        return {
            "label": 1, "t0": 0.0, "t1": 30.0,
            "lines": [{"text": "a^2-b^2=(a-b)(a+b)", "is_latex": True}],
            "speech": [{"start": 3.0, "text": "平方差公式"}],
            "_section": {"id": 1, "title": title, "t_start": 0.0, "t_end": 30.0},
        }

    def test_feedback_reaches_prompt(self):
        seg = self._seg()
        seg["_feedback"] = "【上一稿经校验发现以下**已确认错误**】\n1) 第 10 行"
        prompt = J.build_prompt(seg, [], "board={{board}}\nasr={{asr}}")
        self.assertIn("已确认错误", prompt)
        self.assertIn("第 10 行", prompt)

    def test_no_feedback_keeps_prompt_unchanged(self):
        seg = self._seg()
        plain = J.build_prompt(seg, [], "board={{board}}\nasr={{asr}}")
        self.assertNotIn("已确认错误", plain)


class RoutingTest(unittest.TestCase):
    """反馈必须真的进到写稿调用里：标题对不上也不能丢。"""

    def _segs(self, *titles):
        out = []
        for i, t in enumerate(titles, 1):
            out.append({"_section": {"id": i, "title": t, "t_start": 0.0,
                                     "t_end": 30.0}})
        return out

    def _fb(self, titles, line=10):
        return {"summary": "【上一稿经校验发现以下**已确认错误**】\n1) 第 10 行",
                "n": 1, "titles": titles}

    def test_matching_title_targets_only_that_section(self):
        segs = self._segs("第一节", "第二节", "第三节")
        fed, hit, glob = J.apply_feedback(
            segs, self._fb([{"title": "第一节", "line": 1},
                            {"title": "第二节", "line": 15},
                            {"title": "第三节", "line": 30}]), {10})
        self.assertEqual(fed, 1)
        self.assertFalse(glob)
        self.assertIn("_feedback", segs[0])
        self.assertNotIn("_feedback", segs[1])

    def test_title_mismatch_falls_back_to_global_feedback(self):
        """重分节后标题全变了：确认反馈仍然必须送达写稿调用。"""
        segs = self._segs("全新标题 A", "全新标题 B")
        fed, hit, glob = J.apply_feedback(
            segs, self._fb([{"title": "旧标题一", "line": 5},
                            {"title": "旧标题二", "line": 20}]), {10})
        self.assertEqual(fed, 2)
        self.assertTrue(glob)
        for seg in segs:
            self.assertIn("已确认错误", seg["_feedback"])
            self.assertIn("行号按上一稿", seg["_feedback"])

    def test_empty_section_table_still_injects(self):
        segs = self._segs("A", "B")
        fed, _, glob = J.apply_feedback(segs, self._fb([]), {10})
        self.assertEqual(fed, 2)
        self.assertFalse(glob)

    def test_no_segments_does_not_crash(self):
        self.assertEqual(J.apply_feedback([], self._fb([]), {10}), (0, set(), False))


class FeedbackCliTest(unittest.TestCase):
    """只验证参数接线：--no-llm 下不读报告、不调模型。"""

    def test_feedback_argument_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fuse = {"sections": [{"id": 1, "title": "T", "t_start": 0, "t_end": 10,
                                  "blocks": [{"kind": "text", "src": "ocr:1",
                                              "text": "x", "t": 1}]}]}
            (root / "fuse.json").write_text(json.dumps(fuse), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = J.main([str(root), "--no-llm",
                             "--feedback-report", str(root / "missing.json")])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

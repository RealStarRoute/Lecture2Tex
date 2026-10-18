r"""guard.py 的离线单测：不需要模型、不需要 GPU、不联网。

    # 从仓库根跑
    python -m unittest discover -s steps/05_refine/tests -t steps/05_refine
    # 或者直接跑（位置无关，内部按 __file__ 解析）
    python steps/05_refine/tests/test_guard.py

重点覆盖三处「会静默搞坏数据」的边界：
  1. 单字条目（像 ← 相）：绝不能被 --apply 碰到，否则「相似矩阵」会被改坏；
  2. 数学区保护：`$...$` 里的东西不替换；
  3. 最长错形优先：「2.0 片反」不该被更短的「片反」抢走而变成「2.0版反」。
"""
from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = HERE.parent                      # steps/05_refine
sys.path.insert(0, str(STEP))

import guard  # noqa: E402

FIXTURES = HERE / "fixtures"


def _read(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class GuardAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guard_test_"))
        self.lexdir = self.tmp / "lexicon"
        shutil.copytree(STEP / "lexicon", self.lexdir)
        self.lex = guard.load_lexicon(self.lexdir)
        self.hotwords = guard.load_hotwords(guard.DEFAULT_HOTWORDS)
        self.asr = _read("asr.sample.json")
        self.ocr = _read("ocr.sample.json")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _report(self) -> dict:
        files = {"asr": "asr.sample.json", "ocr": "ocr.sample.json",
                 "hotwords": str(guard.DEFAULT_HOTWORDS)}
        return guard.analyze(self.asr, self.ocr, self.lex, self.hotwords, files)

    def _codes(self, report: dict) -> set:
        return {f["code"] for f in report["findings"]}

    def test_finds_known_mishears_and_suggests_correct_forms(self):
        report = self._report()
        codes = self._codes(report)
        # 「对应法则」不在热词表里 ⇒ 普通词级错误
        self.assertIn("term_mishear", codes)
        # 「映射」「原像」在热词表里却仍以错形出现 ⇒ 升级成「上一环节没兜住」
        self.assertIn("hotword_regression", codes)
        # OCR 侧的固有误识是另一个类别
        self.assertIn("ocr_misread", codes)
        suggestions = {f["suggestion"] for f in report["findings"] if f["suggestion"]}
        for want in ("映射", "原像", "对应法则", "2.0版"):
            self.assertIn(want, suggestions)

    def test_regression_finding_is_high_severity(self):
        report = self._report()
        regressions = [f for f in report["findings"] if f["code"] == "hotword_regression"]
        # apply=true 的词条（影射 / 原相）必须报 high
        self.assertTrue(any(f["severity"] == "high" for f in regressions))
        # apply=false 的单字条目（相）只报 medium，且说清原因
        single = [f for f in regressions if f["suggestion"] == "像"]
        self.assertTrue(single)
        self.assertTrue(all(f["severity"] == "medium" for f in single))
        self.assertTrue(any("apply=false" in f["reason"] for f in single))
        misreads = [f for f in report["findings"] if f["code"] == "ocr_misread"]
        self.assertTrue(misreads and all(f["severity"] == "high" for f in misreads))

    def test_finds_structure_and_character_problems(self):
        report = self._report()
        codes = self._codes(report)
        for want in ("latex_brace_unbalanced",     # \frac{a}{b 缺一个右花括号
                     "latex_unknown_cmd",          # \lamda
                     "naked_math_marker",          # 数学区外的 a_1
                     "fullwidth_alnum",             # 全角 x
                     "invisible_char",              # U+200B
                     "space_like_char",             # U+3000
                     "punct_mix",                   # 中文后跟西文冒号
                     "empty_text",                  # 纯空白段
                     "duplicate_text"):             # 两条一模一样的 ASR 段
            self.assertIn(want, codes, f"没检出 {want}")
        # 文件名/路径类字段不该被当成行文检查（board_state_01.png 里的下划线）
        paths = {f["path"] for f in report["findings"]}
        self.assertNotIn("boards[0].image", paths)
        # ASR 与 OCR 里同名的 video 字段不该被判成"重复条目"
        dup_paths = {f["path"] for f in report["findings"] if f["code"] == "duplicate_text"}
        self.assertEqual(dup_paths, {"segments[5].text"})

    def test_math_span_internal_checks(self):
        lex = self.lex
        f1 = guard.check_text("$a × x$", "p", "ocr", lex)
        self.assertIn("confusable_char", {f.code for f in f1})
        f2 = guard.check_text(r"$x = 一 + 2$", "p", "ocr", lex)
        self.assertIn("numeral_mix", {f.code for f in f2})
        f3 = guard.check_text(r"\(a+b\) 与 $c$", "p", "ocr", lex)
        self.assertIn("latex_delimiter_mixed", {f.code for f in f3})

    def test_latex_field_is_not_naked_math(self):
        findings = guard.check_text(
            r"D_f=X,\ R_f \subset Y", "regions[0].latex", "ocr",
            self.lex, latex_field=True)
        self.assertNotIn("naked_math_marker", {f.code for f in findings})

    def test_clean_text_has_no_high_findings(self):
        text = r"映射三要素：$D_{f}=X$，$R_{f} \subset Y$，f"
        findings = [f for f in guard.check_text(text, "p", "ocr", self.lex)
                    if f.severity == "high"]
        self.assertEqual(findings, [])


class GuardApplyTest(unittest.TestCase):
    """--apply 的护栏。这三条如果不灵，产物会被静默改坏。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guard_test_"))
        self.lexdir = self.tmp / "lexicon"
        shutil.copytree(STEP / "lexicon", self.lexdir)
        self.terms = guard.load_lexicon(self.lexdir)["terms"]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_replaces_known_wrong_forms(self):
        new, subs = guard.apply_terms_to_text("上节课我们讲了影射的定义。", "asr", self.terms)
        self.assertEqual(new, "上节课我们讲了映射的定义。")
        self.assertEqual(subs[0]["correct"], "映射")

    def test_single_char_entry_never_applied(self):
        """「像 ← 相」在词库里，但「相似矩阵」「相关变化率」里的「相」是对的。"""
        for text in ("相似矩阵的定义", "相关变化率", "相对误差"):
            new, subs = guard.apply_terms_to_text(text, "asr", self.terms)
            self.assertEqual(new, text, f"{text} 被误改")
            self.assertEqual(subs, [])

    def test_math_span_is_protected(self):
        new, _ = guard.apply_terms_to_text(r"$原相$ 与 原相", "asr", self.terms)
        self.assertEqual(new, r"$原相$ 与 原像")

    def test_longest_wrong_form_wins(self):
        new, _ = guard.apply_terms_to_text("标题是 2.0 片反 这本书", "ocr", self.terms)
        self.assertEqual(new, "标题是 2.0版 这本书")

    def test_ocr_scope_does_not_touch_asr_fields(self):
        new, _ = guard.apply_terms_to_text("2.0 片反", "asr", self.terms)
        self.assertEqual(new, "2.0 片反", "scope=ocr 的条目不该动 ASR 文本")

    def test_main_apply_keeps_original_and_writes_derived(self):
        asr_src = self.tmp / "asr.json"
        asr_src.write_text(json.dumps(_read("asr.sample.json"), ensure_ascii=False),
                           encoding="utf-8")
        before = asr_src.read_bytes()
        # 吃掉 main() 的控制台输出，别把单测日志刷满
        with contextlib.redirect_stdout(io.StringIO()):
            code = guard.main(["--asr", str(asr_src), "--apply",
                               "--lexicon-dir", str(self.lexdir),
                               "--outdir", str(self.tmp / "out")])
        self.assertEqual(code, 0)
        self.assertEqual(asr_src.read_bytes(), before, "原文件被改动了")
        derived = self.tmp / "out" / "asr.guard.json"
        self.assertTrue(derived.exists())
        text = derived.read_text(encoding="utf-8")
        self.assertIn("映射的定义", text)
        self.assertIn("原像和值域", text)
        self.assertTrue((self.tmp / "out" / "guard_report.json").exists())


class GuardLexiconTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guard_test_"))
        self.lexdir = self.tmp / "lexicon"
        shutil.copytree(STEP / "lexicon", self.lexdir)
        self.hotwords = guard.load_hotwords(guard.DEFAULT_HOTWORDS)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_shipped_lexicon_has_no_conflicts(self):
        lex = guard.load_lexicon(self.lexdir)
        problems, _ = guard.check_lexicon(lex, self.hotwords)
        self.assertEqual(problems, [])

    def test_conflict_is_detected(self):
        doc = json.loads((self.lexdir / "terms.zh.json").read_text(encoding="utf-8"))
        doc["terms"].append({"correct": "别的东西", "wrong": ["影射"], "apply": True,
                             "min_len": 2, "severity": "low"})
        guard.write_json(self.lexdir / "terms.zh.json", doc)
        lex = guard.load_lexicon(self.lexdir)
        problems, _ = guard.check_lexicon(lex, self.hotwords)
        self.assertTrue(any("同时映射到" in p for p in problems))

    def test_sync_seed_is_idempotent_and_keeps_docs(self):
        seed = guard.load_seed_terms(guard.DEFAULT_ASR_TERMS)
        self.assertIn("映射", seed)
        lex = guard.load_lexicon(self.lexdir)
        guard.sync_seed(lex, self.hotwords, seed)
        doc = json.loads((self.lexdir / "terms.zh.json").read_text(encoding="utf-8"))
        doc["terms"] = lex["terms"]
        guard.write_json(self.lexdir / "terms.zh.json", doc)
        n_first = len(lex["terms"])
        lex2 = guard.load_lexicon(self.lexdir)
        added, _, unregistered = guard.sync_seed(lex2, self.hotwords, seed)
        self.assertEqual(added, 0, "第二次同步不该重复添加")
        self.assertEqual(len(lex2["terms"]), n_first)
        self.assertTrue(unregistered, "未登记的热词应当单独汇总，不混进改动说明")
        self.assertIn("field_help", doc, "回写时丢了顶层说明字段")


class GuardSuggestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="guard_test_"))
        self.lexdir = self.tmp / "lexicon"
        shutil.copytree(STEP / "lexicon", self.lexdir)
        self.lex = guard.load_lexicon(self.lexdir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_suggest_finds_new_mishearing_variant(self):
        obj = {"segments": [{"text": "这就是迎射的定义。"},
                            {"text": "迎射很重要。"}]}
        items = guard.collect_items(obj, None)
        cands = guard.build_candidates(items, self.lex, [])
        hit = [c for c in cands if c["kind"] == "variant" and c["pattern"] == "迎射"]
        self.assertTrue(hit, "没把「迎射」挖成候选")
        self.assertEqual(hit[0]["correct_guess"], "映射")
        self.assertEqual(hit[0]["hits"], 2)

    def test_suggest_finds_garbled_and_unknown_latex(self):
        obj = {"lines": [{"text": "正常文本 🚀 混进来了 \\lamda 也在"}]}
        items = guard.collect_items(None, obj)
        cands = guard.build_candidates(items, self.lex, [])
        kinds = {(c["kind"], c["pattern"]) for c in cands}
        self.assertIn(("latex_cmd", "\\lamda"), kinds)
        self.assertIn(("garbled", "\U0001F680"), kinds)


if __name__ == "__main__":
    unittest.main(verbosity=2)

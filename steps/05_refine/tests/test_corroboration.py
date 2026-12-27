"""Regressions for corrected evidence and LLM formula preservation."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import align
import fuse
import ingest


def line(text, *, formula=False):
    return ingest.OcrLine("L1", text, text if formula else None, None,
                          "board.t_done", "b.png", "B1", [1, 2, 100, 40],
                          "formula" if formula else "text", False, "fixture")


def section(ln):
    return ingest.Section(1, "fixture", 0, 60, [ln], ["b.png"])


class Picks:
    def __init__(self, *ids):
        self.ids = list(ids)

    def select_units(self, payload):
        return {"matches": {"L1": self.ids}}


class MatchingRegressionTest(unittest.TestCase):
    def test_overlapping_sections_reuse_corrected_asr_tokens(self):
        units = [ingest.AsrUnit("u1", 5, 7, "wrong", [], match_text="alpha beta"),
                 ingest.AsrUnit("u2", 170, 172, "wide evidence", [])]
        sections = [section(line("alpha beta")), section(line("wide evidence"))]
        sections[1].id = 2
        bundle = SimpleNamespace(asr_units=units, asr_items=[], sections=sections)
        baseline = [align.align_section(sec, units, [])[0] for sec in sections]
        with patch.object(align, "tokens", wraps=align.tokens) as tokenize:
            actual, _ = align.align_all(bundle)
        self.assertEqual([rows for _, rows in actual], baseline)
        self.assertEqual(tokenize.call_count, len(units) + len(sections))

    def test_complete_latex_commands(self):
        for latex, spoken in [(r"\leq", "小于等于"), (r"\geq", "大于等于"),
                              (r"\iint", "二重积分"), (r"\simeq", "约等于")]:
            with self.subTest(latex=latex):
                self.assertEqual(align.tokens(latex), align.tokens(spoken))
        self.assertNotIn("eq", align.tokens(r"A \subseteq B"))
        self.assertNotIn("ilon", align.tokens(r"\epsilon"))

    def test_fraction_and_braced_power(self):
        self.assertEqual(align.normalize_text(r"\frac{a}{b}"), "b 分之 a")
        self.assertEqual(align.tokens("x^{2}+1"), align.tokens("x^2+1"))
        self.assertNotIn("平方", align.tokens("x^{20}"))
        self.assertIn("20", align.tokens("x^{20}"))

    def test_spaced_variables_stay_separate(self):
        self.assertEqual(align.tokens("x y z"), {"x", "y", "z"})
        self.assertEqual(align.tokens("C a u c h y"), align.tokens("Cauchy"))

    def test_corrected_text_used_in_both_alignment_paths(self):
        ln = line("alpha beta")
        u = ingest.AsrUnit("u0001", 5, 10, "unrelated", [1], match_text="alpha beta")
        for client in (None, Picks(u.id)):
            with self.subTest(client=client):
                rows, warnings = align.align_section(section(ln), [u], [], client)
                self.assertEqual(rows[0].unit_ids, [u.id])
                self.assertEqual(rows[0].evidence, ["unrelated"])
                self.assertFalse(any(w["code"] == "llm_align_weak_picks" for w in warnings))

    def test_phrase_uses_corrected_items_but_quotes_original(self):
        items = {1: ingest.AsrItem(1, 0, 3, "影射", match_text="映射"),
                 2: ingest.AsrItem(2, 3, 6, "无关讲解")}
        u = ingest.AsrUnit("u0001", 0, 6, "影射 无关讲解", [1, 2],
                           match_text="映射 无关讲解")
        self.assertEqual(align._clamp_phrase(align.tokens("映射"), u, items, {}),
                         (0, 3, "phrase", ["影射"]))

    def test_generic_word_cannot_validate_llm_match(self):
        ln = line("定义 收敛")
        u = ingest.AsrUnit("u0001", 5, 10, "定义", [1])
        rows, warnings = align.align_section(section(ln), [u], [], Picks(u.id))
        self.assertEqual(rows[0].unit_ids, [])
        self.assertTrue(any(w["code"] == "llm_align_weak_picks" for w in warnings))

    def test_score_belongs_to_selected_unit(self):
        ln = line("alpha beta gamma")
        units = [ingest.AsrUnit("u0001", 0, 4, ln.text, [1]),
                 ingest.AsrUnit("u0002", 30, 34, "alpha beta", [2])]
        idf = align.build_idf(units)
        rows, _ = align.align_section(section(ln), units, [], Picks("u0002"), idf)
        expected = align.score(align.tokens(ln.text), align.tokens(units[1].text), idf)
        self.assertEqual(rows[0].unit_ids, ["u0002"])
        self.assertAlmostEqual(rows[0].score, expected)
        self.assertLess(rows[0].score, 1.0)

    def test_repeated_unit_ids_do_not_use_up_selection_budget(self):
        ln = line("alpha beta")
        units = [ingest.AsrUnit("u0001", 5, 10, ln.text, [1]),
                 ingest.AsrUnit("u0002", 11, 14, ln.text, [2])]
        rows, _ = align.align_section(section(ln), units, [],
                                      Picks("u0001", "u0001", "u0001", "u0002"))
        self.assertEqual(rows[0].unit_ids, ["u0001", "u0002"])


class FormulaIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.ln = line("x^2+1", formula=True)
        self.sec = section(self.ln)
        self.row = align.AlignedLine(self.ln, 5, [5, 10], "unit", unit_ids=["u0001"])
        self.unit = ingest.AsrUnit("u0001", 5, 10, "这是一个函数", [1])
        self.evidence = fuse._evidence(self.sec, [self.row],
                                      {self.unit.id: self.unit}, [], [], [self.unit])

    def test_changed_relabelled_merged_and_invented_formulas_are_rejected(self):
        cases = [
            {"kind": "formula", "text": "x^2+2", "src": ["ocr:L1"]},
            {"kind": "text", "text": "x^2+1", "src": ["ocr:L1"]},
            {"kind": "formula", "text": "x^2+1", "src": ["ocr:L1", "asr:u0001"]},
            {"kind": "formula", "text": "x=7", "src": ["asr:u0001"]},
        ]
        for block in cases:
            with self.subTest(block=block):
                warnings, audit = [], []
                _, accepted = fuse._validate_blocks({"blocks": [block]},
                                                     self.evidence, warnings, audit)
                self.assertEqual(accepted, [])
                self.assertEqual(warnings[0]["code"], "llm_formula_rejected")
                self.assertEqual(audit[0]["action"], "rejected")
                self.assertEqual(audit[0]["after"], block["text"])

    def test_exact_formula_and_prose_rewrite_are_audited_separately(self):
        warnings, audit = [], []
        _, accepted = fuse._validate_blocks({"blocks": [
            {"kind": "formula", "text": self.ln.text, "src": ["ocr:L1"]},
            {"kind": "speech", "text": "这里介绍一个函数", "src": ["asr:u0001"]},
        ]}, self.evidence, warnings, audit)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(warnings, [])
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["action"], "rewritten")
        self.assertEqual(audit[0]["before"][0]["text"], self.unit.text)

    def test_formula_source_bytes_are_preserved(self):
        self.evidence[0]["text"] = "  x^2+1\n"
        _, accepted = fuse._validate_blocks({"blocks": [
            {"kind": "formula", "text": "x^2+1", "src": ["ocr:L1"]},
        ]}, self.evidence, [])
        self.assertEqual(accepted[0]["text"], "  x^2+1\n")

    def test_invalid_source_cannot_be_hidden_by_valid_source(self):
        warnings = []
        _, accepted = fuse._validate_blocks({"blocks": [
            {"kind": "speech", "text": "invented", "src": ["asr:u0001", "asr:u9999"]}
        ]}, self.evidence, warnings)
        self.assertEqual(accepted, [])
        self.assertEqual(warnings[0]["code"], "llm_bad_src")

    def test_rejected_formula_restored_with_coordinates_and_speech(self):
        class Changed:
            def integrate_section(client, payload):
                return {"blocks": [
                    {"kind": "formula", "text": "x^2+2", "src": ["ocr:L1"]},
                    {"kind": "speech", "text": "这是一个函数", "src": ["asr:u0001"]},
                ]}
        warnings, audit = [], []
        out = fuse._assemble_section(self.sec, [self.row], {self.unit.id: self.unit},
                                     [], audit, Changed(), warnings, [self.unit])
        restored = next(b for b in out["blocks"] if b["src"] == "ocr:L1")
        self.assertEqual(restored["text"], self.ln.text)
        self.assertEqual(restored["kind"], "formula")
        self.assertEqual(restored["bbox"], self.ln.bbox)
        self.assertEqual(restored["board"], self.ln.board)
        self.assertEqual(restored["added_by"], "union_guard")
        self.assertEqual(out["coverage"]["block_units"], 1)

    def test_full_pipeline_records_rejection_and_preserves_inputs(self):
        class Changed:
            calls = []
            def integrate_section(client, payload):
                return {"blocks": [
                    {"kind": "text", "text": "changed formula", "src": [e["src"]]}
                    for e in payload["evidence"] if e["kind"] == "formula"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "board_ocr").mkdir()
            docs = {
                "asr.json": {"segments": [{"start": 0, "end": 10, "text": "x 平方加一"}]},
                "boards.json": {"boards": [{"image": "b.png", "t_start": 0, "t_done": 10}]},
                "board_ocr/b.board_ocr.json": {"regions": [
                    {"kind": "formula", "text": "x^2+1", "latex": "x^2+1",
                     "bbox": [1, 2, 100, 40]}]},
            }
            for name, doc in docs.items():
                (root / name).write_text(json.dumps(doc), encoding="utf-8")
            before = {name: (root / name).read_bytes() for name in docs}
            with patch.object(fuse, "make_client", return_value=Changed()):
                out = fuse.run(root, quiet=True)
            audit = json.loads((root / "fuse.audit.json").read_text(encoding="utf-8"))
            self.assertEqual(out["meta"]["quality"]["llm_rejected"], 1)
            self.assertEqual(out["meta"]["quality"]["llm_repairs"], 0)
            self.assertEqual(out["meta"]["quality"]["lexicon_corrections"], 0)
            self.assertEqual(out["meta"]["alignment"]["retained_union_rate"], 1)
            self.assertTrue(any(c.get("action") == "rejected" for c in audit["corrections"]))
            formulas = [b["text"] for s in out["sections"] for b in s["blocks"]
                        if b["kind"] == "formula"]
            self.assertEqual(formulas, ["x^2+1"])
            for name, original in before.items():
                self.assertEqual((root / name).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()

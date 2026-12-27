r"""Offline tests for L2-L4 (no model / GPU / network)."""
from __future__ import annotations

import json
import threading
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
sys.path.insert(0, str(STEP))

import align
import fuse
import ingest
import llm
from llm import StubClient


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _asr() -> dict:
    return {
        "duration": 100.0,
        "segments": [
            {"start": 5.0, "end": 8.0, "text": "这里我们看"},
            {"start": 8.0, "end": 12.0, "text": "x 平方加一这个函数"},
            {"start": 14.0, "end": 18.0, "text": "它的定义域是实数集"},
            {"start": 24.0, "end": 28.0, "text": "再看下一个例子"},
            {"start": 30.0, "end": 34.0, "text": "映射把原像送到像"},
        ],
    }


def _board_workdir(root: Path) -> Path:
    _write(root / "asr.json", _asr())
    _write(root / "boards.json", {"boards": [
        {"image": "b1.png", "t_start": 0.0, "t_done": 20.0},
        {"image": "b2.png", "t_start": 20.0, "t_done": 40.0},
    ]})
    _write(root / "board_ocr" / "b1.board_ocr.json", {"regions": [
        {"id": "r1", "bbox": [0, 0, 100, 40], "latex": "x^2+1", "kind": "formula"},
        {"id": "r2", "bbox": [0, 50, 100, 90], "text": "定义域：实数集", "kind": "text"},
    ]})
    _write(root / "board_ocr" / "b2.board_ocr.json", {"regions": [
        {"id": "r1", "bbox": [0, 0, 100, 40], "text": "映射：原像到像", "kind": "text"},
    ]})
    return root


class NormalizeAsrTest(unittest.TestCase):
    def test_end_only_is_reconstructed(self):
        doc = {"segments": [{"end": 3.0, "text": "第一句"},
                            {"end": 7.0, "text": "第二句"}]}
        items, units, gran, dur, warns, _ = ingest.normalize_asr(doc)
        self.assertEqual([round(x.start, 2) for x in items], [0.0, 3.0])
        self.assertEqual(dur, 7.0)
        self.assertEqual(gran, "fragment")
        self.assertTrue(units)

    def test_units_are_deterministic(self):
        a = ingest.normalize_asr(_asr())[1]
        b = ingest.normalize_asr(_asr())[1]
        self.assertEqual([x.to_dict() for x in a], [x.to_dict() for x in b])
        self.assertEqual([x.id for x in a], [f"u{i:04d}" for i in range(1, len(a) + 1)])

    def test_start_after_end_is_repaired(self):
        doc = {"segments": [{"start": 9.0, "end": 4.0, "text": "坏区间"}]}
        items, _, _, _, warns, _ = ingest.normalize_asr(doc)
        self.assertEqual((items[0].start, items[0].end), (4.0, 9.0))
        self.assertTrue(any(w["code"] == "asr_start_after_end" for w in warns))


class LoadInputTest(unittest.TestCase):
    def test_mixed_text_is_not_formula(self):
        ln = ingest.OcrLine("L1", "例1 设 f(x)=x^2+1", None, 1.0, "t",
                            None, None, None, None, False, "p")
        self.assertFalse(ln.is_formula)

    def test_board_level_load_and_sections(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            self.assertEqual(len(b.boards), 2)
            self.assertEqual(len(b.lines), 3)
            self.assertEqual([x.t_done for x in b.boards], [20.0, 40.0])
            self.assertEqual(b.sections[0].t_start, 0.0)
            self.assertLessEqual(b.sections[0].t_end, 25.0)
            self.assertEqual(b.sections[1].t_start, 20.0)
            self.assertEqual(b.sections[0].lines[0].key, "B001L001")

    def test_line_level_join(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root / "asr.json", _asr())
            _write(root / "ocr.json", {"lines": [
                {"id": 1, "text": "x^2+1", "t_first": 18.0},
                {"id": 2, "text": "定义域：实数集", "t_first": 19.0},
            ]})
            _write(root / "lines.json", {"lines": [
                {"id": 1, "bbox_native": [0, 0, 100, 40]},
                {"id": 2, "bbox_native": [0, 50, 100, 90]},
            ]})
            b = ingest.load_inputs(root)
            self.assertEqual([x.key for x in b.lines], ["L1", "L2"])
            self.assertEqual(b.lines[0].bbox, [0.0, 0.0, 100.0, 40.0])
            self.assertEqual(b.lines[0].t, 18.0)
            self.assertFalse(b.sections[0].unknown_time)
            self.assertEqual(b.sections[0].t_start, 18.0)
            aligned, _ = align.align_all(b)
            formula = aligned[0][1][0]
            self.assertIn(formula.time_quality, ("phrase", "unit"))
            self.assertGreaterEqual(formula.t, 5.0)

    def test_missing_board_time_is_not_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root / "asr.json", _asr())
            _write(root / "boards.json", {"boards": [
                {"image": "b1.png", "t_start": None, "t_done": None}]})
            _write(root / "board_ocr" / "b1.board_ocr.json", {"regions": [
                {"text": "x^2+1", "latex": "x^2+1"}]})
            b = ingest.load_inputs(root)
            self.assertIsNone(b.lines[0].t)
            self.assertTrue(b.sections[0].unknown_time)
            self.assertTrue(any(w["code"] == "board_time_unknown" for w in b.warnings))


class AlignTest(unittest.TestCase):
    def test_symbol_only_formula_gets_nonzero_score(self):
        cases = [
            ("f: X \\to Y", "设 f 是从 X 到 Y 的一个映射"),
            ("D_f=X,\\ R_f \\subset Y", "其中定义域 D f 等于 X"),
            ("f^{-1}(5)=\\{2,-2\\}", "所以 f 逆五等于正负二"),
        ]
        for latex, spoken in cases:
            with self.subTest(latex=latex):
                a, b = align.tokens(latex, True), align.tokens(spoken)
                self.assertGreater(align.score(a, b, formula=True), 0.2)

    def test_unrelated_formula_does_not_score(self):
        cases = [
            ("x^2+1", "矩阵 一 二 三 四"),
            ("A \\subset B", "x 平方加一"),
            ("\\frac{a}{b}", "阿尔法加贝塔"),
        ]
        for latex, spoken in cases:
            with self.subTest(latex=latex):
                a, b = align.tokens(latex, True), align.tokens(spoken)
                self.assertEqual(align.score(a, b, formula=True), 0.0)

    def test_formula_matches_spoken_math(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            idf = align.build_idf(b.asr_units)
            rows, _ = align.align_section(b.sections[0], b.asr_units, b.asr_items, None, idf)
            formula = rows[0]
            self.assertGreater(formula.score, 0.3)
            self.assertIn(formula.time_quality, ("phrase", "unit"))
            self.assertIsNotNone(formula.t)
            self.assertGreaterEqual(formula.t, 5.0)
            self.assertLessEqual(formula.t, 20.0)
            self.assertIn("u", formula.unit_ids[0])

    def test_text_line_matches_definition(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            idf = align.build_idf(b.asr_units)
            rows, _ = align.align_section(b.sections[0], b.asr_units, b.asr_items, None, idf)
            definition = rows[1]
            self.assertIn(definition.time_quality, ("phrase", "unit", "interpolated"))
            self.assertIsNotNone(definition.t)

    def test_time_is_monotonic_inside_section(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            rows, _ = align.align_all(b)
            ts = [r.t for _, rs in rows for r in rs if r.t is not None]
            self.assertEqual(ts, sorted(ts))

    def test_llm_candidate_set_is_capped(self):
        units = [ingest.AsrUnit(f"u{i:04d}", i * 2.0, i * 2.0 + 1.5,
                                "映射 定义 内容", [i + 1]) for i in range(100)]
        items = [ingest.AsrItem(i + 1, u.start, u.end, u.text) for i, u in enumerate(units)]
        ln = ingest.OcrLine("L1", "映射 定义", None, 10.0, "t", None, None,
                            None, None, False, "p")
        sec = ingest.Section(1, "测试", 0.0, 200.0, [ln], [])
        stub = StubClient()
        align.align_section(sec, units, items, stub, align.build_idf(units))
        self.assertTrue(stub.calls)
        self.assertLessEqual(len(stub.calls[0]["payload"]["units"]),
                             align.MAX_LLM_CANDIDATES)


class FuseBudgetTest(unittest.TestCase):
    def test_evidence_chunking(self):
        evidence = [{"kind": "text", "text": "映射定义" * 20,
                     "src": f"ocr:{i}", "t": float(i)} for i in range(60)]
        chunks = fuse._chunk_evidence(evidence, limit=300)
        self.assertGreater(len(chunks), 1)
        for ch in chunks:
            self.assertLessEqual(sum(fuse._token_estimate(e["text"]) for e in ch),
                                 300 + fuse._token_estimate("映射定义" * 20))


class FuseTest(unittest.TestCase):
    def test_single_ocr_read_keeps_board_indices_across_missing_and_damaged_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write(root / "asr.json", _asr())
            _write(root / "boards.json", {"boards": [
                {"image": "missing.png", "t_done": 2},
                {"image": "broken.png", "t_done": 4},
                {"image": r"boards\right.png", "t_done": 15}]})
            good = root / "board_ocr" / "right.board_ocr.json"
            _write(good, {"regions": [{"text": "说明映射"}]})
            (good.parent / "broken.board_ocr.json").write_bytes(b"{")
            with patch.object(Path, "read_text", autospec=True, side_effect=Path.read_text) as read:
                fuse.run(root, profile="stub", apply=True, quiet=True)
            self.assertEqual(sum(c.args[0] == good for c in read.call_args_list), 1)
            derived = root / "board_ocr_guard"
            self.assertEqual([p.name for p in derived.iterdir()], [good.name])
            self.assertEqual(json.loads((derived / good.name).read_bytes()), json.loads(good.read_bytes()))

    def test_cli_entry_point(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            rc = fuse.main([str(root), "--profile", "stub", "--quiet"])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "fuse.json").exists())

    def test_stub_end_to_end_and_inputs_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            before = (root / "asr.json").read_bytes()
            fuse.run(root, profile="stub", quiet=True)
            self.assertEqual((root / "asr.json").read_bytes(), before)
            doc = json.loads((root / "fuse.json").read_text(encoding="utf-8"))
            self.assertEqual(len(doc["sections"]), 2)
            self.assertTrue(doc["sections"][0]["blocks"])
            self.assertEqual(fuse.validate_fuse(doc), [])
            self.assertTrue(doc["meta"]["schema_ok"])
            self.assertTrue((root / "fuse.audit.json").exists())
            self.assertTrue((root / "tune_report.txt").exists())
            for sec in doc["sections"]:
                for b in sec["blocks"]:
                    self.assertIn("src", b)
                    self.assertNotIn("t=", b["text"])

    def test_apply_writes_derived_only(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            original = (root / "asr.json").read_bytes()
            fuse.run(root, profile="stub", apply=True, quiet=True)
            self.assertEqual((root / "asr.json").read_bytes(), original)
            self.assertTrue((root / "asr.guard.json").exists())
            self.assertTrue((root / "ocr.guard.json").exists())
            self.assertTrue((root / "board_ocr_guard" / "b1.board_ocr.json").exists())

    def test_no_llm_profile_runs(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            fuse.run(root, profile="none", quiet=True)
            doc = json.loads((root / "fuse.json").read_text(encoding="utf-8"))
            self.assertTrue(doc["sections"][0]["blocks"])

    def test_lexicon_correction_is_in_output_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            asr = _asr()
            asr["segments"][0]["text"] = "上节课我们讲了影射的定义"
            _write(root / "asr.json", asr)
            fuse.run(root, profile="stub", quiet=True)
            doc = json.loads((root / "fuse.json").read_text(encoding="utf-8"))
            texts = [b["text"] for sec in doc["sections"] for b in sec["blocks"]]
            self.assertTrue(any("映射" in t for t in texts))
            audit = json.loads((root / "fuse.audit.json").read_text(encoding="utf-8"))
            self.assertTrue(any(c["correct"] == "映射" for c in audit["corrections"]))


class LlmProtocolTest(unittest.TestCase):
    def test_openai_compatible_client(self):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                self.rfile.read(n)
                body = {"choices": [{"message": {"content": "```json\n{\"matches\": {}}\n```"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2,
                                  "total_tokens": 12}}
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cfg = llm.LlmConfig(base_url=f"http://127.0.0.1:{srv.server_port}",
                                model="mock", send_template_kwargs=False)
            client = llm.LlmClient(cfg)
            got = client.select_units({"section": {"id": 1}, "lines": [], "units": []})
            self.assertEqual(got, {"matches": {}})
            self.assertTrue(client.calls)
            self.assertEqual(client.usage["prompt_tokens"], 10)
            self.assertEqual(client.usage["completion_tokens"], 2)
        finally:
            srv.shutdown()
            th.join(timeout=2)
            srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)


class UnionEvidenceTest(unittest.TestCase):
    def test_evidence_keeps_unmatched_asr_and_unmatched_ocr(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            sec = b.sections[1]
            idf = align.build_idf(b.asr_units)
            rows, _ = align.align_section(sec, b.asr_units, b.asr_items, None, idf)
            section_units = [u for u in b.asr_units if u.end >= sec.t_start - sec.backtrack
                             and u.start <= sec.t_end + 2.0]
            ev = fuse._evidence(sec, rows, {u.id: u for u in b.asr_units}, [], [],
                                section_units)
            self.assertTrue(any(e["kind"] != "speech" for e in ev))
            self.assertTrue(any(e["kind"] == "speech" and not e["matched"] for e in ev))

    def test_union_guard_appends_sources_the_llm_dropped(self):
        class DropLLM:
            def integrate_section(self, payload):
                return {"title": "tt", "blocks": [
                    {"kind": "formula", "text": "x^2+1", "src": ["ocr:B001L001"]}
                ]}
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            sec = b.sections[0]
            idf = align.build_idf(b.asr_units)
            rows, _ = align.align_section(sec, b.asr_units, b.asr_items, None, idf)
            section_units = [u for u in b.asr_units if u.end >= sec.t_start - sec.backtrack
                             and u.start <= sec.t_end + 2.0]
            warnings = []
            out = fuse._assemble_section(sec, rows, {u.id: u for u in b.asr_units},
                                         [], [], DropLLM(), warnings, section_units)
            srcs = {x for blk in out["blocks"] for x in blk.get("sources", [])}
            self.assertIn("ocr:B001L001", srcs)
            self.assertIn("ocr:B001L002", srcs)
            self.assertTrue(any(x.startswith("asr:") for x in srcs))
            self.assertTrue(any(blk.get("added_by") == "union_guard"
                                for blk in out["blocks"]))

    def test_fuse_keeps_every_asr_unit_and_reports_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            root = _board_workdir(Path(td))
            b = ingest.load_inputs(root)
            fuse.run(root, profile="stub", quiet=True)
            doc = json.loads((root / "fuse.json").read_text(encoding="utf-8"))
            srcs = {x for sec in doc["sections"] for blk in sec["blocks"]
                    for x in blk.get("sources", [])}
            for u in b.asr_units:
                self.assertIn("asr:" + u.id, srcs)
            a = doc["meta"]["alignment"]
            self.assertEqual(a["asr_units"], len(b.asr_units))
            self.assertEqual(a["retained_asr"], len(b.asr_units))
            self.assertEqual(a["ocr_lines"], len(b.lines))
            self.assertEqual(a["retained_ocr"], len(b.lines))
            self.assertLessEqual(a["retained_union_rate"], 1.0)

    def test_speech_outside_board_windows_becomes_its_own_section(self):
        with tempfile.TemporaryDirectory() as td:
            b = ingest.load_inputs(_board_workdir(Path(td)))
            units = [ingest.AsrUnit("u9999", 80.0, 90.0, "结尾总结", [99])]
            mapping, extra = fuse._assign_section_units(b.sections, units, 100.0)
            self.assertEqual(len(extra), 1)
            self.assertEqual(extra[0].lines, [])
            self.assertEqual(mapping[extra[0].id][0].id, "u9999")

"""分章拼稿、独立重试和双帧数值证据的离线回归。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as chapters
import numeric_evidence as evidence


class EvidenceTest(unittest.TestCase):
    def test_sequence_witnesses(self):
        def scan(a,b):
            return evidence.sequence_witnesses(f"0 formula ocr:B01L01 ${a}$\n1 text ocr:B02L01 ${b}$")
        self.assertFalse(scan("b_n=2^n",r"b_{n+1}=2\cdot b_n"))
        self.assertIn("左侧=8、右侧=12",scan("b_n=2^n","b_{n+1}=3b_n"))
        self.assertIn("左侧=9/4、右侧=3/2",scan(r"a_n=(1+\frac{1}{n})^n",r"a_n<1+\sum_{k=2}^n\frac{1}{k!}"))
        for bad in (r"\input{n}", "n^99999", "n/0", "n^", "n.2", "n^{n^9}"):
            self.assertFalse(scan("b_n="+bad,"b_{n+1}=3b_n"))
        self.assertFalse(evidence.sequence_witnesses("0 text ocr:B1L1 $a_n=n$\n本章完整证据\n1 text ocr:B2L1 $a_{n+1}=3a_n$"))

    row = dict(name="甲烷", symbol="CH₄", field="热容比", unit="1", value="3.16")

    def doc(self, text="那么甲烷是三点六"):
        return {"sections": [{"blocks": [dict(kind="speech", t=5, text=text)]}]}

    def test_double_read_and_exact_offsets(self):
        doc = self.doc("甲烷是三点六，甲烷3.6")
        report = evidence.verify(doc, lambda t: [self.row])
        self.assertEqual(len(report["verified"]), 2)
        out = evidence.overlay(doc, report)
        self.assertEqual(out["sections"][0]["blocks"][0]["text"], "甲烷是3.16，甲烷3.16")
        with self.assertRaises(ValueError):
            evidence.overlay(out, report)

    def test_unconfirmed(self):
        for rows in [[], [dict(self.row, value="3.6")], [dict(self.row, unit="J")],
                     [dict(self.row, field="温度")], [self.row, dict(self.row, value="3.61")]]:
            out = evidence.verify(self.doc(), lambda t: [self.row] if t == 5 else rows)
            self.assertFalse(out["verified"])
            self.assertEqual(len(out["pending"]), 1)
        for text in ["乙烷是3.6", "这里有3.6", "甲烷的温度为3.6", "甲烷是-3.6"]:
            self.assertFalse(evidence.verify(self.doc(text), lambda t: [self.row])["verified"])

    def test_correct_name_and_number(self):
        hits = evidence.verify(self.doc(), lambda t: [self.row])["verified"]
        for bad in ["乙烷 3.16", "甲烷 3.6\n乙烷 3.16", "甲烷 3.1609", "甲烷 3.6，乙烷 3.16"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evidence.check_anchors(bad, hits)
        evidence.check_anchors(r"CH$_4$ & 3.160", hits)
        evidence.check_anchors("甲烷 3.16，乙烷 3.6", hits)


    def test_stale_or_changed_evidence_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root/"fuse.json"
            src.write_text(json.dumps(self.doc()))
            req = evidence.verify(self.doc(), lambda t: [self.row])
            req["fuse_sha"] = hashlib.sha256(src.read_bytes()).hexdigest()
            (root/"chapter_request.json").write_text(json.dumps(req))
            with self.assertRaises(ValueError):
                evidence.bound_request(root)
            copy = root/"fuse.verified.json"
            copy.write_text(json.dumps(evidence.overlay(self.doc(), req)))
            self.assertEqual(evidence.bound_request(root)["verified"], req["verified"])
            copy.write_text(src.read_text())
            with self.assertRaises(ValueError):
                evidence.bound_request(root)
            src.write_text(json.dumps(self.doc("不同内容")))
            self.assertIsNone(evidence.bound_request(root))

    def test_visual_cache_keyed_by_image_not_file_name(self):
        from unittest.mock import Mock
        client = Mock()
        client.chat_image.return_value = ("识别内容", {})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "api_base": SimpleNamespace(APIClient=lambda: client),
                "figure_selection": SimpleNamespace(collect_candidate_figures=lambda _: ([], []))}):
            root = Path(tmp)
            frame = root/"frame.jpg"
            refs = [{"path":frame.name}]
            frame.write_bytes(b"one")
            self.assertEqual(evidence.describe(root,refs), {frame.name:"识别内容"})
            evidence.describe(root,refs)
            self.assertEqual(client.chat_image.call_count, 1)
            frame.write_bytes(b"other")
            client.chat_image.return_value = ("", {})
            with self.assertRaises(ValueError):
                evidence.describe(root,refs)
            self.assertEqual(client.chat_image.call_count, 2)


class ChaptersTest(unittest.TestCase):
    def test_coverage(self):
        for n in (1, 5, 71, 500):
            sections = [{"blocks":[{"text":"段"*470}]}]*n
            plan = chapters.plan(sections)
            self.assertEqual([i for a,b in plan for i in range(a,b)], list(range(n)))
            self.assertLessEqual(len(plan), 12)
        with self.assertRaises(ValueError):
            chapters.plan([])

    def test_figure_and_labels(self):
        body = r"\section{标题}\label{x}\eqref{x}"+"正文"*60
        chapters.validate(body+r"\\[2pt] \[x\] % \(", [], [], "01", [])
        figures = [{"placeholder":"%%FIG1%%","id":"FIG001"}]
        selected = [dict(id="FIG001",selected=True)]
        for s, decisions in [(body, selected), (body, []), (body+r"\(", [])]:
            with self.assertRaises(ValueError):
                chapters.validate(s, decisions, figures, "01", [])
        out, _ = chapters.validate(body+"\n%%FIG001%%", selected, figures, "01", [])
        self.assertIn("%%FIG1%%", out)
        self.assertIn(r"\label{01:x}\eqref{01:x}", out)

    def test_only_failed_chapter_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"dsh_work"
            for name in ["workspace/evidence", "workspace/sections", "template", "output"]:
                (work/name).mkdir(parents=True)
            (work/"workspace/candidate_figures.json").write_text('{"figures":[]}')
            (work/"workspace/evidence/index.txt").write_text("header\n1\n2\n")
            (work/"template/preamble.tex").write_text(r"\begin{document}")
            src = root/"fuse.json"
            src.write_text(json.dumps(dict(sections=[dict(blocks=[dict(text="a"*8000)])]*2)))
            (root/"chapter_request.json").write_text(json.dumps(dict(
                fuse_sha=hashlib.sha256(src.read_bytes()).hexdigest())))
            def fake(cmd, cwd, **opts):
                if cwd.name != "02-1":
                    (cwd/"chapter.tex").write_text(r"\section{"+cwd.name+"}"+"x"*100)
                return SimpleNamespace(returncode=0)
            def stats(home):
                return dict(llm_calls=1, tool_calls=1, tool_by_name={"write":1}, compaction_count=0,
                            input_uncached_tokens=100, cache_read_tokens=0, output_tokens=20,
                            estimated_cost_cny=0.1, max_context_tokens=120)
            dw = SimpleNamespace(_subproc_kwargs=dict, parse_zstd_telemetry=stats)
            with patch.object(chapters.subprocess,"run",fake):
                out = chapters.schedule(dw, root, work, str, {}, 300, 1)
            self.assertEqual(out["attempts"],3)
            self.assertEqual([len(c["attempts"]) for c in out["chapters"]],[1,2])
            self.assertAlmostEqual(out["estimated_cost_cny"],0.3)
            tex = (work/"output/notes.tex").read_text()
            self.assertLess(tex.index("01-1"), tex.index("02-2"))

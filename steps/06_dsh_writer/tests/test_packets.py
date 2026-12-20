"""证据预处理与不包含原始命令的遥测。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dsh_writer as writer


class PacketTest(unittest.TestCase):
    def test_no_dropped_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            rows = [{"kind": k, "text": v, "t": 2.3, "src": "board-7"}
                    for k, v in [("formula", r"\alpha=1"), ("speech", "原句"), ("text", "原句"),
                                 ("figure", "图示")]]
            (p/"fuse.json").write_text(json.dumps({"sections": [{"blocks": rows}, {"blocks": []}]}))
            writer.build_evidence_packets(p, p)
            body = (p/"evidence/001.txt").read_text(encoding="utf-8")
            self.assertEqual(body.count("原句"), 2)
            self.assertIn(r"\alpha=1", body)
            self.assertIn("board-7", body)
            self.assertIn("图示", body)
            self.assertIn("002.txt", (p/"evidence/index.txt").read_text(encoding="utf-8"))
            with writer.DraftTimeline(p) as timeline:
                (p/"workspace/sections").mkdir(parents=True)
                (p/"workspace/sections/first.tex").write_text("text")
                timeline.sample()
            self.assertEqual([e["stage"] for e in timeline.events], ["section"])

    def test_assembly_coverage_and_order(self):
        from assemble_sections import assemble
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root/"workspace"
            for path in (ws/"sections", root/"template", root/"output"):
                path.mkdir(parents=True)
            (root/"fuse.json").write_text('{"sections":[{},{}]}')
            writer.build_evidence_packets(root, ws)
            (root/"template/preamble.tex").write_text(r"\begin{document}")
            (ws/"sections/02.tex").write_text("% packets: 2-2\nB")
            with self.assertRaises(ValueError):
                assemble(root)
            self.assertEqual(assemble(root, True)["missing"], [1])
            (ws/"sections/01.tex").write_text("% packets: 1-1\nA")
            assemble(root)
            tex = (root/"output/notes.tex").read_text()
            self.assertLess(tex.index("A"), tex.index("B"))
            self.assertIn(r"\end{document}", tex)
            (ws/"sections/02.tex").write_text("% packets: 1-2\nB")
            with self.assertRaises(ValueError):
                assemble(root)

    def test_turn_stats_without_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"sessions").mkdir()
            (p/"sessions/session.v4.jsonl.zstd").touch()
            data = {"message": {"content": [{"type": "tool-call", "name": "bash", "args": "PRIVATE"}]},
                    "usage": {"inputTokens": 47, "cacheReadTokens": 200, "outputTokens": 12}}
            raw = json.dumps({"type": "assistant/message", "data": data})
            with patch.object(writer.shutil, "which", return_value="zstd"), \
                 patch.object(writer.subprocess, "check_output", return_value=raw):
                tele = writer.parse_zstd_telemetry(p)
            self.assertEqual(tele["turns"][0]["tools"], ["bash"])
            self.assertEqual(tele["turns"][0]["context"], 247)
            self.assertNotIn("PRIVATE", str(tele))
            self.assertEqual(tele["tool_by_name"], {"bash": 1})

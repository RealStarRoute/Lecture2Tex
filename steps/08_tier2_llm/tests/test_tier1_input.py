r"""档2 只接档1 的 tier1.json：不读 boards/board_ocr/asr/fuse。"""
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

import polish_tex


def _tier1() -> dict:
    return {
        "schema_version": 1,
        "meta": {"video": "demo.mp4", "duration": 40.0, "source": "fuse.json"},
        "sections": [{
            "id": 1, "title": "2.0版 映射的定义", "t_start": 0.0, "t_end": 40.0,
            "boards": ["b1.png"],
            "blocks": [
                {"kind": "text", "text": "2.0版 映射的定义",
                 "src": "ocr:B001L001", "t": 0.0, "time_quality": "unit"},
                {"kind": "formula", "text": "f: X \\to Y",
                 "src": "ocr:B001L002", "t": 12.0, "time_quality": "unit"},
                {"kind": "speech", "text": "设 f 是从 X 到 Y 的一个映射",
                 "src": "asr:u0002", "t": 12.0, "t_span": [12.0, 20.0],
                 "time_quality": "unit"},
            ],
        }],
    }


class Tier1InputTest(unittest.TestCase):
    def test_missing_formula_is_repaired(self):
        seg = {"lines": [{"text": "D_f=X", "is_latex": True}]}
        txt, n = polish_tex.repair_missing_formulas(seg, "这里没有公式")
        self.assertEqual(n, 1)
        self.assertIn("D_f=X", txt)
        # 补录走 fit_width：公式被包进 adjustbox 收宽盒（不再是裸 \[）
        self.assertIn("adjustbox", txt)

    def test_load_and_prompt(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tier1.json"
            p.write_text(json.dumps(_tier1(), ensure_ascii=False), encoding="utf-8")
            segs, asr = polish_tex.load_segments_tier1(p)
            self.assertEqual(len(segs), 1)
            self.assertEqual(len(segs[0]["lines"]), 2)
            self.assertEqual(len(segs[0]["speech"]), 1)
            prompt = polish_tex.build_prompt(
                segs[0], asr["segments"], "board={{board}}\nasr={{asr}}")
            self.assertIn("2.0版 映射的定义", prompt)
            self.assertIn("f: X \\to Y", prompt)
            self.assertIn("[12s] 设 f 是从 X 到 Y 的一个映射", prompt)

    def test_main_auto_detects_tier1_without_upstream(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tier1.json").write_text(
                json.dumps(_tier1(), ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = polish_tex.main([str(root), "--show-prompt"])
            self.assertEqual(rc, 0)
            self.assertIn("tier1.json", buf.getvalue())
            self.assertIn("2.0版 映射的定义", buf.getvalue())
            self.assertFalse((root / "asr.json").exists())
            self.assertFalse((root / "boards.json").exists())


class SanitizeCommandsTest(unittest.TestCase):
    def test_pseudo_command_inside_latin_word_is_dropped(self):
        self.assertEqual(
            polish_tex.sanitize_llm_commands(r"Cau\ch{y}列"),
            "Cauch{y}列")

    def test_real_greek_command_after_letter_is_kept(self):
        s = polish_tex.sanitize_llm_commands(r"C\theta^{n}+k\varepsilon")
        self.assertEqual(s, r"C\theta^{n}+k\varepsilon")

if __name__ == "__main__":
    unittest.main(verbosity=2)

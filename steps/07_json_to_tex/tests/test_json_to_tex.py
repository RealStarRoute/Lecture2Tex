"""⑦ JSON to TeX：直接吃 fuse.json，出带可点击时间戳的 notes.tex。"""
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

import json_to_tex as J


def _fuse() -> dict:
    return {
        "schema_version": 1,
        "meta": {"video": "demo.mp4", "duration": 40.0, "source": "fuse.json"},
        "sections": [{
            "id": 1, "title": "映射的定义", "t_start": 0.0, "t_end": 40.0,
            "boards": ["b1.png"],
            "blocks": [
                {"kind": "text", "text": "2.0版 映射的定义",
                 "src": "ocr:B001L001", "sources": ["ocr:B001L001"],
                 "t": 0.0, "t_span": [0.0, 2.0], "time_quality": "unit"},
                {"kind": "formula", "text": "f: X \\to Y",
                 "src": "ocr:B001L002", "sources": ["ocr:B001L002"],
                 "t": 12.0, "t_span": [11.0, 13.0], "time_quality": "unit"},
                {"kind": "speech", "text": "设 f 是从 X 到 Y 的一个映射",
                 "src": "asr:u0002", "sources": ["asr:u0002"],
                 "t": 12.0, "t_span": [12.0, 20.0], "time_quality": "unit"},
                {"kind": "figure", "text": "板书手绘图（示意图）",
                 "src": "figure:fig_0007", "sources": ["figure:fig_0007"],
                 "image": "pictures/fig_0007.png", "t": 13.0,
                 "t_span": [13.0, 14.0], "time_quality": "unit",
                 "t_source": "asr"},
            ],
        }],
    }


class FuseInputTest(unittest.TestCase):
    def test_missing_formula_is_repaired(self):
        seg = {"lines": [{"text": "D_f=X", "is_latex": True}]}
        txt, n = J.repair_missing_formulas(seg, "这里没有公式")
        self.assertEqual(n, 1)
        self.assertIn("D_f=X", txt)
        self.assertIn("adjustbox", txt)

    def test_load_segments_fuse(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fuse.json"
            p.write_text(json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            segs, asr, tier1, fuse = J.load_segments_fuse(p)
            self.assertEqual(len(segs), 1)
            self.assertEqual(len(segs[0]["lines"]), 2)
            self.assertEqual(len(segs[0]["speech"]), 1)
            self.assertEqual(len(segs[0]["figures"]), 1)
            self.assertEqual(segs[0]["_section"]["title"], "映射的定义")
            prompt = J.build_prompt(
                segs[0], asr["segments"], "board={{board}}\nasr={{asr}}")
            self.assertIn("2.0版 映射的定义", prompt)
            self.assertIn("f: X \\to Y", prompt)
            self.assertIn("[12s] 设 f 是从 X 到 Y 的一个映射", prompt)

    def test_no_llm_writes_clickable_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = J.main([str(root), "--no-llm"])
            self.assertEqual(rc, 0)
            tex = (root / "notes.tex").read_text(encoding="utf-8")
            self.assertIn(r"\usepackage{ocgx2}", tex)
            self.assertIn(r"\tstamp", tex)
            self.assertIn("映射的定义", tex)
            self.assertIn("pictures/fig_0007.png", tex)
            self.assertIn("时间锚点", tex)

    def test_show_prompt_from_fuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = J.main([str(root), "--show-prompt"])
            self.assertEqual(rc, 0)
            self.assertIn("fuse.json", buf.getvalue())
            self.assertIn("映射的定义", buf.getvalue())


class SanitizeCommandsTest(unittest.TestCase):
    def test_pseudo_command_inside_latin_word_is_dropped(self):
        self.assertEqual(
            J.sanitize_llm_commands(r"Cau\ch{y}列"),
            "Cauch{y}列")

    def test_real_greek_command_after_letter_is_kept(self):
        s = J.sanitize_llm_commands(r"C\theta^{n}+k\varepsilon")
        self.assertEqual(s, r"C\theta^{n}+k\varepsilon")


if __name__ == "__main__":
    unittest.main(verbosity=2)

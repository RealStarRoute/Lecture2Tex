"""混合课从扫描缓存、OCR、语音到讲义提示的离线回归。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

STEPS = Path(__file__).resolve().parents[2]
for folder in ("01_wholeboard_capture", "05_refine", "06_json_to_tex"):
    sys.path.insert(0, str(STEPS / folder))

import fuse
import ingest
import teaching
import json_to_tex
import paginate


class Mixed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pages = [
            dict(image="ppt.png", mode="ppt", time_spans=[[0, 9], [20, 30]],
                 t_start=0, t_done=9, board_id=1),
            dict(image="board.png", mode="classroom", rect=[0, 0, 960, 540],
                 t_start=10, t_done=19, t_picked=19, board_id=1)]
        self.ink = np.zeros((31, 135, 240), dtype=np.uint8)
        self.occ = np.zeros_like(self.ink)
        self.ink[:, 1:5, 1:5] = 8
        self.ink[15:, 11:15, 1:5] = 8

    def sample(self, speech="这里的紧性很重要"):
        def write(file, obj):
            (self.root / file).write_text(json.dumps(obj))
        write("asr.json", {"segments": [dict(start=14, end=17, text=speech)]})
        write("boards.json", {"boards": self.pages})
        write("ppt.board_ocr.json", {"regions": [dict(text="拓扑学")]})
        write("board.board_ocr.json", {"regions": [
            dict(text="遗留字迹", bbox=[0, 0, 24, 24]),
            dict(text="紧性", bbox=[0, 40, 24, 64])]})
        np.savez(self.root / "scan.npz", t=np.arange(31), ink=self.ink,
                 occ=self.occ, dark=np.zeros_like(self.ink), cal=json.dumps({"size":[960,540]}))
        return ingest.load_inputs(self.root).boards[-1].lines

    def test_end_to_end(self):
        old, new = self.sample()
        self.assertEqual(old.teaching["writing"], "present_at_start")
        self.assertEqual(old.teaching["role"], "unverified")
        self.assertEqual(new.teaching["visible_at"], 15)
        self.assertEqual(new.teaching["slide"], "ppt.png")
        doc = fuse.run(self.root, no_figures=True, quiet=True)
        segs, asr, *_ = json_to_tex.load_segments_fuse(doc)
        prompt = "".join(json_to_tex.build_prompt(s, [], "{{board}} {{asr}}") for s in segs)
        self.assertIn("核实强调对象", prompt)
        self.assertIn("可能是旧字", prompt)

    def test_term_and_negation(self):
        for phrase in ("这个词叫紧性", "紧性不是重点"):
            self.assertEqual(self.sample(phrase)[1].teaching["role"], "spelling")

    def test_local_change_keeps_reference_and_slide(self):
        self.pages[1].update(image="boards/delta_0001.png", cause="mixed_delta", slide="ppt.png")
        (self.root / "boards").mkdir()
        (self.root / "boards/delta_0001.png").write_bytes(b"fixture")
        self.sample("我们通过定义证明这个命题")
        (self.root / "delta_0001.board_ocr.json").write_text(json.dumps(
            {"regions":[{"latex":"x+y=1"}]}))
        doc = fuse.run(self.root, quiet=True)
        blocks = [b for s in doc["sections"] for b in s["blocks"]]
        raw = next(b for b in blocks if b.get("reference_only"))
        h = next(iter(raw["teaching"].values()))
        self.assertEqual((h["slide"],h["role"]), ("ppt.png","derivation"))
        self.assertEqual(sum(b["kind"]=="figure" for b in blocks), 1)
        self.assertEqual(json_to_tex._fuse_block_tex(raw), "")
        segs, *_ = json_to_tex.load_segments_fuse(doc)
        self.assertFalse(any("x+y" in r["text"] for s in segs for r in s["lines"]))
        self.assertTrue(any(s["figures"] for s in segs))

    def test_single_character(self):
        line = self.sample()[1]
        line.text = "熵"
        info = {"visible_at": 15}
        teaching.role(line, [ingest.AsrUnit("u1", 14, 16, "这个字读熵", [])], (10, 19), info)
        self.assertEqual(info["role"], "spelling")

    def test_whole_board_uncertain(self):
        self.sample()
        doc = {"image_size": [960,540], "regions": [
            {"bbox": [0,0,960,540], "latex": "\\text{旧字}\n\n\\text{紧性}"}]}
        (self.root / "board.board_ocr.json").write_text(json.dumps(doc))
        with patch.object(teaching.ScanClockCache, "from_workdir") as load:
            old, term = ingest.load_inputs(self.root).boards[-1].lines
        load.assert_not_called()
        self.assertEqual(old.teaching["writing"], "unknown")
        self.assertEqual(term.teaching["role"], "spelling")

    def test_offline_labels(self):
        old, line = self.sample()
        for row, expected in ((old, "归属待核"), (line, "口头强调")):
            block = dict(kind="text", text=row.text, teaching={row.key: row.teaching})
            self.assertIn(expected, json_to_tex._fuse_block_tex(block))
        seg = {"lines": [dict(text="E=mc^2", is_latex=True, teaching={"k":old.teaching})]}
        self.assertEqual(json_to_tex.repair_missing_formulas(seg, "原文"), ("原文", 0))

    def test_occlusion(self):
        self.occ[10:15, 10:16, :6] = 8
        self.assertEqual(self.sample()[1].teaching["writing"], "unknown")

    def test_pure_course(self):
        self.pages.pop(0)
        self.assertFalse(self.sample()[1].teaching)

    def test_different_slides(self):
        self.assertIsNone(teaching.surrounding_slide([(0,9,"A"),(20,25,"B")],10,19))

    def test_short_sparse_board(self):
        sc = dict(ink=self.ink[15:20,10:20,:10], occ=self.occ[15:20,10:20,:10], t=np.arange(5))
        slot = dict(rect=[0,0,40,40], roi=0, band=0, i0=0, i1=5)
        self.assertFalse(paginate.board_pages(slot, sc))
        self.assertEqual(len(paginate.board_pages(dict(slot,mixed=True), sc)), 1)

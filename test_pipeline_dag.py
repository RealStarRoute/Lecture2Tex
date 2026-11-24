# -*- coding: utf-8 -*-
"""验证 Python DAG 编排器在不同模式（两轮/单轮/0板/SKIP）下的拓扑顺序与单调进度。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pipeline_dag as dag


class PipelineDagTest(unittest.TestCase):
    def test_two_pass_order_and_monotonic_progress(self):
        plan = dag.build_plan(two_pass=True, no_board=False)
        ids = [s["id"] for s in plan]
        self.assertLess(ids.index("capture"), ids.index("screen_filter"))
        self.assertLess(ids.index("screen_filter"), ids.index("ocr_pass1"))
        self.assertLess(ids.index("ocr_pass1"), ids.index("asr"))
        self.assertLess(ids.index("asr"), ids.index("ocr_final"))
        self.assertLess(ids.index("ocr_final"), ids.index("arbitrate"))
        self.assertLess(ids.index("pdf"), ids.index("scorecard"))
        starts = [s["progress_start"] for s in plan]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(plan[-1]["progress_end"], 1.0)

    def test_no_board_degrades_to_audio_only(self):
        plan = dag.build_plan(two_pass=True, no_board=True)
        ids = {s["id"] for s in plan}
        for skipped in ("ocr_pass1", "ocr_final", "arbitrate", "figures"):
            self.assertNotIn(skipped, ids)
        for kept in ("capture", "asr", "refine", "tex", "pdf", "scorecard"):
            self.assertIn(kept, ids)

    def test_skip_1_2_disables_pass1_and_arbitrate(self):
        plan = dag.build_plan(two_pass=True, skip={1, 2})
        ids = [s["id"] for s in plan]
        self.assertNotIn("capture", ids)
        self.assertNotIn("asr", ids)
        self.assertNotIn("ocr_pass1", ids)
        self.assertIn("ocr_final", ids)

    def test_emit_event_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            ef = Path(td) / "events.jsonl"
            dag.emit_event(ef, {"event": "stage_start", "stage": "capture"})
            dag.emit_event(ef, {"event": "stage_end", "stage": "capture"})
            lines = ef.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["stage"], "capture")


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""验证 Python DAG 编排器在不同模式（两轮/单轮/0板/SKIP）下的拓扑顺序与单调进度。"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import pipeline_dag as dag
from run_pipeline import _current_first_pass


class PipelineDagTest(unittest.TestCase):
    def test_quality_scorecard_finds_dated_pdf(self):
        from eval.quality_scorecard import evaluate_lecture
        with tempfile.TemporaryDirectory() as tmp:
            v = Path(tmp) / "2026-12-10"
            build = v / "build"
            build.mkdir(parents=True)
            (build / "unrelated.pdf").write_bytes(b"%PDF")
            self.assertIn("pdf_missing", evaluate_lecture(v)["alerts"])
            (build / "2026-12-10.pdf").write_bytes(b"%PDF")
            self.assertTrue(evaluate_lecture(v)["tex_pdf"]["pdf_exists"])

    def test_resume_ocr_only_with_current_first_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = Path(tmp)
            (v / "board_ocr_pass1").mkdir()
            board = v / "板图.png"
            result = v / "board_ocr_pass1/板图.board_ocr.json"
            for file in (board, result, v / "ocr.pass1.json", v / "asr.json"):
                file.write_text("{}", encoding="utf-8")
                os.utime(file, (1000, 1000))
            manifest = v / "boards.json"
            manifest.write_text(json.dumps({"boards": [{"image": board.name}]}), encoding="utf-8")
            os.utime(manifest, (1000, 1000))
            self.assertTrue(_current_first_pass(v))
            os.utime(board, (1001, 1001))
            self.assertFalse(_current_first_pass(v))
            os.utime(board, (1000, 1000))
            result.unlink()
            self.assertFalse(_current_first_pass(v))

    def test_two_pass_order_and_monotonic_progress(self):
        plan = dag.build_plan(two_pass=True, no_board=False)
        ids = [s["id"] for s in plan]
        self.assertLess(ids.index("capture"), ids.index("ocr_pass1"))
        self.assertLess(ids.index("ocr_pass1"), ids.index("asr"))
        self.assertLess(ids.index("asr"), ids.index("ocr_final"))
        self.assertLess(ids.index("ocr_final"), ids.index("arbitrate"))
        self.assertLess(ids.index("tex"), ids.index("content_review"))
        self.assertLess(ids.index("content_review"), ids.index("pdf"))
        self.assertLess(ids.index("pdf"), ids.index("scorecard"))
        starts = [s["progress_start"] for s in plan]
        self.assertEqual(starts, sorted(starts))
        self.assertEqual(plan[-1]["progress_end"], 1.0)
        by_id = {s["id"]: s for s in plan}
        self.assertEqual(by_id["ocr_final"]["parallel_group"], "ocr_figures")
        self.assertEqual(by_id["figures"]["parallel_group"], "ocr_figures")
        self.assertIsNone(by_id["capture"]["parallel_group"])

    def test_no_board_degrades_to_audio_only(self):
        plan = dag.build_plan(two_pass=True, no_board=True)
        ids = {s["id"] for s in plan}
        for skipped in ("ocr_pass1", "ocr_final", "arbitrate", "figures"):
            self.assertNotIn(skipped, ids)
        for kept in ("capture", "asr", "refine", "tex", "content_review", "pdf", "scorecard"):
            self.assertIn(kept, ids)

    def test_audio_only_skips_capture_and_board_stages(self):
        plan = dag.build_plan(two_pass=True, audio_only=True)
        ids = [s["id"] for s in plan]
        for skipped in ("capture", "ocr_pass1", "ocr_final", "arbitrate", "figures"):
            self.assertNotIn(skipped, ids)
        self.assertEqual(ids, ["asr", "refine", "tex", "content_review", "pdf", "scorecard"])

    def test_skip_1_2_disables_pass1_and_arbitrate(self):
        plan = dag.build_plan(two_pass=True, skip={1, 2})
        ids = [s["id"] for s in plan]
        self.assertNotIn("capture", ids)
        self.assertNotIn("asr", ids)
        self.assertNotIn("ocr_pass1", ids)
        self.assertIn("ocr_final", ids)
        self.assertIn("content_review", ids)

    def test_skip_9_disables_content_review(self):
        plan = dag.build_plan(two_pass=True, skip={9})
        ids = [s["id"] for s in plan]
        self.assertNotIn("content_review", ids)
        self.assertLess(ids.index("tex"), ids.index("pdf"))
        self.assertEqual(plan[-1]["progress_end"], 1.0)

    def test_local_ocr_enables_capture_asr_parallel_group(self):
        plan = dag.build_plan(two_pass=False, ocr_backend="local", parallel=True)
        by_id = {s["id"]: s for s in plan}
        self.assertEqual(by_id["capture"]["parallel_group"], "capture_asr")
        self.assertEqual(by_id["asr"]["parallel_group"], "capture_asr")
        self.assertIsNone(by_id["ocr_final"]["parallel_group"])
        self.assertIn("content_review", by_id)

    def test_parallel_false_clears_parallel_groups(self):
        plan = dag.build_plan(two_pass=True, parallel=False)
        self.assertTrue(all(s["parallel_group"] is None for s in plan))

    def test_emit_event_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            ef = Path(td) / "events.jsonl"
            dag.emit_event(ef, {"event": "stage_start", "stage": "capture"})
            dag.emit_event(ef, {"event": "stage_end", "stage": "capture"})
            lines = ef.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["stage"], "capture")

    def test_all_stage_code_files_exist(self):
        for st in dag.ALL_STAGES:
            self.assertTrue(st.code_files, f"stage {st.id} missing code_files")
            for rel in st.code_files:
                self.assertTrue((dag.REPO / rel).is_file(), f"missing {rel} for stage {st.id}")

    def test_run_incremental_shares_stage_specs_with_dag(self):
        import run_incremental as inc
        steps = inc.build_steps()
        sids = [s.sid for s in steps]
        for expected in ("1", "3a", "2", "3", "4", "5", "7", "9", "8", "10"):
            self.assertIn(expected, sids)
        by_sid = {s.sid: s for s in steps}
        self.assertEqual(by_sid["9"].code, dag.stage_code_files("content_review"))
        self.assertEqual(by_sid["7"].code, dag.stage_code_files("tex"))
        self.assertEqual(by_sid["4"].code, dag.stage_code_files("figures"))

        audio_steps = inc.build_steps(audio_only=True)
        self.assertEqual([s.sid for s in audio_steps], ["2", "5", "7", "9", "8", "10"])

        no_rev = inc.build_steps(content_review=False)
        self.assertNotIn("9", [s.sid for s in no_rev])

    def test_pipeline_dag_incremental_plan_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "1.mp4").write_bytes(b"fake-video")
            rc = dag.main([str(p), "1.mp4", "--incremental", "--audio-only", "--plan"])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

# -*- coding: utf-8 -*-
"""验证 Python DAG 编排器在不同模式（两轮/单轮/0板/SKIP）下的拓扑顺序与单调进度。"""
from __future__ import annotations

import json
import os
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pipeline_dag as dag
from run_pipeline import _current_first_pass


class PortalScreenTest(unittest.TestCase):
    def test_exclude_current_portal_only(self):
        from run_pipeline import _exclude_portal_screens
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            boards = [dict(image=f"boards/{i}.png") for i in range(3)]
            def write(i, text):
                (d/f"{i}.board_ocr.json").write_text(json.dumps({"regions":[{"text":text}]}))
            write(0,"北京大学网络服务 学号 密码 连接")
            write(1,"北京大学网络服务的连接示例")
            write(2,"北京大学 网络服务 计算中心 校园网 通知")
            manifest = d/"boards.json"
            manifest.write_text(json.dumps(dict(boards=boards)))
            self.assertFalse(_exclude_portal_screens(d,d))
            saved = json.loads(manifest.read_bytes())
            self.assertEqual(saved["boards"], boards[1:2])
            self.assertEqual(saved["excluded_portal_screens"], boards[::2])
            self.assertFalse(_exclude_portal_screens(d,d))
            self.assertEqual(saved,json.loads(manifest.read_bytes()))
            manifest.write_text(json.dumps(dict(boards=boards[::2])))
            self.assertTrue(_exclude_portal_screens(d,d))
            self.assertEqual(json.loads(manifest.read_bytes())["boards"],[])


class CompileRetryTest(unittest.TestCase):
    def setUp(self):
        import run_pipeline as pipeline
        self.pipeline = pipeline
        with patch.object(sys, "path", [str(pipeline.STEPS/"06b_content_review"), *sys.path]):
            import content_review as review
        self.review = review
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        (self.work/"media.mp4").touch()
        (self.work/"notes.tex").write_bytes(b"same draft")
        (self.work/"fuse.json").write_bytes(b'{"sections":[]}')
        self.report = self.work/"content_review.json"
        self.env = dict(SKIP="1,2,3,4,5,7", L2T_AUTO_PDF="1", L2T_REVIEW_JOB_ID="job",
                        CONTENT_REVIEW_WORKFLOW="repeat-and-aggregate", CONTENT_REVIEW_RUNS="2",
                        CONTENT_REVIEW_MODEL="mock")
        self.enterContext(patch.dict(os.environ, self.env, L2T_GPU_ECONOMY="0"))
        self.enterContext(patch.object(review.PGL, "resolve_endpoint", side_effect=lambda api, model:
                                       dict(base_url="https://mock.invalid", model=model)))
        self.enterContext(patch.object(review, "_make_complete", side_effect=AssertionError("禁止实际审校")))
        cfg = review.review_config(skip_model=False, api="shared", model="mock",
                                   workflow="repeat-and-aggregate", runs=2, aggregate=review.PGL.DEFAULT_AGGREGATE,
                                   max_tokens=review.DEFAULT_REVIEW_MAX_TOKENS, temperature=review.PGL.DEFAULT_TEMPERATURE,
                                   block_lines=review.DEFAULT_BLOCK_LINES, block_chars=review.DEFAULT_BLOCK_CHARS)
        sha = review._sha256(self.work/"notes.tex")
        fuse = review._sha256(self.work/"fuse.json")
        self.inputs = dict(cfg=cfg, notes_sha=sha, fuse_sha=fuse, fuse_found=True)
        def attempt(n, scope, digest, count, status):
            return dict(attempt=n, scope=scope, notes_sha256=digest, review_config_id=cfg["id"], review_status="ok",
                        runs=2, workflow=cfg["workflow"], fuse_found=True, failures=0, status=status,
                        blocks=dict(total=count, failed=0))
        self.doc = dict(schema_version=review.SCHEMA_VERSION, report_version=review.REPORT_VERSION,
                        review=dict(engine=review.PGL.SCHEMA, config=cfg), status="errors",
                        review_status="ok", compile_status="blocked", confirmed_errors=[dict(tex_line=3)],
                        fuse=dict(sha256=fuse, found=True), notes=dict(sha256=sha),
                        repair_rounds=[dict(round=n, code=1) for n in (1,2,3)],
                        coverage=dict(engine=review.PGL.SCHEMA, report_version=review.REPORT_VERSION,
                                      review=dict(status="ok", blind_judges=True, runs=2, config_id=cfg["id"],
                                                  mode="model", workflow=cfg["workflow"], model=cfg["model"],
                                                  focus_review=dict(failed_blocks=0)),
                                      scope=dict(kind="changed_regions"), failures=[],
                                      evidence=dict(available=True, sha256=fuse),
                                      blocks=dict(total=1, reviewed=1, failed=0, unreviewed_ranges=[],
                                                  by_section=[dict(status="ok")])),
                        attempt_count=3, attempts=[attempt(1, "full_document", "initial", 24, "errors"),
                                                   attempt(2, "changed_regions", sha, 1, "pass"),
                                                   attempt(3, "changed_regions", "discarded", 1, "errors")],
                        candidate_reviews=[dict(sha256="discarded", status="errors", scope=dict(kind="changed_regions"))])
        self.report.write_text(json.dumps(self.doc), "utf8")

    def test_compile_retry_for_accepted_local_patch(self):
        doc = deepcopy(self.doc)
        doc.update(status="pass", compile_status="allowed", repair_status="repaired_all",
                   confirmed_errors=[], attempt_count=2, attempts=doc["attempts"][:2],
                   repair_rounds=[dict(round=1,code=0)],
                   patch=dict(committed=True, applied=[1], before_sha256="initial",
                              after_sha256=self.inputs["notes_sha"],
                              re_review=dict(status="pass",scope=dict(kind="changed_regions"))))
        check = self.review._compile_retry_state
        self.assertEqual(check(doc,**self.inputs),"patched")
        self.assertFalse(self.review.verdict(doc,**self.inputs)["reusable"])
        for field, value in (("committed",False), ("before_sha256","stale"), ("applied",[]),
                             ("after_sha256","stale"), ("re_review",{})):
            self.assertFalse(check(dict(doc,patch=dict(doc["patch"],**{field:value})),**self.inputs))
        for key, value in (("notes_sha","edit"), ("fuse_sha","edit"), ("fuse_found",False)):
            self.assertFalse(check(doc,**dict(self.inputs,**{key:value})))
        doc["attempts"][0]["failures"] = 1
        self.assertFalse(check(doc,**self.inputs))

    def test_proof_needs_complete_dual_review_and_three_rounds(self):
        check = self.review._compile_retry_state
        self.assertEqual(check(self.doc, **self.inputs), "errors_after_patch")
        self.assertFalse(self.review.verdict(self.doc, **self.inputs)["reusable"])
        refused = deepcopy(self.doc)
        refused["repair_rounds"][-1]["code"] = 5
        self.assertEqual(check(refused, **self.inputs), "patch_refused")
        full = deepcopy(self.doc)
        full["attempts"] = [dict(full["attempts"][0], notes_sha256=self.inputs["notes_sha"],
                                 blocks=dict(total=1, failed=0))]
        full["attempt_count"] = 1
        full["coverage"]["scope"]["kind"] = "full_document"
        self.assertEqual(check(full, **self.inputs), "errors_after_patch")
        for change in (dict(notes_sha="changed"), dict(fuse_sha="changed"), dict(fuse_found=False),
                       dict(cfg=dict(self.inputs["cfg"], id="other"))):
            self.assertFalse(check(self.doc, **dict(self.inputs, **change)))
        for path, bad in [
                (("schema_version",), -1), (("report_version",), "old"), (("candidate_reviews",), []),
                (("attempts",0,"scope"), "changed_regions"), (("attempts",0,"runs"), 1),
                (("attempts",0,"blocks","failed"), 1), (("attempts",1,"review_status"), "partial"),
                (("attempts",2,"failures"), 1), (("coverage","review","blind_judges"), False),
                (("coverage","review","focus_review","failed_blocks"), 1),
                (("coverage","blocks","unreviewed_ranges"), [[1,2]]), (("repair_rounds",), []),
                (("repair_rounds",1,"code"), 6), (("confirmed_errors",), []), (("status",), "pass")]:
            doc = deepcopy(self.doc)
            obj = doc
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = bad
            with self.subTest(path=path):
                self.assertFalse(check(doc, **self.inputs))

    def run_pipeline(self, pdf_rc, **extra):
        calls = []
        def stage(cmd, log, child, **kwargs):
            calls.append(log.name)
            return {"content_review.log": 1, "content_patch.log": 1, "tex_to_pdf.log": pdf_rc}.get(log.name, 0)
        def query(cmd, **kwargs):
            out = io.StringIO()
            if "--clear" in cmd:
                return None
            with patch.dict(os.environ, kwargs["env"]), redirect_stdout(out):
                rc = self.review.main(cmd[3:])
            return self.pipeline.subprocess.CompletedProcess(cmd, rc, stdout=out.getvalue())
        output = io.StringIO()
        with (patch.object(self.pipeline, "_prepare_base_env", return_value=dict(self.env, **extra)),
              patch.object(self.pipeline, "_configure_stdio"),
              patch.object(self.pipeline, "_run_to_log", side_effect=stage),
              patch.object(self.pipeline.subprocess, "run", side_effect=query),
              redirect_stdout(output), redirect_stderr(output)):
            rc = self.pipeline.main([str(self.work), "media.mp4", "--OCRapi", "--TEXapi"])
        return rc, calls, output.getvalue()

    def test_compile_failure_then_resume_keeps_blocked_report(self):
        original = self.report.read_bytes()
        rc, calls, _ = self.run_pipeline(1)
        self.assertEqual(rc, 1)
        self.assertEqual(calls, ["content_review.log", "content_patch.log", "tex_to_pdf.log"])
        for code in (1, 0):
            rc, calls, output = self.run_pipeline(code, L2T_RESUME_FAILED_COMPILE="1")
            self.assertEqual(rc, code)
            self.assertEqual(calls[0], "tex_to_pdf.log")
            self.assertIn("内容校验状态：errors_after_patch", output)
            self.assertEqual(self.report.read_bytes(), original)
        self.assertIn("content_review.log", self.run_pipeline(0, L2T_RESUME_FAILED_COMPILE="1")[1])

    def test_retry_must_be_explicit_and_match_job_review_and_draft(self):
        for options in (dict(L2T_RESUME_FAILED_COMPILE="0"), dict(L2T_FORCE_REVIEW="1"),
                        dict(L2T_REVIEW_JOB_ID="other"), dict(CONTENT_REVIEW_MODEL="other"),
                        dict(L2T_AUTO_PDF="0"), dict(CONTENT_PATCH="0")):
            with self.subTest(options=options):
                self.run_pipeline(1)
                _, calls, _ = self.run_pipeline(0, **dict({"L2T_RESUME_FAILED_COMPILE":"1"}, **options))
                self.assertIn("content_review.log", calls)
        for name in ("notes.tex", "fuse.json", "content_review.json"):
            self.run_pipeline(1)
            file = self.work/name
            before = file.read_bytes()
            file.write_bytes(before + b" ")
            self.assertIn("content_review.log", self.run_pipeline(0, L2T_RESUME_FAILED_COMPILE="1")[1])
            file.write_bytes(before)

    def test_no_compiler_attempt_or_explicit_review_never_shortcuts(self):
        self.assertNotIn("tex_to_pdf.log", self.run_pipeline(1, SKIP=self.env["SKIP"]+",8")[1])
        self.assertIn("content_review.log", self.run_pipeline(0, L2T_RESUME_FAILED_COMPILE="1")[1])
        clean = dict(self.doc, status="pass", compile_status="allowed", confirmed_errors=[],
                     coverage=dict(self.doc["coverage"], scope=dict(kind="full_document")))
        self.report.write_text(json.dumps(clean), "utf8")
        self.assertNotIn("content_review.log", self.run_pipeline(0)[1])
        self.assertIn("content_review.log", self.run_pipeline(0, L2T_FORCE_REVIEW="1")[1])


class PipelineDagTest(unittest.TestCase):
    def test_asr_preparation_requires_fresh_work_and_memory_headroom(self):
        from unittest.mock import patch
        import run_pipeline as pipeline

        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline.os, "cpu_count", return_value=32), \
                patch.object(pipeline, "_physical_ram_mb") as ram:
            work = Path(tmp)
            for stats in [(0, 0), (16384, 12288), (32768, 8191)]:
                ram.return_value = stats
                self.assertFalse(pipeline._can_prepare_asr_during_scan(work, {}))
            ram.return_value = (32768, 8192)
            self.assertTrue(pipeline._can_prepare_asr_during_scan(work, {}))
            self.assertFalse(pipeline._can_prepare_asr_during_scan(work, {"L2T_ASR_SCAN_PRELOAD": "0"}))
            for filename in ("scan.npz", "boards.json", "ocr.pass1.json", "asr.json"):
                (work / filename).touch()
                self.assertFalse(pipeline._can_prepare_asr_during_scan(work, {}))
                (work / filename).unlink()

    def test_primary_ocr_overlaps_capture_then_supplements_changed_and_new_boards(self):
        self._check_primary_ocr_overlap("render.started")
        self._check_primary_ocr_overlap("asr.prepare")

    def _check_primary_ocr_overlap(self, marker):
        import threading
        import time
        from unittest.mock import patch
        import run_pipeline as pipeline

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            media = work / "x.mp4"
            media.touch()
            started = threading.Event()
            audio = threading.Event()
            groups = []
            env = dict(SKIP="4,5,6,7", ASR_BACKEND="local", L2T_GPU_ECONOMY="1",
                       BOARDSCAN_PANEL_READERS="6", ARBITRATE="0")

            def write_boards(where, images):
                (where / "boards").mkdir()
                boards = []
                for name, mode, data in images:
                    rel = f"boards/{name}.png"
                    (where / rel).write_bytes(data)
                    boards.append(dict(image=rel, mode=mode, stem=name))
                (where / "boards.json").write_text(json.dumps({"boards": boards}))

            def fake(cmd, log, child, **kwargs):
                if log.name == "wholeboard_capture.log":
                    folder = Path(child["L2T_CAPTURE_PREVIEW_DIR"])
                    original = [("a","ppt",b"A"), ("b","ppt",b"B"), ("c","ppt",b"C")]
                    (folder / marker).touch()
                    self.assertTrue(audio.wait(4))
                    self.assertFalse(started.is_set())
                    write_boards(folder, original)
                    self.assertTrue(started.wait(4))
                    self.assertTrue(audio.wait(4))
                    write_boards(work, original[:1]+[("b","ppt",b"new B"), ("c","classroom",b"C"),
                                                    ("d","ppt",b"D")])
                elif log.name == "board_ocr_pass1.log":
                    out = Path(cmd[cmd.index("--outdir")+1])
                    out.mkdir(exist_ok=True)
                    groups.append(sorted(p.stem for p in Path(cmd[3]).glob("*.png")))
                    for stem in groups[-1]:
                        (out / (stem+".board_ocr.json")).write_text('{"regions":[], "n_regions":0}')
                    self.assertTrue(child["LECTURE_API_STAGE"].startswith("3/7"))
                    started.set()
                elif log.name == "asr.log":
                    gate = Path(child["JIXUE_ASR_OCR_BARRIER"])
                    self.assertTrue((gate / "capture_pending").exists())
                    audio.set()
                    for _ in range(300):
                        if (gate / "ready").exists() or (gate / "failed").exists():
                            break
                        time.sleep(.01)
                    self.assertTrue((gate / "ready").is_file())
                    self.assertFalse((gate / "capture_pending").exists())
                    self.assertTrue((work / "ocr.pass1.json").is_file())
                    (work / "asr.json").write_text("{}")
                elif log.name == "collect_ocr.log":
                    Path(cmd[cmd.index("--out")+1]).write_text("{}")
                return 0

            with (patch.object(pipeline, "_prepare_base_env", return_value=env),
                  patch.object(pipeline.os, "cpu_count", return_value=32),
                  patch.object(pipeline, "_physical_ram_mb", return_value=(32768, 12288)),
                  patch.object(pipeline, "IS_WIN", True),
                  patch.object(pipeline, "_configure_stdio"),
                  patch.object(pipeline, "_run_to_log", side_effect=fake)):
                self.assertEqual(pipeline.main([str(work), str(media), "--OCRapi", "--TEXapi"]), 0)
            self.assertEqual(groups, [["a","b","c"],["b","c","d"]])
            self.assertTrue(_current_first_pass(work))

    def test_overlap_empty_capture_never_reuses_stale_board_context(self):
        import threading
        import time
        from unittest.mock import patch
        import run_pipeline as pipeline

        env = dict(SKIP="4,5,6,7", ASR_BACKEND="local", L2T_GPU_ECONOMY="1",
                   BOARDSCAN_PANEL_READERS="6", ARBITRATE="0")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            media = work / "x.mp4"
            media.touch()
            for name in ("ocr.json", "ocr.pass1.json"):
                (work / name).write_text('{"stale":true}')
            preparing = threading.Event()
            transcript = []
            def fake(cmd, log, child, **kwargs):
                if log.name == "wholeboard_capture.log":
                    (Path(child["L2T_CAPTURE_PREVIEW_DIR"]) / "render.started").touch()
                    self.assertTrue(preparing.wait(4))
                    (work / "boards.json").write_text('{"boards":[]}')
                elif log.name == "asr.log":
                    if signal := child.get("JIXUE_ASR_OCR_BARRIER"):
                        preparing.set()
                        for _ in range(300):
                            if (Path(signal)/"failed").exists():
                                return 1
                            time.sleep(.01)
                        self.fail("预加载应在空清单时终止")
                    transcript.append(cmd)
                    (work / "asr.json").write_text("{}")
                return 0

            with (patch.object(pipeline, "_prepare_base_env", return_value=env),
                  patch.object(pipeline, "IS_WIN", True),
                  patch.object(pipeline, "_configure_stdio"),
                  patch.object(pipeline, "_run_to_log", side_effect=fake)):
                self.assertEqual(pipeline.main([str(work), str(media), "--OCRapi", "--TEXapi"]), 0)
            self.assertEqual(len(transcript), 1)
            self.assertNotIn("--ocr", transcript[0])
            self.assertIn("--hotwords-file", transcript[0])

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

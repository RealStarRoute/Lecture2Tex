"""学生端自动编译策略。只模拟外部审校、编译进程，走真实调度。"""
from contextlib import redirect_stdout, redirect_stderr
import io
from pathlib import Path
import subprocess
import tempfile
import sys
import unittest
from unittest.mock import patch

import run_pipeline as pipeline


class AutoPdfTest(unittest.TestCase):
    def run_case(self, status, *, automatic=True, fail_pdf=False, repair=False):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "v.mp4").touch()
            (work / "notes.tex").write_text("original")
            env = {"SKIP": "1,2,3,4,5,7", "L2T_GATEWAY_URL": "https://example.invalid",
                   "L2T_AUTO_PDF": str(int(automatic))}
            calls = []

            def query(cmd, **kw):
                if "--status-word" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, status)
                return subprocess.CompletedProcess(cmd, int("--check-report" in cmd), "")

            def stage(cmd, log, *args, **kwargs):
                if "--auto-repair" in cmd:
                    calls.append("repair")
                    if repair:
                        (work / "notes.tex").write_text("accepted")
                        return 0
                    return 1
                if "tex_to_pdf.py" in str(cmd[2]):
                    calls.append(Path(cmd[3]).name)
                    calls.append(Path(cmd[3]).read_text())
                    return int(fail_pdf)
                return 0

            with patch.object(pipeline, "_prepare_base_env", return_value=env), \
                    patch.object(pipeline, "_resolve_runtime_paths", return_value=("python", "python")), \
                    patch.object(pipeline, "_run_to_log", side_effect=stage), \
                    patch.object(pipeline.subprocess, "run", side_effect=query), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = pipeline.main([tmp, "v.mp4"])
            return rc, calls

    def test_definition_and_counterexample(self):
        with patch.object(sys, "path", [str(pipeline.STEPS / "06b_content_review"), *sys.path]):
            import content_review as review
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "notes.tex"
            example = "元素的阶定义如下\n\\[\n" + r"o(\alpha)=\min\{i\in\mathbb Z_{\geq 0}\mid \alpha^i=1\}" + "\n\\]\n"
            src.write_text("错误写法，反例：" + example, encoding="utf8")
            self.assertEqual(review._fix_order_definition(src, review._sha256(src)), [])
            src.write_text(example, encoding="utf8")
            self.assertEqual(len(review._fix_order_definition(src, review._sha256(src))), 1)
            self.assertEqual(src.read_text("utf8"), example.replace(r"\geq 0", ">0"))
            self.assertEqual(review._fix_order_definition(src, review._sha256(src)), [])

    def test_timeout_only_applies_to_desktop_review(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline.subprocess, "run") as run:
            run.return_value.returncode = 0
            env = {"L2T_AUTO_PDF": "1", "L2T_PDF_DEADLINE": "1000"}
            with patch.object(pipeline.time, "time", return_value=830):
                for file in ("content_review.log", "content_patch.log"):
                    self.assertEqual(pipeline._run_to_log(["stub"], Path(tmp)/file, env), 4)
                run.assert_not_called()
                self.assertEqual(pipeline._run_to_log(["stub"], Path(tmp)/"tex_to_pdf.log", env), 0)
                self.assertEqual(run.call_args.kwargs["timeout"], 240)
            with patch.object(pipeline.time, "time", return_value=750):
                run.side_effect = subprocess.TimeoutExpired("stub", 70)
                self.assertEqual(pipeline._run_to_log(["stub"], Path(tmp)/"content_review.log", env), 4)
                self.assertEqual(run.call_args.kwargs["timeout"], 70)

    def test_local_asr_and_pictures_use_verified_first_pass_only(self):
        import json
        import threading
        for failure in (None, "board_ocr_pass1.log", "pictures.log"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                (work / "v.mp4").touch()
                images = [{"image": f"b{i}.png"} for i in range(12)]
                for img in images:
                    (work / img["image"]).touch()
                (work / "boards.json").write_text(json.dumps({"boards": images}))
                ready = threading.Event()
                done = threading.Event()
                calls = []

                def simulate(cmd, log, env, **kwargs):
                    if log.name == "asr.log":
                        self.assertTrue(ready.wait(3))
                        (work / "asr.json").write_text("{}")
                        done.set()
                    if log.name == "board_ocr_pass1.log":
                        calls.append("first")
                        if log.name == failure:
                            ready.set()
                            return 7
                    if log.name == "collect_ocr.log":
                        (work / "ocr.pass1.json").write_text("{}")
                    if log.name == "pictures.log" and "extract_pictures.py" in cmd[2]:
                        self.assertTrue((work / "ocr.pass1.json").exists())
                        self.assertEqual(env["L2T_FIGURE_FIRST_ONLY"], "1")
                        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "-1")
                        self.assertIn("ocr.pass1.json", cmd)
                        calls.append("pictures")
                        ready.set()
                        if log.name == failure:
                            return 7
                    if log.name == "board_ocr.log":
                        self.assertTrue(done.is_set())
                        self.assertIn("--asr", cmd)
                        self.assertEqual(cmd[cmd.index("--workers")+1], "10")
                        calls.append("final")
                        return 8
                    return 0
                env = {"SKIP": "1", "ASR_BACKEND": "local", "L2T_GPU_ECONOMY": "1",
                       "OCR_SOLO_WORKERS": "10"}
                with patch.object(pipeline, "_prepare_base_env", return_value=env), \
                     patch.object(pipeline, "IS_WIN", True), \
                     patch.object(pipeline, "_total_ram_mb", return_value=32768), \
                     patch.object(pipeline, "_resolve_runtime_paths", return_value=("python","python")), \
                     patch.object(pipeline, "_run_to_log", side_effect=simulate), \
                     redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc = pipeline.main([tmp, "v.mp4", "--OCRapi"])
                self.assertEqual(rc, 7 if failure else 8)
                self.assertEqual(calls, ["first","pictures","final"][:{
                    None:3, "board_ocr_pass1.log":1, "pictures.log":2}[failure]])

    def test_filetrans_overlaps_only_first_ocr(self):
        import threading
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                (work / "v.mp4").touch()
                release = threading.Event()
                finished = threading.Event()
                calls = []
                def simulate(cmd, log, env, **kwargs):
                    if log.name == "wholeboard_capture.log":
                        (work / "boards.json").write_text('{"boards":[{"image":"one.png"}]}')
                    if log.name == "asr.log":
                        self.assertTrue(release.wait(3))
                        (work / "asr.json").write_text("{}")
                        finished.set()
                    if log.name == "board_ocr_pass1.log":
                        calls.append(1)
                        release.set()
                        return 9 if fail else 0
                    if log.name == "board_ocr.log":
                        self.assertTrue(finished.is_set())
                        self.assertIn("--asr",cmd)
                        calls.append(2)
                        return 8  # 不启动后续写稿
                    return 0
                env = {"ASR_BACKEND":"api","ASR_MODE":"filetrans","SKIP":"4"}
                with patch.object(pipeline, "_prepare_base_env", return_value=env), \
                     patch.object(pipeline, "_resolve_runtime_paths", return_value=("python","python")), \
                     patch.object(pipeline, "_run_to_log", side_effect=simulate), \
                     redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    rc = pipeline.main([tmp,"v.mp4","--OCRapi"])
                self.assertEqual(calls, [1] if fail else [1,2])
                self.assertEqual(rc, 9 if fail else 8)

    def test_retry_transient_only(self):
        env = {"L2T_AUTO_PDF":"1", "L2T_PDF_DEADLINE":"10000"}
        with tempfile.TemporaryDirectory() as tmp, patch.object(pipeline.time, "time", return_value=1), \
                patch.object(pipeline.time, "sleep"):
            for msg, expected in [("HTTP 503", 0), ("HTTP 429 quota", 1), ("invalid data", 1)]:
                path = Path(tmp)/"dsh_writer.log"
                path.write_text(msg, "utf8")
                with patch.object(pipeline, "_run_stage_once", side_effect=[1,0]) as run:
                    self.assertEqual(pipeline._run_to_log(["stub"], path, env), expected)
                    self.assertEqual(run.call_count, 2 if not expected else 1)

    def test_auto(self):
        for status in ("pass", "unavailable", "not_reviewed", "failed"):
            with self.subTest(status=status):
                self.assertEqual(self.run_case(status), (0, ["notes.tex", "original"]))
        self.assertEqual(self.run_case("errors"), (0, ["repair", "notes.tex", "original"]))
        self.assertEqual(self.run_case("errors", repair=True), (0, ["repair", "notes.tex", "accepted"]))

    def test_no_false_success(self):
        self.assertEqual(self.run_case("errors", automatic=False), (1, ["repair"]))
        self.assertEqual(self.run_case("errors", fail_pdf=True), (1, ["repair", "notes.tex", "original"]))

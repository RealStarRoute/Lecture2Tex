"""Windows 原生流水线失败时不能走 WSL 诊断。"""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import pipeline


class NativePipelineTest(unittest.TestCase):
    def test_compile_resume_flag_only_on_ordinary_retry(self):
        import worker
        class Captured(Exception):
            pass
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(pipeline.cfgmod, "load", return_value={}),
              patch.object(pipeline.cfgmod, "gateway_url", return_value=""),
              patch.object(pipeline.cfgmod, "notes_api_source", return_value="pipeline"),
              patch.object(pipeline, "reuse_skip", return_value="1,2,3,4,5,7"),
              patch.object(pipeline, "available", return_value=(True, "")),
              patch.object(pipeline, "native_windows_python", return_value=Path("python.exe")),
              patch.object(pipeline, "_native_tools_env", side_effect=lambda _: {
                  "L2T_FORCE_REVIEW": "1", "L2T_RESUME_FAILED_COMPILE": "1"}),
              patch.object(pipeline.ondemand, "ensure", return_value={}),
              patch.object(pipeline.ondemand, "mac_enabled", return_value=False),
              patch.object(pipeline.subprocess, "Popen", side_effect=Captured) as launch,
              patch.object(pipeline, "os", wraps=os) as host,
              patch.object(pipeline, "sys", executable="python") as platform):
            host.environ = {}
            (Path(tmp) / "notes.tex").touch()
            for platform.platform, host.name in (("win32", "nt"), ("darwin", "posix")):
                for attempt, changes, retry, force in (
                        (1, {}, "0", "0"), (2, {}, "1", "0"),
                        (2, {"review_edited": True}, "0", "1"),
                        (2, {"ignore_review_block": True}, "0", "0")):
                    job = dict(id="queue-1", attempt=attempt, media_path=str(Path(tmp)/"sample.mp4"))
                    with self.assertRaises(Captured):
                        worker._exec_notes(Mock(cancel_event=threading.Event()), job,
                                           dict(work_dir=tmp, backend="api", **changes))
                    env = launch.call_args.kwargs["env"]
                    self.assertEqual(env["L2T_REVIEW_JOB_ID"], job["id"])
                    self.assertEqual(env["L2T_RESUME_FAILED_COMPILE"], retry)
                    self.assertEqual(env["L2T_FORCE_REVIEW"], force)

    def test_usage_receipt_counts_only_this_job_and_includes_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"logs").mkdir()
            row = dict(cost_cny=0.32, stage="写稿", base_url="private", call_count=4)
            pipeline._usage_receipt(root, "one", [row, {}])
            retry = pipeline._usage_receipt(root, "one", [row])
            self.assertEqual(retry["calls"], 9)
            self.assertEqual(retry["unpriced"], 1)
            self.assertEqual(retry["estimated_cny"], 0.64)
            self.assertNotIn("private",str(retry))
            other = pipeline._usage_receipt(root, "two", [row])
            self.assertEqual(other["calls"], 4)
            self.assertEqual(other["unpriced"], 0)

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_shared_runtime(self):
        import run_pipeline
        from app import transcribe, usage
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "ASR_PY": "", "PY": "", "L2T_RUNTIME": "", "LECTURE_USAGE_SYNC_WSL": "",
        }):
            py = Path(tmp) / "python.exe"
            py.touch()
            py.with_name("l2t-shared-asr").touch()
            os.environ["L2T_PYTHON"] = str(py)
            self.assertEqual(run_pipeline._resolve_runtime_paths(), (str(py), str(py)))
            self.assertEqual(transcribe._find_qwen_asr_python(), str(py))
            with patch.object(usage, "_fetch_wsl_usage_rows") as fetch:
                self.assertEqual(usage.sync_from_wsl(), 0)
                fetch.assert_not_called()
            override = Path(tmp) / "override.exe"
            override.touch()
            os.environ["ASR_PY"] = str(override)
            self.assertEqual(run_pipeline._resolve_runtime_paths()[1], str(override))
            self.assertEqual(transcribe._find_qwen_asr_python(), str(override))

    def test_manifest_tracks_dated_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "2026-12-10"
            (work / "build").mkdir(parents=True)
            pdf = work / "build/2026-12-10.pdf"
            pdf.write_bytes(b"%PDF")
            self.assertEqual(pipeline.resolve_result_file(work, "notes.pdf"), pdf)
            self.assertIn("build/2026-12-10.pdf", pipeline._required_artifacts(work, 7))

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_chapter_default_with_managed_local_or_filetrans(self):
        class Captured(Exception):
            pass

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ),
            patch.object(pipeline, "available", return_value=(True, "")),
            patch.object(pipeline.cfgmod, "load", return_value={}),
            patch.object(pipeline.cfgmod, "notes_api_source", return_value="pipeline"),
            patch.object(pipeline.cfgmod, "gateway_url") as gateway,
            patch.object(pipeline, "native_windows_python", return_value=Path("python.exe")),
            patch.object(pipeline, "_native_tools_env", return_value={}),
            patch.object(pipeline.ondemand, "ensure") as ensure,
            patch.object(pipeline.subprocess, "Popen", side_effect=Captured) as launch,
        ):
            for asr, team, override, expected in [
                    ("local",True,None,"1"), ("local",True,"0","0"),
                    ("filetrans",True,None,"1"), ("filetrans",False,None,None),
                    ("api",True,None,None), ("local",False,None,None)]:
                os.environ.pop("L2T_GPU_ECONOMY", None)
                os.environ.pop("OCR_WORKERS", None)
                if override:
                    os.environ["L2T_GPU_ECONOMY"] = override
                gateway.return_value = pipeline.cfgmod.STUDENT_GATEWAY if team else ""
                ensure.return_value = ({"ASR_BACKEND": "api", "ASR_MODE": "filetrans"}
                                       if asr == "filetrans" else {"ASR_BACKEND": asr})
                with self.assertRaises(Captured):
                    pipeline.run_notes("sample.mp4", Path(tmp), "api", threading.Event(), Mock(), Mock())
                env = launch.call_args.kwargs["env"]
                self.assertEqual(env.get("L2T_GPU_ECONOMY"), expected)
                workers = "6" if asr == "filetrans" else "8"
                self.assertEqual(env.get("OCR_WORKERS"), workers if expected == "1" else None)
            gateway.return_value = pipeline.cfgmod.STUDENT_GATEWAY
            os.environ["OCR_WORKERS"] = "2"
            with self.assertRaises(Captured):
                pipeline.run_notes("sample.mp4", Path(tmp), "api", threading.Event(), Mock(), Mock())
            self.assertEqual(launch.call_args.kwargs["env"]["OCR_WORKERS"], "2")

    def test_native_failures_keep_exit_code(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "os", name="windows", wraps=os) as host,
            patch.object(pipeline, "available", return_value=(True, "")),
            patch.object(pipeline.cfgmod, "load", return_value={}),
            patch.object(pipeline.cfgmod, "gateway_url", return_value=""),
            patch.object(pipeline, "native_windows_python", return_value=Path("python.exe")),
            patch.object(pipeline, "_native_tools_env", return_value={}),
            patch.object(pipeline, "_wsl_unavailable") as probe,
            patch.object(pipeline.subprocess, "Popen") as spawn,
        ):
            host.name = "nt"
            host.environ = {}
            for rc in (1, 127):
                proc = spawn.return_value
                proc.stdout = Mock()
                proc.stdout.__iter__ = lambda _: iter(["[1/7] 整板采集\n"])
                proc.poll.return_value = proc.wait.return_value = rc
                with self.assertRaisesRegex(pipeline.PipelineError, f"主流水线退出码 {rc}"):
                    pipeline.run_notes("sample.mp4", Path(tmp), "local", threading.Event(), Mock(), Mock())
            probe.assert_not_called()

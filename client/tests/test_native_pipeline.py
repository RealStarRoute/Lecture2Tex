"""Windows 原生流水线失败时不能走 WSL 诊断。"""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from app import pipeline


class NativePipelineTest(unittest.TestCase):
    def test_manifest_tracks_dated_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "2026-12-10"
            (work / "build").mkdir(parents=True)
            pdf = work / "build/2026-12-10.pdf"
            pdf.write_bytes(b"%PDF")
            self.assertEqual(pipeline.resolve_result_file(work, "notes.pdf"), pdf)
            self.assertIn("build/2026-12-10.pdf", pipeline._required_artifacts(work, 7))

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

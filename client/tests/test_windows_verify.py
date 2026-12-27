"""Windows 生成环境自检。全部使用临时文件和模拟命令，无需 GPU 或网络。"""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from app import ondemand as od
import setup_client
from windows import verify as v

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "steps/06_json_to_tex"), *sys.path]):
    from tex_preamble import render_preamble


class WindowsVerifyTest(unittest.TestCase):
    def test_untracked_step_dependency_fails_before_packaging(self):
        from windows import ci_package
        with tempfile.TemporaryDirectory() as tmp:
            writer = Path(tmp) / "writer.py"
            sibling = writer.with_name("direction.py")
            writer.write_text("import json, direction as d\nfrom direction import repair\n", encoding="utf8")
            sibling.write_text("def repair(): pass", encoding="utf8")
            entries = {"steps/06/writer.py": writer}
            with self.assertRaisesRegex(ValueError, "direction.py"):
                ci_package.check_step_imports(entries)
            entries["steps/06/direction.py"] = sibling
            ci_package.check_step_imports(entries)

    def compile_samples(self, outcomes):
        self.samples = []

        def run(argv, **kwargs):
            tex = Path(argv[-1])
            self.assertEqual(tex.parent, Path(kwargs["cwd"]))
            self.samples.append((tex.stem, "--only-cached" in argv, tex.read_text("utf8")))
            result = outcomes[tex.stem]
            if result != "missing":
                tex.with_suffix(".pdf").write_bytes(b"" if result == "empty" else b"%PDF")
            return SimpleNamespace(returncode=int(result == "failed"))

        with patch.object(v.subprocess, "run", side_effect=run):
            v.check_tex("tectonic", render_preamble, setup_client.TOOLS_TEX)

    def test_cached_tex_uses_one_complete_offline_sample(self):
        self.compile_samples({"combined": "ok"})
        self.assertEqual([(name, offline) for name, offline, _ in self.samples], [("combined", True)])
        source = self.samples[0][2]
        for token in ("ctexart", "tikz", "amsmath", "amssymb", "amsthm", "mathtools", "geometry",
                      "fancyhdr", "enumitem", "graphicx", "adjustbox", "xcolor", "hyperref", "ocgx2",
                      "zref-savepos", "eso-pic", "中文公式", r"\begin{enumerate}", r"\begin{example}",
                      r"\bm{x}", r"\xlongequal", r"\cancel"):
            self.assertIn(token, source)

    def test_only_real_notes_can_retry_online(self):
        self.compile_samples({"combined": "failed", "tools": "ok", "list": "ok",
                              "notes": "empty", "retry": "ok"})
        self.assertEqual([(name, offline) for name, offline, _ in self.samples],
                         [("combined", True), ("tools", True), ("list", True),
                          ("notes", True), ("retry", False)])
        self.assertEqual(self.samples[-1][2], self.samples[-2][2])
        self.assertEqual(self.samples[1][2], setup_client.TOOLS_TEX)

    def test_missing_basics_or_stale_pdf_cannot_pass(self):
        for outcome in ({"tools": "missing"}, {"tools": "ok", "list": "empty"},
                        {"tools": "ok", "list": "ok", "notes": "failed", "retry": "missing"}):
            with self.subTest(outcome=outcome), self.assertRaises(RuntimeError):
                self.compile_samples({"combined": "failed", **outcome})

    def test_both_media_tools_must_run(self):
        with patch.object(setup_client.subprocess, "run") as run:
            setup_client.check_media_tools("ffmpeg", "ffprobe")
        self.assertEqual(run.call_args_list, [call([name, "-version"], check=True, stdout=v.subprocess.DEVNULL)
                                              for name in ("ffmpeg", "ffprobe")])

    def test_imports_overlap_validation_and_device_stays_on_main_thread(self):
        setup = Mock()
        barrier = threading.Barrier(3, timeout=5)
        setup.vision.side_effect = lambda check: barrier.wait()
        log = io.StringIO()
        main = threading.current_thread()
        with patch.object(v, "check_imports", side_effect=barrier.wait), \
                patch.object(v, "check_tex", side_effect=lambda *args: barrier.wait()), \
                patch.object(v, "check_device", side_effect=lambda *args: self.assertIs(threading.current_thread(), main)) as device, \
                contextlib.redirect_stdout(log):
            v.verify(Path("."), setup, "ffmpeg", "ffprobe", "engine", render_preamble)
        setup.vision.assert_called_once_with(True)
        setup.check_media_tools.assert_called_once_with("ffmpeg", "ffprobe")
        device.assert_called_once()
        for phase in ("视觉权重", "媒体工具", "中文排版", "流水线与运行库导入", "设备与语音模型"):
            self.assertIn(phase, log.getvalue())

    def test_failed_dependencies_are_never_ignored(self):
        for phase in ("vision", "check_media_tools", "tex", "imports", "device"):
            setup = Mock()
            with self.subTest(phase=phase), patch.object(v, "check_imports") as imports, \
                    patch.object(v, "check_tex") as tex, patch.object(v, "check_device") as device, \
                    contextlib.redirect_stdout(io.StringIO()):
                checks = dict(vision=setup.vision, check_media_tools=setup.check_media_tools,
                              tex=tex, imports=imports, device=device)
                checks[phase].side_effect = RuntimeError(phase)
                with self.assertRaisesRegex(RuntimeError, phase):
                    v.verify(Path("."), setup, "ffmpeg", "ffprobe", "engine", render_preamble)
                if phase in ("vision", "imports"):
                    device.assert_not_called()

    def test_gpu_and_cpu_paths_still_exercise_models(self):
        torch, setup, detector = Mock(__version__="test"), Mock(), Mock()
        torch.ones.return_value.sum.return_value.item.return_value = 8
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, L2T_CPU_ONLY="0"), \
                patch.dict(sys.modules, qwen_asr=SimpleNamespace(Qwen3ASRModel=object),
                           detect_board=SimpleNamespace(load_detector=detector)), \
                contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            torch.cuda.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                v.check_device(root, torch, setup)
            setup.models.assert_not_called()
            torch.cuda.is_available.return_value = True
            v.check_device(root, torch, setup)
            torch.ones.assert_called_once_with(8, device="cuda")
            os.environ["L2T_CPU_ONLY"] = "1"
            (root / "steps/02_asr").mkdir(parents=True)
            (root / "steps/02_asr/asr_api.py").touch()
            v.check_device(root, torch, setup)
            torch.ones.assert_called_with(8)
            detector.assert_called_once_with(device="cpu")
            setup.models.assert_called_once_with(True)

    def test_only_success_stamps_current_version(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(od, "ROOT", Path(tmp)), \
                patch.object(od, "CACHE", Path(tmp)), patch.object(od, "enabled", return_value=True), \
                patch.object(od, "mac_enabled", return_value=False), patch.object(od, "_ready", return_value=True), \
                patch.object(od, "detect", return_value=("0", "GPU", 8000, 8)), \
                patch.object(od, "_lock", return_value=contextlib.nullcontext()), \
                patch.object(od.subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(od.subprocess, "run") as run:
            specs = {name: dict(sha256=name) for name in ("runtime", "models", "media", "tex")}
            (Path(tmp) / "assets.json").write_text(json.dumps(specs))
            version, stamp = Path(tmp) / "app_version.txt", Path(tmp) / "verified"
            version.write_text("v1")
            run.return_value.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "自检失败"):
                od.ensure("generate")
            self.assertFalse(stamp.exists())
            run.return_value.returncode = 0
            od.ensure("generate")
            od.ensure("generate")
            self.assertEqual(run.call_count, 2)
            first = stamp.read_text()
            version.write_text("v2")
            od.ensure("generate")
            self.assertEqual(run.call_count, 3)
            self.assertNotEqual(first, stamp.read_text())
            self.assertEqual(run.call_args.args[0][-1], "verify.py")

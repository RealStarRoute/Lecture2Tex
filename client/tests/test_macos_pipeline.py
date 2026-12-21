"""在隔离目录验证 Mac 版的任务提交、原生子进程和工作台，不使用模型或访问网关。"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

CLIENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLIENT))
import server
from app import config, pipeline, transcribe
from app.routes import jobs_routes


class MacPipelineTest(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.repo = Path(temp).resolve() / "记学 运行环境"
        self.repo.mkdir()
        self.video = self.repo.parent / "数学 第一讲.mp4"
        self.video.touch()
        self.runner = self.repo / "run_pipeline.py"
        self.runner.write_text(
            'from pathlib import Path\n'
            'import sys\n'
            'assert Path.cwd() == Path(__file__).parent\n'
            'assert Path(sys.argv[2]).is_file()\n'
            'out = Path(sys.argv[1]) / "build"\n'
            'out.mkdir(parents=True)\n'
            'print("═══ 7/7 本机编译 ═══")\n'
            '(out / "notes.pdf").write_bytes(b"%PDF")\n',
            encoding="utf-8")
        self.enterContext(patch.object(sys, "platform", "darwin"))
        self.enterContext(patch.multiple(pipeline, REPO=self.repo, RUN_PY=self.runner,
                                         RUN_SH=self.repo / "run.sh"))
        self.enterContext(patch.multiple(config, CONFIG_PATH=self.repo / "config.json",
                                         NOTES_API_CONFIG=self.repo / "api_config.json"))
        self.enterContext(patch.dict(os.environ, {
            "LECTURE_VAULT_DIR": str(self.repo.parent / "课程资料"),
            "LECTURE_HOSTED_SERVICE": "0", "L2T_GATEWAY_URL": config.STUDENT_GATEWAY,
            "DSH_REMOTE_URL": "https://dev.invalid", "DSH_WORKER_TOKEN": "dev",
            "TIER2_API": "https://dev.invalid", "TIER2_API_KEY": "dev",
            "ASR_BACKEND": "local", "ASR_MODE": "chunk", "ASR_API_KEY": "dev",
            "WRITER_BACKEND": "dsh_local", "AUDIO_ONLY": "1", "SKIP": "8",
            "DEEPSEEK_BASE_URL": "https://dev.invalid", "DEEPSEEK_API_KEY": "dev",
        }))

    def test_mac_speech_reports_actual_source(self):
        script = self.repo / "steps/02_asr/asr_api.py"
        script.parent.mkdir(parents=True)
        script.write_text(
            'import json, os, sys\n'
            'assert os.environ["ASR_MODE"]=="filetrans" and "ASR_API_KEY" not in os.environ\n'
            'local = "JIXUE_SENSE_DIR" in os.environ\n'
            'if local: print("本地 SenseVoice 已转写 5/10 秒")\n'
            'with open(sys.argv[sys.argv.index("--json")+1],"w") as f:\n'
            ' json.dump(dict(duration=10,segments=[dict(start=1,end=2,text="hi")],'
            'asr={"model":"sensevoice-small-int8"} if local else {}),f)\n',encoding="utf8")
        for local in (True, False):
            args = {"JIXUE_ENGINE":str(self.repo)}
            if local:
                args["JIXUE_SENSE_DIR"] = "managed"
            logs, live = [], []
            with patch.multiple(transcribe.ondemand, ensure=Mock(return_value=args),
                                mac_enabled=lambda: True, enabled=lambda:False), patch.dict(
                                    os.environ, JIXUE_SENSE_DIR="old", PYTHONUTF8="1"):
                transcribe.transcribe_cloud(self.video, "zh", on_log=logs.append,on_live=live.append)
            self.assertIn("本地 SenseVoice" if local else "云端 ASR", logs[-1])
            self.assertEqual(live[0]["pct"],50 if local else 100)

    def test_system_uses_managed_services_without_local_probes(self):
        with patch.object(transcribe, "has_cuda_gpu") as gpu, \
                patch.object(transcribe, "qwen_asr_available") as qwen, \
                patch.object(shutil, "which") as which:
            status = server.api_system(config.load())
        gpu.assert_not_called()
        qwen.assert_not_called()
        which.assert_not_called()
        self.assertEqual(status["device"], "CPU")
        self.assertEqual(status["writer_backend"], "dsh_remote")
        self.assertTrue(status["dsh_available"])
        self.assertTrue(status["notes_api_only"])
        self.assertTrue(status["notes_pipeline"])
        self.assertTrue(status["asr_available"])
        self.assertEqual(status["asr_backend"], "api")
        self.assertEqual(status["default_backend"], "api")

    def test_unconfigured_or_incomplete_install(self):
        with patch.dict(os.environ, {"L2T_GATEWAY_URL": ""}):
            self.assertFalse(pipeline.available()[0])
            status = server.api_system(config.load())
            self.assertFalse(status["dsh_available"])
            self.assertFalse(status["notes_api"])
        with patch.object(pipeline, "RUN_PY", self.repo / "missing.py"):
            self.assertFalse(pipeline.available()[0])

    def test_request_without_backend_defaults_to_api(self):
        from app import pku_sync
        manager = Mock()
        handler = Mock()
        handler._body.return_value = {"path": str(self.video), "mode": "notes"}
        with (patch.object(server, "_queue_enabled", return_value=False),
              patch.object(server, "MGR", manager),
              patch.object(pku_sync, "infer_course_from_text", return_value=None),
              patch.object(pku_sync, "import_matches", return_value=[])):
            jobs_routes.dispatch(server, handler, "POST", "/api/jobs", {}, config.load(), "demo", True)
        self.assertEqual(manager.create.call_args.args[1]["backend"], "api")

    def test_local_backend_rejected_before_enqueue_and_in_worker(self):
        handler = Mock()
        handler._body.return_value = {"path": str(self.video), "mode": "notes", "backend": "local"}
        with patch.object(server, "_qconn") as connect:
            jobs_routes.dispatch(server, handler, "POST", "/api/jobs", {}, config.load(), "demo", True)
            connect.assert_not_called()
        error, code = handler._json.call_args.args
        self.assertEqual(code, 400)
        self.assertIn("云端 API", error["error"])
        with self.assertRaisesRegex(pipeline.PipelineError, "云端 API"):
            pipeline.run_notes(str(self.video), self.repo, "local", threading.Event(), Mock(), Mock())

    @unittest.skipIf(os.name == "nt", "需要 POSIX 子进程")
    def test_filetrans_usage_reaches_host_once(self):
        work = self.repo.parent / "计费"
        self.runner.write_text(
            "import os, json\nfrom pathlib import Path\n"
            "assert os.environ['LECTURE_USAGE_SKIP_SQLITE']=='1'\n"
            "log = Path(os.environ['LECTURE_API_USAGE_LOG'])\n"
            "log.write_text(json.dumps(dict(model='qwen3-asr-flash-filetrans',"
            "usage=dict(seconds=78, estimated_cost_cny=0.01716)))+'\\n')\n"
            "out=log.parent.parent/'build'\nout.mkdir()\n"
            "(out/'notes.pdf').write_bytes(b'%PDF')\n", encoding="utf8")
        with patch.object(pipeline.usagemod, "record") as record:
            pipeline.run_notes(str(self.video), work, "api",threading.Event(),Mock(),Mock(),job_name="测试讲次")
        record.assert_called_once()
        self.assertEqual(record.call_args.kwargs["job"],"测试讲次")
        self.assertEqual(record.call_args.kwargs["usage"]["seconds"],78)
        self.assertFalse(list((work/"logs").glob(".usage_*")))

    @unittest.skipIf(os.name == "nt", "需要 POSIX 子进程")
    def test_full_and_audio_jobs_launch_in_current_python(self):
        for audio in (False, True):
            work = self.repo.parent / ("仅语音" if audio else "完整讲义")
            on_stage = Mock()
            with self.subTest(audio=audio), patch.object(subprocess, "Popen", wraps=subprocess.Popen) as spawn:
                result = pipeline.run_notes(
                    str(self.video), work, "api", threading.Event(), Mock(), on_stage,
                    audio_only=audio, skip="2" if audio else None, job_name="数学 第一讲")
                self.assertEqual(result, work / "build" / "notes.pdf")
                on_stage.assert_called_once_with(7, "本机编译")
                cmd = spawn.call_args.args[0]
                self.assertEqual(cmd[:5], [sys.executable, "-u", str(self.runner), str(work), str(self.video)])
                self.assertIn("--OCRapi", cmd)
                self.assertIn("--TEXapi", cmd)
                self.assertEqual("--audio-only" in cmd, audio)
                self.assertTrue(spawn.call_args.kwargs["start_new_session"])
                env = spawn.call_args.kwargs["env"]
                self.assertEqual(env["PY"], sys.executable)
                self.assertEqual(env["ASR_BACKEND"], "api")
                self.assertEqual(env["ASR_MODE"], "filetrans")
                self.assertEqual(env["L2T_CPU_ONLY"], "1")
                self.assertEqual(env["WRITER_BACKEND"], "dsh_remote")
                self.assertEqual(env["LECTURE_API_JOB"], "数学 第一讲")
                self.assertEqual(env["DEEPSEEK_BASE_URL"], config.STUDENT_GATEWAY + "/api/model/v1")
                self.assertEqual(env["SSL_CERT_FILE"], str(config.GATEWAY_CERT))
                self.assertEqual(env.get("SKIP"), "2" if audio else None)
                for key in ("AUDIO_ONLY", "DSH_REMOTE_URL", "DSH_WORKER_TOKEN",
                            "TIER2_API", "TIER2_API_KEY", "ASR_API_KEY"):
                    self.assertNotIn(key, env)
                self.assertEqual(os.environ["DSH_WORKER_TOKEN"], "dev")
                self.assertFalse((work / self.video.name).exists())

    @unittest.skipIf(os.name == "nt", "需要 POSIX 子进程")
    def test_recompile_uses_same_runtime(self):
        cmd, _, error = pipeline.build_tex_compile_cmd(
            Path("compile.py"), Path("notes.tex"), Path("build"), self.repo)
        self.assertEqual(error, "")
        self.assertEqual(cmd[0], sys.executable)

    @unittest.skipUnless(shutil.which("node"), "未安装 Node.js")
    def test_workspace_explains_cloud_inputs_for_both_modes(self):
        status = server.api_system(config.load())
        js = r"""
const assert = require('node:assert/strict');
const workspace = require('node:fs').readFileSync(process.argv[1], 'utf8');
const status = JSON.parse(process.argv[2]);
const local = {remove(){this.removed=true}};
const fields = {mode:{value:'notes'}, backend:{value:'local', querySelector(){return local}},
                targetCourse:{value:'__auto__'}};
global.document = {getElementById(id){return fields[id] ||= {}}, querySelector(){}, addEventListener(){}};
global.window = {addEventListener(){}};
global.fetch = async () => ({ok:true,json:async()=>status});
require('node:vm').runInThisContext(workspace.split('/* ---------------- boot')[0]);
(async () => {
    await loadSys();
    assert.equal(fields.backend.value, 'api');
    assert.ok(fields.backend.disabled && local.removed);
    for (const term of ['云端', '音频', '板书', '文字', 'Mac', 'PDF'])
        assert.ok(fields.notesBackendStatus.textContent.includes(term));
    fields.mode.value='audio';
    syncNotesBackend();
    assert.ok(fields.notesBackendStatus.textContent.includes('音频'));
    assert.ok(!fields.notesBackendStatus.textContent.includes('板书'));
})().catch(err=>{console.error(err);process.exitCode=1});
"""
        subprocess.run(["node", "-e", js, str(CLIENT / "web/js/workspace.js"),
                        json.dumps(status)], check=True, timeout=15)

# -*- coding: utf-8 -*-
"""⑥b 内容校验接入 Client 的回归：进度、失败说明、报告入口、续跑复用。

这些用例都跑**真** `pipeline.run_notes`（起一个假的 run.sh 脚本），只把主脚本
换成一个确定性的假实现，因此覆盖的是「客户端怎么解析/怎么报错/怎么暴露报告」，
而不是把某段文案抄一遍。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import pipeline  # noqa: E402

# 假 run.sh：按 FAKE_MODE 决定这次「流水线」怎么走，全部输出都走 stdout，
# 与真 run.sh 的 `═══ N/7 标签 ═══` / `内容校验状态：…` 格式一致。
FAKE_RUN_SH = r"""#!/usr/bin/env bash
set -u
WORK="$1"; NAME="$2"; shift 2
mkdir -p "$WORK/logs" "$WORK/build"
say(){ printf '═══ %s ═══\n' "$1"; }
log(){
  printf '%s\n' "$*" >> "$WORK/logs/fake.log"
}
log "argv=$* SKIP=${SKIP:-} FAKE_MODE=${FAKE_MODE:-pass}"
write_notes(){
  cat > "$WORK/notes.tex" <<'TEX'
\documentclass{article}
\begin{document}
由平方差公式可得 $(a-b)(a+b)=a^2-b^2$。
\end{document}
TEX
}
write_report(){   # $1=status
  local sha
  sha=$(sha256sum "$WORK/notes.tex" | cut -d' ' -f1)
  cat > "$WORK/content_review.json" <<JSON
{"schema_version": 3, "report_version": "pgl-4", "status": "$1",
 "generated_at": "2026-12-05T09:00:00+08:00",
 "notes": {"path": "$WORK/notes.tex", "sha256": "$sha", "lines": 3, "sections": []},
 "fuse": {"path": "$WORK/fuse.json", "found": false, "sha256": null},
 "coverage": {"review": {"status": "ok"},
              "scope": {"kind": "full_document", "covered_lines": 3, "lecture_lines": 3},
              "blocks": {"total": 1, "reviewed": 1, "failed": 0}},
 "confirmed_errors": [{"tex_line": 3, "reason": "公式写错", "category": "formula",
                       "quote": "a^2+b^2", "independent_votes": 2}],
 "pending": [], "patch": {"committed": false, "scope": "local_patch",
                          "commit_reason": "补丁被拒：定位不唯一"},
 "attempt_count": 1}
JSON
  printf '# 内容校验报告\n\n状态：%s\n' "$1" > "$WORK/content_review.md"
}
case "${FAKE_MODE:-pass}" in
  blocked)
    write_notes; say "6/7 JSON to TeX"
    say "6/7 内容校验（分块多路独立评审）"
    write_report errors
    printf '  内容校验状态：errors（报告 %s/content_review.json）\n' "$WORK"
    printf '❌ 讲义仍有共识通过的可重写问题：本次不编译新 PDF（旧 PDF 原样保留）\n' >&2
    exit 1
    ;;
  blocked_after_patch)
    write_notes; say "6/7 JSON to TeX"
    say "6/7 内容校验（分块多路独立评审）"
    say "6/7 按报告做局部纠错（只改错误所在的最小单元）"
    write_report errors
    printf '  内容校验状态：patch_refused（报告 %s/content_review.json）\n' "$WORK"
    printf '❌ 局部纠错未能完成：无法确认本稿可编译（旧 PDF 原样保留）\n' >&2
    exit 1
    ;;
  compile_fail)
    write_notes; say "6/7 JSON to TeX"
    say "6/7 内容校验（分块多路独立评审）"
    write_report pass
    printf '  内容校验状态：pass（报告 %s/content_review.json）\n' "$WORK"
    say "7/7 TeX to PDF"
    printf '❌ TeX 编译失败\n' >&2
    exit 1
    ;;
  degraded_compile_fail)
    # CONTENT_REVIEW=0 降级：先打印阻断状态词，然后照样编译，最后 ⑦ 编译失败
    write_notes; say "6/7 JSON to TeX"
    say "6/7 内容校验（分块多路独立评审）"
    write_report errors
    printf '  内容校验状态：errors（报告 %s/content_review.json）\n' "$WORK"
    printf '  ⚠️ CONTENT_REVIEW=0：仍有共识问题，按降级策略继续编译（见报告）\n'
    say "7/7 TeX to PDF"
    printf '❌ TeX 编译失败\n' >&2
    exit 1
    ;;
  early_fail)
    # ⑤ 就失败：目录里那些「上一轮的阻断报告」不该把这次说成校验失败
    say "5/7 OCR × ASR 互证"
    printf '❌ 互证失败\n' >&2
    exit 1
    ;;
  *)
    write_notes; say "6/7 JSON to TeX"
    say "6/7 内容校验（分块多路独立评审）"
    write_report pass
    printf '  内容校验状态：pass（报告 %s/content_review.json）\n' "$WORK"
    say "7/7 TeX to PDF"
    printf '%%PDF-1.5 fake\n' > "$WORK/build/notes.pdf"
    exit 0
    ;;
esac
"""


class FakeRunShBase(unittest.TestCase):
    """把 pipeline 指向临时「仓库」里的假 run.sh，其余逻辑全用真的。"""

    MODE = "pass"

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        repo = Path(self.td.name) / "repo"
        repo.mkdir()
        self.run_sh = repo / "run.sh"
        self.run_sh.write_text(FAKE_RUN_SH, encoding="utf-8", newline="\n")
        self.run_sh.chmod(0o755)
        if os.name == "nt":
            # Windows 原生入口不读取 RUN_SH，必须同时隔离 RUN_PY，避免启动真实生成。
            import shutil
            git = Path(shutil.which("git") or "git")
            bash = git.parent.parent / "bin" / "bash.exe"
            if not bash.exists():
                self.skipTest("此 shell 测试需要 Git Bash")
            runner = repo / "run_pipeline.py"
            runner.write_text(
                "import sys, subprocess, pathlib\n"
                f"cmd = [{bash.as_posix()!r}, {self.run_sh.as_posix()!r}]\n"
                "cmd += [pathlib.Path(sys.argv[1]).as_posix(), *sys.argv[2:]]\n"
                "sys.exit(subprocess.call(cmd))\n", encoding="utf8")
            for name, value in (("RUN_PY", runner), ("native_windows_python", lambda: Path(sys.executable))):
                patcher = mock.patch.object(pipeline, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
        self.media = Path(self.td.name) / "1.mp4"
        self.media.write_bytes(b"fake-video")
        self.work = Path(self.td.name) / "work"
        self.work.mkdir()
        self.stages: list[tuple[int, str]] = []
        env = {"FAKE_MODE": self.MODE}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name, value in (("RUN_SH", self.run_sh), ("REPO", repo)):
            p = mock.patch.object(pipeline, name, value)
            p.start()
            self.addCleanup(p.stop)
        p_src = mock.patch.object(pipeline.cfgmod, "notes_api_source", return_value="pipeline")
        p_src.start()
        self.addCleanup(p_src.stop)

    def run_pipeline(self, *, skip=None, audio_only=False):
        return pipeline.run_notes(
            str(self.media), self.work, "api", threading.Event(),
            lambda line: None, lambda step, label: self.stages.append((step, label)),
            skip=skip, audio_only=audio_only)

    def fake_log(self) -> str:
        p = self.work / "logs" / "fake.log"
        return p.read_text(encoding="utf-8") if p.is_file() else ""


class ReviewSuccessTest(FakeRunShBase):
    """通过校验：进度经过 ⑥b，PDF 正常产出，报告可读。"""

    def test_progress_passes_through_review_and_backend_keeps_working(self):
        pdf = self.run_pipeline()
        self.assertEqual(pdf, self.work / "build" / "notes.pdf")
        labels = [label for _step, label in self.stages]
        self.assertTrue(any(pipeline.review_kind(l) == "verify" for l in labels), labels)
        # ⑥b 必须夹在写稿和编译之间，且不同标签解析出的进度严格递增
        idx_write = next(i for i, l in enumerate(labels) if l.startswith("JSON to TeX"))
        idx_pdf = next(i for i, l in enumerate(labels) if l.startswith("TeX to PDF"))
        idx_rev = next(i for i, l in enumerate(labels) if pipeline.review_kind(l))
        self.assertLess(idx_write, idx_rev)
        self.assertLess(idx_rev, idx_pdf)
        progresses = [pipeline.stage_progress(step, label=l) for step, l in self.stages]
        self.assertEqual(progresses, sorted(progresses))
        self.assertLess(pipeline.stage_progress(6, label="JSON to TeX"),
                        pipeline.stage_progress(6, label="内容校验（分块多路独立评审）"))
        self.assertLess(pipeline.stage_progress(6, label="按报告做局部纠错（只改错误所在的最小单元）"),
                        pipeline.stage_progress(7, label="TeX to PDF"))
        rep = pipeline.read_review(self.work)
        self.assertEqual(rep["state"], "pass")
        self.assertFalse(rep["blocking"])
        self.assertTrue(rep["has_markdown"])

    def test_audio_only_entry_keeps_review_and_transcript_export(self):
        (self.work / "asr.json").write_text(json.dumps({"duration": 3, "segments": [
            {"start": 0, "end": 3, "text": "仅语音讲次"}]}), encoding="utf-8")
        self.run_pipeline(audio_only=True)
        self.assertIn("--audio-only", self.fake_log())
        self.assertEqual(pipeline.read_review(self.work)["state"], "pass")
        pipeline.export_transcript(self.work)      # 仅语音入口沿用既有导出
        self.assertIn("仅语音讲次",
                      (self.work / "transcript.txt").read_text(encoding="utf-8"))


class ReviewBlockedTest(FakeRunShBase):
    """被校验拦住：错误可读、TeX 保留、重试复用 TeX（不重新写稿）。"""

    MODE = "blocked"

    def test_blocking_failure_explains_reason_and_keeps_tex(self):
        with self.assertRaises(pipeline.PipelineError) as ctx:
            self.run_pipeline()
        msg = str(ctx.exception)
        self.assertIn("内容校验未通过", msg)
        self.assertIn("仍有共识问题", msg)
        self.assertIn("content_review.md", msg)
        self.assertIn("TeX 已保留", msg)
        self.assertNotIn("主流水线退出码", msg)   # 不是裸退出码
        self.assertTrue((self.work / "notes.tex").is_file())
        self.assertFalse((self.work / "build" / "notes.pdf").exists())
        self.assertEqual(pipeline.read_review(self.work)["state"], "errors")

    def test_retry_reuses_tex_and_reruns_review(self):
        with self.assertRaises(pipeline.PipelineError):
            self.run_pipeline()
        tex_before = (self.work / "notes.tex").read_bytes()
        done = pipeline.completed_before_stage(
            6, "内容校验（分块多路独立评审）", self.work)
        skip = pipeline._skip_for_completed(done)
        self.assertEqual(skip, "1,2,3,4,5,7")
        self.assertNotIn("9", skip.split(","))        # 绝不能跳过校验本身
        (self.work / "logs" / "fake.log").unlink()
        with mock.patch.dict(os.environ, {"FAKE_MODE": "pass"}):
            pdf = self.run_pipeline(skip=skip)
        self.assertTrue(pdf.is_file())
        self.assertIn(f"SKIP={skip}", self.fake_log())
        self.assertEqual((self.work / "notes.tex").read_bytes(), tex_before)


class ReviewPatchRefusedTest(FakeRunShBase):
    """补丁被拒：状态词 patch_refused 要能翻译成人话，且报告照样在。"""

    MODE = "blocked_after_patch"

    def test_patch_refused_reads_as_review_failure(self):
        with self.assertRaises(pipeline.PipelineError) as ctx:
            self.run_pipeline()
        msg = str(ctx.exception)
        self.assertIn("局部纠错被拒", msg)
        rep = pipeline.read_review(self.work)
        self.assertTrue(rep["blocking"])
        self.assertFalse(rep["committed"])
        self.assertIn("补丁被拒", rep["reason"])


class ReviewMislabelTest(FakeRunShBase):
    """不能把别处的失败算到内容校验头上。"""

    def test_compile_failure_after_pass_is_not_a_review_error(self):
        with mock.patch.dict(os.environ, {"FAKE_MODE": "compile_fail"}):
            with self.assertRaises(pipeline.PipelineError) as ctx:
                self.run_pipeline()
        msg = str(ctx.exception)
        self.assertNotIn("内容校验未通过", msg)
        self.assertIn("退出码 1", msg)

    def test_degraded_blocking_state_then_compile_failure_is_compile_error(self):
        """CONTENT_REVIEW=0 会先打印 errors 再编译：停在 ⑦ 就是编译失败，不能算校验失败。"""
        with mock.patch.dict(os.environ, {"FAKE_MODE": "degraded_compile_fail"}):
            with self.assertRaises(pipeline.PipelineError) as ctx:
                self.run_pipeline()
        msg = str(ctx.exception)
        self.assertNotIn("内容校验未通过", msg)
        self.assertIn("7/7", msg)
        self.assertIn("退出码 1", msg)

    def test_early_failure_ignores_stale_blocking_report(self):
        # 上一轮留下的阻断报告（对不上当前 notes.tex）不得让这次 ⑤ 失败变成校验失败
        (self.work / "notes.tex").write_text("old", encoding="utf-8")
        (self.work / "content_review.json").write_text(json.dumps({
            "status": "errors", "report_version": "pgl-4",
            "notes": {"sha256": "0" * 64},
            "confirmed_errors": [{"tex_line": 1}],
            "coverage": {"review": {"status": "ok"}},
        }), encoding="utf-8")
        with mock.patch.dict(os.environ, {"FAKE_MODE": "early_fail"}):
            with self.assertRaises(pipeline.PipelineError) as ctx:
                self.run_pipeline()
        msg = str(ctx.exception)
        self.assertNotIn("内容校验未通过", msg)
        self.assertIn("5/7", msg)


class ReadReviewTest(unittest.TestCase):
    """报告解析只读、只取 UI 用得到的字段，畸形 JSON 也不能炸。"""

    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.work = Path(self.td.name)
        (self.work / "notes.tex").write_text("x", encoding="utf-8")
        self.sha = hashlib.sha256(b"x").hexdigest()

    def _write(self, doc):
        (self.work / "content_review.json").write_text(
            doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")

    def test_missing_and_unreadable(self):
        self.assertEqual(pipeline.read_review(self.work)["state"], "missing")
        self._write("{not json")
        rep = pipeline.read_review(self.work)
        self.assertEqual(rep["state"], "unreadable")
        self.assertEqual(rep["errors"], 0)

    def test_malformed_but_valid_json_does_not_raise(self):
        self._write({"status": "errors", "notes": {"sha256": self.sha},
                     "coverage": [1, 2, 3],                 # 该是 dict
                     "confirmed_errors": "xx",              # 该是 list
                     "attempt_count": "两",                  # 该是 int
                     "patch": "nope"})
        rep = pipeline.read_review(self.work)
        self.assertEqual(rep["state"], "errors")
        self.assertEqual((rep["errors"], rep["pending"], rep["attempts"]), (0, 0, 0))
        self.assertIn("共识问题", pipeline.review_error_message(self.work, "errors", 1))

    def test_report_from_other_notes_is_stale(self):
        self._write({"status": "errors", "notes": {"sha256": "f" * 64},
                     "coverage": {"review": {"status": "ok"}}})
        rep = pipeline.read_review(self.work)
        self.assertEqual(rep["state"], "stale")
        self.assertFalse(rep["blocking"])       # 旧报告不能当成这次阻断
        self.assertIn("不能当作本次结论",
                      pipeline.review_error_message(self.work, "errors", 1))

    def test_uncovered_states_never_look_like_success(self):
        for status in ("not_reviewed", "unavailable", "partial"):
            self._write({"status": status, "notes": {"sha256": self.sha},
                         "coverage": {"review": {"status": status}}})
            rep = pipeline.read_review(self.work)
            self.assertEqual(rep["state"], status)
            self.assertNotEqual(rep["state"], "pass")
            self.assertFalse(rep["blocking"])   # 未覆盖 ≠ 阻断（不阻断编译，但也不算检查过）
            self.assertIn("未覆盖", rep["label"])

    def test_pass_with_incomplete_coverage_is_partial(self):
        self._write({"status": "pass", "notes": {"sha256": self.sha},
                     "coverage": {"review": {"status": "unavailable"}}})
        self.assertEqual(pipeline.read_review(self.work)["state"], "partial")


class WorkerStageLabelTest(unittest.TestCase):
    """Worker 写进队列的阶段名不能和 ⑥ 写稿撞车。"""

    def test_review_stage_uses_6b_prefix(self):
        import worker
        seen = {}

        class _Store:
            @staticmethod
            def end_stage(*a, **k):
                pass

            @staticmethod
            def begin_stage(conn, jid, attempt, key):
                seen["key"] = key

            @staticmethod
            def append_event(*a, **k):
                pass

        ex = worker.Execution.__new__(worker.Execution)
        ex.conn, ex.jid, ex.attempt, ex.worker_id = object(), "j", 1, "w"
        ex._db_lock = threading.Lock()
        ex.current_stage = None
        ex._max_progress = 0.0
        ex.beat = lambda **k: None
        with mock.patch.object(worker, "store", _Store):
            ex.on_stage(6, "内容校验（分块多路独立评审）")
        self.assertEqual(seen["key"], "6b/7 内容校验")
        with mock.patch.object(worker, "store", _Store):
            ex.on_stage(6, "JSON to TeX")
        self.assertEqual(seen["key"], "6/7 JSON to TeX")


class ReportRouteTest(unittest.TestCase):
    """报告入口走既有鉴权与白名单：队列 / 内存两条路径都能看，且只给纯文本。"""

    @classmethod
    def setUpClass(cls):
        import http.client
        import server
        from app import auth, jobs as jobsmod, store
        from http.server import ThreadingHTTPServer

        cls.http = http.client
        cls.server, cls.store, cls.jobsmod = server, store, jobsmod
        cls.td = tempfile.TemporaryDirectory()
        cls.old_auth, cls.old_env = server.auth.DB, dict(os.environ)
        server.auth.DB = Path(cls.td.name) / "auth.sqlite3"
        auth.register("reviewer", "ReviewPass123!")
        cls.cookie = "vidsum_session=" + auth.login("reviewer", "ReviewPass123!")
        cls.db = Path(cls.td.name) / "queue.sqlite3"
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(cls.db)
        cls.outputs = Path(cls.td.name) / "outputs"
        cls.outputs.mkdir()
        server.MGR = jobsmod.JobManager({"outputs_dir": cls.td.name})
        # 让 server 的路径解析落到临时 outputs（真跑 _job_dirs，不塞桩）
        cls.real_load = server.cfgmod.load
        cls.load_patch = mock.patch.object(
            server.cfgmod, "load",
            side_effect=lambda *a, **k: {**cls.real_load(*a, **k),
                                         "outputs_dir": str(cls.outputs)})
        cls.load_patch.start()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()
        cls.load_patch.stop()
        cls.server.auth.DB = cls.old_auth
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _req(self, path):
        c = self.http.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", path, headers={"Cookie": self.cookie})
        r = c.getresponse()
        raw = r.read()
        c.close()
        try:
            return r.status, json.loads(raw) if raw else {}
        except ValueError:
            return r.status, raw

    def _queue_job(self, work: Path | None, params: dict | None = None):
        conn = self.store.connect(self.db)
        try:
            jid, _ = self.store.create_job(conn, "reviewer", "/tmp/v.mp4",
                                           params or {"mode": "notes", "backend": "api"})
            row = self.store.get_job(conn, "reviewer", jid)
        finally:
            conn.close()
        target = work or (self.outputs / jid / "work")
        target.mkdir(parents=True, exist_ok=True)
        out = self.outputs / jid
        return jid, out, target

    def _write_report(self, work: Path, status="errors", sha="ab" * 32):
        (work / "notes.tex").write_text("x", encoding="utf-8")
        (work / "content_review.json").write_text(json.dumps({
            "report_version": "pgl-4", "status": status,
            "notes": {"sha256": sha},
            "coverage": {"review": {"status": "ok"},
                         "scope": {"kind": "full_document",
                                   "covered_lines": 1, "lecture_lines": 1}},
            "confirmed_errors": [] if status == "pass" else [{"tex_line": 1, "reason": "错"}],
            "pending": [], "patch": {"committed": False, "commit_reason": "补丁被拒"},
            "attempt_count": 1,
            "generated_at": "2026-12-05T09:00:00+08:00",
        }), encoding="utf-8")
        (work / "content_review.md").write_text("# 报告\n\n状态：%s\n" % status,
                                                encoding="utf-8")

    def test_queue_detail_exposes_report_and_serves_plain_text(self):
        jid, out, work = self._queue_job(None)
        self._write_report(work)
        st, view = self._req(f"/api/jobs/{jid}")
        self.assertEqual(st, 200, view)
        self.assertTrue(view["files"]["content_review.md"])
        self.assertTrue(view["files"]["content_review.json"])
        self.assertEqual(view["review"]["state"], "stale")   # sha 对不上 → 旧报告
        # Markdown 一律纯文本（不渲染成 HTML），JSON 原样可下载
        st, md = self._req(f"/api/jobs/{jid}/result?name=content_review.md")
        self.assertEqual(st, 200, md)
        self.assertIn("状态：errors", md["content"])
        st, md2 = self._req(f"/api/jobs/{jid}/result-html?name=content_review.md")
        self.assertEqual(st, 200, md2)
        self.assertNotIn("html", md2)
        self.assertIn("状态：errors", md2["content"])
        st, js = self._req(f"/api/jobs/{jid}/file?name=content_review.json")
        self.assertEqual(st, 200, js)
        self.assertEqual(js["status"], "errors")     # 下载的是原始 JSON
        # 白名单外的名字仍然拒绝：/result 沿用既有语义（不在表里 → 404），
        # /file 是严格白名单校验（→ 400）。生产路由状态码不变。
        st, bad = self._req(f"/api/jobs/{jid}/result?name=../config.json")
        self.assertEqual(st, 404, bad)
        st, bad = self._req(f"/api/jobs/{jid}/file?name=../config.json")
        self.assertEqual(st, 400, bad)

    def test_reused_pass_survives_event_cursor_on_compile_failure(self):
        jid, _, work = self._queue_job(None)
        self._write_report(work, "pass", hashlib.sha256(b"x").hexdigest())
        conn = self.store.connect(self.db)
        self.addCleanup(conn.close)
        conn.execute("UPDATE jobs SET attempt=2, status='failed', started_at=1800000000,"
                     " pipeline_step='7/7 TeX to PDF' WHERE id=?", (jid,))
        reused = {"type": "log", "msg": "  内容校验状态：reused（报告 content_review.json）"}
        self.store.append_event(conn, jid, 1, "log", reused)
        path = f"/api/jobs/{jid}"
        # 报告匹配、上轮复用、这轮已到编译，都不能代替本轮复用信号。
        self.assertEqual(self._req(path)[1]["review"]["state"], "pass")
        cursor = self.store.append_event(conn, jid, 2, "log", reused)
        status, view = self._req(f"{path}?after={cursor}")
        self.assertEqual(status, 200)
        self.assertEqual(view["events"], [])
        self.assertEqual(view["status"], "error")
        self.assertEqual(view["review"]["state"], "reused")
        self.assertEqual(view["review"]["status"], "pass")
        _, raw = self._req(f"{path}/stream?after={cursor}")
        first = next(line[6:] for line in raw.splitlines() if line.startswith(b"data: "))
        self.assertEqual(json.loads(first)["review"]["state"], "reused")
        self.assertEqual(pipeline.read_review(work)["state"], "pass")  # 未写回报告
        (work / "notes.tex").write_text("y", encoding="utf-8")
        self.assertEqual(self._req(path)[1]["review"]["state"], "stale")
        self._write_report(work, "errors", hashlib.sha256(b"x").hexdigest())
        self.assertEqual(self._req(path)[1]["review"]["state"], "errors")

    def test_memory_reuse_scoped_to_current_start_and_latest_status(self):
        from app.routes.jobs_routes import _memory_job_detail
        job = self.jobsmod.Job("memory", "/v.mp4", {"mode": "notes"}, self.outputs / "memory")
        work = job.lecture_work_dir()
        work.mkdir(parents=True)
        self._write_report(work, "pass", hashlib.sha256(b"x").hexdigest())
        job.started, job.status = 200, "error"
        signal = "内容校验状态：reused（报告 content_review.json）"
        job.events = [{"t": 199, "type": "log", "msg": signal}]
        self.assertEqual(_memory_job_detail(job)["review"]["state"], "pass")
        job.events.append({"t": 201, "type": "log", "msg": signal})
        self.assertEqual(_memory_job_detail(job)["review"]["state"], "reused")
        job.events.append({"t": 202, "type": "log", "msg": "内容校验状态：pass"})
        self.assertEqual(_memory_job_detail(job)["review"]["state"], "pass")

    def test_summary_job_has_no_report_files(self):
        jid, out, work = self._queue_job(None, {"mode": "summary"})
        self._write_report(work)
        st, view = self._req(f"/api/jobs/{jid}")
        self.assertEqual(st, 200, view)
        self.assertNotIn("content_review.md", view["files"])
        self.assertNotIn("review", view)

    def test_malformed_report_does_not_break_detail(self):
        jid, out, work = self._queue_job(None)
        (work / "notes.tex").write_text("x", encoding="utf-8")
        (work / "content_review.json").write_text(
            '{"status": "errors", "coverage": [1,2], "confirmed_errors": 5}',
            encoding="utf-8")
        st, view = self._req(f"/api/jobs/{jid}")
        self.assertEqual(st, 200, view)
        self.assertEqual(view["review"]["state"], "stale")
        self.assertEqual(view["review"]["errors"], 0)


class MemoryReportTest(unittest.TestCase):
    """内存任务路径（WEBUI_QUEUE=0）也要能看报告。"""

    def test_job_files_include_report_and_path_is_whitelisted(self):
        from app import jobs as jobsmod
        with tempfile.TemporaryDirectory() as td:
            j = jobsmod.Job("x", "/v.mp4", {"mode": "notes"}, Path(td))
            work = j.out_dir / "work"
            work.mkdir(parents=True)
            (work / "content_review.md").write_text("# 报告", encoding="utf-8")
            (work / "content_review.json").write_text("{}", encoding="utf-8")
            self.assertEqual(j.result_path("content_review.md"),
                             work / "content_review.md")
            self.assertEqual(j.result_path("content_review.json"),
                             work / "content_review.json")
            files = j.to_dict()["files"]
            self.assertTrue(files["content_review.md"])
            self.assertTrue(files["content_review.json"])
            self.assertIsNone(j.result_path("../config.json"))


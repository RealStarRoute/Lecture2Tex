"""run.sh 级别的 ⑥b 闸门测试（合成 TeX/fuse + 本地 mock 端点，不碰 data/）。

覆盖验收要求：
  * 编译断点（SKIP 含 7）不能靠旧版本的「通过」报告绕过本版校验；
  * 有共识问题时既不编译新 PDF，旧 PDF 也原样保留，报告仍可下载；
  * 「全文评审 → 局部补丁 → 只复查改动区域」闭环（mock 端点按补丁协议回替换）；
  * 局部纠错**不再调用写稿模型**，范围之外的字节逐字节不变；
  * 复查提示确实包含**未改动的邻近正文**（不是只看改动行），但没扩成全文；
  * 有 fuse.json 的正常流水线不会因补丁流程被误判成「证据已消失」；
  * CONTENT_REVIEW=0 / CONTENT_REWRITE=0 / CONTENT_REVIEW_NO_MODEL=1 的降级行为。
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STEP06B = ROOT / "steps" / "06b_content_review"
PY = Path(sys.executable).as_posix()
if str(STEP06B) not in sys.path:
    sys.path.insert(0, str(STEP06B))
import content_review as CR          # noqa: E402  （版本常量以本版为准）
TEX_PREAMBLE = (r"\documentclass[11pt]{ctexart}" "\n"
                r"\usepackage{amsmath,amssymb}" "\n"
                r"\begin{document}" "\n")
BAD_BODY = r"""
\section{平方差公式}
由平方差公式可得
\begin{equation}
a^2-b^2 = (a+b)^2
\end{equation}
\section{小结}
平方差公式把两个平方的差写成两个一次式的积。
"""
GOOD_BODY = BAD_BODY.replace(r"a^2-b^2 = (a+b)^2", r"a^2-b^2 = (a-b)(a+b)")

FUSE = {
    "meta": {"video": "synthetic.mp4", "duration": 240.0},
    "sections": [{
        "id": 1, "title": "平方差公式", "t_start": 0.0, "t_end": 240.0,
        "blocks": [
            {"kind": "speech", "src": "asr:u0001", "t": 4.0,
             "text": "今天我们讲平方差公式，a 方减 b 方等于 a 减 b 乘以 a 加 b。"},
            {"kind": "formula", "src": "ocr:B001L001", "t": 30.0,
             "text": r"a^2-b^2=(a-b)(a+b)"},
        ]}],
}

_CACHE: dict = {}


def tectonic_cache_dir() -> str:
    """⑦ 编译需要可写的 Tectonic 缓存（进程级共享，别在测试类里删）。"""
    cached = _CACHE.get("dir")
    if cached and Path(cached).is_dir():
        return cached
    _CACHE.clear()
    given = os.environ.get("TECTONIC_CACHE_DIR")
    if given and Path(given).is_dir():
        _CACHE["dir"] = given
        return given
    src = Path.home() / ".cache" / "Tectonic"
    if not src.is_dir():
        return ""
    tmp = tempfile.mkdtemp(prefix="l2t-tectonic-")
    atexit.register(shutil.rmtree, tmp, True)
    shutil.copytree(src, Path(tmp) / "cache", dirs_exist_ok=True)
    _CACHE["dir"] = str(Path(tmp) / "cache")
    return _CACHE["dir"]


class MockWriter(BaseHTTPRequestHandler):
    """最小 OpenAI 兼容端点：兼当写稿模型与评审模型。

    * 写稿请求（user 里带讲义任务）→ 返回 ``body``，``fix`` 模式下收到反馈才改对；
    * 评审请求（system 里带评审模板）→ 返回一处/零处 finding 的 JSON。
    """

    mode = "fix"                 # good | fix | always_bad
    review_mode = "auto"         # auto（按正文判断）| clean | error
    #: 「打上补丁之后端点就挂了」：局部纠错返回过补丁，之后的评审调用一律 503。
    #: 比按次数计数稳（块数/重试次数变了也不用改测试）。
    down_after_rewrite = False
    rewritten = False
    calls: list[dict] = []

    def do_POST(self):           # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n).decode("utf-8"))
        system = body["messages"][0]["content"]
        user = body["messages"][-1]["content"]
        # 评审提示都要求「只输出一个 JSON 对象」；写稿提示不会。用这个当判据，
        # 免得写稿 prompt 改一个词就把夹具判错。
        is_patch = "局部纠错器" in system
        is_review = (not is_patch) and "只输出一个 JSON 对象" in system
        MockWriter.calls.append({"review": is_review, "patch": is_patch,
                                 "has_feedback": "已确认错误" in user,
                                 "system": system, "user": user})
        if "课堂讲义辩护人" in system:
            content = json.dumps({"decision": "error", "proof": "L6 代入 a=b=1，原式左边为零，右边为四"})
        elif "独立验收员" in system:
            content = json.dumps({"decision": "fixed", "proof": "L6 改为平方差，代入 a=b=1 两边均为零"})
        elif is_patch:
            content = self._patch(user)
            MockWriter.rewritten = True
        elif is_review:
            if MockWriter.down_after_rewrite and MockWriter.rewritten:
                raw = b'{"error": "upstream overloaded"}'
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            content = json.dumps(self._verdict(system, user), ensure_ascii=False)
        else:
            if "已确认错误" in user:
                MockWriter.rewritten = True
            content = self._draft(user)
        raw = json.dumps({
            "id": "chatcmpl-mock", "object": "chat.completion",
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *a):
        pass

    @staticmethod
    def _patch(user: str) -> str:
        """按【待改区域】里的真实行号回一条结构化替换（模拟写稿/纠错模型）。"""
        rows = []
        for raw in user.split("\n"):
            if raw.startswith("L") and "|" in raw:
                rows.append(raw.split("|", 1))
        if not rows:
            return json.dumps({"start_line": 0, "end_line": 0, "quote": "",
                               "replacement": "", "why": "没看到待改区域"})
        start = int(rows[0][0][1:])
        end = int(rows[-1][0][1:])
        quote = "\n".join(r[1] for r in rows)
        if MockWriter.mode == "always_bad" or r"a^2-b^2 = (a+b)^2" not in quote:
            return json.dumps({"start_line": 0, "end_line": 0, "quote": "",
                               "replacement": "", "why": "这段不需要改"},
                              ensure_ascii=False)
        return json.dumps({"start_line": start, "end_line": end, "quote": quote,
                           "replacement": quote.replace(r"(a+b)^2",
                                                        r"(a-b)(a+b)"),
                           "why": "右边应为平方差展开"},
                          ensure_ascii=False)

    @staticmethod
    def _draft(user: str) -> str:
        if MockWriter.mode == "good":
            return GOOD_BODY
        if MockWriter.mode == "fix":
            return GOOD_BODY if "已确认错误" in user else BAD_BODY
        return BAD_BODY

    @staticmethod
    def _verdict(system: str, user: str) -> dict:
        if "拆成" in system:                    # 拆解步骤那一路
            lines = [ln.partition("|")[0].strip().lstrip("L")
                     for ln in user.split("\n") if ln.startswith("L")]
            first = int(lines[0]) if lines and lines[0].isdigit() else 0
            return {"steps": [{"line": first, "claim": "原文这一步在断言平方差展开式",
                               "gap": False, "uncertain": False, "note": ""}],
                    "summary": "推导平方差"}
        if "质疑者" in system:
            return {"judgements": [{"index": 1, "verdict": "uphold",
                                    "why": "反例可复核"}],
                    "missed": [], "summary": "维持原判"}
        want = MockWriter.review_mode
        line, quote = None, None
        for raw in user.split("\n"):
            if raw.startswith("L") and "|" in raw and r"a^2-b^2 = (a+b)^2" in raw:
                head, _, body = raw.partition("|")
                try:
                    line, quote = int(head.strip()[1:]), body.strip()
                except ValueError:
                    line, quote = None, None
                break
        if want == "clean" or line is None:
            return {"score": 7, "findings": [], "summary": "未见问题"}
        # 只引用提示里**确实列出来**的板书/讲解来源（审稿人不会凭空编来源）
        src, t = "", None
        for raw in user.split("\n"):
            if raw.startswith("- ") and "：" in raw:
                head = raw[2:].split("：")[0]
                parts = head.split()
                if parts:
                    src = parts[0]
                    break
        return {"score": 2, "summary": "一处变形错误", "findings": [{
            "line": line, "quote": quote, "category": "formula_error",
            "reason": "右边应为 (a-b)(a+b)，展开会多出 2ab 项",
            "check": "取 a=1,b=2：左边 -3，右边 9，不相等",
            "confidence": "high",
            "evidence": {"src": src, "t": t}}]}


def bash_bin() -> str:
    if os.name == "nt":
        # Windows 的系统 bash.exe 会启动 WSL，无法使用原生 Python 和盘符。
        git = shutil.which("git.exe")
        roots = [Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git"]
        if git:
            roots.insert(0, Path(git).parents[1])
        for root in roots:
            shell = root / "bin/bash.exe"
            if shell.is_file():
                return str(shell)
        raise unittest.SkipTest("需要 Git for Windows 自带的 Bash")
    b = shutil.which("bash")
    if not b:
        raise unittest.SkipTest("no bash")
    return b


def _run(cmd, cwd=None, env=None, timeout=180):
    try:
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError("子进程超时（%ss）：%s" % (timeout, " ".join(cmd))) from exc


class RunShBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache = tectonic_cache_dir()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockWriter)
        cls.api = "http://127.0.0.1:%d/v1" % cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        MockWriter.calls = []
        MockWriter.mode = "fix"
        MockWriter.review_mode = "auto"
        MockWriter.down_after_rewrite = False
        MockWriter.rewritten = False
        self.td = tempfile.TemporaryDirectory()
        self.work = Path(self.td.name) / "synthetic"
        self.work.mkdir()
        (self.work / "fuse.json").write_text(json.dumps(FUSE, ensure_ascii=False),
                                             encoding="utf-8")
        (self.work / "synthetic.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
        (self.work / "logs").mkdir()

    def tearDown(self):
        self.td.cleanup()

    # ── helpers ──────────────────────────────────────────────────────
    def write_notes(self, body: str) -> Path:
        p = self.work / "notes.tex"
        p.write_text(TEX_PREAMBLE + body + r"\end{document}" "\n",
                     encoding="utf-8", newline="\n")
        return p

    def env(self, **over):
        env = dict(os.environ)
        for k in ("TIER2_API", "TIER2_API_KEY", "TIER2_MODEL",
                  "CONTENT_REVIEW", "CONTENT_REWRITE", "CONTENT_REVIEW_NO_MODEL",
                  "CONTENT_REVIEW_ANNOTATE",
                  "CONTENT_REVIEW_MODEL", "CONTENT_REVIEW_WORKFLOW",
                  "CONTENT_REVIEW_RUNS", "CONTENT_REVIEW_AGGREGATE",
                  "CONTENT_REVIEW_BLOCK_LINES", "CONTENT_REVIEW_BLOCK_CHARS",
                  "CONTENT_REVIEW_TEMPERATURE"):
            env.pop(k, None)
        env.update({"PY": PY, "WRITER_BACKEND": "local", "TIER2_API": self.api, "TIER2_MODEL": "mock",
                    "TIER2_MAX_TOKENS": "2048", "START_LLM": "0",
                    "LECTURE_USAGE_SKIP_SQLITE": "1"})
        if self.cache:
            env["TECTONIC_CACHE_DIR"] = self.cache
        env.update({k: str(v) for k, v in over.items()})
        return env

    def run_sh(self, *args, env=None, skip="1,2,3,4,5"):
        e = env or self.env()
        e.setdefault("SKIP", skip)
        return _run([bash_bin(), (ROOT / "run.sh").as_posix(), self.work.as_posix(),
                     "synthetic.mp4", *args], cwd=ROOT, env=e)

    def report(self) -> dict:
        return json.loads((self.work / "content_review.json").read_text(encoding="utf-8"))

    def rewrite_calls(self):
        """⑥ 的写稿调用（含分节/标题这类子调用），不含局部纠错。"""
        return [c for c in MockWriter.calls if not c["review"] and not c["patch"]]

    def review_calls(self):
        return [c for c in MockWriter.calls if c["review"]]

    def patch_calls(self):
        return [c for c in MockWriter.calls if c["patch"]]


class BashSyntaxTest(unittest.TestCase):
    def test_run_sh_syntax(self):
        res = _run([bash_bin(), "-n", (ROOT / "run.sh").as_posix()])
        self.assertEqual(res.returncode, 0, res.stderr)


class CompileBreakpointTest(RunShBase):
    """SKIP 含 7：只编译的断点也必须过本版校验闸门。"""

    def _old_pass_report(self, notes: Path, *, report_version="pgl-1",
                         schema_version=1, status="pass") -> dict:
        doc = {
            "schema_version": schema_version,
            "report_version": report_version,
            "status": status,
            "notes": {"path": str(notes),
                      "sha256": hashlib.sha256(notes.read_bytes()).hexdigest(),
                      "lines": 10, "sections": []},
            "fuse": {"path": str(self.work / "fuse.json"), "found": True,
                     "sha256": hashlib.sha256(
                         (self.work / "fuse.json").read_bytes()).hexdigest()},
            "confirmed_errors": [],
            "pending": [], "attempts": [],
            "coverage": {"review": {"status": "ok"}, "blocks": {"failed": 0}},
            "rewrite": {"performed": False},
        }
        (self.work / "content_review.json").write_text(
            json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        return doc

    def test_old_version_pass_report_cannot_bypass(self):
        notes = self.write_notes(BAD_BODY)          # 稿子本身有共识问题
        old = self.work / "build" / "notes.pdf"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_bytes(b"%PDF-1.5 old-previous-build\n")
        self._old_pass_report(notes)                 # 旧版本「通过」报告
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                          env=self.env(CONTENT_REWRITE="0",
                                       CONTENT_REVIEW_ANNOTATE="0"))
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-3000:])
        self.assertIn("不编译新 PDF", out, out[-3000:])
        # 旧 PDF 原样保留
        self.assertEqual(old.read_bytes(), b"%PDF-1.5 old-previous-build\n")
        # 报告被本版重写（可下载、可复核）
        rep = self.report()
        # 断言的是「报告被本版重写」，所以跟着本版常量走，不写死版本号
        self.assertEqual(rep["report_version"], CR.REPORT_VERSION)
        self.assertEqual(rep["status"], "errors")
        self.assertTrue(rep["confirmed_errors"])
        self.assertTrue((self.work / "content_review.md").is_file())

    def test_shared_args_carry_workflow_runs_aggregate(self):
        """env 覆盖必须真的进 argv：否则查指纹与真评审看到的配置不一致。"""
        self.write_notes(GOOD_BODY)
        MockWriter.review_mode = "clean"
        try:
            res = self.run_sh("--TEXapi", env=self.env(
                CONTENT_REWRITE="0", CONTENT_REVIEW_AGGREGATE="min",
                CONTENT_REVIEW_WORKFLOW="repeat-and-aggregate",
                CONTENT_REVIEW_RUNS="3", CONTENT_REVIEW_BLOCK_LINES="40"))
            out = res.stdout + res.stderr
            self.assertEqual(res.returncode, 0, out[-3000:])
            cfg = self.report()["review"]["config"]
            self.assertEqual(cfg["aggregate"], "min")
            self.assertEqual(cfg["workflow"], "repeat-and-aggregate")
            self.assertEqual(cfg["runs"], 3)
            self.assertEqual(cfg["block_lines"], 40)
        finally:
            MockWriter.review_mode = "auto"

    def test_current_pass_report_is_reused_without_calling_endpoint(self):
        notes = self.write_notes(GOOD_BODY)
        MockWriter.review_mode = "clean"
        try:
            first = self.run_sh("--TEXapi", env=self.env(CONTENT_REWRITE="0"))
            self.assertEqual(first.returncode, 0, (first.stdout + first.stderr)[-3000:])
            self.assertEqual(self.report()["status"], "pass")
            MockWriter.calls = []
            # 只编译的断点：报告与配置都对得上 → 直接复用，不再调端点
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                              env=self.env(CONTENT_REWRITE="0"))
            out = res.stdout + res.stderr
            self.assertEqual(res.returncode, 0, out[-3000:])
            self.assertIn("reused", out, out[-3000:])
            self.assertEqual(self.review_calls(), [])
        finally:
            MockWriter.review_mode = "auto"

    def test_review_config_change_invalidates_cache(self):
        self.write_notes(GOOD_BODY)
        MockWriter.review_mode = "clean"
        try:
            self.run_sh("--TEXapi", env=self.env(CONTENT_REWRITE="0"))
            before = self.report()
            MockWriter.calls = []
            # 换聚合方式：配置指纹变了，旧报告不能复用（必须重跑校验）
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                              env=self.env(CONTENT_REWRITE="0",
                                           CONTENT_REVIEW_AGGREGATE="min"))
            out = res.stdout + res.stderr
            self.assertNotIn("reused", out, out[-3000:])
            self.assertTrue(self.review_calls())
            self.assertNotEqual(self.report()["review"]["config"]["id"],
                                before["review"]["config"]["id"])
        finally:
            MockWriter.review_mode = "auto"


class LocalPatchLoopTest(RunShBase):
    """全文评审 → 局部补丁 → 只复查改动区域 → 通过才提交。"""

    def test_desktop_patch_checks_changed_regions(self):
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7", env=self.env(L2T_AUTO_PDF="1"))
        report = self.report()
        self.assertTrue(report["patch"]["committed"], (res.stdout+res.stderr)[-1000:])
        self.assertEqual(report["coverage"]["scope"]["kind"], "changed_regions")
        self.assertTrue(report["coverage"]["scope"]["regions"])
        self.assertTrue(report["patch"]["acceptance"][0]["acceptance"]["accepted"])

    def test_error_triggers_local_patch_then_compiles(self):
        before = self.write_notes(BAD_BODY).read_bytes()
        # 预置 notes.tex：连同 ⑦ 一起跳过，用现成讲义跑评审→补丁→复查
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7")
        out = res.stdout + res.stderr
        self.assertIn("按报告做局部纠错", out, out[-4000:])
        self.assertIn("patched", out, out[-4000:])
        self.assertEqual(res.returncode, 0, out[-4000:])
        rep = self.report()
        self.assertEqual(rep["status"], "pass")
        self.assertEqual(rep["patch"]["scope"], "local_patch")
        self.assertTrue(rep["patch"]["committed"])
        # 有 fuse.json 的正常流水线不得被自己的前置检查误判成「证据已消失」
        self.assertTrue(rep["fuse"]["found"])
        self.assertTrue(rep["fuse"]["sha256"])
        self.assertEqual(rep["coverage"]["evidence"]["available"], True)
        self.assertEqual(rep["patch"]["re_review"]["status"], "pass")
        self.assertEqual(rep["attempt_count"], 2)
        self.assertTrue(rep["patch"]["applied"])
        # ① 不再整篇重写：没有任何「带着已确认错误重写全文」的写稿调用
        self.assertEqual([c for c in self.rewrite_calls() if c["has_feedback"]], [])
        # 局部纠错确实走了补丁协议（而不是写稿协议）
        self.assertTrue(self.patch_calls())
        # ② 范围之外的字节一个都没变
        after = (self.work / "notes.tex").read_bytes()
        self.assertIn("(a-b)(a+b)".encode("utf-8"), after)
        head = before.split(b"\n")
        tail = after.split(b"\n")
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(head, tail)) if a != b]
        self.assertEqual(len(head), len(tail))
        # 只该有公式那一行不同（段落/节标题/导言区全部原样）
        self.assertEqual(len(diff), 1, diff)
        self.assertIn(b"a^2-b^2", diff[0][1])
        # ③ 验收后复查候选全文
        scope = rep["coverage"]["scope"]
        self.assertEqual(scope["kind"], "full_document")
        self.assertTrue(rep["patch"]["acceptance"][0]["acceptance"]["accepted"])
        if self.cache:
            pdfs = list((self.work / "build").glob("????-??-??.pdf"))
            self.assertEqual(len(pdfs), 1)
            self.assertTrue(pdfs[0].read_bytes().startswith(b"%PDF-"))
        # ④ 暂存文件已清理
        self.assertFalse((self.work / "notes.patch.tex").exists())
        self.assertFalse((self.work / "notes.patch.json").exists())

    def test_re_review_includes_neighbouring_text(self):
        """复查提示里必须出现**未改动的邻近正文**（否则等于只看了改动行）。"""
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7")
        self.assertEqual(res.returncode, 0, (res.stdout + res.stderr)[-4000:])
        kinds = [(c["patch"], c["review"]) for c in MockWriter.calls]
        self.assertIn((True, False), kinds)
        first_patch = kinds.index((True, False))
        after = [c for c in MockWriter.calls[first_patch:] if c["review"]]
        self.assertTrue(after, "补丁之后没再做复查")
        joined = "\n".join(c["user"] for c in after)
        # 改动行之外的真实正文（L75 那句前提）必须在复查范围里
        self.assertIn("由平方差公式可得", joined)
        # 定向验收后还需全文复查，确保修订不与小结冲突
        self.assertIn("平方差公式把两个平方的差", joined)

    def test_persistent_error_blocks_compile_and_keeps_old_pdf(self):
        MockWriter.mode = "always_bad"
        try:
            self.write_notes(BAD_BODY)
            old = self.work / "build" / "notes.pdf"
            old.parent.mkdir(parents=True, exist_ok=True)
            old.write_bytes(b"%PDF-1.5 old\n")
            before = (self.work / "notes.tex").read_bytes()
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                              env=self.env(CONTENT_REVIEW_ANNOTATE="0"))
        finally:
            MockWriter.mode = "fix"
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-4000:])
        self.assertIn("patch_refused", out, out[-4000:])
        self.assertIn("不编译新 PDF", out)
        self.assertEqual(old.read_bytes(), b"%PDF-1.5 old\n")
        # 补丁被拒：正式 TeX 一字节不动，暂存文件不残留
        self.assertEqual((self.work / "notes.tex").read_bytes(), before)
        self.assertFalse((self.work / "notes.patch.tex").exists())
        rep = self.report()
        self.assertEqual(rep["status"], "errors")
        self.assertFalse(rep["patch"]["committed"])
        self.assertTrue(rep["confirmed_errors"][0]["evidence"]["src"])
        self.assertTrue((self.work / "content_review.md").is_file())

    def test_persistent_error_pauses_until_manual_annotation(self):
        """默认暂停；仅明确选择后才标红并编译。"""
        MockWriter.mode = "always_bad"
        try:
            self.write_notes(BAD_BODY)
            before = (self.work / "notes.tex").read_bytes()
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7")
        finally:
            MockWriter.mode = "fix"
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0)
        self.assertFalse((self.work / "notes.annotated.tex").exists())
        self.assertEqual(len(self.report()["repair_rounds"]), 3)
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7,9", env=self.env(L2T_IGNORE_REVIEW="1"))
        out = res.stdout + res.stderr
        self.assertEqual(res.returncode, 0, out[-4000:])
        self.assertIn("内容校验状态：annotated", out, out[-4000:])
        # 正式 TeX 保持 100% 干净未改动
        self.assertEqual((self.work / "notes.tex").read_bytes(), before)
        # 临时红标副本与侧车元数据均已生成
        ann_tex = self.work / "notes.annotated.tex"
        ann_meta = self.work / ".review_annotated.json"
        self.assertTrue(ann_tex.is_file())
        self.assertTrue(ann_meta.is_file())
        self.assertIn(r"\lreviewblock{1}", ann_tex.read_text(encoding="utf-8"))
        meta = json.loads(ann_meta.read_text(encoding="utf-8"))
        self.assertEqual(meta["count"], 1)
        if self.cache:
            pdfs = list((self.work / "build").glob("*.pdf"))
            self.assertTrue(pdfs, "未生成带标红的 PDF")


class PostPatchUnavailableTest(RunShBase):
    """补丁打上后复查没跑成：**默认不覆盖旧 PDF**，正式 TeX 保持打补丁前那一版。"""

    def test_unavailable_after_patch_keeps_old_pdf_and_tex(self):
        self.write_notes(BAD_BODY)
        old_pdf = self.work / "build" / "notes.pdf"
        old_pdf.parent.mkdir(parents=True, exist_ok=True)
        old_pdf.write_bytes(b"%PDF-1.5 old\n")
        before = (self.work / "notes.tex").read_bytes()
        # 首轮全文评审正常（能形成共识），补丁产出后的复查一律 503
        MockWriter.down_after_rewrite = True
        try:
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                              env=self.env(CONTENT_REVIEW_TIMEOUT="5"))
        finally:
            MockWriter.down_after_rewrite = False
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-4000:])
        self.assertIn("unverified_after_patch", out, out[-4000:])
        self.assertIn("不覆盖旧 PDF", out)
        self.assertEqual(old_pdf.read_bytes(), b"%PDF-1.5 old\n")
        # 复查没过 → 补丁从未提交，磁盘上的 TeX 与打补丁前逐字节相同
        self.assertEqual((self.work / "notes.tex").read_bytes(), before)
        self.assertFalse((self.work / "notes.patch.tex").exists())

    def test_content_review_0_blocks_compiling_after_unavailable_patch(self):
        self.write_notes(BAD_BODY)
        MockWriter.down_after_rewrite = True
        try:
            res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                              env=self.env(CONTENT_REVIEW="0",
                                           CONTENT_REVIEW_TIMEOUT="5"))
        finally:
            MockWriter.down_after_rewrite = False
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-4000:])
        self.assertIn("unverified_after_patch", out, out[-4000:])
        self.assertIn("内容校验暂停", out)


class DegradeTest(RunShBase):
    def test_content_review_0_blocks_known_errors(self):
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", env=self.env(CONTENT_REVIEW="0",
                                                   CONTENT_REWRITE="0"))
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-3000:])
        self.assertIn("内容校验暂停", out)
        self.assertEqual(self.report()["status"], "errors")

    def test_content_rewrite_0_reports_only(self):
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", env=self.env(CONTENT_REWRITE="0",
                                                   CONTENT_REVIEW_ANNOTATE="0"))
        out = res.stdout + res.stderr
        self.assertIn("errors_no_rewrite", out, out[-3000:])
        self.assertNotEqual(res.returncode, 0, out[-3000:])
        self.assertFalse((self.report().get("patch") or {}).get("performed"))
        self.assertEqual(self.patch_calls(), [])

    def test_offline_no_model_is_unverified_and_does_not_block(self):
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", env=self.env(CONTENT_REVIEW_NO_MODEL="1"))
        out = res.stdout + res.stderr
        self.assertEqual(res.returncode, 0, out[-3000:])
        self.assertIn("unverified", out, out[-3000:])
        rep = self.report()
        self.assertEqual(rep["status"], "not_reviewed")
        self.assertEqual(rep["confirmed_errors"], [])
        # 没评审就不能自动改稿
        self.assertFalse((rep.get("patch") or {}).get("performed"))

    def test_skip_9_turns_review_off(self):
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,9",
                          env=self.env(CONTENT_REWRITE="0"))
        out = res.stdout + res.stderr
        self.assertEqual(res.returncode, 0, out[-3000:])
        self.assertFalse((self.work / "content_review.json").is_file())


class EndpointDownTest(RunShBase):
    def test_unreachable_endpoint_marks_unavailable_and_stops(self):
        # SKIP 含 7：不跑写稿（写稿端点同样会被指到死地址），只测评审端点的降级
        self.write_notes(BAD_BODY)
        res = self.run_sh("--TEXapi", skip="1,2,3,4,5,7",
                          env=self.env(TIER2_API="http://127.0.0.1:9/v1",
                                       CONTENT_REVIEW_TIMEOUT="5"))
        out = res.stdout + res.stderr
        self.assertNotEqual(res.returncode, 0, out[-4000:])
        self.assertIn("unavailable", out, out[-4000:])
        rep = self.report()
        self.assertEqual(rep["status"], "unavailable")
        self.assertEqual(rep["confirmed_errors"], [])
        self.assertFalse((rep.get("patch") or {}).get("performed"))
        # 端点不可用 ≠ 检查通过：报告不能被下次续跑当成「已检查」
        self.assertNotEqual(rep["status"], "pass")


if __name__ == "__main__":
    unittest.main()

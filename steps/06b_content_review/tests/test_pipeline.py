"""content_review.py + 假 OpenAI 兼容端点的端到端测试（不联网、不碰 data/）。

覆盖：四种工作流、五种聚合、坏 JSON、端点未配/临时故障、伪造行号与引文、
重复投票、分歧与共识、缓存复用与自动重写闸门。
"""
from __future__ import annotations

import hashlib
import json
import re
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
if str(STEP) not in sys.path:
    sys.path.insert(0, str(STEP))

import content_review as CR  # noqa: E402
import proofgrader_lite as PGL  # noqa: E402

os.environ.setdefault("LECTURE_USAGE_SKIP_SQLITE", "1")


class DraftTest(unittest.TestCase):
    def test_only_verified_draft_replaces_original(self):
        from unittest.mock import patch
        for case in ("pass", "errors", "partial", "edited"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as root:
                notes, out = Path(root)/"notes.tex", Path(root)/"review.json"
                notes.write_bytes(b"old")
                initial = dict(notes=dict(sha256=CR._sha256(notes)), status="errors",
                               review_status="ok", pending=[], confirmed_errors=[dict(tex_line=1, reason="bad")])
                out.write_text(json.dumps(initial), encoding="utf8")

                def rounds(args, **kw):
                    draft = kw["notes_path"]
                    self.assertTrue(kw["private_draft"])
                    self.assertNotEqual(draft, notes)
                    draft.write_bytes(b"verified")
                    if case == "edited":
                        notes.write_bytes(b"manual")
                    report = dict(initial, status="pass", confirmed_errors=[],
                                  notes=dict(sha256=CR._sha256(draft)),
                                  coverage=dict(review=dict(status="partial" if case == "partial" else "ok")))
                    kw["out_path"].write_text(json.dumps(report), encoding="utf8")
                    return int(case == "errors")

                write = CR._write_report
                with patch.dict(os.environ, L2T_GATEWAY_URL="example"), patch.object(
                        CR, "_repair_rounds", rounds), patch.object(
                        CR, "_write_report", lambda doc, p: write(doc, p, markdown=False)):
                    rc = CR._auto_repair(None, notes_path=notes, out_path=out,
                                         notes_sha=CR._sha256(notes), fuse_found=False)
                self.assertEqual(rc == 0, case == "pass")
                self.assertEqual(notes.read_bytes(), {"pass": b"verified", "edited": b"manual"}.get(case, b"old"))
                self.assertEqual(bool(CR._load_report(out)["confirmed_errors"]), case != "pass")
                self.assertFalse(list(Path(root).glob(".review-*")))


class SplitFocusTest(unittest.TestCase):
    def test_recovered_and_incomplete_children(self):
        left = dict(enabled=True, status="ok", candidates=2, promoted=1, refused=1)
        right = dict(enabled=True, status="ok", candidates=1, promoted=0, refused=1)
        cfg = dict(mode="model", runs=2, workflow="decompose-then-judge")
        for failed in (False, True):
            focus = CR._merge_split_focus([left, dict(right, status="failed", failure_kind="format")
                                           if failed else right])
            self.assertEqual(focus["candidates"], 3)
            block = dict(status="ok", n_valid=2, focus=focus)
            status, _ = CR._review_status(cfg, [block], [block], 1, [])
            self.assertEqual(status == "ok", not failed)
            self.assertEqual(CR._focus_coverage([block])["failed_blocks"], int(failed))


# 一份「看起来正常、实际有一处变形错误」的讲义
NOTES = r"""\documentclass{ctexart}
\usepackage{amsmath}
\begin{document}
\section{平方差公式}
由平方差公式可得
\begin{equation}
a^2-b^2 = (a+b)^2
\end{equation}
\section{例题}
\begin{align}
x+y &= 1 \\
x-y &= 2
\end{align}
解上述方程组即可。
\end{document}
"""

CLEAN_NOTES = NOTES.replace(r"a^2-b^2 = (a+b)^2", r"a^2-b^2 = (a-b)(a+b)")

FUSE = {
    "sections": [{
        "id": 1, "title": "平方差公式", "t_start": 0, "t_end": 120,
        "blocks": [
            {"kind": "formula", "src": "ocr:B001L001", "t": 42.0,
             "text": r"a^2-b^2 = (a+b)^2"},
            {"kind": "speech", "src": "asr:u0001", "t": 43.0,
             "text": "平方差公式是 a 方减 b 方等于 a 减 b 乘以 a 加 b"},
        ]}],
}

ERROR_FINDING = {
    "line": 6,
    "quote": r"a^2-b^2 = (a+b)^2",
    "category": "formula_error",
    "reason": "右边应为 (a-b)(a+b)，展开后多出 2ab 项",
    "check": "取 a=1,b=2：左边 -3，右边 9，不相等",
    "confidence": "high",
    "evidence": {"src": "ocr:B001L001", "t": 42.0},
}


class MockEndpoint:
    """可编程的假 OpenAI 兼容端点。

    ``mode``：
      * ``good``     —— 每个 judge 都报同一处错误（可形成共识）
      * ``clean``    —— 不给任何 finding
      * ``bad_json`` —— 返回不能解析的文字
      * ``http503``  —— 一直 503
      * ``forge``    —— 编造行号与引文
      * ``stuff``    —— 单条评审里把同一问题重复 5 次（刷票）
      * ``one_only`` —— 只有第一个 judge 报错（制造分歧）
      * ``flaky``    —— 只服务前几次调用，之后一律 503（制造 partial）
      * ``forge_src`` / ``forge_time`` —— 来源或时间编造（应被驳回）
    """

    BAD_FORMULA = r"a^2-b^2 = (a+b)^2"
    # 长讲义夹具里还有一处错公式，用同一套「按真实行号定位」逻辑
    BAD_FORMULA_2 = r"u^2-v^2 = (u+v)^2"

    #: flaky 模式下先服务多少次调用（一块 = 拆解 + 2 次 judge = 3 次）
    FLAKY_BUDGET = 3

    def __init__(self, mode="good"):
        self.mode = mode
        self.calls = []
        self.served = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()

    @property
    def base_url(self):
        return "http://127.0.0.1:%d/v1" % self._server.server_address[1]

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def judge_calls(self):
        with self._lock:
            calls = list(self.calls)
        return [c for c in calls if "拆成" not in c["messages"][0]["content"]
                and "课堂讲义辩护人" not in c["messages"][0]["content"]]

    #: 提示里证据行的格式：``- src 00:42 formula：原文``
    _EV_RE = re.compile(r"^- (\S+) (\d\d:\d\d) \w+：(.*)$")

    @classmethod
    def _locate(cls, user_text):
        """在喂给评审的行文本里找到那处错误公式的真实行号。"""
        for raw in user_text.split("\n"):
            if raw.startswith("L") and "|" in raw:
                head, _, body = raw.partition("|")
                if cls.BAD_FORMULA in body or cls.BAD_FORMULA_2 in body:
                    try:
                        return int(head[1:].strip()), body.strip()
                    except ValueError:
                        return None, None
        return None, None

    @classmethod
    def _evidence(cls, user_text):
        """只抄**提示里真实给出**的证据（src/t/原文），模拟守规矩的模型。"""
        out = []
        for raw in user_text.split("\n"):
            m = cls._EV_RE.match(raw.strip())
            if m:
                clock = m.group(2)                     # mm:ss
                mm, ss = clock.split(":")
                out.append({"src": m.group(1),
                            "t": float(int(mm) * 60 + int(ss)),
                            "clock": clock, "text": m.group(3)})
        return out

    @staticmethod
    def _clue_ids(user_text):
        """从定点复核提示里读出候选编号（``[候选#N]``）。"""
        return [int(m) for m in re.findall(r"\[候选#(\d+)\]", user_text)]

    def _focus(self, user_text, *, accept=False):
        """定点复核的回答：**逐条**给出 verdict。

        默认全部 reject —— 这样既满足「每个候选都要有明确结论」的新协议，
        又保留这些用例原本的验证意图：线索凑不成严格共识时不得自动改稿。
        ``accept=True`` 只有专门的 focus 用例才用。
        """
        ids = self._clue_ids(user_text) or [1]
        if accept:
            line, quote = self._locate(user_text)
            out = []
            for cid in ids:
                if line is None:
                    out.append({"id": cid, "verdict": "reject",
                                "why": "本块没有可定位的错误"})
                else:
                    out.append({
                        "id": cid, "verdict": "uphold", "line": line,
                        "quote": quote, "category": "formula_error",
                        "reason": "平方差被写成完全平方，等式不成立",
                        "check": "取 a=1,b=1：左边 0，右边 4"})
            return {"judgements": out, "summary": "复核确认一处变形错误"}
        return {"judgements": [{"id": cid, "verdict": "reject",
                                "why": "线索不足以判定为数学错误"}
                               for cid in ids],
                "summary": "复核未确认"}

    def _verdict(self, user_text):
        line, quote = self._locate(user_text)
        ev = self._evidence(user_text)
        if line is None or self.mode == "clean":
            return {"score": 7, "findings": [], "summary": "未见问题"}
        cited = {}
        if ev:
            cited = {"src": ev[0]["src"], "t": ev[0]["t"],
                     "excerpt": ev[0]["text"]}
        found = dict(ERROR_FINDING, line=line, quote=quote, evidence=cited)
        if self.mode == "forge":
            return {"score": 2,
                    "findings": [dict(found, line=9999,
                                      quote="这一行原文里根本不存在的内容")],
                    "summary": "编造"}
        if self.mode == "forge_src":
            # 编造一个本块根本没有的来源：该条目不算证据
            return {"score": 2,
                    "findings": [dict(found, evidence={
                        "src": "ocr:B999L999", "t": 42.0,
                        "excerpt": "板书上根本没写过的话"})],
                    "summary": "编造来源"}
        if self.mode == "forge_time":
            # 来源对得上，但时间对不上：同样是编造依据
            return {"score": 2,
                    "findings": [dict(found, evidence={
                        "src": (ev[0]["src"] if ev else ""),
                        "t": 999.0, "clock": "00:42"})],
                    "summary": "时间编造"}
        if self.mode == "stuff":
            return {"score": 3, "findings": [dict(found) for _ in range(5)],
                    "summary": "重复报同一处"}
        if self.mode == "one_only":
            if len(self.judge_calls()) <= 1:
                return {"score": 2, "findings": [dict(found)],
                        "summary": "只有一条评审报错"}
            return {"score": 6, "findings": [], "summary": "没问题"}
        return {"score": 2, "findings": [dict(found)], "summary": "一处变形错误"}

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):                       # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                with outer._lock:
                    outer.calls.append(body)
                    outer.served += 1
                    served = outer.served
                if outer.mode == "http503":
                    self._send(503, b'{"error": "model loading"}')
                    return
                if outer.mode == "flaky" and served > outer.FLAKY_BUDGET:
                    self._send(503, b'{"error": "upstream overloaded"}')
                    return
                system = body["messages"][0]["content"]
                user_text = body["messages"][-1]["content"]
                if "课堂讲义辩护人" in system:
                    content = json.dumps({"decision": "error", "proof": "L6 代入 a=b=1，原式左边为零，右边为四"})
                elif "独立验收员" in system:
                    content = json.dumps({"decision": "fixed", "proof": "L6 已改为平方差，代入 a=b=1 两边均为零"})
                elif "定点复核" in system:
                    # 定点复核：必须逐条回答（新协议不允许空列表代表全部否定）
                    content = json.dumps(
                        outer._focus(user_text,
                                     accept=(outer.mode == "focus_accept")),
                        ensure_ascii=False)
                elif "拆成" in system:
                    content = json.dumps(
                        {"steps": [{"line": 6, "claim": "断言平方差展开式",
                                    "gap": False, "uncertain": False, "note": ""}],
                         "summary": "推导平方差"},
                        ensure_ascii=False)
                elif "质疑者" in system:
                    content = json.dumps(
                        {"judgements": [{"index": 1, "verdict": "uphold",
                                         "why": "反例可复核"}],
                         "missed": [], "summary": "维持原判"}, ensure_ascii=False)
                elif outer.mode == "bad_json":
                    content = "这份讲义看起来还行，我不打算输出 JSON。"
                else:
                    content = json.dumps(
                        outer._verdict(body["messages"][-1]["content"]),
                        ensure_ascii=False)
                raw = json.dumps({
                    "choices": [{"message": {"content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                }, ensure_ascii=False).encode("utf-8")
                self._send(200, raw)

            def _send(self, code, payload):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        return Handler


class Workdir:
    """临时工作目录：notes.tex + 可选 fuse.json。"""

    def __init__(self, notes=NOTES, fuse=FUSE):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name)
        (self.path / "notes.tex").write_text(notes, encoding="utf-8")
        if fuse is not None:
            (self.path / "fuse.json").write_text(
                json.dumps(fuse, ensure_ascii=False), encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._tmp.cleanup()

    @property
    def report_path(self):
        return self.path / "content_review.json"

    @property
    def report(self):
        return json.loads(self.report_path.read_text(encoding="utf-8"))

    def notes_sha(self):
        return hashlib.sha256((self.path / "notes.tex").read_bytes()).hexdigest()

    def fuse_sha(self):
        p = self.path / "fuse.json"
        return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ""


def run_cli(*args, endpoint=None, model="mock-review", retries=0):
    argv = [str(a) for a in args]
    if endpoint is not None:
        argv += ["--api", endpoint.base_url, "--model", model,
                 "--review-retries", str(retries)]
    return CR.main(argv + ["--quiet"])


class CliBasicsTest(unittest.TestCase):
    def test_missing_notes_exits_2(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(run_cli(td), 2)

    def test_offline_skip_model_is_not_reviewed_and_writes_report(self):
        with Workdir() as wd:
            rc = run_cli(wd.path, "--skip-model")
            self.assertEqual(rc, 0)
            rep = wd.report
            self.assertEqual(rep["status"], "not_reviewed")
            self.assertEqual(rep["coverage"]["review"]["status"], "not_reviewed")
            self.assertEqual(rep["confirmed_errors"], [])
            self.assertTrue((wd.path / "content_review.md").is_file())
            self.assertFalse(rep["rewrite_allowed"])

    def test_unconfigured_endpoint_is_unavailable_but_writes_report(self):
        from unittest import mock
        with Workdir() as wd:
            env_key = os.environ.pop("DEEPSEEK_API_KEY", None)
            try:
                with mock.patch.object(
                    CR.PGL, "resolve_endpoint",
                    side_effect=CR.PGL.Unavailable("没有可用的审阅端点"),
                ):
                    rc = run_cli(wd.path, "--api", "shared")
            finally:
                if env_key is not None:
                    os.environ["DEEPSEEK_API_KEY"] = env_key
            self.assertEqual(rc, 0)
            rep = wd.report
            self.assertEqual(rep["status"], "unavailable")
            self.assertEqual(rep["coverage"]["review"]["status"], "unavailable")
            self.assertFalse(rep["rewrite_allowed"])
            # 报告仍然可读、可下载，状态如实标注未覆盖
            self.assertTrue((wd.path / "content_review.json").is_file())

    def test_describe_mode(self):
        self.assertEqual(CR.main(["--describe"]), 0)


class WorkflowEndToEndTest(unittest.TestCase):
    def test_default_workflow_finds_consensus_and_blocks(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 1)          # 有共识问题 → 阻断
                rep = wd.report
                self.assertEqual(rep["status"], "errors")
                self.assertEqual(rep["coverage"]["review"]["workflow"],
                                 "decompose-then-judge")
                self.assertEqual(rep["coverage"]["review"]["runs"], 2)
                self.assertEqual(len(rep["confirmed_errors"]), 1)
                err = rep["confirmed_errors"][0]
                self.assertEqual(err["tex_line"], 7)   # 夹具里那行公式的真实行号
                self.assertEqual(err["section"], "平方差公式")
                self.assertTrue(err["confirmed"])
                self.assertEqual(err["category"], "formula_error")
                self.assertTrue(err["reason"])
                self.assertTrue(err["evidence"]["src"].startswith("ocr:"))
                # 每个分块：拆解 1 次 + 2 个互不可见的 judge
                blocks = rep["coverage"]["blocks"]["total"]
                self.assertGreaterEqual(blocks, 1)
                self.assertEqual(len(ep.judge_calls()), 2 * blocks)
        finally:
            ep.close()

    def test_unblocked_returns_3(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                self.assertEqual(run_cli(wd.path, "--unblocked", endpoint=ep), 3)
                self.assertEqual(wd.report["status"], "errors")
        finally:
            ep.close()

    def test_single_workflow_cannot_confirm(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, "--workflow", "single", endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["status"], "partial")
                self.assertEqual(rep["confirmed_errors"], [])
                self.assertTrue(rep["pending"])
                # 单条评审线：没有任何独立票，只能是待复核
                self.assertTrue(all(p["independent_votes"] == 0
                                    for p in rep["pending"]))
                blocks = rep["coverage"]["blocks"]["total"]
                self.assertEqual(len(ep.judge_calls()), blocks)
        finally:
            ep.close()

    def test_repeat_and_aggregate_three_runs(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, "--workflow", "repeat-and-aggregate",
                             "--runs", "3", "--aggregate", "consistency",
                             endpoint=ep)
                self.assertEqual(rc, 1)
                rep = wd.report
                self.assertEqual(rep["coverage"]["review"]["runs"], 3)
                self.assertEqual(rep["coverage"]["review"]["aggregate"],
                                 "consistency")
                blocks = rep["coverage"]["blocks"]["total"]
                self.assertEqual(len(ep.judge_calls()), 3 * blocks)
                self.assertEqual(len(rep["confirmed_errors"]), 1)
        finally:
            ep.close()

    def test_reflect_and_revise_reports_but_does_not_confirm(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, "--workflow", "reflect-and-revise",
                             endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["status"], "partial")
                self.assertEqual(rep["confirmed_errors"], [])
                self.assertTrue(rep["pending"])
                self.assertFalse(rep["coverage"]["review"]["blind_judges"])
                # 每个分块：初审 + 质疑 + 终审
                blocks = rep["coverage"]["blocks"]["total"]
                self.assertEqual(len(ep.calls), 3 * blocks)
        finally:
            ep.close()


class AggregatorTest(unittest.TestCase):
    def test_all_five_aggregators_run_end_to_end(self):
        for agg in ("mean", "middle", "min", "max", "consistency"):
            ep = MockEndpoint("good")
            try:
                with Workdir() as wd:
                    run_cli(wd.path, "--workflow", "repeat-and-aggregate",
                            "--runs", "3", "--aggregate", agg, endpoint=ep)
                    rep = wd.report
                    self.assertEqual(rep["coverage"]["review"]["aggregate"], agg)
                    block = rep["coverage"]["blocks"]["by_section"][0]
                    self.assertEqual(block["score"], 2)
            finally:
                ep.close()


class FailureModesTest(unittest.TestCase):
    def test_bad_json_never_becomes_pass(self):
        ep = MockEndpoint("bad_json")
        try:
            with Workdir() as wd:
                # 响应解析不了 = 评审没完成：按既有宽松约定不阻断编译，
                # 但状态绝不能是 pass，否则下次续跑会当成「已检查」。
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertNotEqual(rep["status"], "pass")
                # 解析失败 ≠ 端点不可用：必须显式报 failed，走阻断分支
                self.assertEqual(rep["status"], "failed")
                self.assertEqual(rep["coverage"]["review"]["status"], "failed")
                self.assertEqual(rep["confirmed_errors"], [])
                self.assertTrue(rep["coverage"]["failures"])
                self.assertEqual(rep["coverage"]["failures"][0]["kind"], "format")
                self.assertFalse(rep["rewrite_allowed"])
        finally:
            ep.close()

    def test_forged_source_cannot_stuff_votes(self):
        """两个 judge 都编同一个假来源：仍不能形成共识。"""
        ep = MockEndpoint("forge_src")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["status"], "pass")
                self.assertEqual(rep["confirmed_errors"], [])
                self.assertFalse(rep["rewrite_allowed"])
                invalid = [p for p in rep["pending"] if p.get("invalid")]
                self.assertEqual(len(invalid), 2)
                self.assertTrue(all("证据" in p["why_pending"] or "来源" in p["why_pending"]
                                    for p in invalid), invalid)
        finally:
            ep.close()

    def test_forged_timestamp_cannot_stuff_votes(self):
        """约束 5：src 唯一定位但模型自报时间不符时，回填真实时间并记录异常标记，不再误杀真错。"""
        ep = MockEndpoint("forge_time")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 1)
                rep = wd.report
                self.assertEqual(rep["status"], "errors")
                self.assertEqual(len(rep["confirmed_errors"]), 1)
                ev = rep["confirmed_errors"][0]["evidence"]
                self.assertEqual(ev["t"], 42.0)
                self.assertTrue(ev.get("time_corrected"))
                self.assertIn("不符", ev.get("time_anomaly") or "")
        finally:
            ep.close()

    def test_http_503_is_unavailable(self):
        ep = MockEndpoint("http503")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 0)          # 端点故障不阻断编译
                rep = wd.report
                self.assertEqual(rep["status"], "unavailable")
                self.assertFalse(rep["rewrite_allowed"])
                kinds = {f["kind"] for f in rep["coverage"]["failures"]}
                self.assertEqual(kinds, {"unavailable"})
        finally:
            ep.close()

    def test_program_error_exits_4(self):
        """程序故障（不是端点问题）要和「端点不可用」分开：退出码 4。"""
        with Workdir() as wd:
            orig = CR.scan_notes
            CR.scan_notes = lambda p: (_ for _ in ()).throw(RuntimeError("boom"))
            try:
                rc = CR.main([str(wd.path), "--skip-model", "--quiet"])
            finally:
                CR.scan_notes = orig
            self.assertEqual(rc, 4)

    def test_forged_line_and_quote_are_rejected(self):
        ep = MockEndpoint("forge")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["status"], "pass")
                self.assertEqual(rep["confirmed_errors"], [])
                invalid = [p for p in rep["pending"] if p.get("invalid")]
                # 只有含那行公式的块会被要求报告，两个 judge 各编造一次
                self.assertEqual(len(invalid), 2)
                self.assertTrue(all("核验" in p["why_pending"] for p in invalid))
        finally:
            ep.close()

    def test_repeated_votes_from_one_lane_cannot_stuff(self):
        ep = MockEndpoint("stuff")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                # 两条独立评审各重复 5 次同一问题 → 依旧只是一票/线，能成共识；
                # 但若只有一条线，重复多少次都不够。
                rep = wd.report
                self.assertEqual(rc, 1)
                err = rep["confirmed_errors"][0]
                self.assertEqual(err["independent_votes"], 2)
                self.assertEqual(len(rep["confirmed_errors"]), 1)
        finally:
            ep.close()

    def test_single_lane_stuffing_never_confirms(self):
        ep = MockEndpoint("stuff")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, "--workflow", "single", endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["confirmed_errors"], [])
                item = rep["pending"][0]
                self.assertEqual(item["independent_votes"], 0)
                self.assertEqual(item["votes"], 1)
                self.assertGreater(item["duplicates_ignored"], 1)
        finally:
            ep.close()

    def test_disagreement_leaves_pending(self):
        ep = MockEndpoint("one_only")
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["status"], "pass")
                self.assertEqual(rep["confirmed_errors"], [])
                self.assertEqual(len(rep["pending"]), 1)
                self.assertEqual(rep["pending"][0]["independent_votes"], 1)
        finally:
            ep.close()


class ReportShapeTest(unittest.TestCase):
    def test_report_keeps_legacy_keys_and_sections(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                rep = wd.report
                for key in ("schema_version", "status", "confirmed_errors",
                            "pending", "notes", "fuse", "attempts", "coverage",
                            "rewrite", "attempt_count", "next_action"):
                    self.assertIn(key, rep, key)
                self.assertEqual(rep["notes"]["sha256"], wd.notes_sha())
                titles = [s["title"] for s in rep["notes"]["sections"]]
                self.assertEqual(titles, ["平方差公式", "例题"])
                self.assertEqual(rep["notes"]["sections"][0]["line"], 4)
                self.assertEqual(rep["attempt_count"], 1)
                self.assertEqual(len(rep["attempts"]), 1)
                self.assertEqual(rep["attempts"][0]["attempt"], 1)
                self.assertIn("chunking", rep["coverage"]["blocks"])
                self.assertTrue(rep["coverage"]["not_covered"])
        finally:
            ep.close()

    def test_writer_feedback_fields_present(self):
        """写稿端 load_feedback 只认 confirmed_errors/confirmed/tex_line 等字段。"""
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                err = wd.report["confirmed_errors"][0]
                for key in ("tex_line", "section", "quote", "reason",
                            "counterexample", "evidence", "confirmed"):
                    self.assertIn(key, err, key)
                self.assertIs(err["confirmed"], True)
                sys.path.insert(0, str(STEP.parent / "06_json_to_tex"))
                import json_to_tex as JT
                fb = JT.load_feedback(wd.report_path)
                self.assertEqual(fb["n"], 1)
                self.assertEqual(fb["notes_sha256"], wd.notes_sha())
                # titles 是 notes.sections（[{title,line}]），写稿端按行号定位
                self.assertEqual([t["title"] for t in fb["titles"]],
                                 ["平方差公式", "例题"])
                self.assertTrue(fb["summary"])
                self.assertIn("已确认错误", fb["summary"])
                self.assertIn("第 7 行", fb["summary"])

                # apply_feedback 要真的把提示塞进对应节（按标题命中）
                segs = [{"lines": [], "_section": {"title": "平方差公式"}},
                        {"lines": [], "_section": {"title": "例题"}}]
                fed, hit, used_global = JT.apply_feedback(segs, fb, [err["tex_line"]])
                self.assertEqual(fed, 1)
                self.assertEqual(hit, {"平方差公式"})
                self.assertFalse(used_global)
                self.assertIn("已确认错误", segs[0]["_feedback"])
                self.assertNotIn("_feedback", segs[1])

                # 行号对不上任何一节 → 全局兜底，反馈不丢
                segs = [{"lines": [], "_section": {"title": "别的节"}}]
                fed, hit, used_global = JT.apply_feedback(segs, fb, [99999])
                self.assertEqual((fed, used_global), (1, True))
                self.assertIn("已确认错误", segs[0]["_feedback"])
        finally:
            ep.close()

    def test_fuse_evidence_is_matched(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                cov = wd.report["coverage"]["evidence"]
                self.assertTrue(cov["available"])
                self.assertGreaterEqual(cov["matched_blocks"], 1)
        finally:
            ep.close()

    def test_markdown_report_written(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                md = (wd.path / "content_review.md").read_text(encoding="utf-8")
                for needle in ("共识通过的可重写问题", "notes.tex:7", "覆盖与限制"):
                    self.assertIn(needle, md)
        finally:
            ep.close()


class RewriteAttemptTest(unittest.TestCase):
    def test_attempt_two_records_rewrite_history(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)              # 第 1 次：有错
                # 模拟写稿端重写：改掉那处公式
                (wd.path / "notes.tex").write_text(CLEAN_NOTES, encoding="utf-8")
                rc = run_cli(wd.path, "--attempt", "2", endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                self.assertEqual(rep["attempt_count"], 2)
                self.assertEqual([a["attempt"] for a in rep["attempts"]], [1, 2])
                self.assertTrue(rep["rewrite"]["performed"])
                self.assertEqual(rep["rewrite"]["report_before"]["attempt"], 1)
                self.assertEqual(len(rep["attempts"][0]["confirmed_errors"]), 1)
                self.assertEqual(rep["status"], "pass")
        finally:
            ep.close()

    def test_attempt_one_preserves_history(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                run_cli(wd.path, "--attempt", "1", endpoint=ep)
                rep = wd.report
                self.assertEqual(rep["attempt_count"], 2)
                self.assertFalse(rep["rewrite"]["performed"])
        finally:
            ep.close()


class VerdictGateTest(unittest.TestCase):
    def _cfg(self, **over):
        base = dict(skip_model=False, api="shared", model="m",
                    workflow="decompose-then-judge", runs=2, aggregate="mean",
                    max_tokens=1200, temperature=PGL.DEFAULT_TEMPERATURE,
                    block_lines=80, block_chars=6000)
        base.update(over)
        return CR.review_config(**base)

    def test_pass_report_reuses_only_with_same_config_and_notes(self):
        ep = MockEndpoint("clean")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                rep = wd.report
                cfg = rep["review"]["config"]
                ok = CR.verdict(rep, cfg=cfg, notes_sha=wd.notes_sha(),
                                fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertTrue(ok["reusable"], ok["reasons"])
                # 换聚合方式 → 配置变了 → 不能复用
                other = dict(cfg, aggregate="min", id="deadbeef")
                stale = CR.verdict(rep, cfg=other, notes_sha=wd.notes_sha(),
                                   fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertFalse(stale["reusable"])
                # 讲义变了 → 不能复用
                moved = CR.verdict(rep, cfg=cfg, notes_sha="0" * 64,
                                   fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertFalse(moved["reusable"])
        finally:
            ep.close()

    def test_fuse_removal_invalidates_reuse(self):
        """fuse.json 被删掉 → 证据来源没了，旧报告不能当「已检查」。"""
        ep = MockEndpoint("clean")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                rep = wd.report
                cfg = rep["review"]["config"]
                gone = CR.verdict(rep, cfg=cfg, notes_sha=wd.notes_sha(),
                                  fuse_sha="", fuse_found=False)
                self.assertFalse(gone["reusable"], gone["reasons"])
                word = CR.report_status_word(rep, cfg=cfg, notes_sha=wd.notes_sha(),
                                             fuse_sha="", fuse_found=False)
                self.assertEqual(word, "stale")
                self.assertEqual(CR.rewrite_allowed(
                    rep, cfg=cfg, notes_sha=wd.notes_sha(),
                    fuse_sha="", fuse_found=False)["allowed"], False)
        finally:
            ep.close()

    def test_check_rewrite_verifies_current_notes_fuse_and_config(self):
        """``--check-rewrite`` 必须核当前 notes/fuse/配置，不是只看报告里的 status。"""
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                self.assertEqual(wd.report["status"], "errors")

                def check(*extra):
                    # 与 run.sh 的 review_query 一样：同一份端点/模型参数
                    return run_cli(wd.path, "--check-rewrite", *extra, endpoint=ep)

                self.assertEqual(check(), 0)
                # 改一行讲义 → notes 指纹变了 → 不能拿旧报告重写
                notes = wd.path / "notes.tex"
                original = notes.read_text(encoding="utf-8")
                notes.write_text(original + "\n% 手动追加一行\n",
                                 encoding="utf-8")
                self.assertNotEqual(check(), 0)
                notes.write_text(original, encoding="utf-8")
                self.assertEqual(check(), 0)
                # 换配置 → 同样不能重写
                self.assertNotEqual(check("--aggregate", "min"), 0)
                # fuse.json 没了 → 证据来源没了，也不能重写
                fuse = wd.path / "fuse.json"
                kept = fuse.read_text(encoding="utf-8")
                fuse.unlink()
                self.assertNotEqual(check(), 0)
                fuse.write_text(kept, encoding="utf-8")
                self.assertEqual(check(), 0)
        finally:
            ep.close()

    def test_errors_report_never_reused(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                rep = wd.report
                res = CR.verdict(rep, cfg=rep["review"]["config"],
                                 notes_sha=wd.notes_sha(),
                                 fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertFalse(res["reusable"])
                self.assertTrue(any("pass" in r for r in res["reasons"]))
        finally:
            ep.close()

    def test_old_schema_or_version_is_not_reusable(self):
        with Workdir() as wd:
            run_cli(wd.path, "--skip-model")
            rep = wd.report
            cfg = rep["review"]["config"]
            for mutate in ({"report_version": "old-1"},
                           {"schema_version": 1},
                           {"review": {"engine": "legacy/1", "config": cfg}}):
                doc = dict(rep, **mutate)
                res = CR.verdict(doc, cfg=cfg, notes_sha=wd.notes_sha(),
                                 fuse_sha="", fuse_found=False)
                self.assertFalse(res["reusable"], mutate)

    def test_status_word_maps_every_state(self):
        with Workdir() as wd:
            run_cli(wd.path, "--skip-model")
            rep = wd.report
            cfg = rep["review"]["config"]
            word = CR.report_status_word(rep, cfg=cfg, notes_sha=wd.notes_sha(),
                                         fuse_sha=wd.fuse_sha(), fuse_found=True)
            self.assertEqual(word, "not_reviewed")
            self.assertEqual(
                CR.report_status_word({}, cfg=cfg, notes_sha="", fuse_sha="",
                                      fuse_found=False), "missing")
            stale = CR.report_status_word(rep, cfg=cfg, notes_sha="0" * 64,
                                          fuse_sha=wd.fuse_sha(), fuse_found=True)
            self.assertEqual(stale, "stale")

    def test_rewrite_gate_requires_complete_review(self):
        with Workdir() as wd:
            run_cli(wd.path, "--skip-model")
            self.assertFalse(CR.rewrite_allowed(wd.report)["allowed"])

    def test_review_config_fingerprint_tracks_semantics(self):
        a = self._cfg()
        b = self._cfg(runs=3)
        c = self._cfg(workflow="single")
        self.assertNotEqual(a["id"], b["id"])
        self.assertNotEqual(a["id"], c["id"])
        self.assertEqual(a["id"], self._cfg()["id"])


class CliQueryModeTest(unittest.TestCase):
    def test_check_report_and_check_rewrite_exit_codes(self):
        ep = MockEndpoint("clean")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                # 复用查询要带同样的评审配置
                args = [str(wd.path), "--check-report",
                        "--api", ep.base_url, "--model", "mock-review"]
                self.assertEqual(CR.main(args), 0)
                self.assertEqual(CR.main([str(wd.path), "--check-rewrite"]), 1)
                # 配置对不上就不能复用
                mismatch = [str(wd.path), "--check-report", "--aggregate", "min",
                            "--api", ep.base_url, "--model", "mock-review"]
                self.assertEqual(CR.main(mismatch), 1)
        finally:
            ep.close()

    def test_status_word_cli(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                with redirect_stdout(buf):
                    CR.main([str(wd.path), "--status-word", "--api", ep.base_url,
                             "--model", "mock-review"])
                self.assertEqual(buf.getvalue().strip(), "errors")
        finally:
            ep.close()


LONG_NOTES = "\n".join(
    [r"\documentclass{ctexart}", r"\begin{document}",
     r"\section{长节}", "本节的正确式子如下：",
     r"\begin{equation}", r"c^2-d^2 = (c-d)(c+d)", r"\end{equation}",
     "再看一处收尾的写法："] +
    ["第 %d 行正文（占位，不构成数学断言）。" % i for i in range(1, 41)] +
    [r"\begin{equation}", r"u^2-v^2 = (u+v)^2", r"\end{equation}",
     r"\end{document}"])


class ChunkingTest(unittest.TestCase):
    """长讲义会切成多块：后面的块照样评审，行号仍是原文件真实行号。"""

    def test_later_chunks_are_reviewed_with_true_line_numbers(self):
        ep = MockEndpoint("good")
        try:
            with Workdir(notes=LONG_NOTES) as wd:      # 只有第二处公式是错的
                rc = run_cli(wd.path, "--workflow", "single", "--block-lines", "15",
                             endpoint=ep)
                self.assertEqual(rc, 0)
                rep = wd.report
                blocks = rep["coverage"]["blocks"]
                self.assertGreater(blocks["total"], 1)
                self.assertEqual(blocks["failed"], 0)
                pend = [p for p in rep["pending"] if p["category"] == "formula_error"
                        and not p.get("invalid")]
                self.assertEqual(len(pend), 1)
                real_line = LONG_NOTES.split("\n").index(r"u^2-v^2 = (u+v)^2") + 1
                self.assertEqual(pend[0]["tex_line"], real_line)
                self.assertEqual(pend[0]["quote"], r"u^2-v^2 = (u+v)^2")
                # 行号落在该块声明的范围内
                blk = pend[0]["block"]
                self.assertLessEqual(blk["line_start"], real_line)
                self.assertGreaterEqual(blk["line_end"], real_line)
        finally:
            ep.close()

    def test_block_budget_is_respected(self):
        with Workdir(notes=LONG_NOTES) as wd:
            run_cli(wd.path, "--skip-model", "--block-lines", "10")
            blocks = wd.report["coverage"]["blocks"]
            self.assertGreater(blocks["total"], 3)
            for b in blocks["by_section"]:
                span = b["line_end"] - b["line_start"] + 1
                self.assertLessEqual(span, 40, b)   # 行间公式整块保留会有余量


class ReportIntegrityTest(unittest.TestCase):
    def test_report_written_atomically_and_no_tmp_left(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                leftovers = list(wd.path.glob("*.tmp"))
                self.assertEqual(leftovers, [])
        finally:
            ep.close()

    def test_tampered_report_is_not_reused(self):
        ep = MockEndpoint("clean")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                rep = wd.report
                cfg = rep["review"]["config"]
                # 有人手工改成「有错」：不能被当成可复用
                bad = dict(rep, status="errors",
                           confirmed_errors=[{"tex_line": 1, "quote": "x"}])
                res = CR.verdict(bad, cfg=cfg, notes_sha=wd.notes_sha(),
                                 fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertFalse(res["reusable"])
                # 有人手工清空 coverage：同样不复用
                broken = dict(rep, coverage={"review": {"status": "ok"},
                                             "blocks": {"failed": 1}})
                res = CR.verdict(broken, cfg=cfg, notes_sha=wd.notes_sha(),
                                 fuse_sha=rep["fuse"]["sha256"], fuse_found=True)
                self.assertFalse(res["reusable"])
        finally:
            ep.close()

    def test_corrupt_report_file_is_reported_missing_not_crash(self):
        with Workdir() as wd:
            (wd.path / "content_review.json").write_text("{not json", encoding="utf-8")
            rc = CR.main([str(wd.path), "--check-report", "--skip-model"])
            self.assertEqual(rc, 1)
            rc = CR.main([str(wd.path), "--status-word", "--skip-model"])
            self.assertEqual(rc, 0)

    def test_report_survives_fuse_missing(self):
        with Workdir(fuse=None) as wd:
            run_cli(wd.path, "--skip-model")
            rep = wd.report
            self.assertFalse(rep["fuse"]["found"])
            self.assertFalse(rep["coverage"]["evidence"]["available"])
            self.assertTrue(rep["coverage"]["evidence"]["note"])


class ConfigValidationTest(unittest.TestCase):
    def test_bad_workflow_and_aggregate_raise(self):
        block = {"title": "t", "lines": [{"line": 1, "text": "x"}], "evidence": []}

        def complete(messages):
            return '{"score": 7, "findings": [], "summary": ""}'

        with self.assertRaises(ValueError):
            PGL.review(block, complete=complete, workflow="nope")
        with self.assertRaises(ValueError):
            PGL.review(block, complete=complete, aggregate="nope")
        with self.assertRaises(ValueError):
            PGL.review(block, complete=complete, workflow="single",
                       aggregate="middle", runs=0)

    def test_cli_rejects_bad_config_cleanly(self):
        with Workdir() as wd:
            with self.assertRaises(SystemExit) as ctx:
                CR.main([str(wd.path), "--skip-model", "--workflow", "nope"])
            self.assertEqual(ctx.exception.code, 2)   # argparse 拒非法值，不是 4


if __name__ == "__main__":
    unittest.main()


class TemperatureTest(unittest.TestCase):
    """多轮独立评审必须传**非零**采样温度，否则各轮会复用同一决定。"""

    def test_default_and_passed_temperature_are_non_zero(self):
        self.assertGreater(PGL.DEFAULT_TEMPERATURE, 0)
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, endpoint=ep)
                bodies = [c for c in ep.judge_calls()]
            self.assertTrue(bodies)
            for body in bodies:
                self.assertIn("temperature", body)
                self.assertGreater(float(body["temperature"]), 0.0)
                self.assertAlmostEqual(float(body["temperature"]),
                                       PGL.DEFAULT_TEMPERATURE, places=6)
        finally:
            ep.close()

    def test_explicit_temperature_reaches_the_wire(self):
        ep = MockEndpoint("good")
        try:
            with Workdir() as wd:
                run_cli(wd.path, "--review-temperature", "0.9", endpoint=ep)
                bodies = ep.judge_calls()
            self.assertTrue(bodies)
            self.assertTrue(all(float(b["temperature"]) == 0.9 for b in bodies))
        finally:
            ep.close()

    def test_temperature_is_part_of_the_config_fingerprint(self):
        a = CR.review_config(skip_model=False, api="shared", model="m",
                             workflow="single", runs=1, aggregate="mean",
                             max_tokens=1200, temperature=0.6, block_lines=80,
                             block_chars=6000)
        b = CR.review_config(skip_model=False, api="shared", model="m",
                             workflow="single", runs=1, aggregate="mean",
                             max_tokens=1200, temperature=0.2, block_lines=80,
                             block_chars=6000)
        self.assertNotEqual(a["id"], b["id"])


class JsonModeWireTest(unittest.TestCase):
    """``response_format`` 与 ``finish_reason`` 的线上行为（真实端点实测过）。

    2026-12-04 的真实失败里，端点其实**支持** ``response_format``；不带它时模型
    更容易写长、写到一半被预算截断。这里锁住三件事：提示要 JSON 就带上、
    端点不认就自动退回不再发、``finish_reason`` 如实回传给内核。
    """

    def _post(self, payload):
        req = urllib.request.Request(
            self.url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def test_json_prompt_gets_response_format_and_reports_finish_reason(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):                       # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                seen.append(json.loads(self.rfile.read(n).decode("utf-8")))
                raw = json.dumps({
                    "choices": [{"message": {"content": '{"score": 3}'},
                                 "finish_reason": "length"}],
                    "usage": {}}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % srv.server_address[1]

        complete = PGL.openai_complete(
            "http://127.0.0.1:%d/v1" % srv.server_address[1], "m",
            timeout=10, max_tokens=256, retries=0)
        out = complete([{"role": "user", "content": "只输出一个 JSON 对象"}])

        self.assertEqual(out, '{"score": 3}')
        self.assertEqual(seen[0]["response_format"], {"type": "json_object"})
        # 适配器必须把结束原因交出来，否则内核无法区分「答完了」和「被截断」
        self.assertEqual(complete.last_finish_reason, "length")

    def test_endpoint_without_response_format_support_degrades_once(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):                       # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                seen.append(body)
                if "response_format" in body:
                    raw = json.dumps({"error": {
                        "message": "response_format is not supported"}}).encode()
                    self.send_response(400)
                else:
                    raw = json.dumps({
                        "choices": [{"message": {"content": '{"score": 5}'},
                                     "finish_reason": "stop"}]}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        complete = PGL.openai_complete(
            "http://127.0.0.1:%d/v1" % srv.server_address[1], "m",
            timeout=10, max_tokens=256, retries=2)
        out = complete([{"role": "user", "content": "只输出 JSON"}])
        self.assertEqual(out, '{"score": 5}')
        self.assertIn("response_format", seen[0])
        self.assertNotIn("response_format", seen[1])
        # 降级只发生一次：第三次调用干脆不带
        complete([{"role": "user", "content": "只输出 JSON"}])
        self.assertNotIn("response_format", seen[2])
        self.assertEqual(len(seen), 3)

    def test_non_json_prompt_never_sends_response_format(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):                       # noqa: N802
                n = int(self.headers.get("Content-Length") or 0)
                seen.append(json.loads(self.rfile.read(n).decode("utf-8")))
                raw = json.dumps({
                    "choices": [{"message": {"content": "好的"},
                                 "finish_reason": "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)

        complete = PGL.openai_complete(
            "http://127.0.0.1:%d/v1" % srv.server_address[1], "m",
            timeout=10, max_tokens=256, retries=0)
        complete([{"role": "user", "content": "请用中文说明"}])
        self.assertNotIn("response_format", seen[0])


class FakeEndpointIdentityTest(unittest.TestCase):
    def test_endpoint_switch_invalidates_reuse(self):
        cfg_shared = CR.review_config(skip_model=False, api="shared", model="m",
                                      workflow="single", runs=1, aggregate="mean",
                                      max_tokens=1200,
                                      temperature=PGL.DEFAULT_TEMPERATURE,
                                      block_lines=80, block_chars=6000)
        cfg_other = CR.review_config(skip_model=False,
                                     api="http://127.0.0.1:9/v1", model="m",
                                     workflow="single", runs=1, aggregate="mean",
                                     max_tokens=1200,
                                     temperature=PGL.DEFAULT_TEMPERATURE,
                                     block_lines=80, block_chars=6000)
        self.assertNotEqual(cfg_shared["endpoint_id"], cfg_other["endpoint_id"])

    def test_config_never_stores_url_or_key(self):
        cfg = CR.review_config(skip_model=False,
                               api="http://user:secret@example.test/v1?key=abc",
                               model="m", workflow="single", runs=1,
                               aggregate="mean", max_tokens=1200,
                               temperature=PGL.DEFAULT_TEMPERATURE,
                               block_lines=80, block_chars=6000)
        blob = json.dumps(cfg)
        for secret in ("secret", "key=abc", "example.test", "http://"):
            self.assertNotIn(secret, blob)
        self.assertEqual(len(cfg["endpoint_id"]), 16)

    def test_reference_or_rubric_change_invalidates_reuse(self):
        base = dict(skip_model=False, api="shared", model="m", workflow="single",
                    runs=1, aggregate="mean", max_tokens=1200,
                    temperature=PGL.DEFAULT_TEMPERATURE, block_lines=80,
                    block_chars=6000)
        none_cfg = CR.review_config(**base)
        ref_cfg = CR.review_config(reference="参考解答：...", **base)
        rub_cfg = CR.review_config(rubric="评分细则：...", **base)
        self.assertEqual(none_cfg["reference_id"], "")
        self.assertNotEqual(none_cfg["id"], ref_cfg["id"])
        self.assertNotEqual(none_cfg["id"], rub_cfg["id"])
        self.assertNotEqual(ref_cfg["id"], rub_cfg["id"])


class ReviewStatusSplitTest(unittest.TestCase):
    """「全都没评完」不能一律算 unavailable：传输故障才放宽，解析/程序错误要拦。"""

    def _result(self, mode):
        ep = MockEndpoint(mode)
        try:
            with Workdir() as wd:
                rc = run_cli(wd.path, endpoint=ep)
                return rc, wd.report
        finally:
            ep.close()

    def test_parse_failure_is_failed_not_unavailable(self):
        _, rep = self._result("bad_json")
        self.assertEqual(rep["status"], "failed")
        self.assertEqual(rep["coverage"]["review"]["status"], "failed")

    def test_transport_failure_stays_unavailable(self):
        _, rep = self._result("http503")
        self.assertEqual(rep["status"], "unavailable")
        self.assertEqual(rep["coverage"]["review"]["status"], "unavailable")

    def test_partial_review_says_partial_and_blocks_rewrite(self):
        """第一块评完、后面的块连不上 → partial，且绝不允许按半份结论改稿。"""
        ep = MockEndpoint("flaky")
        try:
            with Workdir(notes=LONG_NOTES) as wd:
                rc = run_cli(wd.path, "--block-lines", "15", endpoint=ep)
                rep = wd.report
                self.assertEqual(rep["coverage"]["review"]["status"], "partial")
                self.assertEqual(rep["status"], "partial")
                self.assertGreater(rep["coverage"]["blocks"]["failed"], 0)
                self.assertFalse(rep["rewrite_allowed"])
                self.assertFalse(CR.rewrite_allowed(
                    rep, cfg=rep["review"]["config"], notes_sha=wd.notes_sha(),
                    fuse_sha=wd.fuse_sha(), fuse_found=True)["allowed"])
                self.assertEqual(rc, 0)   # 未到重写闸门，退出码交由 run.sh 判断
        finally:
            ep.close()


ADJUSTBOX_NOTES = "\n".join([
    r"\documentclass{ctexart}",
    r"\usepackage{amsmath,adjustbox}",
    r"\begin{document}",
    r"\section{矩阵与变换}",
    r"\subsection{转置的性质}",
    "由转置的定义可得：",
    r"\adjustbox{max width=\linewidth}{$\displaystyle",
    r"\begin{aligned}",
    r"(AB)^{\mathsf{T}} &= B^{\mathsf{T}}A^{\mathsf{T}} \\",
    r"(A+B)^{\mathsf{T}} &= A^{\mathsf{T}}+B^{\mathsf{T}}",
    r"\end{aligned}$}",
    "以上两式都成立。",
    r"\section{行列式}",
    r"\subsection{按行展开}",
    "行列式可以按任意一行展开：",
    r"\begin{equation}",
    r"\det A = \sum_{j} a_{ij} A_{ij}",
    r"\end{equation}",
    r"\end{document}",
])


class AdjustBoxScanTest(unittest.TestCase):
    """写稿端 ``fit_width`` 产出的 adjustbox 块必须整块保留，不能按行切开。"""

    def test_adjustbox_block_is_one_unit(self):
        with Workdir(notes=ADJUSTBOX_NOTES, fuse=None) as wd:
            scan = CR.scan_notes(wd.path / "notes.tex")
        start = ADJUSTBOX_NOTES.split("\n").index(
            r"\adjustbox{max width=\linewidth}{$\displaystyle") + 1
        end = ADJUSTBOX_NOTES.split("\n").index(r"\end{aligned}$}") + 1
        units = [u for u in scan["units"] if u["start"] == start]
        self.assertEqual(len(units), 1, scan["units"])
        self.assertEqual(units[0]["end"], end)
        # 中间那些行不能再单独成单元（否则会被切开评审）
        inner = [u for u in scan["units"] if start < u["start"] <= end]
        self.assertEqual(inner, [])

    def test_tiny_block_budget_does_not_split_adjustbox(self):
        """max_lines=2 比这个块还小：仍然整块进同一个分块。"""
        with Workdir(notes=ADJUSTBOX_NOTES, fuse=None) as wd:
            scan = CR.scan_notes(wd.path / "notes.tex")
            blocks = CR.build_blocks(scan, max_lines=2, max_chars=200)
            self.assertGreater(len(blocks), 1)
        start = ADJUSTBOX_NOTES.split("\n").index(
            r"\adjustbox{max width=\linewidth}{$\displaystyle") + 1
        end = ADJUSTBOX_NOTES.split("\n").index(r"\end{aligned}$}") + 1
        holders = [b for b in blocks
                   if b["lines"][0]["line"] <= start and b["lines"][-1]["line"] >= end]
        self.assertEqual(len(holders), 1, "adjustbox 块被拆到多个分块里")
        body = "\n".join(x["text"] for x in holders[0]["lines"])
        self.assertIn(r"(AB)^{\mathsf{T}}", body)
        self.assertIn(r"(A+B)^{\mathsf{T}}", body)


class SectionTitlesForWriterTest(unittest.TestCase):
    """``report.notes.sections`` 只给主 \\section：写稿端按它匹配反馈。"""

    def test_notes_sections_are_main_sections_only(self):
        with Workdir(notes=ADJUSTBOX_NOTES, fuse=None) as wd:
            run_cli(wd.path, "--skip-model")
            rep = wd.report
        titles = [s["title"] for s in rep["notes"]["sections"]]
        self.assertEqual(titles, ["矩阵与变换", "行列式"])

    def test_error_entry_carries_main_section_and_local_subsection(self):
        notes = ADJUSTBOX_NOTES.replace(
            r"\det A = \sum_{j} a_{ij} A_{ij}",
            r"\det A = \sum_{j} a_{ij} A_{ji}")     # 故意写错下标
        ep = MockEndpoint("clean")
        try:
            with Workdir(notes=notes, fuse=None) as wd:
                run_cli(wd.path, "--skip-model")
                rep = wd.report
                self.assertEqual([s["title"] for s in rep["notes"]["sections"]],
                                 ["矩阵与变换", "行列式"])
                # 手工造一条共识条目，验证 section/subsection 的取法
                scan = CR.scan_notes(wd.path / "notes.tex")
                blocks = CR.build_blocks(scan)
                target = [b for b in blocks
                          if any("det A" in x["text"] for x in b["lines"])][0]
                line = [x["line"] for x in target["lines"]
                        if "det A" in x["text"]][0]
                item = {"tex_line": line, "tex_line_end": line,
                        "quote": "det A", "category": "formula_error",
                        "reason": "下标写反了", "check": "取 a=1 验证",
                        "evidence": {}, "votes": 2, "independent_votes": 2,
                        "lanes": ["judge-1", "judge-2"]}
                entry = CR._error_entry(item, target["title"], target)
        finally:
            ep.close()
        self.assertEqual(entry["section"], "行列式")       # 写稿端匹配用主节
        self.assertEqual(entry["subsection"], "按行展开")   # 评审显示用副标题


class SharedArgsParityTest(unittest.TestCase):
    """查指纹与真评审必须看到同一份参数（run.sh 里只拼一次的原因）。"""

    def _fingerprint(self, wd, *args):
        """模拟 review_query：只带参数、不落报告，读回算出的配置指纹。"""
        code = (
            "import sys, json\n"
            "sys.path.insert(0, %r)\n"
            "import content_review as CR\n"
            "ap = CR._parser()\n"
            "a = ap.parse_args(%r)\n"
            "runs = a.runs if a.runs is not None else 2\n"
            "cfg = CR.review_config(skip_model=a.skip_model, api=a.api,\n"
            "                       model=a.model, workflow=a.workflow, runs=runs,\n"
            "                       aggregate=a.aggregate, max_tokens=a.review_max_tokens,\n"
            "                       temperature=a.review_temperature,\n"
            "                       block_lines=a.block_lines, block_chars=a.block_chars)\n"
            "print(cfg['id'])\n"
        )
        import subprocess
        out = subprocess.run([sys.executable, "-c",
                              code % (str(Path(CR.__file__).parent),
                                      list(args))],
                             capture_output=True, text=True, timeout=120)
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.strip()

    def test_query_and_run_agree_on_every_flag(self):
        with Workdir() as wd:
            plain = self._fingerprint(wd, str(wd.path))
            changed = self._fingerprint(
                wd, str(wd.path), "--workflow", "repeat-and-aggregate",
                "--runs", "3", "--aggregate", "min",
                "--block-lines", "40", "--block-chars", "3000")
            self.assertNotEqual(plain, changed)

    def test_each_config_flag_changes_the_fingerprint(self):
        """少拼任何一个 flag，缓存就会把不匹配的报告当可复用。"""
        base = ["--workflow", "decompose-then-judge", "--runs", "2",
                "--aggregate", "mean", "--block-lines", "80",
                "--block-chars", "6000"]
        with Workdir() as wd:
            ref = self._fingerprint(wd, str(wd.path), *base)
            variants = [
                ["--workflow", "single", "--runs", "2", "--aggregate", "mean",
                 "--block-lines", "80", "--block-chars", "6000"],
                ["--workflow", "decompose-then-judge", "--runs", "3",
                 "--aggregate", "mean", "--block-lines", "80",
                 "--block-chars", "6000"],
                ["--workflow", "decompose-then-judge", "--runs", "2",
                 "--aggregate", "max", "--block-lines", "80",
                 "--block-chars", "6000"],
                ["--workflow", "decompose-then-judge", "--runs", "2",
                 "--aggregate", "mean", "--block-lines", "40",
                 "--block-chars", "6000"],
                ["--workflow", "decompose-then-judge", "--runs", "2",
                 "--aggregate", "mean", "--block-lines", "80",
                 "--block-chars", "3000"],
            ]
            for v in variants:
                self.assertNotEqual(ref, self._fingerprint(wd, str(wd.path), *v), v)


class FocusReviewTest(unittest.TestCase):
    """定点复核：候选收敛、伪造来源不成票、拒绝无根据候选、失败不当成「没问题」。

    这些用例直接调内核（不启端点），用**受控回调**精确构造首审票型。
    """

    BLOCK = {
        "title": "消去律",
        "evidence": [],
        "lines": [
            {"line": 20, "text": "设 $a,b,c$ 是实数，且 $ab=ac$。"},
            {"line": 21, "text": ""},
            {"line": 22, "text": "证明：两边同时消去 $a$，即得 $b=c$。"},
            {"line": 23, "text": "证毕。"},
        ],
    }

    def _verdict(self, findings, *, score=3):
        return json.dumps({"score": score, "findings": findings,
                           "summary": "x"}, ensure_ascii=False)

    def _finding(self, *, line=22, quote="两边同时消去 $a$", category="proof_gap",
                 confidence="high", evidence=None):
        f = {"line": line, "quote": quote, "category": category,
             "reason": "消去公因子需要 $a\\neq 0$，这里没有给出",
             "check": "取 $a=0,b=1,c=2$：$ab=ac$ 但 $b\\neq c$",
             "confidence": confidence}
        if evidence is not None:
            f["evidence"] = evidence
        return f

    def _run(self, *, judge_findings, focus_payload, runs=2):
        """跑一次内核评审：judge 恒返回给定 findings，focus 返回给定 JSON。"""
        calls = {"focus": 0}

        def complete(messages, **kw):
            system = messages[0]["content"]
            if "定点复核" in system:
                calls["focus"] += 1
                if isinstance(focus_payload, Exception):
                    raise focus_payload
                return focus_payload if isinstance(focus_payload, str) else \
                    json.dumps(focus_payload, ensure_ascii=False)
            return self._verdict(judge_findings)

        res = PGL.review(self.BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=runs, focus=True)
        return res, calls

    # ── 1. 候选收敛：单票/类别分歧都能收成一个候选 ────────────────────
    def test_candidates_converge_across_categories(self):
        """同一行同一引文被标成不同类别：算**一个**候选，不是两个。"""
        res, calls = self._run(
            judge_findings=[self._finding(category="proof_gap", confidence="low")],
            focus_payload={"judgements": [{"id": 1, "verdict": "reject",
                                           "why": "确有前提问题但归因不同"}]})
        self.assertEqual(res["focus"]["candidates"], 1, res["focus"])
        self.assertEqual(calls["focus"], 1, "同一问题只发一次复核请求")

    def test_one_focus_call_handles_all_candidates(self):
        """一块里多条候选 → 只发**一次**复核请求（不是逐条问）。"""
        res, calls = self._run(
            judge_findings=[
                self._finding(category="proof_gap", confidence="low"),
                self._finding(line=20, quote="且 $ab=ac$",
                              category="missing_condition", confidence="low"),
            ],
            focus_payload={"judgements": [
                {"id": 1, "verdict": "reject", "why": "a"},
                {"id": 2, "verdict": "reject", "why": "b"}]})
        self.assertEqual(res["focus"]["candidates"], 2, res["focus"])
        self.assertEqual(calls["focus"], 1)

    # ── 2. 伪造来源不会直接成票 ────────────────────────────────────────
    def test_forged_source_clue_still_needs_focus_uphold(self):
        """首审来源被驳回的条目只当线索；复核否定 → 不进共识。"""
        res, _ = self._run(
            judge_findings=[self._finding(
                confidence="high",
                evidence={"src": "ocr:B999L999", "t": 42.0})],
            focus_payload={"judgements": [{"id": 1, "verdict": "reject",
                                           "why": "前提已在同节写出"}]})
        self.assertEqual(res["consensus"], [])
        self.assertTrue(all(not p.get("confirmed") for p in res["pending"]))

    def test_focus_uphold_after_rejected_source_is_marked_provenance(self):
        """复核成立时：来源标 focus_review、votes=1，**不伪装**成两轮严格一致。"""
        res, _ = self._run(
            judge_findings=[self._finding(
                confidence="high",
                evidence={"src": "ocr:B999L999", "t": 42.0})],
            focus_payload={"judgements": [{
                "id": 1, "verdict": "uphold", "line": 20,
                "quote": "且 $ab=ac$", "category": "missing_condition",
                "reason": "断言 $b=c$ 需要 $a\\neq 0$",
                "check": "取 $a=0,b=1,c=2$：$ab=ac$ 但 $b\\neq c$"}]})
        self.assertEqual(len(res["consensus"]), 1, res["consensus"])
        item = res["consensus"][0]
        self.assertEqual(item["provenance"], "focus_review")
        self.assertEqual(item["agreement"], "focus")
        self.assertEqual(item["votes"], 1)
        self.assertEqual(item["independent_votes"], 1)
        self.assertTrue(item["attributed_to_root"], item)
        self.assertEqual(item["tex_line"], 20)
        self.assertEqual(item["clue_tex_line"], 22)

    # ── 3. 拒绝没有根据的候选 ──────────────────────────────────────────
    def test_focus_cannot_invent_findings(self):
        """复核不许报候选之外的问题：未知 id 判格式失败，候选留待复核。"""
        res, _ = self._run(
            judge_findings=[self._finding(confidence="low")],
            focus_payload={"judgements": [{
                "id": 9, "verdict": "uphold", "line": 23, "quote": "证毕。",
                "category": "proof_gap", "reason": "x", "check": "yyyyyy"}]})
        self.assertEqual(res["consensus"], [])
        self.assertEqual(res["status"], "partial")
        kinds = {f["kind"] for f in res["failures"]}
        self.assertIn("format", kinds, res["failures"])

    def test_focus_rejects_unlocated_quote(self):
        """引文在归因行找不到（改写过的）→ 不成票。"""
        res, _ = self._run(
            judge_findings=[self._finding(confidence="low")],
            focus_payload={"judgements": [{
                "id": 1, "verdict": "uphold", "line": 22,
                "quote": "完全改写过的一句话", "category": "proof_gap",
                "reason": "x", "check": "yyyyyy"}]})
        self.assertEqual(res["consensus"], [])
        self.assertEqual(res["status"], "partial")

    def test_focus_requires_explicit_verdict_for_every_candidate(self):
        """空列表**不再**代表全部否定：有候选时必须逐条给结论。"""
        res, _ = self._run(
            judge_findings=[self._finding(confidence="low")],
            focus_payload={"judgements": []})
        self.assertEqual(res["consensus"], [])
        self.assertEqual(res["status"], "partial",
                         "空列表必须判格式不完整，不能当成「全部否定」")

    def test_focus_skip_in_diagnostic_workflows(self):
        """single / reflect 是诊断用单线评审，不启用定点复核。"""
        res = PGL.review(self.BLOCK,
                         complete=lambda m, **k: self._verdict([]),
                         workflow="single", runs=1, focus=True)
        self.assertFalse(res["focus"]["enabled"], res["focus"])
        self.assertEqual(res["focus"]["candidates"], 0)

    # ── 4. 失败不能当成「已检查且没问题」 ────────────────────────────
    def test_focus_failure_is_partial_not_pass(self):
        """复核调用失败：报告必须 partial，且保留候选与失败类型。"""
        res, _ = self._run(
            judge_findings=[self._finding(confidence="low")],
            focus_payload=PGL.Unavailable("端点连不上"))
        self.assertEqual(res["status"], "partial", res["status"])
        kinds = {f["kind"] for f in res["failures"]}
        self.assertIn("unavailable", kinds,
                      "失败要保留原始 kind，不能一律记成 focus")
        self.assertFalse(res["checked"])
        self.assertTrue(res["pending"], "候选必须留在待复核里")
        self.assertEqual(res["focus"]["promoted"], 0)

    def test_focus_format_error_keeps_kind(self):
        """复核返回坏 JSON：kind 记 format（不是 focus），仍判 partial。"""
        res, _ = self._run(
            judge_findings=[self._finding(confidence="low")],
            focus_payload="这不是 JSON")
        self.assertEqual(res["status"], "partial")
        kinds = {f["kind"] for f in res["failures"]}
        self.assertIn("format", kinds, res["failures"])

    def test_focus_off_keeps_strict_semantics(self):
        """focus=False（既有 API 严格模式）：行为与从前完全一致。"""
        def complete(messages, **kw):
            if "拆成" in messages[0]["content"]:      # 拆解阶段另有格式
                return json.dumps(
                    {"steps": [{"line": 22, "line_end": 22,
                                "claim": "两边同时消去 a",
                                "gap": False, "uncertain": False, "note": ""}],
                     "summary": "消去律"}, ensure_ascii=False)
            return self._verdict([self._finding(confidence="low")])

        res = PGL.review(self.BLOCK, complete=complete,
                         workflow="decompose-then-judge", runs=2)
        self.assertFalse(res["focus"]["enabled"])
        self.assertEqual(res["consensus"], [])
        self.assertEqual(res["status"], "ok")

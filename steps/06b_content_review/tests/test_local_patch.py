"""局部纠错（local_patch）的针对性用例。

覆盖验收提出的三条硬要求：

* 提交必须推迟到**局部复查通过之后**，中断也不能改正式 ``notes.tex``；
* 只要有**任何一处被拒**，就不得提交部分补丁；
* 严格解码原字节：不做 ``errors="replace"``、不做换行转换，范围之外字节必须
  逐字节不变（非 LF / 非法 UTF-8 一律拒绝）。
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import sys
import io

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
sys.path.insert(0, str(STEP))

import content_review as CR   # noqa: E402
import local_patch as LP      # noqa: E402

PREAMBLE = "\\documentclass{ctexart}\n\\begin{document}\n"
BAD = "\\section{第一节}\n设 $a,b$ 为实数。\n\\begin{equation}\na^2-b^2 = (a+b)^2\n\\end{equation}\n所以结论成立。\n"
GOOD = BAD.replace("(a+b)^2", "(a-b)(a+b)")


def _notes(body: str = BAD, *, tail: str = "\\end{document}\n") -> str:
    return PREAMBLE + body + tail


class LinkedDefinitionTest(unittest.TestCase):
    def test_only_current_cited_definition_is_patchable(self):
        body = r"""\section{导热}
\[
j=\frac{Q}{At}.
\]
\tsmarkcopy{04:30}{其中 \(j\) 表示热量。}
后续独立论证。
"""
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp)/"notes.tex"
            notes.write_text(_notes(body),encoding="utf8")
            scan = CR.scan_notes(notes)
            issue = dict(tex_line=5,quote=scan["lines"][4],source_window=[3,8],
                         reason="公式与符号定义的量纲冲突",
                         review_refs=[dict(line=7,sha256=LP.policy._reference_hash(scan,7,5))])
            def end(**kw):
                return LP.plan_ranges(scan,[{**issue,**kw}])["candidates"][0]["end"]
            cand = LP.plan_ranges(scan,[issue])["candidates"][0]
            tier,targets = LP.extract_patch_targets(scan,cand,[issue])
            self.assertEqual(tier,"tier1_locked")
            self.assertEqual(targets[0]["end"],7)
            self.assertIn("表示热量",targets[0]["original"])
            self.assertEqual(end(),7)
            self.assertEqual(end(review_refs=[]),6)
            self.assertEqual(end(source_window=[3,6]),6)
            self.assertEqual(end(review_refs=[dict(line=7,sha256="stale")]),6)
            self.assertEqual(end(reason="漏乘常数"),6)


class DigitCheckTest(unittest.TestCase):
    def test_explicit_range(self):
        s = r"十进制第 k 位小数 \(e_k\in\{1,2,\dots,8\}\) 且 \(e_k\neq d_k^{(k)}\)，例如 \(e_k=(d_k^{(k)}+1)\bmod 9+1\)"
        fixed = LP.check_digit_example(s)
        self.assertEqual(fixed,s.replace("9+1","8+1"))
        self.assertEqual(LP.check_digit_example(fixed),fixed)
        with self.assertRaises(LP.PatchError):
            LP.check_digit_example(s.replace("+1)", "+7)"))
        for other in (s.replace("8","9"),s.replace("neq","="),s.replace("9+1","9+1+3")):
            self.assertEqual(LP.check_digit_example(other),other)


class WholeExampleTest(unittest.TestCase):
    def test_carry_pending_after_edits(self):
        previous = dict(pending=[dict(tex_line=k, quote=str(k)) for k in (5, 9, 11)])
        new = dict(pending=[dict(tex_line=5, quote="5")], confirmed_errors=[])
        CR._carry_pending(previous, new, [dict(old_start=8, old_end=10, start=8, end=8)])
        self.assertEqual([r["tex_line"] for r in new["pending"]], [5,8,9])
        self.assertTrue(new["pending"][1]["needs_relocation"])
        self.assertEqual(previous["pending"][-1]["tex_line"],11)

    def test_answer_after_environment_and_summary_boundary(self):
        body = ("\\section{题目}\n\\begin{example}\n求积分\n\\end{example}\n"
                "\\tsmarkcopy{1:00}{解答}\n结果错误\n\\paragraph{本节小结}\n其他内容\n")
        with _Workdir(_notes(body)) as w:
            units = LP.rewrite_ranges(CR.scan_notes(w.notes), [{"tex_line": 7}, {"tex_line": 8}])
            self.assertEqual(len(units["candidates"]), 1)
            unit = units["candidates"][0]
            self.assertEqual((unit["start"], unit["end"]), (4, 8))
            raw = "<<<TEX\n" + unit["quote"].replace("结果错误", "结果正确") + "\n>>>END"
            self.assertIn("结果正确", LP.parse_rewrite(unit, raw)["replacement"])
            with self.assertRaises(LP.PatchError):
                LP.parse_rewrite(unit, raw.replace("1:00", "1:30"))


class _Workdir:
    def __init__(self, text: str = _notes()):
        self.td = tempfile.TemporaryDirectory()
        self.path = Path(self.td.name)
        self.notes = self.path / "notes.tex"
        self.notes.write_bytes(text.encode("utf-8"))

    def close(self):
        self.td.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def sha(self) -> str:
        return hashlib.sha256(self.notes.read_bytes()).hexdigest()

    def report(self, errors=None, **over) -> dict:
        doc = {
            "schema_version": CR.SCHEMA_VERSION,
            "report_version": CR.REPORT_VERSION,
            "generated_at": "2026-01-01T00:00:00+08:00",
            "status": "errors",
            "notes": {"path": str(self.notes), "sha256": self.sha(),
                      "lines": len(self.notes.read_text().split("\n")),
                      "sections": [{"title": "第一节", "line": 3}]},
            "fuse": {"found": False, "sha256": ""},
            "review": {"engine": "proofgrader_lite/1",
                       "config": {"id": "cfg"}},
            "coverage": {"review": {"status": "ok"}, "blocks": {"failed": 0}},
            "confirmed_errors": errors if errors is not None else [_err()],
            "pending": [], "attempts": [],
            "rewrite_allowed": True,
        }
        doc.update(over)
        return doc


def _err(line=5, **over) -> dict:
    err = {"tex_line": line, "tex_line_end": line,
           "quote": "a^2-b^2 = (a+b)^2", "category": "formula_error",
           "category_label": "公式错误", "reason": "平方差展开式右边多出 2ab 项",
           "check": "取 a=1,b=2：左 -3，右 9", "confidence": "high",
           "evidence": {"src": "ocr:B001L001", "t": 42.0, "clock": "00:42",
                        "excerpt": "a^2-b^2=(a-b)(a+b)"},
           "confirmed": True}
    err.update(over)
    return err


def _line_of(path: Path, needle: str) -> int:
    """1-based 行号：用例里按内容定位，避免手数行号数错。"""
    for i, text in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if needle in text:
            return i
    raise AssertionError("找不到 %r" % needle)


def _good_complete(messages):
    """照提示里给的真实行号，把公式那几行换成正确版本。"""
    user = messages[-1]["content"]
    rows = []
    for raw in user.split("\n"):
        # 只有【待改区域】的行带 L<行号>| 前缀；上下文行是 "[只读] L…"
        if raw.startswith("L") and "|" in raw:
            rows.append(raw.split("|", 1))
    start = int(rows[0][0][1:])
    end = int(rows[-1][0][1:])
    quote = "\n".join(r[1] for r in rows)
    if "a^2-b^2 = (a+b)^2" in quote:
        quote = quote.replace("(a+b)^2", "(a-b)(a+b)")
    return json.dumps({"start_line": start, "end_line": end,
                       "quote": "\n".join(r[1] for r in rows),
                       "replacement": quote, "why": "改成平方差"}, ensure_ascii=False)


class RepairEvidenceTest(unittest.TestCase):
    BODY = ("\\section{第一节}\n前一节无关说明。\n\\section{估计}\n"
            "\\subsection{定义}\n单项样本的和等于平均值。\n"
            + "前文。\n" * 14 + "\\subsection{应用}\n"
            + "\\tsmarkcopy{4:53}{各项平均值为总和。}\n"
            + "后文。\n" * 11 + "\\section{下一节}\n下一例的说明。\n")

    def _issue(self, wd):
        n = _line_of(wd.notes, "各项平均值")
        cite = _line_of(wd.notes, "单项样本")
        return _err(n, section="估计", issue_id="ERR-0003", quote="平均值为总和",
                    reason="缺少项数", check="两项均为一时为一，不为二。",
                    block=dict(line_start=4, line_end=n+3),
                    defense=dict(decision="defend", proof=f"L4、L{cite}、L{n+13} 有约定。不要转发我的猜测"),
                    arbitration=dict(decision="error", proof=f"L{n} 常量样本反驳断言。"))

    def test_verbatim_context_in_targeted_wide_and_both_independent_checks(self):
        with _Workdir(_notes(self.BODY)) as wd, patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            scan, issue = CR.scan_notes(wd.notes), self._issue(wd)
            issue["review_refs"] = CR.policy.review_refs(issue, scan)
            n = issue["tex_line"]
            messages = []
            def proposer(msg):
                messages.append(msg[-1]["content"])
                return "拒绝"
            proposer.is_remote_http = True
            for number in (1, 3):
                messages.clear()
                CR.prepare_local_patches(notes_path=wd.notes, report=wd.report([issue]), scan=scan,
                                         complete=proposer, repair_round_no=number)
                self.assertIn("单项样本", messages[0])
                self.assertNotIn("前一节无关说明", messages[0])
                self.assertNotIn("下一例的说明", messages[0])
                self.assertNotIn("不要转发我的猜测", messages[0])
                self.assertIn(issue["check"], messages[0])
                self.assertEqual(messages[0].count("单项样本"), 1)
            staged = dict(scan, lines=list(scan["lines"]))
            staged["lines"][n-1] = "总和除以项数得到平均值。"
            ballots = []
            def verify(msg):
                ballots.append(msg[-1]["content"])
                return json.dumps(dict(decision="fixed", proof=f"L{n} 已改为总和除以项数，满足定义。"))
            verify.second_judge = lambda msg: verify(msg)
            verdict = CR.policy.acceptance(issue, staged, n, n, verify, previous_body=scan["lines"][n-1])
            self.assertTrue(verdict["accepted"])
            self.assertEqual(len(ballots), 2)
            self.assertTrue(all("单项样本" in v and "不要转发我的猜测" not in v for v in ballots))
            self.assertNotIn(issue["check"], ballots[1])

    def test_source_citations_follow_untouched_rows_only_and_do_not_cross_exercises(self):
        with _Workdir(_notes(self.BODY)) as wd:
            scan, issue = CR.scan_notes(wd.notes), self._issue(wd)
            cite = _line_of(wd.notes, "单项样本")
            issue["review_refs"] = CR.policy.review_refs(issue, scan)
            self.assertEqual([r["line"] for r in issue["review_refs"]], [cite])
            shifted, = CR._remaining_issues([issue], [dict(old_start=4, old_end=4, start=4, end=6, errors=[1])])
            self.assertEqual(shifted["review_refs"][0]["line"], cite+2)
            self.assertEqual(issue["review_refs"][0]["line"], cite)
            replaced, = CR._remaining_issues([issue], [dict(old_start=cite, old_end=cite,
                                                             start=cite, end=cite, errors=[1])])
            self.assertEqual(replaced["review_refs"], [])
            scan["lines"][cite-1] = "新问题，不能套用。"
            n = issue["tex_line"]
            self.assertFalse(CR.policy.review_context(issue, scan, n, n))
            scan["lines"][cite] = r"\begin{example}"
            self.assertFalse(CR.policy.review_refs(issue, scan))

    def test_rollback_counterexample_reaches_only_the_anchored_current_issue(self):
        with _Workdir(_notes(self.BODY)) as wd, patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            scan, issue = CR.scan_notes(wd.notes), self._issue(wd)
            n = issue["tex_line"]
            staged = dict(scan, lines=list(scan["lines"]))
            staged["lines"][n-1] = "各项平均值为总和的一半。"
            new = _err(n, section="估计", quote="总和的一半", severity="B", reason="混淆分母",
                       check="三项均为二时平均值为二，六除以二得三。")
            other = dict(new, quote="无关猜测", severity="E", confirmed=False)
            unit = dict(start=n, end=n, errors=[0])
            candidate = dict(review_status="ok", confirmed_errors=[new], patch=dict(regions=[unit]))
            spans = list(CR._rejected_spans(scan, staged, candidate, [issue]))
            doc = wd.report([issue, dict(issue, issue_id="ERR-0004")],
                            candidate_reviews=[dict(rejected_spans=spans, findings=[new, other])],
                            patch=dict(acceptance=[dict(issue, acceptance=dict(accepted=True))]))
            cue = CR._retry_guidance(doc, dict(errors=[0]), "不同问题的错误", scan=scan)
            self.assertIn(new["quote"], cue)
            self.assertIn(new["check"], cue)
            self.assertNotIn("无关猜测", cue)
            self.assertNotIn("不同问题", cue)
            self.assertFalse(CR._retry_guidance(doc, dict(errors=[1]), "不同问题的错误", scan=scan))
            scan["lines"][n-1] = "新一轮已手动修改。"
            self.assertFalse(CR._retry_guidance(doc, dict(errors=[0]), "不同问题的错误", scan=scan))

    def test_rejected_format_only_follows_the_exact_prior_file_and_line(self):
        with _Workdir(_notes(self.BODY)) as wd, patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            scan, issue = CR.scan_notes(wd.notes), self._issue(wd)
            doc = wd.report([issue], patch=dict(before_sha256=wd.sha(), refused=[
                dict(error_lines=[issue["tex_line"]], reason="保留插图次序"),
                dict(error_lines=[issue["tex_line"]+1], reason="另题要求")]))
            msg = CR._retry_guidance(doc, dict(errors=[0]), "全局反馈", scan=scan)
            self.assertIn("保留插图次序", msg)
            self.assertNotIn("另题要求", msg)
            doc["notes"]["sha256"] = "已改动"
            self.assertFalse(CR._retry_guidance(doc, dict(errors=[0]), "全局反馈", scan=scan))


class StrictBytesTest(unittest.TestCase):
    """严格解码：CRLF / 非法 UTF-8 / 字节还原失败一律拒绝，原稿不动。"""

    def test_crlf_is_refused(self):
        with _Workdir() as wd:
            wd.notes.write_bytes(_notes().replace("\n", "\r\n").encode("utf-8"))
            before = wd.notes.read_bytes()
            with self.assertRaises(LP.PatchError):
                LP.read_strict(wd.notes)
            self.assertEqual(wd.notes.read_bytes(), before)

    def test_invalid_utf8_is_refused(self):
        with _Workdir() as wd:
            wd.notes.write_bytes(_notes().encode("utf-8") + b"%\xff\xfe\n")
            with self.assertRaises(LP.PatchError):
                LP.read_strict(wd.notes)

    def test_nul_bytes_are_refused(self):
        with _Workdir() as wd:
            wd.notes.write_bytes(_notes().encode("utf-8") + b"\x00\n")
            with self.assertRaises(LP.PatchError):
                LP.read_strict(wd.notes)

    def test_valid_file_roundtrips_byte_exact(self):
        with _Workdir() as wd:
            raw = wd.notes.read_bytes()
            text, got = LP.read_strict(wd.notes)
            self.assertEqual(got, raw)
            self.assertEqual(text.encode("utf-8"), raw)


class OutsideBytesTest(unittest.TestCase):
    """范围之外的字节必须逐字节保留（构造上保证 + 事后校验）。"""

    def test_unchanged_quote_is_not_a_repair(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            cand = LP.plan_ranges(scan, [_err()])["candidates"][0]
            for quote in (cand["quote"], "a^2-b^2 = (a+b)^2"):
                with self.assertRaisesRegex(LP.PatchError, "未做实质修改"):
                    LP.validate(scan, cand, dict(start_line=cand["start"], end_line=cand["end"],
                                                quote=quote, replacement=quote))

    def test_outside_bytes_are_identical(self):
        with _Workdir() as wd:
            text, raw = LP.read_strict(wd.notes)
            scan = CR.scan_notes(wd.notes)
            plan = LP.plan_ranges(scan, [_err()])
            self.assertEqual(len(plan["candidates"]), 1)
            cand = plan["candidates"][0]
            patch = LP.validate(scan, cand, {
                "start_line": cand["start"], "end_line": cand["end"],
                "quote": cand["quote"],
                "replacement": cand["quote"].replace("(a+b)^2", "(a-b)(a+b)"),
                "why": "x"})
            new_raw = LP.apply_patches(raw, text, [patch])
            self.assertEqual(LP.outside_unchanged(raw, new_raw, [patch]), [])
            old_lines, new_lines = raw.split(b"\n"), new_raw.split(b"\n")
            # 前缀（第一处改动之前）逐字节相同
            head = patch["start"] - 1
            self.assertEqual(old_lines[:head], new_lines[:head])
            # 尾随部分同样逐字节相同
            self.assertEqual(old_lines[patch["end"]:], new_lines[len(new_lines)
                                - (len(old_lines) - patch["end"]):])

    def test_outside_tamper_is_detected(self):
        with _Workdir() as wd:
            text, raw = LP.read_strict(wd.notes)
            scan = CR.scan_notes(wd.notes)
            cand = LP.plan_ranges(scan, [_err()])["candidates"][0]
            patch = LP.validate(scan, cand, {
                "start_line": cand["start"], "end_line": cand["end"],
                "quote": cand["quote"],
                "replacement": cand["quote"].replace("(a+b)^2", "(a-b)(a+b)"),
                "why": "x"})
            tampered = raw.replace(b"\\section{\xe7\xac\xac\xe4\xb8\x80\xe8\x8a\x82}",
                                   b"\\section{\xe7\xac\xac\xe4\xba\x8c\xe8\x8a\x82}")
            self.assertNotEqual(tampered, raw)
            self.assertTrue(LP.outside_unchanged(raw, tampered, [patch]))

    def test_non_ascii_outside_range_kept_verbatim(self):
        body = ("\\section{第一节}\n设 $a,b$ 为实数。\n\\begin{equation}\n"
                "a^2-b^2 = (a+b)^2\n\\end{equation}\n所以结论成立。\n")
        with _Workdir(_notes(body, tail="注：这里没有改动。\n\\end{document}\n")) as wd:
            text, raw = LP.read_strict(wd.notes)
            scan = CR.scan_notes(wd.notes)
            cand = LP.plan_ranges(
                scan, [_err(_line_of(wd.notes, "a^2-b^2 = (a+b)^2"))]
            )["candidates"][0]
            patch = LP.validate(scan, cand, {
                "start_line": cand["start"], "end_line": cand["end"],
                "quote": cand["quote"],
                "replacement": cand["quote"].replace("(a+b)^2", "(a-b)(a+b)"),
                "why": "x"})
            new_raw = LP.apply_patches(raw, text, [patch])
            self.assertIn("注：这里没有改动。".encode("utf-8"), new_raw)
            self.assertIn("设 $a,b$ 为实数。".encode("utf-8"), new_raw)


class ReReviewScopeTest(unittest.TestCase):
    """复查范围 = 改动行 ± 同节上下文；不越过导言区/正文边界，不跨节。"""

    def test_includes_neighbouring_lines_of_same_section(self):
        body = ("\\section{第一节}\n"
                "前提一：设 $a,b$ 为实数。\n"
                "前提二：$a>b>0$。\n"
                "\\begin{equation}\n"
                "a^2-b^2 = (a+b)^2\n"
                "\\end{equation}\n"
                "因此可得下面的结论。\n"
                "\\section{第二节}\n"
                "这一节与上面的错误无关。\n")
        with _Workdir(_notes(body)) as wd:
            scan = CR.scan_notes(wd.notes)
            cand = LP.plan_ranges(
                scan, [_err(_line_of(wd.notes, "a^2-b^2 = (a+b)^2"))]
            )["candidates"][0]
            regions = LP.re_review_regions(
                scan, [{"start": cand["start"], "end": cand["end"]}])
            self.assertEqual(len(regions), 1)
            lo, hi = regions[0]["start"], regions[0]["end"]
            # 改动行本身在范围内
            self.assertLessEqual(lo, cand["start"])
            self.assertGreaterEqual(hi, cand["end"])
            # **邻近未改动正文**也在范围内（否则等于只看了改动行）
            self.assertLess(lo, cand["start"])
            self.assertGreater(hi, cand["end"])
            texts = [scan["lines"][i - 1] for i in range(lo, hi + 1)]
            self.assertTrue(any("前提" in t for t in texts), texts)
            # 不跨节：下一节的内容不得进复查范围
            self.assertLess(hi, _line_of(wd.notes, "第二节"))
            self.assertFalse(any("这一节与上面的错误无关" in t for t in texts))
            # 不越出正文（导言区第一行不进范围）
            self.assertGreaterEqual(lo, scan["body_start"])

    def test_merges_overlapping_regions(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            line = _line_of(wd.notes, "a^2-b^2 = (a+b)^2")
            regions = LP.re_review_regions(
                scan, [{"start": line, "end": line},
                       {"start": line + 1, "end": line + 1}])
            self.assertEqual(len(regions), 1, regions)
            self.assertLessEqual(regions[0]["start"], line)
            self.assertGreaterEqual(regions[0]["end"], line + 1)


class NoPartialCommitTest(unittest.TestCase):
    """只要有 refused，就不得提交任何一处补丁。"""

    def test_one_refused_aborts_everything(self):
        body = ("\\section{第一节}\n\\begin{equation}\na^2-b^2 = (a+b)^2\n"
                "\\end{equation}\n中间一段正文。\n\\begin{equation}\n"
                "u^2-v^2 = (u+v)^2\n\\end{equation}\n")
        with _Workdir(_notes(body)) as wd:
            scan = CR.scan_notes(wd.notes)
            before = wd.notes.read_bytes()
            calls = {"n": 0}

            def complete(messages):
                calls["n"] += 1
                if calls["n"] == 1:
                    return _good_complete(messages)
                return json.dumps({"start_line": 0, "end_line": 0, "quote": "",
                                   "replacement": "", "why": "不该改"})

            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(errors=[
                    _err(_line_of(wd.notes, "a^2-b^2 = (a+b)^2"),
                         quote="a^2-b^2 = (a+b)^2"),
                    _err(_line_of(wd.notes, "u^2-v^2 = (u+v)^2"),
                         quote="u^2-v^2 = (u+v)^2")]),
                scan=scan, complete=complete)
            self.assertFalse(prepared["performed"])
            self.assertEqual(prepared["staged"], "")
            self.assertEqual(len(prepared["refused"]), 1)
            # 第一处明明能打，也不许落到正式稿上
            self.assertEqual(wd.notes.read_bytes(), before)
            self.assertFalse((wd.path / "notes.patch.tex").exists())

    def test_all_refused_keeps_original(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            before = wd.notes.read_bytes()

            def complete(messages):
                return "不是 JSON"

            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(), scan=scan,
                complete=complete)
            self.assertFalse(prepared["performed"])
            self.assertEqual(wd.notes.read_bytes(), before)


class StagedThenCommitTest(unittest.TestCase):
    """补丁只写暂存文件；提交必须显式发生且核对原稿哈希。"""

    def test_stage_does_not_touch_notes_and_commit_is_explicit(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            before = wd.notes.read_bytes()
            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(), scan=scan,
                complete=_good_complete)
            self.assertTrue(prepared["performed"])
            staged = Path(prepared["staged"])
            self.assertTrue(staged.is_file())
            # ① 暂存期间正式 TeX 一个字节都没动
            self.assertEqual(wd.notes.read_bytes(), before)
            self.assertIn(b"(a-b)(a+b)", staged.read_bytes())
            # ② 提交后才替换，且范围外字节不变
            commit = CR.commit_patch(prepared, wd.notes)
            self.assertTrue(commit["committed"], commit)
            after = wd.notes.read_bytes()
            self.assertIn(b"(a-b)(a+b)", after)
            self.assertEqual(after.split(b"\n")[:3], before.split(b"\n")[:3])
            self.assertEqual(after.split(b"\n")[-2:], before.split(b"\n")[-2:])

    def test_stale_stage_is_not_committed(self):
        """打补丁期间原稿被改：绝不能把基于旧稿的补丁盖上去。"""
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(), scan=scan,
                complete=_good_complete)
            self.assertTrue(prepared["performed"])
            wd.notes.write_bytes(_notes(BAD.replace("所以结论成立", "所以结论显然成立"))
                                 .encode("utf-8"))
            changed = wd.notes.read_bytes()
            commit = CR.commit_patch(prepared, wd.notes)
            self.assertFalse(commit["committed"])
            self.assertIn("哈希", commit["reason"])
            self.assertEqual(wd.notes.read_bytes(), changed)

    def test_tampered_stage_is_not_committed(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            before = wd.notes.read_bytes()
            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(), scan=scan,
                complete=_good_complete)
            Path(prepared["staged"]).write_bytes(b"\\documentclass{evil}\n")
            commit = CR.commit_patch(prepared, wd.notes)
            self.assertFalse(commit["committed"])
            self.assertIn("哈希", commit["reason"])
            self.assertEqual(wd.notes.read_bytes(), before)


def _cli_cfg(api: str, model: str) -> dict:
    """`main()` 会算出的评审配置指纹：夹具报告必须与它一致才允许打补丁。"""
    return CR.review_config(skip_model=False, api=api, model=model,
                            workflow=CR.PGL.DEFAULT_WORKFLOW,
                            runs=CR.PGL.DEFAULT_RUNS,
                            aggregate=CR.PGL.DEFAULT_AGGREGATE,
                            max_tokens=CR.DEFAULT_REVIEW_MAX_TOKENS,
                            temperature=CR.PGL.DEFAULT_TEMPERATURE,
                            block_lines=CR.DEFAULT_BLOCK_LINES,
                            block_chars=CR.DEFAULT_BLOCK_CHARS)


def _write_report(wd, *, api: str, model: str, **over) -> dict:
    """写一份「配置/讲义都对得上当前稿」的报告，让它能通过前置检查。"""
    doc = wd.report(**over)
    doc["review"]["config"] = {"id": _cli_cfg(api, model)["id"]}
    (wd.path / CR.REPORT_NAME).write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return doc


class AutoPatchRollbackTest(unittest.TestCase):
    """自动修复中的候选稿拆分。只替换模型回调，保留真实验收、分块、报告和原子提交。"""

    BODY = ("\\section{甲}\n$x=0$。\n\n" + "说明。\n" * 20 +
            "\\section{乙}\n$y=0$。\n\n乙节待核实。\n")

    def test_explicit_rebuttal_on_unchanged_manuscript_blocks_automatic_edit(self):
        with _Workdir(_notes(GOOD)) as wd:
            scan = CR.scan_notes(wd.notes)
            item = _err(6, section="第一节", quote="a^2-b^2 = (a-b)(a+b)", reason="右侧符号错误")
            old = wd.report(errors=[item])
            CR.policy.track(old, {})
            withdrawal = dict(item, confirmed=False, state="withdrawn", source_window=[4, 8],
                              defense=dict(decision="defend", proof="L6 右侧展开为 a²+ab-ab-b²=a²-b²"),
                              arbitration=dict(decision="valid", proof="L6 是平方差恒等式，交叉项相消，原式成立"))
            withdrawal.pop("issue_id")
            review = wd.report(errors=[], withdrawn=[withdrawal])
            review["coverage"]["scope"] = {"kind": "full_document"}
            CR.policy.carry(review, old, scan, None)
            issue, = review["confirmed_errors"]
            self.assertEqual(issue["issue_id"], item["issue_id"])
            self.assertEqual(review["status"], "errors")
            self.assertEqual(review["compile_status"], "blocked")
            self.assertEqual(issue["review_conflict"]["arbitration"], withdrawal["arbitration"])
            for number in (1, 3):
                def never(*args):
                    self.fail("有明确反证的原句不应发送给自动改稿")
                plan = CR.prepare_local_patches(notes_path=wd.notes, report=review, scan=scan,
                                                complete=never, repair_round_no=number)
                self.assertFalse(plan["performed"])
                self.assertIn("冲突", plan["refused"][0]["reason"])
            for scope, changed, fields in (
                    ("changed_regions", False, {}), ("full_document", True, {}),
                    ("full_document", False, {"tex_line": 5}),
                    ("full_document", False, {"quote": "(a+b)^2"}),
                    ("full_document", False, {"category": "missing_condition"}),
                    ("full_document", False, {"arbitration": {"decision": "unknown"}}),
                    ("full_document", False, {"defense": {"decision": "defend", "proof": "L7 成立"}})):
                with self.subTest(scope=scope, changed=changed, fields=fields):
                    fresh = wd.report(errors=[], withdrawn=[dict(withdrawal, **fields)])
                    fresh["coverage"]["scope"] = {"kind": scope}
                    if changed:
                        fresh["notes"]["sha256"] = "changed"
                    CR.policy.carry(fresh, old, scan, None)
                    self.assertNotIn("review_conflict", fresh["confirmed_errors"][0])
                    self.assertEqual(fresh["status"], "errors")

    def _run(self, wd, mode):
        args = CR._parser().parse_args([str(wd.path)])
        cfg = dict(_cli_cfg("http://127.0.0.1:1/v1", "mock"), workflow="repeat-and-aggregate", runs=2)
        x, y = (_line_of(wd.notes, s) for s in ("x=0", "y=0"))
        doc = wd.report(errors=[_err(x, quote="x=0", section="甲"), _err(y, quote="y=0", section="乙")],
                        review_status="ok", compile_status="blocked",
                        pending=[dict(quote="乙节待核实", tex_line=y+2, section="乙")])
        doc["review"]["config"] = cfg
        CR.policy.track(doc, {})
        out = wd.path / CR.REPORT_NAME
        CR._write_report(doc, out, markdown=False)
        calls = {"patch": [], "accept": [], "review": []}

        def complete(messages):
            user = messages[-1]["content"]
            if "独立验收员" in messages[0]["content"]:
                issue = json.loads(user)["原问题"]
                calls["accept"].append(issue["quote"])
                decision = "open" if mode == "reject" and len(calls["accept"]) == 6 else "fixed"
                if mode.startswith("wide-") and issue["quote"] == "y=0":
                    decision = "open"
                if mode == "refusal" and len(calls["accept"]) == 4:
                    return json.dumps(dict(decision="open", proof="L28 代入 y=1 后不满足给定的 y=2"))
                return json.dumps(dict(decision=decision, proof="L4 代入验证，等式两边均为 1=1"))
            rows = [r.split("|", 1) for r in user.splitlines() if r.startswith("L") and "|" in r]
            q = "\n".join(r[1] for r in rows)
            target = "x" if "x=0" in q else "y"
            calls["patch"].append(target)
            repaired = calls["patch"].count("y") > 1 and mode != "repeat-rejected"
            rep = q.replace("x=0", "x=1").replace("y=0", "y=2" if repaired else "y=1")
            if mode.startswith("retry-"):
                rep = rep.replace("y=1", "y=2")
                if mode == "retry-changed" and calls["patch"].count("x") == 2:
                    rep = rep.replace("x=1", "x=2")
            if target == "x":
                rep += "\n补充说明。"
            if mode.startswith("wide-"):
                return "<<<TEX\n"+rep+"\n>>>END"
            if mode == "repeat-rejected" and "重写完整例题" in messages[0]["content"]:
                return "<<<TEX\n$y=1$。\n\n乙节待核实。\n>>>END"
            return json.dumps(dict(start_line=int(rows[0][0][1:]), end_line=int(rows[-1][0][1:]),
                                   quote=q, replacement=rep, why="重新计算"))

        def review(payload, **kwargs):
            calls["review"].append(payload["title"])
            quote = "x=1" if mode == "new_error" and len(calls["review"]) == 3 else "y=1"
            bad = next((r for r in payload["lines"] if quote in r["text"]), None)
            if mode == "wide-incomplete":
                raise ValueError("末轮全文复查中断")
            if mode == "incomplete" and len(calls["review"]) == 3:
                raise ValueError("模拟重建稿复查中断")
            findings = [dict(tex_line=bad["line"], quote=quote, category="formula_error",
                             reason="候选引入新错", check="代入得到 1=2", rule="calculation")] if bad else []
            if mode in ("repeat-rejected", "substantive-fix") and bad:
                line = bad["line"]
                findings = [dict(tex_line=line+2, quote="乙节待核实", category="formula_error",
                                 reason=f"L{line} 与 L{line+2} 的定义矛盾", check="代入得到 1=2",
                                 rule="calculation")] if calls["patch"].count("y") == 1 else []
            return dict(status="ok", consensus=findings, pending=[], failures=[],
                        score=dict(value=7, per_run=[7, 7], n_valid=2, n_failed=0))

        kwargs = dict(notes_path=wd.notes, out_path=out, notes_sha=wd.sha(), cfg=cfg,
                      fuse_path=wd.path / "fuse.json", fuse_found=False, fuse_sha="")
        write = CR._write_report
        commit = CR.commit_patch
        def try_commit(prepared, path):
            if mode.startswith("retry-") and len(calls["patch"]) == 2:
                return dict(committed=False, reason="模拟首次提交未成功，正式稿仍为原文")
            return commit(prepared, path)

        with patch.dict(os.environ, L2T_AUTO_PDF="1", CONTENT_REVIEW_PARALLEL="0",
                        L2T_GPU_ECONOMY="0" if mode in ("incomplete", "new_error") else "1"), \
                patch.object(CR, "_make_complete", return_value=(complete, "")), \
                patch.object(CR, "commit_patch", try_commit), \
                patch.object(CR.PGL, "review", review), \
                patch.object(CR, "_write_report", lambda data, p: write(data, p, markdown=False)), \
                redirect_stdout(io.StringIO()):
            if mode in ("rounds", "repeat-rejected", "substantive-fix") or mode.startswith("retry-"):
                rc = CR._auto_repair(args, **kwargs)
            else:
                number = 3 if mode.startswith("wide-") else 0 if mode == "manual" else 1
                rc = CR._patch_main(args, repair_round_no=number, **kwargs)
        self.assertFalse((wd.path / "notes.patch.tex").exists())
        return rc, CR._load_report(out), calls

    def test_recomputed_reading_keeps_original_evidence(self):
        before = r"\tsmarkcopy{1:00:08}{代入计算}\[W=3448.02\]"
        after = r"\tsmarkcopy{1:00:08}{代入计算}\[W=3471.70\]"
        row = dict(t=3610, src="ocr:1", kind="formula", text="W=3448.02J", norm="W=3448.02J", clock="1:00:10")
        cand = dict(quote=before, start=1, section="例", replacement=after)
        self.assertIn("3448.02", CR._missing_source_result(cand, [row]))
        self.assertEqual(CR._patch_evidence_for_cand(cand, {}, [row])[0]["src"], "ocr:1")
        for wrong in (dict(t=0),dict(kind="speech"),dict(text="W=3448.021J"),dict(text="3448.02")):
            self.assertFalse(CR._missing_source_result(cand, [dict(row, **wrong)]))
        self.assertFalse(CR._missing_source_result(dict(cand, replacement="原列3448.02，复算"+after), [row]))
        self.assertFalse(CR._recorded_values(r"\includegraphics{pictures/fig_0088.png}"))

    def test_independent_wide_edits_require_full_recheck(self):
        for mode in ("wide-pass", "wide-incomplete"):
            with self.subTest(mode=mode), _Workdir(_notes(self.BODY)) as wd:
                before = wd.sha()
                rc, doc, calls = self._run(wd, mode)
                self.assertTrue(calls["review"])
                self.assertNotEqual(rc, 0)
                if mode == "wide-incomplete":
                    self.assertEqual(wd.sha(), before)
                    continue
                self.assertTrue(doc["patch"]["partial_commit"])
                self.assertEqual(doc["patch"]["re_review"]["scope"]["kind"], "full_document")
                self.assertIn("x=1", wd.notes.read_text("utf8"))
                self.assertIn("y=0", wd.notes.read_text("utf8"))
                self.assertEqual([e["quote"] for e in doc["confirmed_errors"]], ["y=0"])
                self.assertEqual(doc["status"], "errors")

    def test_new_error_keeps_independent_patch_and_tracks_old_and_new_ids(self):
        with _Workdir(_notes(self.BODY)) as wd:
            y = _line_of(wd.notes, "y=0")
            rc, doc, calls = self._run(wd, "partial")
            self.assertEqual(rc, 1)
            self.assertTrue(doc["patch"]["partial_commit"])
            self.assertEqual(doc["notes"]["sha256"], wd.sha())
            self.assertEqual(doc["patch"]["re_review"]["status"], "pass")
            self.assertEqual(doc["status"], "errors")
            self.assertEqual(doc["compile_status"], "blocked")
            self.assertEqual(doc["coverage"]["scope"]["kind"], "changed_regions")
            self.assertEqual(len(doc["coverage"]["scope"]["regions"]), 1)
            self.assertEqual(calls["accept"], ["x=0", "x=0", "y=0", "y=0"])
            self.assertEqual(doc["reused_blocks"], 1)
            self.assertEqual(wd.notes.read_text(), _notes(self.BODY.replace("$x=0$。", "$x=1$。\n补充说明。")))
            self.assertEqual([(r["issue_id"], r["tex_line"]) for r in doc["confirmed_errors"]], [("ERR-0002", y+1)])
            self.assertEqual(doc["pending"][0]["tex_line"], y+3)
            self.assertEqual([r["state"] for r in doc["issue_history"]],
                             ["resolved", "confirmed", "pending", "candidate_rolled_back"])
            rolled, = doc["candidate_reviews"]
            self.assertEqual(rolled["findings"][0]["issue_id"], "ERR-0004")
            self.assertEqual(rolled["sha256"], doc["attempts"][0]["notes_sha256"])
            self.assertNotEqual(rolled["sha256"], wd.sha())
            self.assertEqual(doc["attempts"][-1]["notes_sha256"], wd.sha())

    def test_next_round_only_retries_reverted_unit(self):
        with _Workdir(_notes(self.BODY)) as wd:
            rc, doc, calls = self._run(wd, "rounds")
            self.assertEqual(rc, 0)
            self.assertEqual(calls["patch"], ["x", "y", "y"])
            self.assertEqual([r["code"] for r in doc["repair_rounds"]], [1, 0])
            self.assertIn("候选引入新错", doc["repair_rounds"][0]["detail"])
            self.assertEqual(doc["confirmed_errors"], [])
            self.assertEqual([r["state"] for r in doc["issue_history"][:2]], ["resolved", "resolved"])
            self.assertIn("y=2", wd.notes.read_text())

    def test_rejected_adjacent_contradiction_cannot_pass_on_later_silence(self):
        for mode in ("repeat-rejected", "substantive-fix"):
            with self.subTest(mode=mode), _Workdir(_notes(self.BODY)) as wd:
                rc, doc, calls = self._run(wd, mode)
                self.assertIn("x=1", wd.notes.read_text())
                if mode == "substantive-fix":
                    self.assertEqual(rc, 0)
                    self.assertIn("y=2", wd.notes.read_text())
                    self.assertEqual(calls["accept"].count("y=0"), 4)
                else:
                    self.assertNotEqual(rc, 0)
                    self.assertIn("y=0", wd.notes.read_text())
                    self.assertEqual(doc["confirmed_errors"][0]["issue_id"], "ERR-0002")
                    self.assertEqual(doc["compile_status"], "blocked")
                    self.assertIn("矛盾", doc["repair_rounds"][1]["detail"])
                    self.assertIn("矛盾", doc["repair_rounds"][2]["detail"])

    def test_rejected_span_is_bound_to_the_changed_unit_and_issue(self):
        with _Workdir(_notes("\\section{计数}\n$x=1$\n相邻说明\n$x=0$\n相邻说明\n")) as wd:
            scan = CR.scan_notes(wd.notes)
            line = _line_of(wd.notes, "x=0")
            staged = dict(scan, lines=list(scan["lines"]))
            staged["lines"][line-1] = "$x=1$"
            unit = dict(start=line, end=line, errors=[0])
            target = _err(line, quote="x=0", section="计数", issue_id="ERR-0001")
            new = _err(line+1, quote="相邻说明", section="计数", severity="A")
            candidate = dict(review_status="ok", confirmed_errors=[new], patch=dict(regions=[unit]))
            spans = list(CR._rejected_spans(scan, staged, candidate, [target]))
            doc = {"candidate_reviews": [dict(rejected_spans=spans)]}
            check = lambda body, issue=target: CR._repeated_contradiction(doc, issue, scan, body, [unit])
            self.assertTrue(check(staged))
            self.assertFalse(check(staged, dict(target, issue_id="ERR-0002")))
            self.assertFalse(check(scan))  # 相邻算例中的同一句不能否定不同的修改。
            staged["lines"][line] = "新说明"
            self.assertFalse(check(staged))

    def test_rebuilt_draft_must_pass_both_acceptance_and_review(self):
        for mode, code in (("reject", 1), ("incomplete", 6), ("new_error", 1)):
            # 乙节与甲节相邻，撤回乙节会改变甲的验收材料，必须重新双验。
            with self.subTest(mode=mode), _Workdir(_notes(self.BODY.replace("说明。\n" * 20, ""))) as wd:
                original = wd.notes.read_bytes()
                rc, doc, calls = self._run(wd, mode)
                self.assertEqual(rc, code)
                self.assertEqual(calls["accept"][-2:], ["x=0", "x=0"])
                self.assertEqual(len(calls["accept"]), 6)
                self.assertFalse(doc["patch"]["committed"])
                self.assertEqual(doc["compile_status"], "blocked")
                self.assertEqual(wd.notes.read_bytes(), original)
                self.assertEqual(len(doc["confirmed_errors"]), 2)
                self.assertEqual(doc["candidate_reviews"][0]["findings"][0]["quote"], "y=1")
                if mode == "new_error":
                    self.assertEqual(len(doc["candidate_reviews"]), 2)
                    self.assertEqual(doc["candidate_reviews"][1]["findings"][0]["quote"], "x=1")

    def test_manual_patch_stays_atomic(self):
        with _Workdir(_notes(self.BODY)) as wd:
            original = wd.notes.read_bytes()
            rc, doc, calls = self._run(wd, "manual")
            self.assertEqual(rc, 1)
            self.assertFalse(doc["patch"]["committed"])
            self.assertEqual(doc["patch"]["re_review"]["scope"]["kind"], "full_document")
            self.assertEqual(len(doc["attempts"]), 1)
            self.assertEqual(wd.notes.read_bytes(), original)

    def test_retry_preserves_real_rejection_and_targets_only_the_same_issue_id(self):
        with _Workdir(_notes(self.BODY)) as wd, patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            rc, doc, calls = self._run(wd, "refusal")
            self.assertEqual(rc, 1)
            self.assertTrue(doc["patch"]["partial_commit"])
            check = doc["patch"]["acceptance"][1]["acceptance"]
            self.assertEqual([v["decision"] for v in check["votes"]], ["fixed", "open"])
            self.assertNotEqual(check["candidate_sha256"], wd.sha())
            guidance = CR._retry_guidance(doc, {"errors": [0]}, "别题的拒因")
            self.assertIn("不满足给定的 y=2", guidance)
            self.assertNotIn("别题的拒因", guidance)
            doc["confirmed_errors"][0]["issue_id"] = "ERR-0099"
            self.assertEqual(CR._retry_guidance(doc, {"errors": [0]}, "无法定位"), "无法定位")

    def test_retry_reuses_only_unchanged_dual_checks_and_clean_review_blocks(self):
        for mode, reused in (("retry-same", 2), ("retry-changed", 1)):
            with self.subTest(mode=mode), _Workdir(_notes(self.BODY)) as wd:
                rc, doc, calls = self._run(wd, mode)
                self.assertEqual(rc, 0)
                self.assertEqual(calls["patch"], ["x", "y", "x", "y"])
                self.assertEqual(len(calls["accept"]), 8 - 2 * reused)
                self.assertEqual(len(calls["review"]), 4 - reused)
                self.assertEqual(doc["repair_rounds"][1]["reused_acceptances"], reused)
                self.assertEqual(doc["attempts"][-1]["reused_blocks"], reused)

    def test_repair_session_invalidated_on_endpoint_or_either_judge_change(self):
        args = CR._parser().parse_args(["."])
        cfg = dict(max_tokens=3000, second_judge="other")
        endpoint = dict(base_url="http://127.0.0.1:1/v1", model="first")
        session = {}
        def make():
            return CR._make_complete(args, cfg, repair_session=session)[0]
        with patch.object(CR.PGL, "resolve_endpoint", return_value=endpoint), \
                patch.object(CR.PGL, "openai_complete", side_effect=lambda *a, **k: lambda m: ""):
            first = make()
            self.assertIs(make(), first)
            for target, key in ((endpoint, "model"), (cfg, "second_judge"), (endpoint, "base_url")):
                session.update(verified={"old": {}}, votes={"old": {}})
                target[key] += "-changed"
                second = make()
                self.assertIsNot(second, first)
                self.assertNotIn("verified", session)
                self.assertNotIn("votes", session)
                first = second

    def test_repair_votes_bind_scope_text_evidence_and_context_without_normalizing(self):
        with _Workdir() as wd, patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            scan = CR.scan_notes(wd.notes)
            blocks = CR.build_blocks(scan)
            cfg = dict(_cli_cfg("http://127.0.0.1:1/v1", "mock"), workflow="repeat-and-aggregate", runs=2)
            votes, calls = {}, []
            def judge(messages):
                calls.append(messages)
                return '{"score":7,"findings":[]}'
            def check(focus=blocks, evidence="原证据", context="L1 前提"):
                ev = [dict(src="ocr:src", kind="text", text=evidence)]
                with patch.object(CR, "attach_evidence", return_value=ev), \
                        patch.object(CR, "_review_context", return_value=context):
                    report = CR.run_review(scan, [], cfg=cfg, complete=judge, blocks=focus, repair_votes=votes)
                self.assertEqual(report["review_status"], "ok")
                return report["per_block"][0]["reused"]
            self.assertFalse(check())
            self.assertTrue(check())
            self.assertFalse(check(focus=None))
            self.assertFalse(check(evidence="改后证据"))
            self.assertFalse(check(context="L2 前提"))
            self.assertFalse(check(focus=[dict(blocks[0], section_line=99)]))
            self.assertEqual(len(calls), 10)
            judge.second_judge = lambda messages: judge(messages)
            self.assertFalse(check())
            self.assertTrue(check())
            self.assertEqual(len(calls), 12)

    def test_acceptance_keeps_distinct_evidence_and_hides_prior_verdict(self):
        original = dict(_err(), check="计算甲", counterexample="反例乙", defense={"proof": "辩护丙"},
                        arbitration={"proof": "仲裁丁"}, acceptance={"votes": [{"decision": "open"}]},
                        independent_votes=2)
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            target = CR._acceptance_issue(original)
            for name in ("check", "counterexample", "defense", "arbitration", "evidence", "quote"):
                self.assertEqual(target[name], original[name])
            self.assertNotIn("acceptance", target)
            self.assertNotIn("independent_votes", target)
            self.assertNotIn("counterexample", CR._acceptance_issue(dict(original, counterexample="计算甲")))
            self.assertIn("acceptance", original)

    def test_rollback_closes_over_context_joint_transactions_and_shared_errors(self):
        applied = [dict(start=n, end=n, replacement="x", tx_group=group, errors=errors)
                   for n, group, errors in [(2, "", [0]), (6, "g", [1]), (30, "g", [2]),
                                            (35, "", [3]), (60, "", [3, 4]), (90, "", [5])]]
        prepared = dict(applied=applied, regions=LP.shifted_ranges(applied))
        ranges = [dict(start=a, end=b) for a, b in [(1, 14), (22, 43), (52, 68), (82, 98)]]
        self.assertEqual(CR._rollback_indices(prepared, ranges, [dict(tex_line=1)]), set(range(5)))
        self.assertFalse(CR._rollback_indices(prepared, ranges, [dict(tex_line=15)]))
        self.assertFalse(CR._rollback_indices(prepared, ranges[:-1], [dict(tex_line=1)]))


class CliPatchFlowTest(unittest.TestCase):
    """``--patch`` 的端到端：复查通过才提交，复查不过保留原稿。

    端点故意指向死地址（``127.0.0.1:1``）：走的是真实的「补丁失败」分支，
    没有任何跳过前置检查的旁路开关。
    """

    API = "http://127.0.0.1:1/v1"

    def _args(self, wd, *extra):
        return [str(wd.path), "--patch", "--api", self.API,
                "--model", "mock", "--review-retries", "1",
                "--review-timeout", "5", *extra]

    def test_review_failure_keeps_original_tex(self):
        with _Workdir() as wd:
            _write_report(wd, api=self.API, model="mock")
            before = wd.notes.read_bytes()
            old_pdf = wd.path / "build" / "notes.pdf"
            old_pdf.parent.mkdir(parents=True)
            old_pdf.write_bytes(b"%PDF-1.5 old\n")
            buf = io.StringIO()
            with redirect_stdout(buf), redirect_stderr(io.StringIO()):
                # 端点连不上：补丁阶段就失败，绝不能碰正式 TeX
                rc = CR.main(self._args(wd))
            self.assertIn(rc, (4, 5), buf.getvalue())
            self.assertEqual(wd.notes.read_bytes(), before)
            self.assertEqual(old_pdf.read_bytes(), b"%PDF-1.5 old\n")
            self.assertFalse((wd.path / "notes.patch.tex").exists())
            # 被拒的事实要落进报告（下一轮续跑能看出为什么没改稿）
            rep = json.loads((wd.path / CR.REPORT_NAME).read_text(encoding="utf-8"))
            self.assertFalse(rep["patch"]["committed"])
            self.assertIn("打补丁", rep["patch"]["commit_reason"])


class StagedCleanupTest(unittest.TestCase):
    """暂存文件归 Python 所有：失败只清自己写的，不碰正式 TeX。"""

    def test_refused_run_leaves_no_staged_files(self):
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            before = wd.notes.read_bytes()
            prepared = CR.prepare_local_patches(
                notes_path=wd.notes, report=wd.report(), scan=scan,
                complete=lambda m: "不是 JSON")
            self.assertFalse(prepared["performed"])
            CR._discard_staged(wd.notes)
            self.assertFalse((wd.path / "notes.patch.tex").exists())
            self.assertFalse((wd.path / "notes.patch.json").exists())
            self.assertEqual(wd.notes.read_bytes(), before)

    def test_discard_never_touches_notes_tex(self):
        with _Workdir() as wd:
            before = wd.notes.read_bytes()
            (wd.path / "notes.patch.tex").write_bytes(b"garbage")
            (wd.path / "notes.patch.json").write_text("{}", encoding="utf-8")
            CR._discard_staged(wd.notes)
            self.assertFalse((wd.path / "notes.patch.tex").exists())
            self.assertEqual(wd.notes.read_bytes(), before)

    def test_patch_cli_failure_keeps_bytes_and_no_staged(self):
        """端点不可用：正式 TeX 一字节不变，且不留下暂存文件。"""
        with _Workdir() as wd:
            _write_report(wd, api="http://127.0.0.1:1/v1", model="mock")
            before = wd.notes.read_bytes()
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc = CR.main([str(wd.path), "--patch", "--api",
                              "http://127.0.0.1:1/v1", "--model", "mock",
                              "--review-retries", "1", "--review-timeout", "3"])
            self.assertIn(rc, (4, 5))
            self.assertEqual(wd.notes.read_bytes(), before)
            self.assertFalse((wd.path / "notes.patch.tex").exists())
            self.assertFalse((wd.path / "notes.patch.json").exists())


class RefusalMarkdownTest(unittest.TestCase):
    """补丁被拒时 md 必须换成「本次被拒」，且不许把退出码 5 变成异常。"""

    def test_minimal_report_still_gets_refusal_markdown(self):
        """旧/最小报告缺 Markdown 渲染字段也不能抛（回归 KeyError: mode）。"""
        with _Workdir() as wd:
            # 只有 refuse 分支会用到的最少字段，没有 coverage.review.mode 等
            doc = {"status": "errors", "generated_at": "2026-01-01T00:00:00+08:00",
                   "notes": {"path": str(wd.notes), "sha256": wd.sha(), "lines": 5},
                   "confirmed_errors": [], "pending": [],
                   "coverage": {"review": {"status": "ok"}}}
            doc["patch"] = {"scope": "local_patch", "committed": False,
                            "commit_reason": "补丁被拒：定位不唯一"}
            out = wd.path / CR.REPORT_NAME
            out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                CR._write_refusal_report(doc, out)     # 不抛就是通过
            md = (wd.path / CR.MARKDOWN_NAME).read_text(encoding="utf-8")
            self.assertIn("局部纠错被拒", md)
            self.assertIn("定位不唯一", md)
            # JSON 也必须带上这次的拒绝记录
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(saved["patch"]["committed"])
            self.assertIn("定位不唯一", saved["patch"]["commit_reason"])

    def test_full_report_renders_patch_section(self):
        """正常报告仍走完整渲染（不因兜底而退化成摘要）。"""
        with _Workdir() as wd:
            doc = wd.report()
            doc.update({"attempt_count": 1, "rewrite": {"performed": False},
                        "pending_truncated": 0})
            doc["coverage"].update({
                "engine": CR.PGL.SCHEMA,
                "blocks": {"total": 1, "reviewed": 1, "failed": 0, "lines": 5,
                           "lecture_lines": 5,
                           "chunking": {"max_lines": 80, "max_chars": 6000}},
                "evidence": {"available": False, "matched_blocks": 0,
                             "note": "没有可用 fuse.json"},
                "scope": {"kind": "full_document", "note": "全文分块评审"},
                "not_covered": [],
            })
            doc["coverage"]["review"].update({
                "mode": "local", "workflow": "decompose-then-judge", "runs": 2,
                "aggregate": "consensus", "model": "mock", "config_id": "cfg",
                "reason": ""})
            doc["fuse"] = {"path": "", "found": False, "sha256": ""}
            doc["patch"] = {"scope": "local_patch", "committed": False,
                            "commit_reason": "补丁被拒：行号超出正文边界"}
            out = wd.path / CR.REPORT_NAME
            out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            with redirect_stderr(io.StringIO()):
                CR._write_refusal_report(doc, out)
            md = (wd.path / CR.MARKDOWN_NAME).read_text(encoding="utf-8")
            self.assertIn("## 局部纠错（不是全文重写）", md)
            self.assertIn("行号超出正文边界", md)


class ReportScopeTest(unittest.TestCase):
    """局部复查必须如实标注覆盖范围，且不能当作「全文已检查」复用。"""

    def test_changed_regions_scope_is_not_reusable(self):
        with _Workdir() as wd:
            cfg = {"id": "cfg"}
            doc = wd.report(errors=[], status="pass")
            doc["coverage"]["scope"] = {"kind": "changed_regions"}
            res = CR.verdict(doc, cfg=cfg, notes_sha=wd.sha(), fuse_sha="",
                             fuse_found=False)
            self.assertFalse(res["reusable"])
            self.assertTrue(any("改动区域" in r for r in res["reasons"]))
            word = CR.report_status_word(doc, cfg=cfg, notes_sha=wd.sha(),
                                         fuse_sha="", fuse_found=False)
            self.assertEqual(word, "pass")

    def test_full_document_scope_can_be_reused(self):
        with _Workdir() as wd:
            cfg = {"id": "cfg"}
            doc = wd.report(errors=[], status="pass")
            doc["coverage"]["scope"] = {"kind": "full_document"}
            res = CR.verdict(doc, cfg=cfg, notes_sha=wd.sha(), fuse_sha="",
                             fuse_found=False)
            self.assertTrue(res["reusable"], res["reasons"])

    def test_plan_ranges_merges_two_and_three_overlapping_errors(self):
        """同一段落内有 2 个或 3 个错误合并时，不得因 list 进 set 崩溃。"""
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            line_no = scan["body_start"] + 2
            errors = [
                {"tex_line": line_no, "quote": scan["lines"][line_no - 1].strip(), "category": "formula_error"},
                {"tex_line": line_no, "quote": scan["lines"][line_no - 1].strip(), "category": "proof_gap"},
                {"tex_line": line_no, "quote": scan["lines"][line_no - 1].strip(), "category": "missing_condition"},
            ]
            plan = LP.plan_ranges(scan, errors)
            self.assertEqual(len(plan["candidates"]), 1)
            self.assertEqual(plan["candidates"][0]["errors"], [0, 1, 2])

    def test_partial_commit_applies_clean_region_and_rolls_back_dirty_region(self):
        """按区局部提交：只落盘复查通过的补丁，回滚仍有错误的区域，且范围外字节不变。"""
        body = (
            "\\section{第一节}\n"
            "第一句有错：$a^2-b^2=(a+b)^2$。\n"
            "中间保持不变。\n"
            "\\section{第二节}\n"
            "第二句有错：$x=-\\pm 2$。\n"
            "结尾保持不变。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l1 = _line_of(wd.notes, "a^2-b^2")
            l2 = _line_of(wd.notes, "x=-\\pm 2")
            scan = CR.scan_notes(wd.notes)
            doc = wd.report(errors=[
                _err(line=l1, quote="$a^2-b^2=(a+b)^2$"),
                _err(line=l2, quote="$x=-\\pm 2$"),
            ])

            def fake_complete(msgs):
                user = msgs[-1]["content"]
                rows = [r.split("|", 1) for r in user.split("\n") if r.startswith("L") and "|" in r]
                s, e = int(rows[0][0][1:]), int(rows[-1][0][1:])
                q = "\n".join(r[1] for r in rows)
                rep = q.replace("(a+b)^2", "(a-b)(a+b)").replace("-\\pm", "\\pm")
                return json.dumps({"start_line": s, "end_line": e,
                                   "quote": q, "replacement": rep, "why": "fix"},
                                  ensure_ascii=False)

            prep = CR.prepare_local_patches(
                notes_path=wd.notes, report=doc, scan=scan, complete=fake_complete)
            self.assertTrue(prep["performed"])
            self.assertEqual(len(prep["applied"]), 2)
            # 模拟：第一节复查干净，第二节复查仍有错误
            focus_blocks = [
                {"lines": [{"line": l1, "text": ""}]},
                {"lines": [{"line": l2, "text": ""}]},
            ]
            clean, rolled = CR._partition_clean_patches(
                prep, focus_blocks, [{"tex_line": l2}])
            self.assertEqual(len(clean), 1)
            self.assertEqual(len(rolled), 1)
            res = CR.commit_partial_patches(prep, clean, wd.notes)
            self.assertTrue(res["committed"])
            final_text = wd.notes.read_text(encoding="utf-8")
            self.assertIn("(a-b)(a+b)", final_text)
            self.assertIn("x=-\\pm 2", final_text)  # 第二节被回滚，保留原稿

    def test_repair_failed_patches_generates_fixed_patch_with_feedback(self):
        """局部复查失败的补丁可通过 _repair_failed_patches 带反馈定向二次修补。"""
        with _Workdir() as wd:
            scan = CR.scan_notes(wd.notes)
            doc = wd.report()
            prep = CR.prepare_local_patches(
                notes_path=wd.notes, report=doc, scan=scan, complete=_good_complete)
            self.assertTrue(prep["performed"])
            ap = prep["applied"][0]
            focus_blocks = [{"lines": [{"line": ap["start"], "text": ""}]}]
            seen_prompt = {}

            def repair_complete(msgs):
                seen_prompt["user"] = msgs[-1]["content"]
                return json.dumps({
                    "start_line": ap["start"], "end_line": ap["end"],
                    "quote": ap["quote"],
                    "replacement": ap["replacement"] + "\n% repaired",
                    "why": "按复查意见补全",
                }, ensure_ascii=False)

            clean, repaired, still_rolled = CR._repair_failed_patches(
                prepared=prep, scan=scan, focus_blocks=focus_blocks,
                confirmed_errors=[{"tex_line": ap["start"], "category_label": "证明跳步",
                                   "reason": "缺少区间长度趋于0的说明", "check": "(b-a)/2^n < delta"}],
                complete=repair_complete,
            )
            self.assertEqual(len(clean), 0)
            self.assertEqual(len(repaired), 1)
            self.assertEqual(len(still_rolled), 0)
            self.assertIn("缺少区间长度趋于0的说明", seen_prompt["user"])
            self.assertIn("% repaired", repaired[0]["replacement"])

    def test_plan_ranges_expands_to_theorem_premise_and_cited_line(self):
        """定理结论报错但前提在前面行（隔着 enumerate/空行）时，应把前提行一并纳入可改范围。"""
        body = (
            "\\section{扩域与不可约多项式}\n"
            "\\begin{theorem}\n"
            "设 $A$ 是 $n$ 阶矩阵，$f$ 是最小零化多项式。\n"
            "\\begin{enumerate}\n"
            "\\item $F[A]$ 的维数为 $n$。\n"
            "\\item 非零元均可逆。\n"
            "\\end{enumerate}\n"
            "\\end{theorem}\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_thm = _line_of(wd.notes, "\\begin{theorem}")
            l_prem = _line_of(wd.notes, "最小零化多项式")
            l_c1 = _line_of(wd.notes, "维数为 $n$")
            l_c2 = _line_of(wd.notes, "非零元均可逆")
            scan = CR.scan_notes(wd.notes)
            errors = [
                _err(line=l_c1, quote="$F[A]$ 的维数为 $n$。",
                     category="missing_condition",
                     reason=f"定理前提（L{l_prem}）缺少 $\\deg f=n$"),
                _err(line=l_c2, quote="非零元均可逆。",
                     category="missing_condition",
                     reason="定理前提缺少 $\\deg f=n$"),
            ]
            plan = LP.plan_ranges(scan, errors)
            self.assertEqual(len(plan["candidates"]), 1)
            cand = plan["candidates"][0]
            self.assertLessEqual(cand["start"], l_thm)
            self.assertLessEqual(cand["start"], l_prem)
            self.assertGreaterEqual(cand["end"], l_c2)
            self.assertIn("最小零化多项式", cand["quote"])

    def test_underline_can_distinguish_a_tail_bound_from_the_sequence(self):
        block = {"lines": [
            {"line":1,"text":r"\underline{a}_n\le a_n\le\overline{a}_n"},
            {"line":2,"text":r"\underline{a_{n+1}}=\inf_{k\ge n+1}a_k"},
            {"line":3,"text":r"\underline{a}_n+\underline{\hspace{1cm}}"},
        ]}
        hits = CR._find_unnecessary_underlines(block)
        self.assertEqual([h["tex_line"] for h in hits],[3])
        self.assertIn("占位",hits[0]["reason"])

    def test_find_unnecessary_underlines_flags_emphasis_and_blank_keeps_underbrace(self):
        """06b 确定性检查应报出强调下划线与空白占位下划线，同时放行 \\underbrace 与 \\underline{\\lim}。"""
        block = {
            "lines": [
                {"line": 776, "text": r"f_2(x)=\underline{g_1(x)\cdots g_s(x)}"},
                {"line": 780, "text": r"\underbrace{a+\cdots+a}_{n} + \underline{\lim} a_n"},
                {"line": 914, "text": r"f'L=\frac{g_1(x)\cdots g_l(x)}{\underline{\hspace{2cm}}}"},
            ]
        }
        hits = CR._find_unnecessary_underlines(block)
        self.assertEqual([h["tex_line"] for h in hits], [776, 914])
        self.assertIn("强调下划线", hits[0]["reason"])
        self.assertIn("空白下划线占位", hits[1]["reason"])

    def test_validate_accepts_expanded_range_with_blank_and_comment_lines(self):
        """回归信物/6：扩展/合并后的范围含空行或注释行时，模型返回 cand 起止行必须通过对齐校验。"""
        body = (
            "\\section{最小多项式}\n"
            "\\begin{theorem}\n"
            "设 $f(x)$ 是 $A$ 的最小零化多项式。\n"
            "\n"
            "% 下面列出结论\n"
            "\\begin{enumerate}\n"
            "\\item $F[A]$ 的维数为 $n$。\n"
            "\\end{enumerate}\n"
            "\\end{theorem}\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_c1 = _line_of(wd.notes, "维数为 $n$")
            scan = CR.scan_notes(wd.notes)
            errors = [_err(line=l_c1, quote="$F[A]$ 的维数为 $n$。",
                           category="missing_condition",
                           reason="定理前提缺少 $\\deg f=n$")]
            plan = LP.plan_ranges(scan, errors)
            self.assertEqual(len(plan["candidates"]), 1)
            cand = plan["candidates"][0]
            self.assertIn("\n\n", cand["quote"])
            self.assertTrue(LP._aligned(scan, cand, cand["start"], cand["end"]))
            fixed = cand["quote"].replace("最小零化多项式。", "次数为 $n$ 的最小零化多项式。")
            patch = LP.validate(scan, cand, {
                "start_line": cand["start"],
                "end_line": cand["end"],
                "quote": cand["quote"],
                "replacement": fixed,
                "why": "补齐定理前提 $\\deg f=n$",
            })
            self.assertEqual(patch["start"], cand["start"])
            self.assertEqual(patch["end"], cand["end"])

    def test_validate_still_rejects_partial_split_of_multiline_unit(self):
        """安全底线：仍必须拒绝把多行 equation 环境从中间截断的补丁。"""
        body = (
            "\\section{公式}\n"
            "\\begin{equation}\n"
            "a^2 - b^2 = (a+b)^2\n"
            "\\end{equation}\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_eq = _line_of(wd.notes, "a^2 - b^2")
            scan = CR.scan_notes(wd.notes)
            plan = LP.plan_ranges(scan, [_err(line=l_eq, quote="a^2 - b^2 = (a+b)^2")])
            cand = plan["candidates"][0]
            with self.assertRaises(LP.PatchError) as ctx:
                LP.validate(scan, cand, {
                    "start_line": l_eq,
                    "end_line": l_eq,
                    "quote": "a^2 - b^2 = (a+b)^2",
                    "replacement": "a^2 - b^2 = (a-b)(a+b)",
                    "why": "只改中间一行",
                })
            self.assertIn("截断了多行单元", str(ctx.exception))

    def test_plan_ranges_unlimited_by_default_and_optional_cap(self):
        """默认取消 MAX_PATCHES 硬截断（8 处错误全部生成 candidate），显式传 max_patches 时才顺延。"""
        blocks = ["\\section{多处公式}\n"]
        for i in range(1, 9):
            blocks.append(f"第{i}式 $x_{i} + 1 = x_{i} + 2$。\n\n")
        with _Workdir(_notes("".join(blocks))) as wd:
            scan = CR.scan_notes(wd.notes)
            errs = []
            for i in range(1, 9):
                ln = _line_of(wd.notes, f"第{i}式")
                errs.append(_err(line=ln, quote=f"x_{i} + 1 = x_{i} + 2"))
            plan_all = LP.plan_ranges(scan, errs)
            self.assertEqual(len(plan_all["candidates"]), 8)
            self.assertEqual(plan_all["deferred"], [])
            plan_cap = LP.plan_ranges(scan, errs, max_patches=3)
            self.assertEqual(len(plan_cap["candidates"]), 3)
            self.assertEqual(len(plan_cap["deferred"]), 5)

    def test_prepare_local_patches_injects_fuse_evidence_and_symbol_ledger(self):
        """局部纠错提示词应自动携带前文符号账本与 fuse.json 文本证据（ASR+板书），且不碰图片。"""
        body = (
            "\\section{预备定义}\n"
            "\\begin{definition}\n"
            "记 $D(a,b) = a^2 - b^2$ 为实数 $a, b$ 的平方差。\n"
            "\\end{definition}\n\n"
            "\\section{平方差}\n"
            "设 $a, b \\in \\mathbb{R}$ 为任意实数。\n\n"
            "由恒等式可得 $a^2 - b^2 = (a+b)^2$。\n"
        )
        fuse = {
            "sections": [{
                "id": 1, "title": "平方差", "t_start": 0.0, "t_end": 120.0,
                "blocks": [
                    {"kind": "speech", "src": "asr:u0001", "t": 12.0,
                     "text": "注意右边是 a 减 b 乘以 a 加 b，不是完全平方。"},
                    {"kind": "formula", "src": "ocr:B001L001", "t": 15.0,
                     "text": "a^2 - b^2 = (a-b)(a+b)"},
                ],
            }]
        }
        with _Workdir(_notes(body)) as wd:
            l_bad = _line_of(wd.notes, "(a+b)^2")
            scan = CR.scan_notes(wd.notes)
            index = CR.build_evidence_index(fuse)
            seen_prompts: list[str] = []

            def fake_complete(msgs):
                seen_prompts.append(msgs[-1]["content"])
                return json.dumps({
                    "start_line": l_bad, "end_line": l_bad,
                    "quote": "由恒等式可得 $a^2 - b^2 = (a+b)^2$。",
                    "replacement": "由恒等式可得 $a^2 - b^2 = (a-b)(a+b)$。",
                    "why": "按语音讲解修正为平方差",
                }, ensure_ascii=False)

            rep = {"confirmed_errors": [_err(line=l_bad, quote="a^2 - b^2 = (a+b)^2")]}
            prep = CR.prepare_local_patches(
                notes_path=wd.notes, report=rep, scan=scan,
                complete=fake_complete, index=index,
            )
            self.assertTrue(prep["performed"], prep.get("reason"))
            self.assertEqual(len(seen_prompts), 1)
            self.assertIn("讲课文本证据", seen_prompts[0])
            self.assertIn("不是完全平方", seen_prompts[0])
            self.assertIn("前文符号与定理账本", seen_prompts[0])

    def test_validate_ignores_trivial_context_lines_and_blocks_multiline_lineno_prefix(self):
        """上下文含短通用行/纯结构行时不得误杀，但抄入真实长句或次行带 L123| 前缀必须拦截。"""
        body = (
            "\\section{测试}\n"
            "\\[\n"
            "x_0 = 1\n"
            "\\]\n"
            "这是上下文里独有的一整句长说明文字，绝对不应该被搬进补丁。\n\n"
            "由恒等式可得 $a^2 - b^2 = (a+b)^2$。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_bad = _line_of(wd.notes, "(a+b)^2")
            scan = CR.scan_notes(wd.notes)
            plan = LP.plan_ranges(scan, [_err(line=l_bad, quote="a^2 - b^2 = (a+b)^2")])
            cand = plan["candidates"][0]

            # 1) 合法新增 \[ ... \]（上下文也有 \[ / \]），不应误判抄袭上下文
            p = LP.validate(scan, cand, {
                "start_line": l_bad, "end_line": l_bad,
                "quote": cand["quote"],
                "replacement": "由恒等式可得：\n\\[\na^2 - b^2 = (a-b)(a+b)\n\\]",
                "why": "改为行间公式并修正右边",
            })
            self.assertIn("(a-b)(a+b)", p["replacement"])

            # 2) 抄入上下文真实长句 → 必须拒绝
            with self.assertRaises(LP.PatchError) as ctx_err:
                LP.validate(scan, cand, {
                    "start_line": l_bad, "end_line": l_bad,
                    "quote": cand["quote"],
                    "replacement": (
                        "这是上下文里独有的一整句长说明文字，绝对不应该被搬进补丁。\n"
                        "由恒等式可得 $a^2 - b^2 = (a-b)(a+b)$。"
                    ),
                    "why": "误搬上下文",
                })
            self.assertIn("只读上下文", str(ctx_err.exception))

            # 3) 第 2 行带 L<行号>| 前缀 → 必须拒绝
            with self.assertRaises(LP.PatchError) as prefix_err:
                LP.validate(scan, cand, {
                    "start_line": l_bad, "end_line": l_bad,
                    "quote": cand["quote"],
                    "replacement": "第一行正常\nL12|由恒等式可得 $a^2 - b^2 = (a-b)(a+b)$。",
                    "why": "次行带行号前缀",
                })
            self.assertIn("行号前缀", str(prefix_err.exception))

    def test_repair_failed_patches_stops_noop_duplicate_replacement(self):
        """二次修补若与上一版未通过的 replacement 实质相同，应直接止损回滚。"""
        body = (
            "\\section{平方差}\n"
            "由恒等式可得 $a^2 - b^2 = (a+b)^2$。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_bad = _line_of(wd.notes, "(a+b)^2")
            scan = CR.scan_notes(wd.notes)
            orig = "由恒等式可得 $a^2 - b^2 = (a+b)^2$。"
            prev_rep = "由恒等式可得 $a^2 - b^2 = (a-b)^2$。"
            prepared = {
                "applied": [{
                    "start": l_bad, "end": l_bad, "quote": orig,
                    "replacement": prev_rep, "why": "第一版", "errors": [0], "kind": "paragraph",
                }],
                "regions": [{"start": l_bad, "end": l_bad, "old_start": l_bad, "old_end": l_bad, "errors": [0]}],
            }
            focus = [{"lines": [{"line": l_bad, "text": prev_rep}]}]
            errs = [_err(line=l_bad, quote="a^2 - b^2 = (a-b)^2")]

            def noop_complete(msgs):
                return json.dumps({
                    "start_line": l_bad, "end_line": l_bad,
                    "quote": orig, "replacement": prev_rep, "why": "原样复读",
                }, ensure_ascii=False)

            clean, repaired, rolled = CR._repair_failed_patches(
                prepared=prepared, scan=scan, focus_blocks=focus,
                confirmed_errors=errs, complete=noop_complete,
            )
            self.assertEqual(clean, [])
            self.assertEqual(repaired, [])
            self.assertEqual(len(rolled), 1)
            self.assertIn("实质相同", rolled[0]["reason"])

    def test_prepare_local_patches_parallel_remote_preserves_order(self):
        """远端 HTTP 多候选并发打补丁应保序产出且线程安全。"""
        body = (
            "\\section{多处}\n"
            "第一式 $a^2-b^2=(a+b)^2$。\n\n"
            "第二式 $c^2-d^2=(c+d)^2$。\n\n"
            "第三式 $e^2-f^2=(e+f)^2$。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l1 = _line_of(wd.notes, "第一式")
            l2 = _line_of(wd.notes, "第二式")
            l3 = _line_of(wd.notes, "第三式")
            scan = CR.scan_notes(wd.notes)
            errs = [
                _err(line=l1, quote="a^2-b^2=(a+b)^2"),
                _err(line=l2, quote="c^2-d^2=(c+d)^2"),
                _err(line=l3, quote="e^2-f^2=(e+f)^2"),
            ]

            def parallel_complete(msgs):
                u = msgs[-1]["content"]
                if f"\nL{l1}|第一式" in u:
                    return json.dumps({"start_line": l1, "end_line": l1,
                                       "quote": "第一式 $a^2-b^2=(a+b)^2$。",
                                       "replacement": "第一式 $a^2-b^2=(a-b)(a+b)$。", "why": "fix1"})
                if f"\nL{l2}|第二式" in u:
                    return json.dumps({"start_line": l2, "end_line": l2,
                                       "quote": "第二式 $c^2-d^2=(c+d)^2$。",
                                       "replacement": "第二式 $c^2-d^2=(c-d)(c+d)$。", "why": "fix2"})
                return json.dumps({"start_line": l3, "end_line": l3,
                                   "quote": "第三式 $e^2-f^2=(e+f)^2$。",
                                   "replacement": "第三式 $e^2-f^2=(e-f)(e+f)$。", "why": "fix3"})

            parallel_complete.is_remote_http = True
            prep = CR.prepare_local_patches(
                notes_path=wd.notes, report={"confirmed_errors": errs},
                scan=scan, complete=parallel_complete,
            )
            self.assertTrue(prep["performed"], prep.get("reason"))
            self.assertEqual([p["start"] for p in prep["applied"]], [l1, l2, l3])

    def test_cascade_merge_combines_adjacent_display_derivation_but_keeps_separate_paragraphs(self):
        """同推导链内紧邻/近邻含行间公式的级联错误应合并为一个候选区；空行隔开的独立段落保持拆分。"""
        body = (
            "\\section{级联推导}\n"
            "\\begin{equation}\n"
            "a^2 - b^2 = (a+b)^2\n"
            "\\end{equation}\n\n"
            "由此立即推出 $a^2 - b^2 > 0$ 恒成立。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l1 = _line_of(wd.notes, "(a+b)^2")
            l2 = _line_of(wd.notes, "由此立即推出")
            scan = CR.scan_notes(wd.notes)
            errs = [
                _err(line=l1, quote="a^2 - b^2 = (a+b)^2"),
                _err(line=l2, quote="a^2 - b^2 > 0"),
            ]
            plan = LP.plan_ranges(scan, errs)
            self.assertEqual(len(plan["candidates"]), 1)
            cand = plan["candidates"][0]
            self.assertEqual(cand["kind"], "merged")
            self.assertEqual(cand["errors"], [0, 1])

    def test_category_repair_guidance_and_role_relabeling_retry(self):
        """按错误类型注入专修指令，且重试时采用 Role-Relabeling（不含 assistant 角色）。"""
        body = (
            "\\section{平方差}\n"
            "由恒等式可得 $a^2 - b^2 = (a+b)^2$。\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_bad = _line_of(wd.notes, "(a+b)^2")
            scan = CR.scan_notes(wd.notes)
            seen_msgs: list[list[dict]] = []

            def retry_complete(msgs):
                seen_msgs.append(msgs)
                if len(seen_msgs) == 1:
                    # 故意漏写正确 quote 触发校验失败与重试
                    return json.dumps({
                        "start_line": l_bad, "end_line": l_bad,
                        "quote": r"写歪的引文（含 10\% 的误差、%s 和 %d）",
                        "replacement": "由恒等式可得 $a^2 - b^2 = (a-b)(a+b)$。",
                        "why": "first try",
                    }, ensure_ascii=False)
                return json.dumps({
                    "start_line": l_bad, "end_line": l_bad,
                    "quote": "由恒等式可得 $a^2 - b^2 = (a+b)^2$。",
                    "replacement": "由恒等式可得 $a^2 - b^2 = (a-b)(a+b)$。",
                    "why": "取 a=2,b=1：左 3 右 3",
                }, ensure_ascii=False)

            retry_complete.is_remote_http = True
            prep = CR.prepare_local_patches(
                notes_path=wd.notes,
                report={"confirmed_errors": [_err(line=l_bad, quote="a^2 - b^2 = (a+b)^2")]},
                scan=scan, complete=retry_complete,
            )
            self.assertTrue(prep["performed"], prep.get("reason"))
            self.assertEqual(len(seen_msgs), 2)
            # 1) 按错误类型专修要求出现在首次提示中
            self.assertIn("formula_error 专修", seen_msgs[0][-1]["content"])
            # 2) 重试提示不含 assistant 角色（Role-Relabeling 打破自我锚定）
            roles = [m["role"] for m in seen_msgs[1]]
            self.assertEqual(roles, ["system", "user"])
            self.assertIn("待修正的外部草稿", seen_msgs[1][-1]["content"])
            self.assertIn("10", seen_msgs[1][-1]["content"])
            self.assertIn("% 的误差、%s 和 %d", seen_msgs[1][-1]["content"])

    def test_validate_allows_quote_whitespace_normalization_and_boundary_env(self):
        """行号范围合法时，quote 允许细微空白差异；切片贴在 enumerate 结束边界时按全文配平校验。"""
        body = (
            "\\section{枚举测试}\n"
            "\\begin{enumerate}\n"
            "\\item 第一条正确。\n"
            "\\item 第二条算错：$1+1=3$。\n"
            "\\end{enumerate}\n"
        )
        with _Workdir(_notes(body)) as wd:
            l_item = _line_of(wd.notes, "1+1=3")
            l_end = _line_of(wd.notes, "\\end{enumerate}")
            scan = CR.scan_notes(wd.notes)
            cand = {
                "start": l_item, "end": l_end,
                "quote": "\n".join(scan["lines"][l_item - 1:l_end]),
                "errors": [0], "kind": "paragraph",
                "context_before": [], "context_after": [],
            }
            # 1) 精确逐字 quote 且切片包含 \end{enumerate} 时整篇配平应放行
            res = LP.validate(scan, cand, {
                "start_line": l_item, "end_line": l_end,
                "quote": cand["quote"],
                "replacement": "\\item 第二条修正：$1+1=2$。\n\\end{enumerate}",
                "why": "1+1=2",
            })
            self.assertEqual(res["start"], l_item)
            self.assertEqual(res["end"], l_end)

            # 2) 若 replacement 自己多写了一个多余的 \end{enumerate} 破坏全文配平，仍必须拒绝
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": l_item, "end_line": l_end,
                    "quote": cand["quote"],
                    "replacement": "\\item 第二条修正：$1+1=2$。\n\\end{enumerate}\n\\end{enumerate}",
                    "why": "bad env",
                })


class DelimitedAndSubstringPatchTest(unittest.TestCase):
    """零转义定界块协议、严格唯一子串替换与控制字符拦截的 12 项回归测试。"""

    LONG_LINE = (
        "\\tsmarkcopy{42:25}{本节用全微分与代入求导两种方法处理隐函数求导问题。}"
        "\\tsmarkcopy{42:25}{对圆方程 $x^2+y^2-1=0$，由 $x\\,dx+y\\,dy=0$ 得 $y\\neq 0$ 时 $\\dfrac{dy}{dx}=-\\dfrac{x}{y}$。}"
        "\\tsmarkcopy{42:27}{对 $-y^3+2e^y=x^2$，全微分给出 $f'(x)=\\dfrac{x}{e^y-y}$;将 $y=f(x)$ 代入可得相同结果。}"
    )

    def _scan_one_line(self, td: str, line_text: str):
        p = Path(td) / "notes.tex"
        src = "\\documentclass{ctexart}\n\\begin{document}\n" + line_text + "\n\\end{document}\n"
        p.write_text(src, encoding="utf-8")
        scan = CR.scan_notes(p)
        cand = {
            "start": 3, "end": 3, "quote": line_text,
            "errors": [0], "kind": "paragraph",
            "context_before": [], "context_after": [],
        }
        return p, scan, cand

    def test_parse_delimited_block_preserves_latex_backslashes(self):
        raw = (
            "START_LINE: 445\n"
            "END_LINE: 445\n"
            "WHY: 修正分母\n"
            "<<<QUOTE\n"
            "\\tsmarkcopy{42:27}{$y\\neq 0$ 与 $\\beta\\right)$ 与 $\\dfrac{x}{e^y-y}$}\n"
            "===\n"
            "\\tsmarkcopy{42:27}{$y\\neq 0$ 与 $\\beta\\right)$ 与 $\\dfrac{2x}{2e^y-3y^2}$}\n"
            ">>>END\n"
        )
        p = LP.parse(raw)
        self.assertEqual(p["start_line"], 445)
        self.assertEqual(p["end_line"], 445)
        self.assertIn("\\tsmarkcopy", p["quote"])
        self.assertIn("\\neq", p["quote"])
        self.assertIn("\\beta\\right)", p["quote"])
        self.assertIn("\\dfrac{2x}{2e^y-3y^2}", p["replacement"])

    def test_parse_keeps_json_backward_compatibility(self):
        raw = json.dumps({
            "start_line": 3, "end_line": 3,
            "quote": "a = 1", "replacement": "a = 2", "why": "fix",
        })
        p = LP.parse(raw)
        self.assertEqual(p["start_line"], 3)
        self.assertEqual(p["replacement"], "a = 2")

    def test_unique_substring_replacement_preserves_siblings(self):
        with tempfile.TemporaryDirectory() as td:
            _, scan, cand = self._scan_one_line(td, self.LONG_LINE)
            q = "全微分给出 $f'(x)=\\dfrac{x}{e^y-y}$"
            rep = "全微分给出 $f'(x)=\\dfrac{2x}{2e^y-3y^2}$"
            res = LP.validate(scan, cand, {
                "start_line": 3, "end_line": 3, "quote": q, "replacement": rep, "why": "fix",
            })
            self.assertIn("本节用全微分与代入求导两种方法处理隐函数求导问题。", res["replacement"])
            self.assertIn("\\dfrac{dy}{dx}=-\\dfrac{x}{y}", res["replacement"])
            self.assertIn("\\dfrac{2x}{2e^y-3y^2}", res["replacement"])
            self.assertNotIn("\\dfrac{x}{e^y-y}", res["replacement"])

    def test_ambiguous_or_drifted_substring_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            dup_line = "设函数 $f(x)=x^2$，又由定义知函数 $f(x)=x^2$ 成立。"
            _, scan, cand = self._scan_one_line(td, dup_line)
            with self.assertRaises(LP.PatchError) as ctx_dup:
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": "函数 $f(x)=x^2$", "replacement": "函数 $f(x)=x^3$", "why": "dup",
                })
            self.assertIn("出现多次", str(ctx_dup.exception))
            with self.assertRaises(LP.PatchError) as ctx_drift:
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": "完全不存在的漂移引文", "replacement": "x", "why": "drift",
                })
            self.assertIn("首处差异位置", str(ctx_drift.exception))

    def test_json_control_char_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _, scan, cand = self._scan_one_line(td, self.LONG_LINE)
            # 模拟 JSON 未双写 \t / \f / \b 导致控制字符污染
            for bad in ("\tsmarkcopy{42:27}", "\x0crac{2x}{y}", "\x08eta"):
                with self.assertRaises(LP.PatchError):
                    LP.validate(scan, cand, {
                        "start_line": 3, "end_line": 3,
                        "quote": "全微分给出 $f'(x)=\\dfrac{x}{e^y-y}$",
                        "replacement": bad, "why": "ctrl",
                    })

    def test_overlapping_substring_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            ov = "abcdefghabcdefghabcdefg"
            _, scan, cand = self._scan_one_line(td, ov)
            with self.assertRaises(LP.PatchError) as ctx:
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": "abcdefghabcdefg", "replacement": "ZZZZZZZZ", "why": "overlap",
                })
            self.assertIn("重叠", str(ctx.exception))

    def test_whitespace_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            line = "设 $\\text{a b} = 1$。"
            _, scan, cand = self._scan_one_line(td, line)
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": "设 $\\text{ab} = 1$。",
                    "replacement": "设 $\\text{ab} = 2$。", "why": "ws",
                })

    def test_json_newline_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            _, scan, cand = self._scan_one_line(td, self.LONG_LINE)
            # 单行子串替换中，JSON 漏转义 \neq -> "\neq" 产生意外 LF，必须拒绝
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": "得 $y\\neq 0$ 时",
                    "replacement": "得 $y\neq 1$ 时", "why": "lf",
                })

    def test_malformed_delimited_block_rejected(self):
        # 缺少 >>>END、重复 ===、尾部夹带第二个补丁，一律拒绝且绝不回退 JSON
        for bad in (
            "START_LINE: 3\nEND_LINE: 3\n<<<QUOTE\nabc\n===\ndef\n",
            "START_LINE: 3\nEND_LINE: 3\n<<<QUOTE\nabc\n===\ndef\n===\nghi\n>>>END\n",
            "START_LINE: 3\nEND_LINE: 3\n<<<QUOTE\nabc\n===\ndef\n>>>END\nextra payload",
            'START_LINE: 3\n{"start_line": 3, "end_line": 3, "quote": "a", "replacement": "b"}',
        ):
            with self.assertRaises(LP.PatchError):
                LP.parse(bad)

    def test_delimited_whitespace_preserved(self):
        raw = (
            "START_LINE: 3\n"
            "END_LINE: 3\n"
            "WHY: keep spaces\n"
            "<<<QUOTE\n"
            "  leading and trailing  \n"
            "===\n"
            "  fixed and trailing  \n"
            ">>>END"
        )
        p = LP.parse(raw)
        self.assertEqual(p["quote"], "  leading and trailing  ")
        self.assertEqual(p["replacement"], "  fixed and trailing  ")

    def test_substring_cannot_bypass_safety_gates(self):
        with tempfile.TemporaryDirectory() as td:
            _, scan, cand = self._scan_one_line(td, self.LONG_LINE)
            q = "全微分给出 $f'(x)=\\dfrac{x}{e^y-y}$"
            # 1) 破坏括号配平
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": q, "replacement": "全微分给出 $f'(x)=\\dfrac{2x}{2e^y-3y^2$", "why": "unbalanced",
                })
            # 2) 越权标记 \section
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 3,
                    "quote": q, "replacement": "\\section{hack}", "why": "forbidden",
                })

    def test_substring_prefix_suffix_byte_identical(self):
        with tempfile.TemporaryDirectory() as td:
            p, scan, cand = self._scan_one_line(td, self.LONG_LINE)
            raw_before = p.read_bytes()
            text_before = raw_before.decode("utf-8")
            q = "$f'(x)=\\dfrac{x}{e^y-y}$"
            rep = "$f'(x)=\\dfrac{2x}{2e^y-3y^2}$"
            validated = LP.validate(scan, cand, {
                "start_line": 3, "end_line": 3, "quote": q, "replacement": rep, "why": "exact",
            })
            new_raw = LP.apply_patches(raw_before, text_before, [validated])
            self.assertEqual(LP.outside_unchanged(raw_before, new_raw, [validated]), [])
            pos = self.LONG_LINE.find(q)
            expected_line = self.LONG_LINE[:pos] + rep + self.LONG_LINE[pos + len(q):]
            self.assertEqual(new_raw.decode("utf-8").split("\n")[2], expected_line)

    def test_center_adjustbox_scanned_as_single_atomic_unit(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notes.tex"
            src = (
                "\\documentclass{ctexart}\n"
                "\\begin{document}\n"
                "\\begin{center}\n"
                "\\adjustbox{max width=\\linewidth}{$\\displaystyle\n"
                "\\sum_{i=1}^n a_i b_i \\leq 1\n"
                "$}\n"
                "\\end{center}\n"
                "\\end{document}\n"
            )
            p.write_text(src, encoding="utf-8")
            scan = CR.scan_notes(p)
            self.assertEqual(scan["units"], [{"start": 3, "end": 7}])

    def test_self_balanced_patch_on_unclosed_slice_rejected_by_full_doc_balance(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notes.tex"
            src = (
                "\\documentclass{ctexart}\n"
                "\\begin{document}\n"
                "\\begin{quote}\n"
                "第一句有错 $1+1=3$。\n"
                "\\end{quote}\n"
                "\\end{document}\n"
            )
            p.write_text(src, encoding="utf-8")
            scan = CR.scan_notes(p)
            orig = "\n".join(scan["lines"][2:4])  # L3-L4: 含 \begin{quote} 但不含 L5 \end{quote}
            cand = {
                "start": 3, "end": 4, "quote": orig,
                "errors": [0], "kind": "paragraph",
                "context_before": [], "context_after": [],
            }
            # 若模型在替换段末尾自行补了 \end{quote}，局部自配平但会导致整篇出现重复 \end{quote}
            with self.assertRaises(LP.PatchError) as ctx:
                LP.validate(scan, cand, {
                    "start_line": 3, "end_line": 4,
                    "quote": orig,
                    "replacement": "\\begin{quote}\n第一句已改 $1+1=2$。\n\\end{quote}",
                    "why": "self-closed outer env",
                })
            self.assertIn("整篇配平失败", str(ctx.exception))

    def test_delimited_patch_allows_marker_whitespace_preserves_body(self):
        """定界符行首尾带空白或外层围栏应容错，但正文首尾空白保持逐字节不变。"""
        raw = (
            "```text\n"
            "START_LINE: 10\n"
            "END_LINE: 10\n"
            "WHY: 修正系数\n"
            "  <<<QUOTE  \n"
            "  $f'(x)=x$ \n"
            " === \n"
            "  $f'(x)=2x$ \n"
            "  >>>END  \n"
            "```\n"
        )
        p = LP.parse(raw)
        self.assertEqual(p["start_line"], 10)
        self.assertEqual(p["quote"], "  $f'(x)=x$ ")
        self.assertEqual(p["replacement"], "  $f'(x)=2x$ ")

    def test_suggested_fix_injected_into_patch_messages(self):
        """评审产生的 suggested_fix 应直接传入局部修补提示词。"""
        body = "\\section{积分}\n由换元可得 $\\int \\frac{dx}{\\sin 4x} = \\frac{1}{2}\\ln|\\tan 2x|+C$。\n"
        with _Workdir(_notes(body)) as wd:
            ln = _line_of(wd.notes, "\\sin 4x")
            scan = CR.scan_notes(wd.notes)
            err = _err(line=ln, quote="\\frac{1}{2}\\ln|\\tan 2x|+C")
            err["suggested_fix"] = "系数应为 \\frac{1}{4}，即 \\frac{1}{4}\\ln|\\tan 2x|+C"
            cand = LP.plan_ranges(scan, [err])["candidates"][0]
            msgs = LP.build_messages(cand, [err])
            self.assertIn("建议修正：", msgs[-1]["content"])
            self.assertIn("\\frac{1}{4}", msgs[-1]["content"])

    def test_logical_unit_merges_errors_in_same_proof_env(self):
        """同一 proof 环境内间隔较远的多个错误应归为同一逻辑单元一起修补与验收。"""
        body = (
            "\\section{例题}\n"
            "\\begin{proof}\n"
            "第一步：$a = b + 1$。\n"
            "说明行 1。\n"
            "说明行 2。\n"
            "说明行 3。\n"
            "说明行 4。\n"
            "说明行 5。\n"
            "说明行 6。\n"
            "因此 $a = b + 2$。\n"
            "\\end{proof}\n"
        )
        with _Workdir(_notes(body)) as wd:
            l1 = _line_of(wd.notes, "a = b + 1")
            l2 = _line_of(wd.notes, "a = b + 2")
            scan = CR.scan_notes(wd.notes)
            errs = [_err(line=l1, quote="a = b + 1"), _err(line=l2, quote="a = b + 2")]
            plan = LP.plan_ranges(scan, errs)
            self.assertEqual(len(plan["candidates"]), 1)
            self.assertEqual(plan["candidates"][0]["errors"], [0, 1])

    def test_risk_tier_and_dual_re_review_policy(self):
        """内容风险分级与分级定向复查策略。"""
        ordinary = {"title": "引言", "lines": [{"line": 1, "text": "本节先回顾上节课关于 $f$ 的背景介绍。"}]}
        self.assertFalse(CR._is_high_risk_block(ordinary))
        self.assertTrue(CR._is_high_risk_block(ordinary, evidence=[{"kind": "conflict", "note": "OCR/ASR 冲突"}]))
        proof_blk = {"title": "定理", "lines": [{"line": 10, "text": "\\begin{proof}\n由条件得 $x=1$。\n\\end{proof}"}]}
        self.assertTrue(CR._is_high_risk_block(proof_blk))

        # 简单公式局部补丁 -> 单路复查；proof_gap / missing_condition / 第3轮 / proof 环境 -> 双路独立复查
        simple_err = [{"category": "formula_error"}]
        proof_err = [{"category": "proof_gap"}]
        applied = [{"errors": [0]}]
        self.assertFalse(CR._needs_dual_re_review([ordinary], applied, simple_err, repair_round_no=1))
        self.assertTrue(CR._needs_dual_re_review([ordinary], applied, proof_err, repair_round_no=1))
        self.assertTrue(CR._needs_dual_re_review([ordinary], applied, simple_err, repair_round_no=3))
        self.assertTrue(CR._needs_dual_re_review([proof_blk], applied, simple_err, repair_round_no=1))

    def test_forbidden_include_does_not_reject_includegraphics(self):
        """越权命令检查必须拒绝 \\include{...}，但绝不能误杀合法的 \\includegraphics{...}。"""
        body = (
            "\\section{图示}\n"
            "\\begin{center}\n"
            "\\includegraphics[width=0.6\\linewidth]{pictures/fig_0001.png}\n"
            "\\end{center}\n"
            "结论：$1+1=3$。\n"
        )
        with _Workdir(_notes(body)) as wd:
            scan = CR.scan_notes(wd.notes)
            l_start = _line_of(wd.notes, "\\begin{center}")
            l_end = _line_of(wd.notes, "1+1=3")
            orig = "\n".join(scan["lines"][l_start - 1:l_end])
            cand = {
                "start": l_start, "end": l_end, "quote": orig,
                "errors": [0], "kind": "subsection",
                "context_before": [], "context_after": [],
            }
            p = LP.validate(scan, cand, {
                "start_line": l_start, "end_line": l_end,
                "quote": orig,
                "replacement": orig.replace("1+1=3", "1+1=2"),
                "why": "保留插图并修正等式",
            })
            self.assertIn("\\includegraphics", p["replacement"])
            with self.assertRaises(LP.PatchError):
                LP.validate(scan, cand, {
                    "start_line": l_start, "end_line": l_end,
                    "quote": orig,
                    "replacement": orig.replace("1+1=3", "\\include{evil}"),
                    "why": "越权 include",
                })


class TieredPatchingTest(unittest.TestCase):
    """验证 Tier 2 完整数学环境 target_id、Tier 3 多目标原子事务回滚及补丁预算放宽。"""

    def test_tier2_math_env_extract_parse_validate_and_hash_drift(self):
        body = (
            "\\section{分块矩阵}\n"
            "设 $\\beta = G^T\\alpha$，取\n"
            "\\begin{center}\n"
            "\\begin{array}{l}\n"
            "D=\\begin{pmatrix} I_{n-1} & -G^{-1}\\alpha \\\\ 0 & 1\\end{pmatrix},\n"
            "\\end{array}\n"
            "\\end{center}\n"
            "则乘积右上块为零。\n"
        )
        with _Workdir(_notes(body)) as wd:
            scan = CR.scan_notes(wd.notes)
            l_d = _line_of(wd.notes, "-G^{-1}")
            errs = [_err(line=l_d, quote="-G^{-1}\\alpha")]
            plan = LP.plan_ranges(scan, errs)
            cand = plan["candidates"][0]
            tier, targets = LP.extract_patch_targets(scan, cand, errs)
            self.assertEqual(tier, "tier2_math_env")
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0]["target_id"], "T1")
            raw_out = (
                "TARGET_ID: T1\n"
                "WHY: 将右上块 -G^{-1}\\alpha 修正为 -G^T\\alpha\n"
                "<<<REPLACE\n"
                + targets[0]["original"].replace("-G^{-1}", "-G^T")
                + "\n>>>END"
            )
            parsed = LP.parse_targeted_patches(raw_out, targets)
            val = LP.validate_targeted_patches(scan, cand, targets, parsed, tier=tier)
            self.assertEqual(len(val), 1)
            self.assertIn("-G^T\\alpha", val[0]["replacement"])
            # 模拟版本哈希漂移 → 必须拒绝
            drifted = [dict(targets[0], sha256="0" * 64)]
            with self.assertRaises(LP.PatchError) as drift_err:
                LP.validate_targeted_patches(scan, cand, drifted, parsed, tier=tier)
            self.assertIn("哈希校验失败", str(drift_err.exception))

    def test_tier3_atomic_joint_and_group_rollback(self):
        body = (
            "\\section{二次型合成}\n"
            "\\begin{example}\n"
            "其中 $Q_1\\sim Q_3$，$Q_2\\nsim Q_3$，且 $h(-23)=3$。\n\n"
            "\\begin{center}\n"
            "$B\\equiv 1 \\pmod 2$\n"
            "\\end{center}\n\n"
            "取 $B\\equiv -1$ 的另一个解则得到 $Q_3$。\n"
            "\\end{example}\n"
        )
        with _Workdir(_notes(body)) as wd:
            scan = CR.scan_notes(wd.notes)
            l1 = _line_of(wd.notes, "Q_1\\sim Q_3")
            l2 = _line_of(wd.notes, "B\\equiv -1")
            errs = [_err(line=l1, quote="Q_1\\sim Q_3"), _err(line=l2, quote="B\\equiv -1")]
            plan = LP.plan_ranges(scan, errs)
            cand = plan["candidates"][0]
            tier, targets = LP.extract_patch_targets(scan, cand, errs)
            self.assertEqual(tier, "tier3_atomic_joint")
            self.assertEqual(len(targets), 2)
            raw_out = (
                "TARGET_ID: T1\nWHY: 修正等价关系\n<<<REPLACE\n"
                + targets[0]["original"].replace("Q_1\\sim Q_3", "Q_1\\nsim Q_3")
                + "\n>>>END\n"
                "TARGET_ID: T2\nWHY: 修正同余解\n<<<REPLACE\n"
                + targets[1]["original"].replace("B\\equiv -1", "B\\equiv 1 \\pmod 4")
                + "\n>>>END\n"
            )
            parsed = LP.parse_targeted_patches(raw_out, targets)
            val = LP.validate_targeted_patches(scan, cand, targets, parsed, tier=tier, tx_group="tx:1")
            self.assertEqual(len(val), 2)
            # 验证中间未被修改的 center 块字节级保持原样
            before_text, before_raw = LP.read_strict(wd.notes)
            new_raw = LP.apply_patches(before_raw, before_text, val)
            self.assertEqual(LP.outside_unchanged(before_raw, new_raw, val), [])
            # 验证原子事务回滚：若 T2 复查仍有错，T1 也必须一起回滚
            prepared = {
                "applied": val,
                "regions": LP.shifted_ranges(val),
            }
            focus = [
                {"lines": [{"line": l1, "text": val[0]["replacement"]}]},
                {"lines": [{"line": l2, "text": val[1]["replacement"]}]},
            ]
            clean, rolled = CR._partition_clean_patches(prepared, focus, [{"tex_line": l2}])
            self.assertEqual(clean, [])
            self.assertEqual(len(rolled), 2)
            self.assertTrue(any("原子事务组" in r["reason"] for r in rolled))


if __name__ == "__main__":
    unittest.main()

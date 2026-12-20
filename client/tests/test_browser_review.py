# -*- coding: utf-8 -*-
"""⑥b 内容校验 UI 的浏览器回归（Playwright；没有浏览器时自动 skip）。

用例全部用**隔离夹具**：临时目录里现写 notes.tex + content_review.json/md，
不读任何课程数据、不调模型、不跑流水线。覆盖的是「人看到的样子」：
状态卡四个阶段、结构化报告的区块、坏/缺 JSON 的回退、旧报告标记、
任务切换后不串内容、报告下载只有一个入口。
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from playwright.sync_api import sync_playwright
except Exception:  # pragma: no cover - optional dependency
    sync_playwright = None

from app import auth  # noqa: E402
from app import jobs as jobsmod  # noqa: E402
from app import store  # noqa: E402
import server  # noqa: E402

NOTES_TEX = "\n".join([
    r"\documentclass{article}",
    r"\begin{document}",
    r"\section{平方差公式}",
    r"由平方差公式可得 $(a-b)(a+b)=a^2-b^2$。",
    r"\end{document}",
]) + "\n"


def _chromium_launch(pw):
    """默认路径优先；本机只装了旧版浏览器时退到已有的 chrome 可执行文件。"""
    try:
        return pw.chromium.launch(headless=True)
    except Exception:
        for cand in sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux64/chrome")):
            if cand.is_file():
                return pw.chromium.launch(headless=True, executable_path=str(cand))
        raise


def _issue(line: int, category: str, label: str, *, confirmed=True, quote="(x+2)(x-2) &= (x-2)^2,"):
    return {
        "tex_line": line, "tex_line_end": line,
        "section": "平方差公式", "subsection": "平方差公式",
        "quote": quote,
        "reason": "左边按平方差应为 x^2-4，右边展开为 x^2-4x+4，等式不恒成立。",
        "category": category, "category_label": label,
        "check": "取 x=0：左边 -4，右边 4，-4≠4。",
        "counterexample": "取 x=0：左边 -4，右边 4，-4≠4。",
        "evidence": {"src": "", "t": None, "clock": "", "excerpt": ""},
        "votes": 1, "independent_votes": 1,
        "confidence": "high", "confirmed": confirmed,
    }


def initial_report(*, generated_at: str, sha: str) -> dict:
    """首审未过：5 条共识问题、4 条待复核、补丁被拒。"""
    return {
        "schema_version": 3, "report_version": "pgl-4",
        "generated_at": generated_at,
        "notes": {"path": "notes.tex", "sha256": sha, "lines": 5},
        "status": "errors", "attempt_count": 1,
        "rewrite": {"performed": False, "run": 1},
        "patch": {"performed": False, "scope": "local_patch",
                  "reason": "局部纠错被拒，讲义原稿未改动"},
        "coverage": {
            "review": {"status": "ok", "reason": "", "mode": "model", "runs": 2},
            "blocks": {"total": 3, "reviewed": 3, "failed": 0,
                       "lines": 5, "lecture_lines": 53},
            "evidence": {"available": False, "sha256": "", "matched_blocks": 0,
                         "note": "没有可用 fuse.json"},
            "scope": {"kind": "full_document",
                      "note": "全文分块评审（每个块都独立评过）"},
            "not_covered": [
                "分数只作参考，判定只看项级证据",
                "每块独立评审，看不到块外上下文",
            ],
        },
        "confirmed_errors": [
            _issue(22, "formula_error", "公式算错/变形错误"),
            _issue(26, "derivation_gap", "推导跳步", quote=r"\therefore x=1"),
            _issue(32, "definition_error", "定义写错", quote=r"\forall \epsilon > 0"),
            _issue(36, "condition_error", "条件缺失/写错", quote=r"f(x) \ge 0"),
            _issue(38, "conclusion_error", "结论写错", quote=r"故原命题得证"),
        ],
        "pending": [
            _issue(24, "formula_error", "公式算错/变形错误", confirmed=False,
                   quote=r"a^2 - b^2 = (a-b)^2"),
            _issue(30, "notation_error", "记号不一致", confirmed=False,
                   quote=r"\mathbf{A} = A"),
        ],
        "pending_truncated": 2,
        "attempts": [{
            "attempt": 1, "when": generated_at, "status": "errors",
            "scope": "full_document", "blocks": {"total": 3, "failed": 0},
            "confirmed_errors": [_issue(22, "formula_error", "公式算错/变形错误")],
            "pending": [], "review_status": "ok",
        }],
        "rewrite_allowed": False,
        "next_action": "停止本次 PDF 编译，只对错误所在的最小单元打补丁后复查（不重写全文）",
    }


def patched_report(*, generated_at: str, sha: str) -> dict:
    """补丁已提交：顶层 confirmed_errors 为空，原始问题在 attempts 快照里。"""
    regions = [{"start": 18, "end": 27}, {"start": 29, "end": 33}, {"start": 35, "end": 39}]
    applied = [{
        "start": 18, "end": 27, "kind": "display",
        "quote": "(x+2)(x-2) &= (x-2)^2,",
        "replacement": "(x+2)(x-2) &= x^2-4,",
        "why": "右边展开应为 x^2-4，原式把平方差写成完全平方。",
        "errors": [0],
    }, {
        "start": 29, "end": 33, "kind": "paragraph",
        "quote": r"\therefore x=1",
        "replacement": r"\therefore x=\pm 1",
        "why": "开方漏掉负根。",
        "errors": [1],
    }]
    return {
        "schema_version": 3, "report_version": "pgl-4",
        "generated_at": generated_at,
        "notes": {"path": "notes.tex", "sha256": sha, "lines": 5},
        "status": "pass", "attempt_count": 2,
        "rewrite": {"performed": True, "run": 1,
                    "reason": "按共识错误打局部补丁（未重写全文）",
                    "report_before": {"attempt": 1, "confirmed_errors": 5,
                                      "notes_sha256": sha}},
        "patch": {
            "performed": True, "scope": "local_patch", "committed": True,
            "commit_reason": "已提交局部补丁（范围之外字节未变）",
            "applied": applied, "refused": [],
            "re_review": {"status": "pass", "scope": {
                "kind": "changed_regions",
                "note": "只复查改动范围及同节上下文（20 行 / 全文 53 行），不是全文复查",
                "regions": regions, "covered_lines": 20, "lecture_lines": 53}},
        },
        "coverage": {
            "review": {"status": "ok", "mode": "model", "runs": 2},
            "blocks": {"total": 3, "reviewed": 3, "failed": 0,
                       "lines": 20, "lecture_lines": 53},
            "evidence": {"available": False, "note": "没有可用 fuse.json"},
            "scope": {"kind": "changed_regions",
                      "note": "只复查改动范围及同节上下文（20 行 / 全文 53 行），不是全文复查",
                      "regions": regions, "covered_lines": 20, "lecture_lines": 53},
            "not_covered": ["分数只作参考，判定只看项级证据"],
        },
        "confirmed_errors": [],
        "pending": [_issue(24, "formula_error", "公式算错/变形错误", confirmed=False)],
        "pending_truncated": 0,
        "attempts": [
            {"attempt": 1, "when": generated_at, "status": "errors",
             "scope": "full_document", "blocks": {"total": 3, "failed": 0},
             "confirmed_errors": [
                 _issue(22, "formula_error", "公式算错/变形错误"),
                 _issue(26, "derivation_gap", "推导跳步", quote=r"\therefore x=1"),
             ], "pending": [], "review_status": "ok"},
            {"attempt": 2, "when": generated_at, "status": "pass",
             "scope": "changed_regions", "blocks": {"total": 2, "failed": 0},
             "confirmed_errors": [], "pending": [], "review_status": "ok"},
        ],
        "rewrite_allowed": False,
        "next_action": "可以编译",
    }


@unittest.skipIf(sync_playwright is None, "Playwright 未安装")
class ReviewUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.tmp = Path(cls.td.name)
        cls.old_auth, cls.old_env = auth.DB, dict(os.environ)
        auth.DB = cls.tmp / "auth.sqlite3"
        auth.register("reviewui", "ReviewUiPass123!")
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(cls.tmp / "queue.sqlite3")
        cls.outputs = cls.tmp / "outputs"
        cls.outputs.mkdir()
        server.MGR = jobsmod.JobManager({"outputs_dir": str(cls.tmp)})
        cls.real_load = server.cfgmod.load
        cls.load_patch = mock.patch.object(
            server.cfgmod, "load",
            side_effect=lambda *a, **k: {**cls.real_load(*a, **k),
                                         "outputs_dir": str(cls.outputs)})
        cls.load_patch.start()
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.pw = sync_playwright().start()
        try:
            cls.browser = _chromium_launch(cls.pw)
        except Exception as e:  # pragma: no cover - browser missing
            cls.pw.stop()
            cls.srv.shutdown(); cls.srv.server_close()
            cls.load_patch.stop()
            auth.DB = cls.old_auth
            os.environ.clear(); os.environ.update(cls.old_env)
            cls.td.cleanup()
            raise unittest.SkipTest(f"Chromium 不可用: {e}")

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.pw.stop()
        cls.srv.shutdown(); cls.srv.server_close()
        cls.load_patch.stop()
        auth.DB = cls.old_auth
        os.environ.clear(); os.environ.update(cls.old_env)
        cls.td.cleanup()

    # ---- 夹具写入 ---------------------------------------------------------
    def _job(self, title, *, work=None, params=None, status="succeeded",
             started_at=None, pipeline_step="", report=None, markdown=True,
             raw_json=None):
        params = params or {"mode": "notes", "work_dir": str(work)}
        with closing(store.connect()) as conn:
            jid, _ = store.create_job(conn, "reviewui", "/tmp/v.mp4", params,
                                      title=title)
            conn.execute(
                "UPDATE jobs SET status=?, stage=?, started_at=?, pipeline_step=?,"
                " finished_at=? WHERE id=?",
                (status, "pipeline" if status == "running" else status,
                 started_at if started_at is not None else time.time(),
                 pipeline_step, time.time(), jid))
            conn.commit()
        work = Path(params["work_dir"])
        work.mkdir(parents=True, exist_ok=True)
        (work / "notes.tex").write_text(NOTES_TEX, encoding="utf-8")
        if raw_json is not None:
            (work / "content_review.json").write_text(raw_json, encoding="utf-8")
        elif report is not None:
            sha = hashlib.sha256((work / "notes.tex").read_bytes()).hexdigest()
            doc = dict(report, notes=dict(report["notes"], sha256=sha))
            (work / "content_review.json").write_text(
                json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        if markdown:
            (work / "content_review.md").write_text(
                "# 内容校验报告\n\n状态：%s\n\n- 共识问题 5 条\n"
                % ((report or {}).get("status") or "errors"), encoding="utf-8")
        return jid

    def _page(self):
        base = f"http://127.0.0.1:{self.port}"
        page = self.browser.new_page(viewport={"width": 1440, "height": 960})
        page.context.add_cookies([{"name": "vidsum_session", "url": base,
                                   "value": auth.login("reviewui", "ReviewUiPass123!")}])
        page.goto(base + "/#/workspace")
        return page

    def _open(self, page, title):
        page.get_by_text(title, exact=True).first.click()
        page.locator("#dTitle").filter(has_text=title).wait_for()

    # ---- 用例 -------------------------------------------------------------
    def test_initial_review_card_and_structured_report(self):
        work = self.tmp / "initial"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("首审未过", work=work, status="failed",
                  started_at=time.time() - 60,
                  pipeline_step="6b/7 内容校验",
                  report=initial_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "首审未过")
            card = page.locator("#dReview")
            self.assertTrue(card.is_visible())
            steps = card.locator(".rc-step")
            self.assertEqual(steps.count(), 4)
            labels = [steps.nth(i).locator(".rc-k").inner_text() for i in range(4)]
            self.assertEqual(labels, ["写稿", "校验", "局部修补", "编译"])
            # 状态只用文字表达，不依赖颜色
            self.assertIn("有共识问题", card.locator("#dReviewState").inner_text())
            card.locator(".rc-step.bad").first.wait_for()
            self.assertIn("已阻断", steps.nth(3).inner_text())

            page.get_by_role("button", name="🔍 内容校验报告（有问题）").click()
            res = page.locator("#resBox")
            res.locator(".rv-sum").wait_for()
            self.assertIn("仍有共识问题", res.locator(".rv-sum-title").inner_text())
            self.assertIn("未提交", res.locator(".rv-flag").first.inner_text())
            self.assertEqual(res.locator(".rv-item").count() >= 5, True)
            first = res.locator(".rv-item").first
            self.assertIn("第 22 行", first.inner_text())
            self.assertIn("公式算错", first.inner_text())
            # 原文与反例默认折叠，展开后可见
            first.locator("details.rv-more summary").first.click()
            self.assertIn("-4≠4", first.inner_text())
            # 待复核单独折叠，不与共识问题混排
            pending = res.locator("details.rv-sec", has_text="待复核").first
            self.assertFalse(pending.get_attribute("open"))
            # 复查范围/未覆盖说明在
            self.assertIn("未覆盖说明", res.inner_text())
            # 报告下载只有一个入口：结果区里有，底部下载行里没有
            self.assertEqual(res.locator(".rv-dl a").count(), 2)
            dl_text = page.locator("#dlRow").inner_text()
            self.assertNotIn("content_review", dl_text)
        finally:
            page.close()

    def test_patched_report_shows_written_scope_and_original_issues(self):
        work = self.tmp / "patched"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("补丁已提交", work=work, status="succeeded",
                  started_at=time.time() - 60, pipeline_step="7/7 TeX to PDF",
                  report=patched_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "补丁已提交")
            card = page.locator("#dReview")
            self.assertIn("已通过", card.locator("#dReviewState").inner_text())
            self.assertIn("已提交", card.locator(".rc-step").nth(2).inner_text())
            page.get_by_role("button", name="🔍 内容校验报告").click()
            res = page.locator("#resBox")
            res.locator(".rv-sum").wait_for()
            self.assertIn("修补已提交", res.locator(".rv-sum-title").inner_text())
            # 顶层 confirmed_errors 为空时，从 attempts 快照里取出原始问题
            self.assertIn("原始问题", res.inner_text())
            self.assertEqual(res.locator(".rv-item").count() >= 2, True)
            # 只复查改动区域：「不是全文复查」与覆盖行数在摘要里，
            # 复查范围小节只列覆盖行段（不再重复整句）
            summary = res.locator(".rv-sum").first
            self.assertIn("不是全文复查", summary.inner_text())
            self.assertIn("20/53", summary.inner_text())
            scope = res.locator("section.rv-sec", has_text="复查范围").first
            self.assertIn("18–27", scope.inner_text())
            # 改动内容可展开
            patchSec = res.locator("section.rv-sec", has_text="局部修补").first
            self.assertIn("已提交", patchSec.inner_text())
            detail = patchSec.locator("details.rv-more").first
            detail.locator("summary").click()
            self.assertIn("x^2-4", detail.inner_text())
        finally:
            page.close()

    def test_markdown_only_and_broken_json_fall_back_to_text(self):
        work = self.tmp / "mdonly"
        self._job("只有Markdown", work=work, status="succeeded",
                  started_at=time.time() - 60, markdown=True, report=None)
        work2 = self.tmp / "broken"
        self._job("坏JSON", work=work2, status="succeeded",
                  started_at=time.time() - 60, raw_json="{ not json at all")
        page = self._page()
        try:
            self._open(page, "只有Markdown")
            self.assertTrue(page.locator("#dReview").is_visible())
            self.assertIn("只有 Markdown", page.locator("#dReviewState").inner_text())
            page.get_by_role("button", name="🔍 内容校验报告").click()
            page.locator("#resBox .rv-raw").wait_for()
            self.assertIn("内容校验报告", page.locator("#resBox .rv-raw").inner_text())
            # 没有 JSON 就不该出现结构化摘要，也不该给 JSON 下载
            self.assertEqual(page.locator("#resBox .rv-sum").count(), 0)
            self.assertEqual(page.locator("#resBox .rv-dl a").count(), 1)

            self._open(page, "坏JSON")
            page.get_by_role("button", name="🔍 内容校验报告").click()
            page.locator("#resBox .rv-raw").wait_for()
            # 坏 JSON 不抛错、不当 HTML：退回 Markdown 原文并说明原因
            self.assertIn("没有可用的结构化 JSON", page.locator("#resBox").inner_text())
            self.assertIn("内容校验报告", page.locator("#resBox .rv-raw").inner_text())
            self.assertEqual(page.locator("#resBox .rv-sum").count(), 0)
        finally:
            page.close()

    def test_previous_round_report_is_marked_historical(self):
        work = self.tmp / "prev"
        old = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime(time.time() - 7200))
        self._job("重试中", work=work, status="running",
                  started_at=time.time(), pipeline_step="6/7 JSON to TeX",
                  report=initial_report(generated_at=old, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "重试中")
            card = page.locator("#dReview")
            self.assertIn("上一轮报告", card.locator("#dReviewState").inner_text())
            self.assertIn("上一轮", card.inner_text())
            page.get_by_role("button", name="🔍 内容校验报告").click()
            page.locator("#resBox .rv-banner").wait_for()
            self.assertIn("上一轮", page.locator("#resBox .rv-banner").inner_text())
        finally:
            page.close()

    def test_switch_task_does_not_leak_previous_report(self):
        w1 = self.tmp / "sw1"
        w2 = self.tmp / "sw2"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("切换甲", work=w1, status="failed", started_at=time.time() - 60,
                  pipeline_step="6b/7 内容校验",
                  report=initial_report(generated_at=now, sha="0" * 64))
        self._job("切换乙", work=w2, status="succeeded", started_at=time.time() - 60,
                  raw_json=json.dumps(patched_report(generated_at=now, sha="0" * 64),
                                      ensure_ascii=False))
        page = self._page()
        try:
            self._open(page, "切换甲")
            page.get_by_role("button", name="🔍 内容校验报告（有问题）").click()
            page.locator("#resBox .rv-sum").wait_for()
            self._open(page, "切换乙")
            page.get_by_role("button", name="🔍 内容校验报告").click()
            page.locator("#resBox .rv-sum").wait_for()
            self.assertIn("修补已提交", page.locator("#resBox .rv-sum-title").inner_text())
            self.assertNotIn("仍有共识问题",
                             page.locator("#resBox .rv-sum-title").inner_text())
        finally:
            page.close()

    def test_json_only_report_is_viewable_and_downloads_json(self):
        """只有 JSON、没有 Markdown 的旧任务：标签页不能按 Markdown 缺失置灰。"""
        work = self.tmp / "jsononly"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("只有JSON", work=work, status="failed", started_at=time.time() - 60,
                  pipeline_step="6b/7 内容校验", markdown=False,
                  report=initial_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "只有JSON")
            tab = page.locator('[id="tab-content_review.md"]')
            # _open 之后标签页可能还没被轮询刷出来，等它可见再断言
            tab.wait_for(state="visible")
            self.assertFalse(tab.is_disabled())
            tab.click()
            res = page.locator("#resBox")
            res.locator(".rv-sum").wait_for()
            self.assertIn("仍有共识问题", res.locator(".rv-sum-title").inner_text())
            self.assertEqual(res.locator(".rv-raw").count(), 0)
            # 没有 Markdown 就不给 Markdown 下载（避免 404）
            self.assertEqual(res.locator(".rv-dl a").count(), 1)
        finally:
            page.close()

    def test_report_tab_stale_download_targets_current_job(self):
        """切换任务后，报告下载链接必须指向当前任务，不能指向刚看过的那个。"""
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        work_a = self.tmp / "dl_a"
        work_b = self.tmp / "dl_b"
        jid_a = self._job("下载甲", work=work_a, status="failed",
                          started_at=time.time() - 60,
                          pipeline_step="6b/7 内容校验",
                          report=initial_report(generated_at=now, sha="0" * 64))
        jid_b = self._job("下载乙", work=work_b, status="succeeded",
                          started_at=time.time() - 60, pipeline_step="7/7 TeX to PDF",
                          report=patched_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "下载甲")
            page.get_by_role("button", name="🔍 内容校验报告（有问题）").click()
            page.locator("#resBox .rv-sum").wait_for()
            self.assertIn(jid_a, page.locator("#resBox .rv-dl a").first.get_attribute("href"))

            self._open(page, "下载乙")
            page.get_by_role("button", name="🔍 内容校验报告").click()
            page.locator("#resBox .rv-sum").wait_for()
            href = page.locator("#resBox .rv-dl a").first.get_attribute("href")
            self.assertIn(jid_b, href)
            self.assertNotIn(jid_a, href)
        finally:
            page.close()

    def test_uncovered_review_is_not_shown_as_checked(self):
        """没评完（not_reviewed）：可以看报告，但绝不能显示成「已检查/通过」。"""
        work = self.tmp / "uncovered"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("未覆盖", work=work, status="failed", started_at=time.time() - 60,
                  pipeline_step="6b/7 内容校验",
                  report={
                      "schema_version": 3, "report_version": "pgl-4",
                      "generated_at": now,
                      "notes": {"path": "notes.tex", "sha256": "0" * 64, "lines": 5},
                      "status": "not_reviewed", "attempt_count": 1,
                      "patch": {"performed": False},
                      "confirmed_errors": [], "pending": [],
                      "coverage": {"review": {"status": "skipped"},
                                   "blocks": {"total": 3, "reviewed": 0, "failed": 3,
                                              "lecture_lines": 53},
                                   "evidence": {"available": False},
                                   "scope": {"kind": "full_document"},
                                   "not_covered": ["离线模式只出报告，未做模型评审"]},
                      "attempts": [],
                  })
        page = self._page()
        try:
            self._open(page, "未覆盖")
            card = page.locator("#dReview")
            state = card.locator("#dReviewState").inner_text()
            self.assertIn("未做模型评审", state)
            for bad in ("已通过", "已检查", "无需修补"):
                self.assertNotIn(bad, state)
            self.assertIn("未完成评审", card.locator(".rc-step").nth(1).inner_text())
            self.assertIn("不能算「已检查」", card.locator("#dReviewNote").inner_text())
            # 未覆盖说明要能看到，而不是被藏起来
            page.get_by_role("button", name="🔍 内容校验报告").click()
            res = page.locator("#resBox")
            res.locator(".rv-sum").wait_for()
            self.assertIn("未做模型评审", res.locator(".rv-sum-title").inner_text())
            self.assertIn("未覆盖说明", res.inner_text())
        finally:
            page.close()

    def test_new_task_without_report_does_not_look_checked(self):
        """刚建的任务还没有报告：卡片要给「待处理」，不能像已经校验过。"""
        work = self.tmp / "brandnew"
        self._job("新任务", work=work, status="queued", started_at=time.time(),
                  markdown=False, report=None)
        page = self._page()
        try:
            self._open(page, "新任务")
            card = page.locator("#dReview")
            card.wait_for(timeout=5000)
            self.assertTrue(card.is_visible())
            state = card.locator("#dReviewState").inner_text()
            self.assertIn("等待开始", state)
            steps = card.locator(".rc-step")
            self.assertEqual(steps.count(), 4)
            for i in range(4):
                self.assertIn("待处理", steps.nth(i).inner_text())
            self.assertIn("本次任务还没有可读的校验报告",
                          card.locator("#dReviewNote").inner_text())
            # 没有报告就不给报告标签页（避免点开一个空面板）
            self.assertTrue(page.locator('[id="tab-content_review.md"]').is_hidden())
        finally:
            page.close()

    def test_summary_job_hides_review_card(self):
        work = self.tmp / "summary"
        self._job("仅语音任务", work=work,
                  params={"mode": "summary", "work_dir": str(work)},
                  status="succeeded", started_at=time.time() - 60)
        page = self._page()
        try:
            self._open(page, "仅语音任务")
            self.assertFalse(page.locator("#dReview").is_visible())
            # id 里带点，必须用属性选择器（`#tab-x.md` 会把 .md 当成类名）
            self.assertTrue(page.locator('[id="tab-content_review.md"]').is_hidden())
        finally:
            page.close()

    def test_small_viewport_wraps_steps(self):
        work = self.tmp / "narrow"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        self._job("窄屏", work=work, status="failed", started_at=time.time() - 60,
                  pipeline_step="6b/7 内容校验",
                  report=initial_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            page.set_viewport_size({"width": 420, "height": 900})
            self._open(page, "窄屏")
            card = page.locator("#dReview")
            card.wait_for()
            page.wait_for_function(
                "() => document.querySelectorAll('#dReview .rc-step').length === 4")
            steps = card.locator(".rc-step")
            tops = set(steps.evaluate_all(
                "nodes => nodes.map(n => Math.round(n.getBoundingClientRect().y))"))
            self.assertGreater(len(tops), 1, "小屏上四个阶段应当换行，而不是挤成一行")
            box = card.bounding_box()
            self.assertLessEqual(box["x"] + box["width"], 420 + 1)
        finally:
            page.close()

    def test_manual_annotate_only_after_review_stops(self):
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        jid = self._job("等待自动修补", work=self.tmp / "auto_fix", status="running",
                        started_at=time.time() - 60, pipeline_step="6b/7 局部纠错",
                        report=initial_report(generated_at=now, sha="0" * 64))
        page = self._page()
        try:
            self._open(page, "等待自动修补")
            page.locator('[id="tab-content_review.md"]').click()
            report = page.locator("#resBox")
            report.get_by_text("请等当前任务结束", exact=False).first.wait_for(timeout=5000)
            self.assertEqual(report.locator(".rv-ignore-btn").count(), 0)
            self.assertEqual(page.request.post(
                f"http://127.0.0.1:{self.port}/api/jobs/{jid}/ignore-review").status, 409)
            with closing(store.connect()) as conn:
                conn.execute("UPDATE jobs SET status='failed', stage='failed' WHERE id=?", (jid,))
                conn.commit()
            page.evaluate("pollDetail()")
            button = report.locator(".rv-ignore-btn")
            button.wait_for(timeout=5000)
            with page.expect_response(lambda r: r.url.endswith("/ignore-review"), timeout=5000) as result:
                button.click()
            self.assertTrue(result.value.json()["ok"])
            with closing(store.connect()) as conn:
                status, params = conn.execute(
                    "SELECT status, params_json FROM jobs WHERE id=?", (jid,)).fetchone()
                self.assertEqual(status, "queued")
                self.assertTrue(json.loads(params)["ignore_review_block"])
        finally:
            page.close()

    def test_partial_commit_state_and_inline_edit_and_ignore_compile(self):
        """部分提交显示警告而非已通过；支持在线修改出错行并重编，以及忽略剩余问题继续编译。"""
        work = self.tmp / "hitl"
        now = time.strftime("%Y-%m-%dT%H:%M:%S+08:00", time.localtime())
        rep = initial_report(generated_at=now, sha="0" * 64)
        rep["patch"] = {
            "performed": True, "scope": "local_patch",
            "committed": True, "partial_commit": True,
            "committed_count": 3,
            "commit_reason": "按区局部提交：已提交 3/4 处复查通过的补丁，回滚 1 处",
            "applied": [], "refused": [],
            "rolled_back": [{"range": [12, 12], "reason": "复查仍有错，回滚"}],
        }
        # 让 tex_line 指向 notes.tex 真实存在的第 1 行，便于测试在线编辑
        rep["confirmed_errors"][0]["tex_line"] = 1
        rep["confirmed_errors"][0]["tex_line_end"] = 1
        jid = self._job("人机协同", work=work, status="failed", started_at=time.time() - 60,
                        pipeline_step="6b/7 局部纠错", report=rep)
        page = self._page()
        try:
            self._open(page, "人机协同")
            st_text = page.locator("#dReviewState").inner_text()
            self.assertIn("部分已提交", st_text)
            self.assertNotIn("已通过", st_text)
            page.get_by_role("button", name="🔍 内容校验报告（有问题）").click()
            res = page.locator("#resBox")
            res.locator(".rv-ignore-btn").wait_for()
            res.locator(".rv-edit-btn").first.click()
            ta = res.locator(".rv-edit-ta").first
            ta.wait_for()
            ta.fill("% edited line 1")
            with page.expect_response(lambda r: f"/api/jobs/{jid}/edit-tex" in r.url and r.status == 200):
                res.locator(".rv-save-btn").first.click()
            first_line = (work / "notes.tex").read_text(encoding="utf-8").splitlines()[0]
            self.assertEqual(first_line, "% edited line 1")
            # 编辑后任务已重新排队，不能对同一任务再次发起标红编译。
            res.locator(".rv-ignore-btn").wait_for(state="hidden")
        finally:
            page.close()

    def test_progressive_live_preview_renders_sections_and_katex_while_running(self):
        """运行中的讲义任务可实时预览已完成章节（含 KaTeX 数学渲染）与待生成大纲。"""
        work = self.tmp / "liveprev"
        work.mkdir(parents=True, exist_ok=True)
        (work / "notes.preview.json").write_text(json.dumps({
            "title": "实数完备性",
            "sections_total": 2,
            "sections_done": 1,
            "sections": [
                {"index": 1, "title": "Cauchy 准则", "t_start": 0, "t_end": 300,
                 "status": "done", "tex": r"\section{Cauchy 准则} 设 $|a_m-a_n|<\varepsilon$。"},
                {"index": 2, "title": "闭区间套定理", "t_start": 300, "t_end": 600,
                 "status": "pending", "tex": ""},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        self._job("实时预览测试", work=work, status="running", started_at=time.time() - 30,
                  pipeline_step="6/7 JSON to TeX", report=None)
        page = self._page()
        try:
            self._open(page, "实时预览测试")
            res = page.locator("#resBox")
            res.locator(".lp-wrap").wait_for()
            txt = res.inner_text()
            self.assertIn("已完成 1 / 2 节", txt)
            self.assertIn("Cauchy 准则", txt)
            self.assertIn("闭区间套定理", txt)
            self.assertIn("生成中", txt)
        finally:
            page.close()


if __name__ == "__main__":
    unittest.main()

"""严格验收门槛和计量完整性。"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lecture_acceptance import both_judges_logged, measure, score
from desktop_acceptance import timing, reconcile, review_chain_ok


class TestDesktopAcceptance(unittest.TestCase):
    def test_real_click_required_and_retries_cannot_reset_clock(self):
        job = dict(params_json='{"requested_at":101}',created_at=130,started_at=1100,
                   finished_at=2500,attempt=2)
        self.assertFalse(timing(job,None)["time_ok"])
        self.assertFalse(timing(job,100000)["time_ok"])
        job["finished_at"] -= .01
        self.assertTrue(timing(job,100000)["time_ok"])
        self.assertEqual(timing(job,100000)["download_and_queue_s"],1000)
        self.assertEqual(timing(job,100000,140)["download_and_queue_s"],40)
        with self.assertRaises(ValueError):
            timing(job,120000)

    def test_local_video_target_counts_install_queue_and_retries(self):
        job = dict(params_json='{}', created_at=35, started_at=305, finished_at=1235, attempt=2)
        result = timing(job, None, gpu_local=True)
        self.assertTrue(result["time_ok"])
        self.assertFalse(result["first_attempt"])
        self.assertTrue(timing(dict(job,attempt=1),None,gpu_local=True)["first_attempt"])
        self.assertFalse(result["from_click"])
        self.assertEqual(result["seconds"], 1200)
        job["params_json"] = '{"requested_at":33}'
        self.assertFalse(timing(job, None, gpu_local=True)["time_ok"])

    def test_committed_full_candidate_requires_proof(self):
        last = dict(scope="candidate_full_document", review_config_id="cfg", review_status="ok",
                    notes_sha256="final", runs=2, failures=0, blocks=dict(total=12, failed=0),
                    status="pass", confirmed_errors=[])
        report = dict(coverage=dict(review=dict(config_id="cfg"), scope=dict(kind="full_document")),
                      attempts=[last], status="pass", confirmed_errors=[], notes=dict(sha256="final"),
                      patch=dict(committed=True, after_sha256="final"))
        self.assertTrue(review_chain_ok(report, "final"))
        for modified in [dict(patch=dict(committed=False, after_sha256="final")),
                         dict(notes=dict(sha256="old")), dict(confirmed_errors=[1]),
                         dict(attempts=[dict(last, runs=1)]), dict(attempts=[dict(last, failures=1)]),
                         dict(attempts=[dict(last, review_config_id="other")])]:
            self.assertFalse(review_chain_ok(dict(report, **modified), "final"))

    def test_local_patch_must_have_full_dual_review(self):
        base = dict(scope="full_document", review_config_id="cfg", review_status="ok",
                    notes_sha256="old", runs=2, failures=0, blocks=dict(total=12, failed=0))
        final = dict(base, scope="changed_regions", notes_sha256="final")
        r = dict(coverage=dict(review=dict(config_id="cfg")), attempts=[base, final])
        self.assertTrue(review_chain_ok(r, "final"))
        self.assertFalse(review_chain_ok(r, "old"))
        for attempts in ([final], [dict(base, runs=1), final], [dict(base, failures=1), final],
                         [dict(base, review_config_id="other"), final],
                         [base, dict(final, blocks=dict(total=4, failed=1))]):
            self.assertFalse(review_chain_ok(dict(r, attempts=attempts), "final"))

    def test_personal_edition_needs_this_attempt_and_the_selected_header(self):
        from desktop_acceptance import check_personal_pdf
        import tempfile
        import importlib.util
        if importlib.util.find_spec("pymupdf") is None:
            self.skipTest("需要 PyMuPDF")
        import pymupdf
        with tempfile.TemporaryDirectory() as folder:
            master = Path(folder) / "notes.pdf"
            master.write_bytes(b"%PDF-placeholder")
            pdf = Path(folder) / "course_完整讲义·湖水蓝.pdf"
            with pymupdf.open() as doc:
                doc.new_page().insert_text((35, 40), "完整讲义·湖水蓝", fontname="china-s")
                doc.save(pdf)
            saved = [f"个人副本已保存至 {pdf}"]
            now = pdf.stat().st_mtime
            def verify(events=saved, edition="full-blue", start=now-1):
                return check_personal_pdf(pdf, master, edition, events, start, now)["personal_pdf_ok"]
            self.assertTrue(verify())
            self.assertFalse(verify(events=[]))
            self.assertFalse(verify(events=["正在生成个人副本：完整讲义·北大红", *saved]))
            self.assertFalse(verify(events=saved * 2))
            self.assertFalse(verify(start=now+1))
            self.assertFalse(verify(edition="full-red"))
            with pymupdf.open() as doc:
                doc.new_page().insert_text((35,40), "完整讲义·北大红", fontname="china-s")
                doc.save(pdf)
            self.assertFalse(verify())

    def test_personal_delivery_requires_final_attempt_not_an_older_copy(self):
        import json
        import os
        import sqlite3
        import tempfile
        from contextlib import closing
        from desktop_acceptance import personal_delivery
        try:
            import pymupdf
        except ImportError:
            self.skipTest("需要 PyMuPDF")
        with tempfile.TemporaryDirectory() as folder, closing(sqlite3.connect(":memory:")) as db:
            master = Path(folder) / "notes.pdf"
            master.write_bytes(b"%PDF-original")
            pdf = Path(folder) / "course_完整讲义·湖水蓝 (1).pdf"
            with pymupdf.open() as doc:
                doc.new_page().insert_text((35, 40), "完整讲义·湖水蓝", fontname="china-s")
                doc.save(pdf)
            now = pdf.stat().st_mtime
            job = dict(id="a", attempt=2, status="succeeded", params_json='{"edition":"full-blue"}',
                       started_at=now-100, finished_at=now+10)
            db.execute("CREATE TABLE job_events(id INTEGER PRIMARY KEY, job_id, attempt, kind, created_at, payload_json)")
            def log(msg, t, attempt=2, jid="a"):
                db.execute("INSERT INTO job_events VALUES(NULL, ?, ?, 'log', ?, ?)",
                           (jid, attempt, t, json.dumps({"msg": msg})))
            def check(path=pdf):
                return personal_delivery(db, job, master, path)
            began = "正在生成个人副本：完整讲义·湖水蓝"
            saved = f"个人副本已保存至 {pdf}"
            for attempt, jid in ((1, "a"), (2, "b")):
                log(began, now-1, attempt, jid)
                log(saved, now+1, attempt, jid)
            self.assertFalse(check()["personal_pdf_ok"])
            log(began, now-1)
            self.assertFalse(check()["personal_pdf_ok"])
            log(saved, now+1)
            self.assertTrue(check()["personal_pdf_ok"])
            self.assertEqual(check(None)["personal_pdf_reason"], "personal_path_required")
            self.assertEqual(check(master)["personal_pdf_reason"], "saved_path_mismatch")
            for t in (now-2, now+2):  # 仍在整个任务内，但早于导出或晚于保存
                os.utime(pdf, (t, t))
                self.assertEqual(check()["personal_pdf_reason"], "outside_export_window")
            os.utime(pdf, (now, now))
            log("完整讲义已保留，个人副本生成失败，可在讲次卡重试：重排编译失败", now+2)
            self.assertEqual(check()["personal_pdf_reason"], "export_failed")
            self.assertFalse(check(None)["personal_pdf_ok"])
            self.assertEqual(personal_delivery(db, dict(job, params_json="{}"), master, None),
                             {"personal_pdf_required": False})

    def test_personal_export_event_order_and_time(self):
        from desktop_acceptance import personal_delivery
        from unittest.mock import Mock
        import json
        job = dict(id="a", attempt=1, params_json='{"edition":"full-blue"}', started_at=30, finished_at=60)
        start = (40, json.dumps({"msg": "正在生成个人副本：完整讲义·湖水蓝"}))
        saved = (50, json.dumps({"msg": "个人副本已保存至 old.pdf"}))
        db = Mock()
        for records in ([saved, start], [start, saved, saved], [start, saved, start],
                        [(20, start[1]), saved], [start, (70, saved[1])], [start, (35, saved[1])]):
            with self.subTest(records=records):
                db.execute.return_value = records
                check = personal_delivery(db, job, Path("notes.pdf"), Path("old.pdf"))
                self.assertTrue(check["personal_pdf_required"])
                self.assertFalse(check["personal_pdf_ok"])
                self.assertIn(check["personal_pdf_reason"], {"missing_or_ambiguous_export", "invalid_export_times"})

    def test_retries_and_stage_amounts_reconciled_with_receipt(self):
        bills = [dict(stage="ocr",status="failed",price_source="gateway_estimate",cost_cny=.10,call_count=1),
                 dict(stage="ocr",status="ok",price_source="gateway_estimate",cost_cny=.20,call_count=1),
                 dict(stage="write",status="ok",price_source="gateway_estimate",cost_cny=1.2,call_count=2)]
        receipt = dict(job_id="abc",calls=4,estimated_cny=1.5,unpriced=0,
                       stages=dict(ocr=dict(calls=2,estimated_cny=.30,unpriced=0),
                                   write=dict(calls=2,estimated_cny=1.2,unpriced=0)))
        self.assertTrue(reconcile(receipt,"abc",bills)["receipt_ok"])
        self.assertFalse(reconcile(receipt,"abc",bills)["cost_ok"])
        self.assertFalse(reconcile(receipt,"other",bills)["receipt_ok"])
        self.assertFalse(reconcile(receipt,"abc",bills[1:])["receipt_ok"])
        bills[2]["cost_cny"]=1.1
        receipt["stages"]["write"]["estimated_cny"]=1.1
        receipt["estimated_cny"]=1.4
        self.assertTrue(reconcile(receipt,"abc",bills)["cost_ok"])
        bills[1]["price_source"]="unknown"
        self.assertFalse(reconcile(receipt,"abc",bills)["cost_ok"])
        bills[1].update(price_source="gateway_estimate",stage="write")
        self.assertFalse(reconcile(receipt,"abc",bills)["receipt_ok"])



class TestLectureAcceptance(unittest.TestCase):
    def test_writer_or_ocr_is_not_a_second_judge(self):
        review = dict(model="first", second_judge="second")
        usage = [dict(stage="6/7 内容校验（分块多路独立评审）", model="first", usage=dict(prompt_tokens=10)),
                 dict(stage="6/7 云端分章写稿", model="second", usage=dict(prompt_tokens=150))]
        self.assertFalse(both_judges_logged(review, usage))
        usage[1]["stage"] = "3/7 板级 OCR"
        self.assertFalse(both_judges_logged(review, usage))
        usage[1]["stage"] = "6/7 按报告做局部纠错"
        self.assertTrue(both_judges_logged(review, usage))
        self.assertFalse(both_judges_logged(dict(model="first", second_judge="first"), usage))
        usage[1]["usage"] = {}
        self.assertFalse(both_judges_logged(review, usage))

    def test_fixed_blocks_and_version(self):
        doc = dict(notes_sha256="a", blocks=[
            dict(start=i, end=i, verdict="error" if i==1 else "ok", reason="重算记录")
            for i in range(1,22)])
        self.assertTrue(score(doc, doc)["quality_ok"])
        changed = deepcopy(doc)
        changed["notes_sha256"] = "other"
        with self.assertRaises(ValueError):
            score(changed, doc)
        changed = deepcopy(doc)
        changed["blocks"].pop()
        with self.assertRaises(ValueError):
            score(changed, doc)
        self.assertFalse(score(changed, changed)["quality_ok"])  # 恰为 5 %
        doc["blocks"][-1]["reason"] = " "
        self.assertIsNone(score(doc, doc)["error_pct"])
        doc["blocks"][-1].update(reason="存疑", verdict="unknown")
        self.assertFalse(score(doc, doc)["quality_ok"])

    def test_retries_require_same_input_and_no_charges_in_idle_gaps(self):
        records = [dict(start=1),dict(start=1,finish=8,rc=1),
                   dict(start=70,skip="1"),dict(start=70,finish=99,rc=0)]
        for r in records:
            r["video"] = "original.mp4"
        bill = dict(t=25, stage="OCR", cny=0.01, peak=0.01)
        with self.assertRaises(ValueError):
            measure(records,[bill])
        bill["t"] = 5
        records[-2]["video"] = "shorter.mp4"
        with self.assertRaises(ValueError):
            measure(records,[bill])

    def test_cost_and_time_include_retries(self):
        records = [dict(start=1),dict(start=1,finish=60,rc=1),
                   dict(start=70,skip="1"),dict(start=70,finish=2401,rc=0)]
        bills = [dict(t=5, stage="OCR", cny=0.4, peak=0.4),
                 dict(t=80, stage="review", cny=1.1, peak=2.2)]
        res = measure(records,bills)
        self.assertFalse(res["time_ok"])
        self.assertFalse(res["cost_ok"])
        self.assertEqual(res["attempts"],2)
        bills[-1]["cny"] = 1.09
        records[-1]["finish"] -= 0.1
        self.assertTrue(measure(records,bills)["cost_ok"])
        self.assertTrue(measure(records,bills)["time_ok"])
        self.assertFalse(measure(records,bills)["peak_ok"])
        bills[-1]["cny"] = None
        self.assertFalse(measure(records,bills)["cost_ok"])
        for broken in [records[:-1],records[2:],records[:2],records[::-1]]:
            with self.assertRaises(ValueError):
                measure(broken,bills)

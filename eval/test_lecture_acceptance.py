"""严格验收门槛和计量完整性。"""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lecture_acceptance import both_judges_logged, measure, score
from desktop_acceptance import timing, reconcile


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

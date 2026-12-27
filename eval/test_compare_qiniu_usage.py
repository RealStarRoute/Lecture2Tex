"""七牛离线比价回归。只使用临时构造的 SQLite 数据。"""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

if __package__:
    from . import compare_qiniu_usage as compare
else:
    import compare_qiniu_usage as compare


class CompareTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.db = Path(root.name) / "fixture.sqlite3"
        with closing(sqlite3.connect(self.db)) as conn, conn:
            conn.execute("CREATE TABLE api_usage (id INTEGER PRIMARY KEY, job, stage, model, prompt_tokens,"
                         "cached_tokens, completion_tokens, call_count, cost_cny, price_source, latency_ms, status)")
            conn.executemany("INSERT INTO api_usage VALUES(NULL,?,?,?,?,?,?,1,?,'gateway_estimate',123,'ok')", [
                ("a", "3/7 板级 OCR · 首轮", compare.PLUS, 1000, 1000, 500, .00256),
                ("a", "3/7 板级 OCR · 终稿", compare.PLUS, 1000, 0, 500, .0032),
                ("a", "6/7 内容校验", compare.DS, 1000, 500, 200, .00131),
                (compare.UNLABELED, "讲义重点导读", compare.DS, 1000, 0, 100, .0014)])

    def test_peak_cost_and_fallback_keep_existing_deepseek_cache_only(self):
        before = self.db.read_bytes()
        rows, excluded = compare.load_rows(self.db)
        self.assertEqual((len(rows), excluded), (3, 1))
        rows, excluded = compare.load_rows(self.db, True)
        self.assertEqual(excluded, 0)
        result = compare.compare(rows)
        self.assertEqual(result["recorded_cny"], .00847)
        item = next(s for s in result["scenarios"] if s["candidate"] == compare.FLASH and s["scope"] == "首轮")
        self.assertEqual(item["candidate_cny"], .0006)
        self.assertEqual(item["total_cny"], .00651)
        self.assertEqual(item["ds_peak_cny"], .00922)
        self.assertEqual(item["ds_peak_plus_fallback_cny"], .009476)
        self.assertEqual(before, self.db.read_bytes())

    def test_single_request_tier_and_oversize(self):
        self.assertEqual(compare.price("z-ai/glm-5.4", 1000, 100, cached=400), .0084)
        self.assertAlmostEqual(compare.price(compare.FLASH, 32000, 1000), .0072)
        self.assertAlmostEqual(compare.price(compare.FLASH, 32001, 1000), .0216006)
        self.assertAlmostEqual(compare.price(compare.FLASH, 256001, 1000), .3120012)
        with self.assertRaises(ValueError):
            compare.price(compare.FLASH, 1000001, 10)

    def test_glm54_review_only_preserves_other_lane_and_patch_cost(self):
        rows, _ = compare.load_rows(self.db)
        rows = [dict(r) for r in rows]
        rows[0]["stage"] = "6/7 内容校验"
        rows[1]["stage"] = "6/7 按报告做局部纠错"
        item = next(s for s in compare.compare(rows)["scenarios"] if s["scope"] == "内容校验"
                    and s["candidate"] == "z-ai/glm-5.4")
        self.assertEqual(item["requests"], 1)
        self.assertEqual(item["candidate_cny"], .022)
        self.assertEqual(item["total_cny"], .02651)

    def test_ambiguous_or_unpriced_runs_are_rejected(self):
        for change in ["job='b'", "cost_cny=NULL", "price_source='unknown'", "call_count=2",
                       "cached_tokens=1100"]:
            with self.subTest(change=change), closing(sqlite3.connect(self.db)) as conn:
                with conn:
                    conn.execute(f"UPDATE api_usage SET {change} WHERE id=1")
                with self.assertRaises(ValueError):
                    compare.load_rows(self.db)
                with conn:
                    conn.execute("UPDATE api_usage SET job='a', cost_cny=.00256, price_source='gateway_estimate',"
                                 "call_count=1, cached_tokens=1000 WHERE id=1")


if __name__ == "__main__":
    unittest.main()

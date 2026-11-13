"""复习计划：确定性排期、顺序、筛选与存储。"""
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import plans  # noqa: E402

POINTS = {"points": [
    {"id": "p1", "course_id": "c1", "course": "测试课程", "title": "高重要未掌握",
     "importance": 0.95, "mastery": 0.2, "frequency": 5, "lecture_no": 1},
    {"id": "p2", "course_id": "c1", "course": "测试课程", "title": "一般已掌握",
     "importance": 0.4, "mastery": 0.8, "frequency": 1, "lecture_no": 2},
    {"id": "p3", "course_id": "c2", "course": "另一门", "title": "别的课",
     "importance": 0.9, "mastery": 0.1, "frequency": 3, "lecture_no": 1},
]}

PAYLOAD = {
    "course_id": "c1", "course": "测试课程", "exam_name": "期中",
    "exam_date": "2026-12-01", "start_date": "2026-11-20",
    "daily_minutes": 60, "buffer_days": 1,
}


class GenerateTest(unittest.TestCase):
    def test_schedules_all_points_within_capacity(self):
        p = plans.generate(PAYLOAD, POINTS)
        self.assertGreater(len(p["tasks"]), 0)
        self.assertEqual(p["unscheduled"], [])
        last = date.fromisoformat("2026-11-30")
        per_day = {}
        for t in p["tasks"]:
            d = date.fromisoformat(t["date"])
            self.assertGreaterEqual(d, date.fromisoformat("2026-11-20"))
            self.assertLessEqual(d, last)
            per_day[d] = per_day.get(d, 0) + t["minutes"]
        self.assertTrue(all(v <= 60 for v in per_day.values()))
        final = next(t for t in p["tasks"] if t["kind"] == "final")
        self.assertEqual(final["date"], last.isoformat())

    def test_study_before_review_and_practice(self):
        p = plans.generate(PAYLOAD, POINTS)
        by_point = {}
        for t in p["tasks"]:
            if t.get("point_id"):
                by_point.setdefault(t["point_id"], []).append(t)
        for tasks in by_point.values():
            study = next(t["date"] for t in tasks if t["kind"] == "study")
            for t in tasks:
                if t["kind"] in ("review", "practice"):
                    self.assertGreaterEqual(t["date"], study)

    def test_low_mastery_filter(self):
        p = plans.generate({**PAYLOAD, "low_mastery_only": True}, POINTS)
        point_ids = {t["point_id"] for t in p["tasks"] if t.get("point_id")}
        self.assertEqual(point_ids, {"p1"})

    def test_invalid_date(self):
        with self.assertRaises(ValueError):
            plans.generate({**PAYLOAD, "exam_date": "2026-11-01"}, POINTS)
        with self.assertRaises(ValueError):
            plans.generate({**PAYLOAD, "exam_date": "不是日期"}, POINTS)

    def test_no_matching_points(self):
        with self.assertRaises(ValueError):
            plans.generate({**PAYLOAD, "course_id": "missing"}, POINTS)
class StorageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.old = (plans.DATA, plans.DATA_EXAMPLE)
        plans.DATA = root / "data"
        plans.DATA_EXAMPLE = root / "data.example"

    def tearDown(self):
        plans.DATA, plans.DATA_EXAMPLE = self.old
        self.tmp.cleanup()

    def test_upsert_load_set_done_delete(self):
        p = plans.generate(PAYLOAD, POINTS)
        saved = plans.upsert(p)
        self.assertEqual(saved["id"], p["id"])
        self.assertEqual(saved["summary"]["task_count"], len(p["tasks"]))

        doc = plans.load()
        self.assertEqual(doc["source"], "file")
        self.assertEqual([x["id"] for x in doc["plans"]], [p["id"]])
        self.assertTrue(doc["plans"][0]["summary"]["days"])

        done_id = p["tasks"][0]["id"]
        updated = plans.set_done(p["id"], [done_id])
        self.assertEqual(updated["summary"]["done_count"], 1)
        self.assertTrue(next(t for t in updated["tasks"] if t["id"] == done_id)["done"])

        self.assertTrue(plans.delete(p["id"]))
        self.assertEqual(plans.load()["plans"], [])


if __name__ == "__main__":
    unittest.main()
"""只读汇总的数据读取与筛选。"""
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import readonly  # noqa: E402


class ReadonlyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data = root / "data"
        self.data.mkdir()
        (self.data / "courses.json").write_text(json.dumps({
            "source": "demo",
            "courses": [{
                "id": "c1", "name": "测试课程", "term": "2026",
                "lectures": [{"id": "L1", "no": 1, "title": "第一讲", "job_id": None}],
            }],
        }, ensure_ascii=False), encoding="utf-8")
        (self.data / "exam_points.json").write_text(json.dumps({
            "source": "demo",
            "points": [
                {"id": "p1", "course_id": "c1", "course": "测试课程", "title": "Dijkstra 最短路",
                 "summary": "最短路", "importance": 0.9, "frequency": 5, "mastery": 0.2,
                 "lecture_id": "L1", "lecture_no": 1, "tags": ["图论"], "confidence": 0.9},
                {"id": "p2", "course_id": "c1", "course": "测试课程", "title": "普通考点",
                 "summary": "一般", "importance": 0.4, "frequency": 1, "mastery": 0.8,
                 "lecture_id": "L1", "lecture_no": 1, "tags": ["其他"], "confidence": 0.8},
            ],
        }, ensure_ascii=False), encoding="utf-8")
        self.old = (readonly.DATA, readonly.DATA_EXAMPLE)
        readonly.DATA = self.data
        readonly.DATA_EXAMPLE = root / "data.example"

    def tearDown(self):
        readonly.DATA, readonly.DATA_EXAMPLE = self.old
        self.tmp.cleanup()

    def test_courses(self):
        out = readonly.courses(None)
        self.assertEqual(out["source"], "demo")
        self.assertEqual(out["courses"][0]["name"], "测试课程")

    def test_empty_exam_database_does_not_hide_courses(self):
        (self.data / "exam_imports.sqlite3").touch()
        with patch.object(readonly.exam_extract.sqlite3, "connect") as connect:
            out = readonly.courses(None)
        connect.assert_not_called()
        self.assertEqual(out["courses"][0]["name"], "测试课程")

    def test_locked_exam_database_does_not_hide_courses(self):
        with closing(sqlite3.connect(self.data / "exam_imports.sqlite3")) as conn:
            conn.execute("CREATE TABLE placeholder (id INTEGER)")
            conn.execute("BEGIN EXCLUSIVE")
            out = readonly.courses(None)
        self.assertEqual(out["courses"][0]["name"], "测试课程")

    def test_health_uses_lecture_coverage(self):
        out = readonly.health(None)
        self.assertEqual(out['source'], 'demo')
        self.assertEqual(out['courses'][0]['score'], 100)
        self.assertEqual(out['courses'][0]['covered_count'], 1)
        self.assertEqual(out['courses'][0]['issues'], [])

    def test_importance_and_mastery_filters(self):
        high = readonly.exam_points(importance="high")["points"]
        self.assertEqual([p["id"] for p in high], ["p1"])
        low = readonly.exam_points(mastery="low")["points"]
        self.assertEqual([p["id"] for p in low], ["p1"])

    def test_search(self):
        out = readonly.search("Dijkstra", None)
        self.assertEqual([p["id"] for p in out["points"]], ["p1"])
        self.assertEqual(out["courses"], [])


if __name__ == "__main__":
    unittest.main()

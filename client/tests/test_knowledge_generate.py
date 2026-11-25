"""知识库与资料生成：确定性汇总、多格式产物、路径白名单。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import generate, knowledge, readonly  # noqa: E402


def _write_demo(root: Path) -> None:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "courses.json").write_text(json.dumps({
        "source": "demo",
        "courses": [{"id": "c1", "name": "测试课程", "term": "2026",
                     "lectures": [{"id": "L1", "no": 1, "title": "第一讲", "job_id": None}]}],
    }, ensure_ascii=False), encoding="utf-8")
    (data / "exam_points.json").write_text(json.dumps({
        "source": "demo",
        "points": [
            {"id": "p1", "course_id": "c1", "course": "测试课程", "title": "Dijkstra 最短路",
             "summary": "非负权单源最短路，优先队列松弛。", "importance": 0.95,
             "frequency": 5, "mastery": 0.2, "lecture_id": "L1", "lecture_no": 1,
             "lecture_title": "第一讲", "tags": ["图论", "最短路"], "source_text": "不能有负权边。"},
            {"id": "p2", "course_id": "c1", "course": "测试课程", "title": "AVL 树的旋转",
             "summary": "LL/RR/LR/RL 四种旋转。", "importance": 0.65,
             "frequency": 2, "mastery": 0.7, "lecture_id": "L1", "lecture_no": 1,
             "lecture_title": "第一讲", "tags": ["树", "AVL"], "source_text": "平衡因子绝对值不超过 1。"},
        ],
    }, ensure_ascii=False), encoding="utf-8")


class KnowledgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_demo(root)
        self.old = (readonly.DATA, readonly.DATA_EXAMPLE)
        readonly.DATA = root / "data"
        readonly.DATA_EXAMPLE = root / "data.example"

    def tearDown(self):
        readonly.DATA, readonly.DATA_EXAMPLE = self.old
        self.tmp.cleanup()

    def test_all_views(self):
        self.assertEqual(knowledge.knowledge("c1")["total"], 2)
        terms = knowledge.glossary("c1")["terms"]
        self.assertIn("最短路", [t["term"] for t in terms])
        self.assertTrue(knowledge.formulas("c1")["formulas"])
        self.assertEqual(len(knowledge.past_exams("c1")["papers"]), 2)
        self.assertTrue(knowledge.graph("c1")["edges"])
        self.assertEqual(len(knowledge.mindmap("c1")["children"]), 1)
        self.assertTrue(knowledge.compare("c1")["rows"])
        self.assertEqual(len(knowledge.timeline("c1")["items"]), 1)
        syl = knowledge.syllabus("c1")["courses"][0]
        self.assertEqual(syl["covered_count"], 1)


class GenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_demo(root)
        self.old = (readonly.DATA, readonly.DATA_EXAMPLE, generate.GEN_DIR)
        readonly.DATA = root / "data"
        readonly.DATA_EXAMPLE = root / "data.example"
        generate.GEN_DIR = root / "generated"

    def tearDown(self):
        readonly.DATA, readonly.DATA_EXAMPLE, generate.GEN_DIR = self.old
        self.tmp.cleanup()

    def test_create_all_kinds_and_downloads(self):
        for kind in generate.KINDS:
            item = generate.create({"kind": kind, "course_id": "c1", "topic": "图论"}, None)
            self.assertEqual(item["kind"], kind)
            self.assertTrue((generate.GEN_DIR / item["id"] / "notes.md").is_file())
            self.assertTrue((generate.GEN_DIR / item["id"] / "notes.tex").is_file())
            self.assertTrue((generate.GEN_DIR / item["id"] / "notes.csv").is_file())
            self.assertIsNotNone(generate.artifact_path(item["id"], "notes.md"))
            self.assertIsNone(generate.artifact_path(item["id"], "../server.py"))
        data = generate.list_generated("c1")
        self.assertEqual(data["total"], len(generate.KINDS))
        one = generate.get_generated(data["items"][0]["id"])
        self.assertIn("#", one["markdown"])
        self.assertTrue(generate.delete(data["items"][0]["id"]))
        self.assertEqual(generate.list_generated("c1")["total"], len(generate.KINDS) - 1)


if __name__ == "__main__":
    unittest.main()

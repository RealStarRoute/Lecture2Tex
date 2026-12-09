"""练习闭环：出题、检测、组卷、错题和闪卡。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import practice, readonly  # noqa: E402


def _write_points(root: Path) -> None:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "exam_points.json").write_text(json.dumps({
        "source": "demo",
        "points": [
            {"id": "p1", "course_id": "c1", "course": "测试课程", "title": "Dijkstra 最短路",
             "summary": "非负权单源最短路，每次取最小点并松弛。", "importance": 0.95,
             "frequency": 5, "mastery": 0.2, "lecture_no": 1, "lecture_title": "第一讲",
             "tags": ["图论", "最短路"], "source_text": "不能处理负权边。"},
            {"id": "p2", "course_id": "c1", "course": "测试课程", "title": "AVL 树的旋转",
             "summary": "LL/RR/LR/RL 四种旋转维持平衡。", "importance": 0.65,
             "frequency": 2, "mastery": 0.7, "lecture_no": 1, "lecture_title": "第一讲",
             "tags": ["树", "AVL"], "source_text": "平衡因子绝对值不超过 1。"},
        ],
    }, ensure_ascii=False), encoding="utf-8")


class PracticeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        _write_points(root)
        self.old = (readonly.DATA, readonly.DATA_EXAMPLE,
                    practice.QUESTIONS_FILE, practice.QUIZZES_FILE,
                    practice.FLASHCARDS_FILE, practice.WRONG_FILE)
        readonly.DATA = root / "data"
        readonly.DATA_EXAMPLE = root / "data.example"
        practice.QUESTIONS_FILE = root / "questions.json"
        practice.QUIZZES_FILE = root / "quizzes.json"
        practice.FLASHCARDS_FILE = root / "flashcards.json"
        practice.WRONG_FILE = root / "wrongbook.json"

    def tearDown(self):
        (readonly.DATA, readonly.DATA_EXAMPLE,
         practice.QUESTIONS_FILE, practice.QUIZZES_FILE,
         practice.FLASHCARDS_FILE, practice.WRONG_FILE) = self.old
        self.tmp.cleanup()

    def test_generate_check_quiz_and_wrongbook(self):
        made = practice.generate_questions({"course_id": "c1", "count": 6,
                                            "types": ["choice", "fill", "short"]})
        self.assertEqual(made["total"], 6)
        for q in made["questions"]:
            self.assertEqual(set(("coverage", "answerability", "ambiguity", "duplicate",
                                  "leakage", "difficulty_fit", "overall", "passed")),
                             set(q["quality"]))
        self.assertEqual(practice.list_questions("c1")["total"], 6)
        report = practice.check_questions({})
        self.assertEqual(report["total"], 6)
        self.assertEqual(len(report["dimensions"]), 6)

        quiz = practice.build_quiz({"course_id": "c1", "title": "小测", "time_limit": 20})
        full = practice.get_quiz(quiz["id"], with_answers=True)
        answers = {q["id"]: (q["answer"] if q["type"] == "choice" else q["answer_text"])
                   for q in full["questions"]}
        result = practice.submit_quiz(quiz["id"], answers)
        self.assertEqual(result["score"], result["total_score"])
        self.assertEqual(result["correct"], result["total"])

        wrong = practice.add_wrong({"course_id": "c1", "stem": "错题", "answer": "A"})
        self.assertEqual(practice.list_wrong("c1")["total"], 1)
        self.assertTrue(practice.update_wrong(wrong["id"], True))
        self.assertEqual(practice.list_wrong("c1")["total"], 0)
        self.assertEqual(practice.list_wrong("c1", include_resolved=True)["total"], 1)
        self.assertTrue(practice.delete_wrong(wrong["id"]))

    def test_flashcards_review(self):
        cards = practice.flashcards("c1")["cards"]
        self.assertEqual(len(cards), 2)
        out = practice.review_card(cards[0]["id"], "good")
        self.assertGreaterEqual(out["interval"], 1)
        self.assertGreaterEqual(out["reviews"], 1)
        again = practice.flashcards("c1")["cards"]
        self.assertTrue(any(c["reviews"] >= 1 for c in again))


if __name__ == "__main__":
    unittest.main()

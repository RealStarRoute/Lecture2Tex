"""练习闭环与作业批改：出题、检测、组卷、错题、闪卡、评分与申诉。"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import grading, practice, readonly  # noqa: E402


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


class GradingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.old = (grading.FILE, grading.DATA_EXAMPLE)
        grading.DATA_EXAMPLE = root / "example"
        grading.DATA_EXAMPLE.mkdir()
        grading.FILE = root / "data" / "submissions.json"
        (grading.DATA_EXAMPLE / "submissions.json").write_text(json.dumps({
            "source": "demo",
            "assignments": [{"id": "hw1", "course": "测试课程", "title": "HW1",
                             "full_score": 100, "rubric": [{"name": "正确性", "weight": 40},
                                                           {"name": "步骤", "weight": 30},
                                                           {"name": "表达", "weight": 30}],
                             "common_errors": ["条件写错"]}],
            "submissions": [{"id": "s1", "assignment_id": "hw1", "student": "张三",
                             "status": "pending", "text": "非负权，优先队列松弛。",
                             "answers": [{"no": 1, "points": 50, "text": "非负权，优先队列松弛。",
                                          "keywords": ["非负", "优先队列", "松弛"], "expected_len": 20}]}],
        }, ensure_ascii=False), encoding="utf-8")

    def tearDown(self):
        grading.FILE, grading.DATA_EXAMPLE = self.old
        self.tmp.cleanup()

    def test_grade_accept_appeal_export(self):
        over = grading.overview()
        self.assertEqual(over["assignments"][0]["pending_count"], 1)
        data = grading.assignment("hw1")
        self.assertEqual(len(data["submissions"]), 1)
        detail = grading.get_submission("s1")
        self.assertEqual(detail["submission"]["student"], "张三")
        graded = grading.grade("s1")
        self.assertGreaterEqual(graded["submission"]["score"], 0)
        self.assertLessEqual(graded["submission"]["confidence"], 1)
        self.assertTrue(graded["submission"]["rows"])
        accepted = grading.accept("s1", {"score": 88})
        self.assertEqual(accepted["score"], 88)
        self.assertEqual(accepted["status"], "confirmed")
        appealed = grading.appeal("s1", "步骤分有异议")
        self.assertEqual(appealed["status"], "appealed")
        self.assertIn("申诉", grading.export_csv("hw1"))
        self.assertEqual(grading.batch_grade("hw1")["graded"], 1)


    def test_similarity_marks_duplicate_answers(self):
        doc = json.loads((grading.DATA_EXAMPLE / 'submissions.json').read_text(encoding='utf-8'))
        doc['submissions'].append({
            'id': 's2', 'assignment_id': 'hw1', 'student': '李四',
            'status': 'pending', 'text': '非负权，优先队列松弛。',
            'answers': [{'no': 1, 'points': 50, 'text': '非负权，优先队列松弛。',
                         'keywords': ['非负', '优先队列', '松弛'], 'expected_len': 20}],
        })
        grading.FILE.parent.mkdir(parents=True, exist_ok=True)
        grading.FILE.write_text(json.dumps(doc, ensure_ascii=False), encoding='utf-8')
        out = grading.similarity('hw1', 0.5)
        self.assertEqual(out['flagged'], 1)
        self.assertGreaterEqual(out['max_score'], 0.5)
        self.assertEqual(out['pairs'][0]['left_student'], '张三')

if __name__ == "__main__":
    unittest.main()

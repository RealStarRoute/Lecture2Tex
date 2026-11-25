"""考点提取的出处、跳过与重复导入回归。"""
import io
import json
import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from app import exam_extract, readonly


NOTES = """物理讲义
目录
1 动量 ........................... 2

1 动量
时间 00:47–01:20
动量是描述物体机械运动状态的物理量。
\f定义 1.1 (动量). 质点的动量等于质量与速度的乘积。
本节小结 动量是矢量，方向与速度相同。
时 间 锚 点： 00:47 01:20
2 作业说明
时间 01:21–02:00
本周作业请在系统中按时提交。
\f"""


class ExamExtractTest(unittest.TestCase):
    def test_extract_uses_body_and_preserves_evidence_pages(self):
        title, points = exam_extract.extract_text(NOTES)
        self.assertEqual(title, "物理讲义")
        self.assertEqual([(p["title"], p["page"]) for p in points], [("动量", 2), ("动量", 1)])
        section = points[1]
        self.assertEqual((section["start"], section["end"]), (47, 80))
        self.assertEqual(section["evidence_page"], 2)
        self.assertEqual(section["source_text"], "动量是矢量，方向与速度相同。")

    def test_batch_import_merges_titles_and_deduplicates_pdf_bytes(self):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("notes/1.pdf", b"%PDF-one")
            z.writestr("notes/2.pdf", b"%PDF-two")
            z.writestr("notes/scan.pdf", b"%PDF-scan")

        def read_pdf(content):
            if content.endswith(b"scan"):
                raise ValueError("PDF 没有可读文本层")
            return NOTES

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(exam_extract, "_pdf_text", side_effect=read_pdf), \
                patch.object(readonly, "DATA", Path(tmp)):
            params = dict(filename="notes.zip", body=archive.getvalue(),
                          course_id="physics", course="物理学")
            result = exam_extract.import_file(Path(tmp), **params)
            self.assertEqual((result["imported"], len(result["skipped"])), (2, 1))
            repeat = exam_extract.import_file(Path(tmp), **params)
            self.assertEqual((repeat["imported"], repeat["duplicates"]), (0, 2))
            points = readonly.exam_points(course="physics", importance="high")["points"]
            self.assertEqual(len(points), 1)
            self.assertEqual(points[0]["frequency"], 2)
            self.assertEqual(len(points[0]["sources"]), 4)
            self.assertEqual(len(readonly.courses(None)["courses"][-1]["lectures"]), 2)


    def test_formula_layout_uses_original_page_and_retains_prose(self):
        notes = """物理讲义
定理 5.3 (动能定理).
                    W� = ∆Ek,
合外力做的功等于动能变化。
本节小结
"""
        point = exam_extract.extract_text(notes)[1][0]
        self.assertEqual(point["summary"], "合外力做的功等于动能变化。")
        self.assertEqual(point["formula_pages"], [1])
        jpeg = bytes.fromhex("ffd8ffd9")
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(exam_extract, "_pdf_text", return_value=notes), \
                patch.object(exam_extract, "_page_jpeg", return_value=jpeg) as render:
            path = Path(tmp)
            args = dict(filename="1.pdf", body=b"%PDF-example", course_id="physics", course="物理学")
            result = exam_extract.import_file(path, **args)
            self.assertEqual(result["imported"], 1)
            point = exam_extract.imported(path)[1][0]
            self.assertEqual(point["image_pages"], [1])
            self.assertEqual(exam_extract.page_image(path, "physics", point["digest"], 1), jpeg)
            self.assertIsNone(exam_extract.page_image(path, "another-course", point["digest"], 1))
            self.assertEqual(exam_extract.import_file(path, **args)["duplicates"], 1)
            render.assert_called_once_with(args["body"], 1)

            with sqlite3.connect(path / "exam_imports.sqlite3") as conn:
                doc = json.loads(conn.execute("SELECT payload FROM documents").fetchone()[0])
                del doc["version"]
                del doc["points"][0]["formula_pages"]
                doc["points"][0]["summary"] = "W� = ∆Ek, 合外力做的功等于动能变化。"
                conn.execute("UPDATE documents SET payload = ?", (json.dumps(doc),))
            self.assertNotIn("�", exam_extract.imported(path)[1][0]["summary"])
            update = exam_extract.import_file(path, **{**args, "filename": "different-name.pdf"})
            self.assertEqual((update["updated"], update["imported"], update["duplicates"]), (1, 0, 0))
            after = exam_extract.imported(path)[1][0]
            self.assertEqual((after["id"], after["document"], after["lecture_no"]), (point["id"], "1.pdf", 1))


    def test_ai_import_replaces_rule_candidates_with_grounded_selection(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(exam_extract, "_pdf_text", return_value=NOTES):
            path = Path(tmp)
            args = dict(filename="1.pdf", body=b"%PDF-test", course_id="physics", course="物理")
            self.assertEqual(exam_extract.import_file(path, **args)["imported"], 1)
            with patch.object(exam_extract, "_chat", return_value=json.dumps({
                "points": [{"id": 999, "summary": "无来源"}, {"id": 1, "summary": "动量等于质量乘速度。第二句应去掉。"}]
            }, ensure_ascii=False)) as chat:
                result = exam_extract.import_file(path, ai_config={}, **args)
                self.assertEqual((result["updated"], result["selected"]), (1, 1))
                point = exam_extract.imported(path)[1][0]
                self.assertEqual(point["summary"], "动量等于质量乘速度。")
                self.assertEqual(point["page"], 2)
                self.assertTrue(point["ai_curated"])
                self.assertEqual(exam_extract.import_file(path, ai_config={}, **args)["duplicates"], 1)
                chat.assert_called_once()

    def test_bad_model_output_does_not_save_any_data(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(exam_extract, "_pdf_text", return_value=NOTES), \
                patch.object(exam_extract, "_chat", return_value='{"points":[{"id":999,"summary":"无来源"}]}'):
            path = Path(tmp)
            with self.assertRaisesRegex(RuntimeError, "未选中有效"):
                exam_extract.import_file(path, filename="1.pdf", body=b"%PDF-test",
                                         course_id="physics", course="物理", ai_config={})
            self.assertEqual(exam_extract.imported(path), ([], []))


if __name__ == "__main__":
    unittest.main()

"""Evidence and suggested edits may only be shortened on byte-for-byte agreement."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_writer as writer


class ChapterRedundancyTests(unittest.TestCase):
    def test_readonly_formula_pointer_retains_source_and_provenance(self):
        eq = r"\int_{-\infty}^{\infty} f(x)\,dx = 1"
        line = "501.752 formula ocr:B013L046 " + eq
        head = f"章5\n前文公式（只读）\n{eq}\n前接（只读）\n{line}\n后接（只读）\n"
        compact = writer._link_neighbor_formulas(head)
        self.assertEqual(compact.count(eq), 1)
        self.assertIn(line, compact)
        self.assertIn("见前接 B013L046", compact)
        self.assertEqual(writer._link_neighbor_formulas(compact), compact)
        for other in (head.replace("= 1", "= 0", 1),
                      head.replace("formula ocr:", "speech asr:"),
                      head.replace(line, line + "\n" + line.replace("046", "050")),
                      head.replace(line, line + "\n" + line.replace("= 1", "= 0")),
                      head.replace("前接（只读）", "本章证据")):
            self.assertEqual(writer._link_neighbor_formulas(other), other)

    def test_verified_copy_leaves_the_actual_edit_for_validation(self):
        body = "甲式\n=乙式\n取近似结果。"
        answer = dict(checks="逐式对照题设和取值条件后得到的核对结果。", edits=[
            dict(line=1, new="甲式\n=乙式", proof="第一行第二行公式都不变"),
            dict(line=3, new="取精确结果。", proof="两式是整数计算的等式")])
        normalized = writer._collapse_unchanged_quotes(body, answer)
        self.assertEqual(answer["edits"][0]["new"], "甲式\n=乙式")
        self.assertEqual(writer.checked_lines(body, normalized), "甲式\n=乙式\n取精确结果。")

    def test_ambiguous_or_changed_multiline_proposals_still_fail(self):
        body = "甲式\n=乙式\n取近似结果。"
        first = dict(line=1, new="甲式\n=乙式", proof="两式是整数计算的等式")
        for edits in ([dict(first, new="甲式\n=丙式")], [dict(first, new="甲式\n")],
                      [dict(first, new="乙式\n=乙式")], [dict(first, line=2)],
                      [dict(first, proof="")], [first, dict(first, line=2, new="=丙式")],
                      [first, first], [dict(first, line=True)], [dict(first, new="甲式\n=乙式\n下一行")]):
            answer = dict(checks="逐式对照题设和取值条件后得到的核对结果。", edits=edits)
            with self.assertRaises(ValueError):
                writer.checked_lines(body, writer._collapse_unchanged_quotes(body, answer))

    def test_protected_exact_table_uses_real_line_numbers(self):
        table = "表头\n一行数据\n另一行"
        self.assertIn("L4–L6", writer._immutable_table_notice("甲\n\n乙\n" + table + "\n丙", table))
        for body in (table + "\n" + table, "另一表", table + "余文", "前缀" + table):
            self.assertEqual("", writer._immutable_table_notice(body, table))


if __name__ == "__main__":
    unittest.main()

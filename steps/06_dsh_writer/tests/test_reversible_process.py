import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reversible_process import repair


WORK = "功转化为热的过程是不可逆的，这是热力学第二定律的开尔文表述。"
SLOW = r"若过程无限慢，即为准静态过程，则 \(A_1=p\Delta V=A_2\)，耗散为零，过程可逆。"
BODY = "\\section{自由膨胀的熵变}\n\\subsection{作业与预习}\n\\end{document}\n"


class Reversible(unittest.TestCase):
    def test_conditions(self):
        src = WORK + "\n活塞膨胀、压缩。\n" + r"\tsmarkcopy{12:14}{" + SLOW + "}"
        out = repair(src)
        self.assertIn("唯一效果", out)
        self.assertIn(r"\tsmarkcopy{12:14}{在无摩擦", out)
        self.assertIn(r"\(A_1=p\Delta V=A_2\)", out)
        self.assertEqual(repair(out), out)

    def test_unchanged(self):
        for src in (SLOW, "反例。\n" + WORK, "% " + WORK, "判断正误。\n活塞压缩、膨胀。\n" + SLOW):
            self.assertEqual(repair(src), src)

    def test_assignment(self):
        with tempfile.TemporaryDirectory() as d:
            lines = ["自由膨胀熵变", "可逆等温膨胀", "讨论：1）也可以设计其它的路径过程来计算（作业 8-17）"]
            items = [dict(src="ocr:b", text=l, board="x", t=6523.3) for l in lines]

            def process(src):
                Path(d, "fuse.json").write_text(json.dumps({"sections":[{"blocks":items}]}))
                return repair(src, d)

            out = process(BODY)
            self.assertIn(r"\tsmarkcopy{1:48:43}{作业 8-17", out)
            self.assertEqual(out.count("作业与预习"), 1)
            self.assertEqual(process(out), out)
            items[0]["board"] = "other"
            self.assertEqual(process(BODY), BODY)
            items[0]["board"] = "x"
            items[-1]["src"] = "asr:t"
            self.assertEqual(process(BODY), BODY)
            items[-1]["src"] = "ocr:b"
            items[0]["text"] += "作业取消"
            self.assertEqual(process(BODY), BODY)


if __name__ == "__main__":
    unittest.main()

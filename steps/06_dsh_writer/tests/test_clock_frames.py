"""Require repeated readings from a single page before changing frame names."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class FrameLabelsTest(unittest.TestCase):
    evidence = """1 text ocr:B2L01 甲站（S′） $T_A$ 0:20
2 text ocr:B2L02 乙站 0:30
3 text ocr:B2L03 (S)
4 text ocr:B2L04 甲站 $1:40$
5 text ocr:B2L05 (S')
6 text ocr:B2L06 乙站（S） 2:50"""
    body = r"""设甲站所在的参考系为 \(S\)，乙站所在的参考系为 \(S'\)。
在甲站的参考系 \(S\) 中观察 \(1{:}40\) 的示数。"""

    def test_repeated_inline_and_separate_labels(self):
        frames = c.clock_frames(self.evidence)
        self.assertEqual(frames,{"甲站":"S'", "乙站":"S"})
        out = c.align_clock_frames(self.body,frames)
        self.assertIn(r"甲站所在的参考系为 \(S'\)，乙站所在的参考系为 \(S\)",out)
        self.assertIn(r"甲站的参考系 \(S'\)",out)
        self.assertEqual(c.align_clock_frames(out,frames),out)

    def test_no_guess_from_incomplete_or_mixed_pages(self):
        for source in (self.evidence.replace("B2L05","B3L05"),
                       self.evidence.replace("(S')","(S)"),
                       self.evidence.replace("B2L05","B2L08"),
                       self.evidence.replace("1:40","无读数"),
                       self.evidence+"\n7 text ocr:B3L01 甲站（S） 3:40"):
            self.assertEqual(c.clock_frames(source),{})

    def test_other_equations_redefinition_or_ambiguous_names_stay_unchanged(self):
        frames = c.clock_frames(self.evidence)
        for text in ("另取一组记号。"+self.body, self.body+r"记 \(\Delta t'\)。",
                     self.body+r"另有 \(S\) 系。",self.body.replace("乙站","丙站"),
                     self.body.replace("1{:}40","九点"),self.body.replace("S'", "S")):
            self.assertEqual(c.align_clock_frames(text,frames),text)

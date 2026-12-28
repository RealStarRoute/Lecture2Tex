"""Merged slide captions keep every original playback destination."""
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_variants as sv


def page(*captions, n=1):
    body = " ".join(
        text + rf" \tstamp{{11:{10+i}}}{{图 · figure:fig\_{i:04d}}}\allowbreak"
        for i, text in enumerate(captions))
    return (r"\begin{center}\includegraphics{pictures/fig_0010_page.png}"
            r"\\[2pt]{\small\textbf{图 " + str(n) + r"}\quad PPT：" + body +
            r"}\label{fig:" + str(n) + r"}\end{center}" + "\n")


class TestMergedCaptions(unittest.TestCase):
    def compact(self, tex):
        with tempfile.TemporaryDirectory() as tmp:
            result = sv.repair(tmp, tex)
            self.assertEqual(result, sv.repair(tmp, result))
        pattern = r"\\tstamp\{[^}]*\}\{[^}]*\}\\allowbreak"
        self.assertEqual(re.findall(pattern, tex), re.findall(pattern, result))
        return result

    def test_three_labels_keep_formula_and_three_links(self):
        common = "麦克斯韦速率分布曲线，标注最概然、平均及方均根速率"
        result = self.compact(page(common + "位置。", common + "位置与公式。", common + "。"))
        self.assertEqual(result.count(common), 1)
        self.assertIn("位置与公式。", result)

    def test_general_label_variants_and_exact_duplicates(self):
        result = self.compact(page("光路图，标注了焦点位置。", "光路图，标注焦点。",
                                   "焦距为 $f$。", "焦距为 $f$"))
        self.assertEqual(result.count("光路图"), 1)
        self.assertEqual(result.count("$f$"), 1)
        self.assertIn("焦点位置", result)

    def test_distinct_details_and_page_boundaries(self):
        tex = page("能级图，标注跃迁位置。", "能级图，标注跃迁方向。", "频率", "负频率",
                   "$E_1$", "$E_2$") + page("频率", n=2)
        self.assertEqual(tex, self.compact(tex))

    def test_unverified_images_and_unrecognized_links_untouched(self):
        tex = page("相同文字", "相同文字")
        for source in (tex.replace("_page.png", ".png"),
                       tex.replace("11:10", "invalid")):
            self.assertEqual(self.compact(source), source)

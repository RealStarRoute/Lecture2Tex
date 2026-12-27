"""有唯一题干证据的表格误放在曲线说明处。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as chapters


class TableBindingTest(unittest.TestCase):
    def setUp(self):
        self.fig = dict(id="FIG005", placeholder="%%FIG5%%", image="sample.png",
                        caption="PPT：记录表共 5 行（1K 至 5K），每行 3 个数据。",
                        anchor_text="5行读数，每行采样3次，记录温度。")
        self.reading = "表格，逐行标记 1K、2K、3K、4K、5K，无坐标轴、曲线、箭头。"
        self.prompt = r"记录温度，\(5\) 组，\(1K,\dots,5K\)，每组 \(3\) 次。"
        self.desc = r"图中给出响应曲线 \(y(x)\) 随 \(x\) 的变化：曲线单调下降。"
        self.body = "\n\n".join([r"\subsection{测量}", self.prompt, "求平均值。",
                                 r"\subsection{响应规律}", "由上式可知。", "%%FIG5%%", self.desc])

    def fix(self, text, reading=None, **fields):
        rows = chapters.visual_rows([dict(self.fig, **fields)],
                                    {"sample.png":reading or self.reading}, "", {})
        return chapters.ground_figure_prose(text, rows)

    def test_move_table_only_and_keep_all_math(self):
        out = self.fix(self.body)
        self.assertIn(self.prompt+"\n\n%%FIG5%%\n\n求平均值。", out)
        self.assertEqual(out.count("%%FIG5%%"), 1)
        self.assertTrue(out.endswith(self.desc.replace("图中给出", "考察")))
        self.assertEqual(self.fix(out), out)

    def test_no_move_without_agreeing_visual_evidence(self):
        for args in (dict(reading=self.reading+"右边还有曲线。"),
                     dict(reading="表格，逐行为 2K、3K、4K。"),
                     dict(reading="实验装置，刻度 1K、5K。"),
                     dict(anchor_text="温度。"), dict(anchor_text="15行读数，每行采样3次，记录温度。"),
                     dict(caption=self.fig["caption"].replace("1K","2L"))):
            self.assertEqual(self.fix(self.body, **args), self.body)

    def test_legacy_rows_require_contiguous_labels_and_explicit_no_curve(self):
        body = self.body.replace(r"1K,\dots", r"1K,2K,\dots")
        row = dict(placeholder="%%FIG5%%", caption=self.fig["caption"], evidence=self.reading)
        for reading in (self.reading, self.reading.replace("1K、", "")):
            out = chapters.ground_figure_prose(body, [dict(row, evidence=reading)])
            self.assertLess(out.index("%%FIG5%%"), out.index("求平均值。"))
        for evidence in (self.reading.replace("3K、", ""), self.reading.replace("、曲线", ""),
                         self.reading.replace("5K", "15K")):
            self.assertEqual(chapters.ground_figure_prose(body, [dict(row, evidence=evidence)]), body)
        self.assertEqual(chapters.ground_figure_prose(self.body, [row]), self.body)
        self.assertEqual(self.fix(body, anchor_text="不同题的6行数据，测量4次。"), body)

    def test_no_move_when_ambiguous_or_unsafe(self):
        for text in (self.body+"\n"+self.prompt,
                     self.body+"\n详见图 4。",
                     self.body+r"\ref{fig:5}",
                     self.body.replace("5K", "15K"),
                     self.body.replace("记录温度", "采集一组"),
                     self.body.replace("图中给出", "比较图中"),
                     self.body.replace("响应曲线", "红色响应曲线"),
                     self.body.replace("由上式可知。", "如下图所示。"),
                     self.body.replace("%%FIG5%%", "%%FIG6%%\n%%FIG5%%"),
                     self.body.replace("求平均值。", "%%FIG7%%"),
                     self.body.replace(r"\subsection{响应规律}", "然后。"),
                     self.body.replace(self.prompt, "\\begin{quote}\n"+self.prompt+"\n\\end{quote}")):
            with self.subTest(text=text):
                self.assertEqual(self.fix(text), text)


if __name__ == "__main__":
    unittest.main()

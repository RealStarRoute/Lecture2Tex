"""跨段错图只移动已有占位符。引用、歧义和原材料一律保留。"""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import align_named_charts, bind_unlabeled_figures


FIG = dict(id="FIG018", placeholder="%%FIG18%%", source_id="figure:fig_1234",
           caption=r"PPT：输出电压随电阻阻值变化的曲线，含 $2U$ 基准线。")
OLD = "图中左右两侧的介质由隔板分开。"
NEW = r"图中横轴为电阻阻值，纵轴为输出电压（单位伏），另有 \(2U\) 参考线。"
RAW = "\n".join([
    r"\begin{document}", "% packets: 1-5", r"\section{测量}", "%%FIG10%%",
    r"\subsection{容器}", "容器结构：", "%%FIG18%%", OLD, "",
    r"\subsection{电路测量}", "结果如下：", "", NEW,
    "讨论器件。", "%%FIG25%%", r"\end{document}",
])


class ChartAlignmentTests(unittest.TestCase):
    def test_only_slot_moves_order_caption_and_prose_unchanged(self):
        for item in (FIG, dict(FIG, caption="横坐标表示电阻阻值，纵坐标表示输出电压。",
                               anchor_text="电路测量（实验结果）")):
            with self.subTest(item=item):
                before = dict(item)
                output, log = align_named_charts(RAW, [item])
                self.assertEqual(log[0]["action"], "moved")
                self.assertEqual(output, RAW.replace("%%FIG18%%\n","").replace(NEW,"%%FIG18%%\n"+NEW))
                self.assertEqual(re.findall(r"%%FIG\d+%%", output), re.findall(r"%%FIG\d+%%", RAW))
                self.assertEqual(item, before)
                self.assertEqual(align_named_charts(output, [item]), (output, []))
                self.assertEqual(bind_unlabeled_figures(output, [item]), output)

    def test_ambiguous_and_protected_inputs_get_warning_only(self):
        for sample in (RAW.replace("2U", "3U"), RAW.replace(NEW,NEW+"\n"+NEW),
                       RAW.replace("电路测量", "另一个题目").replace(NEW, "见图 2。\n"+NEW),
                       RAW.replace(OLD,"图中也给出输出电压。"), RAW.replace("容器结构", "见下图"),
                       RAW.replace("结果如下", "%%FIG21%%\n结果如下"),
                       RAW.replace("结果如下", r"\begin{example}"+"\n结果如下"),
                       RAW.replace("容器结构", r"\begin{quote}"+"\n容器结构"),
                       RAW.replace(r"\subsection{电路测量}", r"\section{电路测量}"),
                       RAW.replace("电阻阻值", "阻值"), RAW.replace(NEW, "图中纵轴为横坐标。"),
                       RAW.replace(NEW, "图中横轴为输出电压，纵轴为电阻阻值，有 $2U$ 参考线。"),
                       RAW.replace("讨论器件", r"见图~\ref{fig:fig_1234}"),
                       RAW.replace("讨论器件", "Fig. 18")):
            with self.subTest(sample=sample):
                out, log = align_named_charts(sample,[FIG])
                self.assertEqual(out, sample)
                self.assertEqual(log[0]["action"], "warning")

    def test_only_unique_publishable_candidates(self):
        for other in (dict(FIG, placeholder="%%FIG55%%"),
                      dict(FIG, placeholder="%%FIG97%%", caption="电阻阻值与输出电压关系图")):
            out, log = align_named_charts(RAW,[FIG,other])
            self.assertEqual(out,RAW)
            self.assertEqual(log[0]["action"], "warning")
        for settings in ({"reference_only":True}, {"refine":{"reference_only":True}}, {"id":"REF018"}):
            out, log = align_named_charts(RAW, [dict(FIG,**settings)])
            self.assertEqual(out,RAW)
            self.assertEqual(log[0]["action"], "warning")
        # No original slot / no caption: no invented substitute.
        self.assertEqual(align_named_charts(RAW, []), (RAW, []))
        no_slot = RAW.replace(FIG["placeholder"],"")
        self.assertEqual(align_named_charts(no_slot,[FIG]), (no_slot, []))


if __name__ == "__main__":
    unittest.main()

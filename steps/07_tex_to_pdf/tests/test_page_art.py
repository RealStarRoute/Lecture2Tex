"""Page-end fitting must never move prose or repeat figure destinations."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tex_to_pdf as T


class PageArtTest(unittest.TestCase):
    block = r"""\begin{center}
\includegraphics[width=.55\linewidth,height=.22\textheight,keepaspectratio]{pictures/f.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：容器示意图 \tstamp{01:00}{图}}\label{fig:1}
\end{center}"""

    def test_duplicate_reference_requires_identical_table_and_scope(self):
        table = r"""
\[
g_0=\int e^x\,dx=e^x,\qquad
g_1=\int x\,dx=x^2/2,
\]
\[
g_2=\int x^2\,dx=x^3/3,\qquad
g_3=\int x^3\,dx=x^4/4.
\]
\tsmarkcopy{10:15}{其中 \(\alpha>0\)。}
"""
        doc = (r"\begin{document}"+"\n"+r"\tsmarkcopy{09:03}{高斯积分公式为}"+table
               + r"\tsmarkcopy{10:14}{用到下列高斯积分：}")
        result = T._reference_repeated_integrals(doc+table)
        self.assertIn("上文的高斯积分", result)
        self.assertIn("10:14", result)
        self.assertEqual(result.count(r"\int"), 4)
        self.assertEqual(result.count("\n"), (doc+table).count("\n"))
        for other in (table.replace("x^4","x^5"), table.replace("alpha","beta"),
                      table.replace("g_3",r"\label{x}g_3")):
            self.assertEqual(T._reference_repeated_integrals(doc+other), doc+other)

    def test_comparison_slide_needs_all_three_labels(self):
        src = "\\documentclass{ctexart}\n\\begin{document}\n" + "\n".join(
            r"\tsmarkcopy{00:15}{“"+name+"”：曲线向上。}\n"+
            self.block.replace("容器示意图","“"+name+"”的曲线图").replace("f.png",name+"_slide.png")
            for name in "甲乙丙") + "\n\\end{document}"
        result = T._compact_figures(src)
        self.assertEqual(result.count(".318"),3)
        self.assertEqual(result.count("曲线向上"),3)
        self.assertEqual(result.count("tstamp"),3)
        for bad in (src.replace("“甲”","“丁”",1),src.replace("01:00","02:00",1)):
            self.assertNotIn(".318", T._compact_figures(bad))

    def test_pair_only_safe_neighboring_integrals(self):
        doc = r"""\begin{document}
\[
g_0=\int_0^1 1\,dx=1,
\]
\[
g_1=\int_0^1 x\,dx=\frac{1}{2}.
\]
\end{document}"""
        out = T._pair_moments(doc)
        self.assertIn(r"\wd0+\wd2+3em", out)
        self.assertEqual(out.count("\n"), doc.count("\n"))
        self.assertEqual(out.count(r"\int"), 2)
        self.assertEqual(T._pair_moments(out), out)
        for other in ("g_2", "h_1", r"\label{x}g_1", r"g_1\tag{1}",r"g_1=\input{x}"):
            raw = doc.replace("g_1", other)
            self.assertEqual(T._pair_moments(raw), raw)

    def test_chart_and_checked_values_are_kept_together(self):
        prefix = "\\documentclass{ctexart}\n\\begin{document}\n"
        a = self.block.replace("容器示意图","概率散点图").replace("f.png","a_context.png")
        b = a.replace("概率散点图","按权重复算，能级 0、1 的概率为 0.5、0.5。").replace("a_context","b_context")
        tex = prefix + a + "\n" + b
        rendered = T._compact_figures(tex)
        self.assertIn(r"\hfill",rendered)
        self.assertEqual(rendered.count("0.5"),2)
        self.assertNotIn(r"\hfill",T._compact_figures(tex.replace("按权重复算","原始读数")))

    def test_same_time_ladder_pair_keeps_ticks_and_height(self):
        prefix = "\\documentclass{ctexart}\n\\begin{document}\n"
        a = self.block.replace("容器示意图","能级图，蓝色圆点与 $8E$ 刻度")
        tex = prefix + a + "\n" + a.replace("f.png","g.png")
        out = T._compact_figures(tex)
        self.assertIn(r"\hfill",out)
        for key in ("$8E$","height=.22","01:00"):
            self.assertEqual(out.count(key),2)
        for changed in (tex.replace("01:00","02:00",1),tex.replace("刻度","读数",1)):
            self.assertNotIn(r"\hfill",T._compact_figures(changed))

    def test_level_sheet_and_two_details_only_when_adjacent_and_simultaneous(self):
        prefix = "\\documentclass{ctexart}\n\\begin{document}\n"
        figs = [self.block.replace("容器示意图","能级分布示意图，"+caption).replace("f.png",path)
                for path,caption in [("a_levels.png","20 种占据方案"),
                                     ("b.png","纵轴能量，蓝点表示粒子"),("c.png","纵轴刻度与蓝点")]]
        tex = prefix + "\n\n".join(figs)
        out = T._compact_figures(tex)
        self.assertEqual(out.count(r"{.25\linewidth}"),2)
        self.assertEqual(out.count(r"\tstamp{01:00}"),3)
        self.assertEqual(out.count(r"\includegraphics"),3)
        for other in (tex.replace("01:00","02:00",1),tex.replace("b.png","c.png"),
                      tex.replace("\n\n","\n说明。\n",1),tex.replace("蓝点","公式",1)):
            self.assertNotIn(r"{.25\linewidth}",T._compact_figures(other))

    def test_simple_sketch_compacts_but_not_a_measurement(self):
        for caption,height in [("单摆示意图",".155"),("单摆示意图及测量刻度",".22")]:
            src = self.block.replace("容器示意图",caption)
            out = T._SINGLE_ART.sub(T._bind_caption,src)
            self.assertIn("height="+height,out)
            self.assertEqual(out.count(caption),1)

    def test_fit_in_place_keeps_one_caption_and_art(self):
        after = "\n" + r"\tsmarkcopy{01:01}{流体沿箭头流动。}\subsection{下一节}"
        out = T._SINGLE_ART.sub(T._bind_caption, self.block + after)
        self.assertTrue(out.endswith(after))
        self.assertIn(r"\ifdim\jxArtSpace>.80\ht0", out)
        self.assertIn(r"\ifinner\else\ifdim\pagegoal<\maxdimen", out)
        for token in (r"\includegraphics", r"\label{fig:1}", r"\tstamp{01:00}", r"图 1"):
            self.assertEqual(out.count(token), 1)
        self.assertEqual(T._SINGLE_ART.sub(T._bind_caption, out), out)

    def test_skip_annotated_and_detailed_slides(self):
        for cap in (r"照片 \tstamp{00:58}{图}", "分布曲线", "电路", "公式", "表格"):
            out = T._SINGLE_ART.sub(T._bind_caption, self.block.replace("容器示意图", cap))
            self.assertNotIn(r"\resizebox", out)

    def test_flow_only_a_self_contained_axis_derivation(self):
        tex = r"""\documentclass{ctexart}
\begin{document}
\subsection{线性拟合}
\tsmarkcopy{00:30}{为比较不同实验条件下的观测值，先选择坐标并转换数据。}\tsmarkcopy{00:32}{横轴表示时间，纵轴表示位移。}
%
\tsmarkcopy{00:34}{各组实验数据分别标在图上。}\tsmarkcopy{00:36}{匀速运动的位置与时间满足以下关系}
\[
x=vt+b
\]
\tsmarkcopy{00:40}{直线斜率给出速度，纵截距给出起点坐标。}\tsmarkcopy{00:45}{拟合时应使用所有数据，同时检查拟合残差的分布是否合理。}
""" + self.block.replace("容器示意图", "位移随时间变化图") + r"""
\tsmarkcopy{01:02}{如果斜率变化很大，需考虑是否满足匀速条件。}
\subsection{其他}
\end{document}"""
        result = T._compact_figures(tex)
        body = result.split(r"\begin{document}")[1]
        self.assertIn(r"\jxFlowMath{x=vt+b}", body)
        self.assertLess(body.index("起点坐标"), body.index(r"\jxPlace"))
        self.assertLess(body.index(r"\jxPlace"), body.index("匀速条件"))
        for token in ("00:30", "00:32", "00:34", "00:36", "00:40", "00:45", "01:00", "01:02",
                      r"\label{fig:1}", r"\includegraphics", "x=vt+b"):
            self.assertEqual(body.count(token), 1)
        self.assertEqual(tex.count("\n"), result.count("\n"))
        for old, new in (("位移随时间变化图", "坐标刻度读数图"), ("横轴", "横线"),
                         ("x=vt+b", r"\begin{aligned}x=vt+b\end{aligned}"),
                         ("直线斜率", r"\label{line}直线斜率"), ("直线斜率", "如下图，直线斜率"),
                         ("\\subsection{其他}", "另有其他内容。")):
            changed = tex.replace(old, new)
            self.assertEqual(T._compact_figures(changed), changed)

    def test_keep_short_numeric_group_with_its_paragraph(self):
        tex = r"""\documentclass{ctexart}
\begin{document}
\paragraph{整数解}
\tsmarkcopy{00:50}{满足总和为一的非负整数解只有}
\[
\begin{gathered}(1,0),\\(0,1).\end{gathered}
\]
""" + self.block + "\n" + r"\end{document}"
        out = T._compact_figures(tex)
        self.assertIn(r"\begin{samepage}\paragraph", out)
        self.assertIn(r"\]\end{samepage}", out)
        for other in [tex.replace("(1,0)", r"(x,y)"), tex.replace("只有", "仅作讨论"),
                      tex.replace("(1,0)", r"(1,2)\\" * 8)]:
            self.assertEqual(T._compact_figures(other), other)

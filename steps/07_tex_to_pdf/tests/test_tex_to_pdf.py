"""⑧ 只做编译：输入文件必须原样交给 TeX 引擎。"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import tex_to_pdf as T  # noqa: E402


class DisplayFirstPassTest(unittest.TestCase):
    def test_approximate_result_on_own_row(self):
        value = r"\times".join([r"1.5\times10^{-4}\,\mathrm{kg}"]*7)
        src = "m\n=\n" + value + "\n" + r"\approx 2\not\ll 1"
        fixed = T._split_unit_substitution(src)
        self.assertEqual(fixed.count(r"\approx"),1)
        self.assertEqual(fixed.count("="),1)
        self.assertIn(value,fixed)
        self.assertIn(r"\begin{aligned}",fixed)

    def test_multiline_equalities_keep_balanced_steps(self):
        first = r"x\approx \left[\frac{a}{b}+\ln n\right]"
        step = "\n=" + r"\frac{1}{2}\ln(2\pi n)"*3
        s = first + step*2
        out = T._split_display_steps(s)
        self.assertIn(first,out)
        self.assertEqual(out.count(r"\\&"),2)
        self.assertEqual(s.count("\n"),out.count("\n"))
        self.assertEqual(out,T._split_display_steps(out))
        for bad in (s.replace("[","("),s.replace("x","%x"),s.replace("x",r"\begin{cases}x")):
            self.assertEqual(T._split_display_steps(bad),bad)

    def test_wide_unit_evaluation_preserves_factors(self):
        factors = r"\times".join([r"1.5\times10^{-4}\,\mathrm{kg}"]*7)
        src = "m=" + factors + r"=2\not\ll 1"
        result = T._split_unit_substitution(src)
        self.assertIn(factors,result)
        self.assertEqual(result.count(r"\\&"),2)
        self.assertIn(r"=2\not\ll 1",result)
        for bad in ["x:="+factors+"=2", "x={"+factors+"=2}", "x="+factors+r"\not=2"]:
            self.assertEqual(T._split_unit_substitution(bad),bad)

    def test_labelled_statements_break_before_trial_layout(self):
        rows = [rf"\text{{第{i}种刚性分子：}}\ i={i},\ E=\frac{{{i}}}{{2}}kT;" for i in [3,5,6]]
        src = "\\usepackage{amsmath}\n\\[\n"+"\n\\qquad\n".join(rows)+"\n\\]"
        fixed = T._prewrap_long_chains(src)
        self.assertIn(r"\begin{aligned}",fixed)
        self.assertTrue(all(r in fixed for r in rows))
        self.assertEqual(src.count("\n"),fixed.count("\n"))
        self.assertEqual(fixed,T._prewrap_long_chains(fixed))
        for skip in [src.replace(";",","),src.replace(r"\text",r"\mathrm"),src.replace("i=","i&=")]:
            self.assertEqual(T._prewrap_long_chains(skip),skip)

    def test_wide_quotients_keep_alignment_and_line_numbers(self):
        first = "+".join([r"2\cdot12"]*9)
        second = "+".join(["24"]*9)
        source = (r"\usepackage{amsmath}" + "\n" + r"\[" + "\n" +
                  r"x=\frac{" + first + "}{84}\n" +
                  r"=\frac{" + second + r"}{84}=\frac{216}{84}" + "\n" + r"\]")
        result = T._prewrap_long_chains(source)
        self.assertIn(r"\begin{aligned}", result)
        self.assertIn(first, result)
        self.assertIn(second, result)
        self.assertEqual(source.count("\n"),result.count("\n"))
        self.assertEqual(result, T._prewrap_long_chains(result))
        small = source.replace(first, "2+2").replace(second, "4")
        self.assertEqual(T._prewrap_long_chains(small),small)

    def test_only_a_matching_isolated_closer_moves(self):
        src = "（提示：写为\n" + r"\[x=y\]" + "\n）\n"
        result = T._attach_display_closer(src)
        self.assertIn(r"x=y\mbox{）}\]",result)
        self.assertEqual(result.count("\n"),src.count("\n"))
        for other in [src.replace("（",""),src.replace("）","）另起一行"),src.replace("x=y",r"\tag{1}x=y")]:
            self.assertEqual(T._attach_display_closer(other), other)

    def test_factorial_denominator_keeps_display(self):
        src = "\\begin{document}\n可得\n" + r"\[W=\frac{N!}{a!b!}.\]"
        self.assertEqual(T._inline_steps(src),src)


class TailLayoutTest(unittest.TestCase):
    def test_dense_tail_only_tightens_heading_and_panel_space(self):
        src = (r"\jxDownload\ctexset{section={beforeskip=7pt},subsection={beforeskip=5pt}}"
               r"\begin{document}\setlength{\baselineskip}{13pt}\normalsize \(a=b\)")
        dense = T._tail_layout("% jixue:dense\n"+src)
        self.assertIn("beforeskip=6pt",dense)
        self.assertIn("beforeskip=4pt",dense)
        self.assertIn(r"\setlength{\smallskipamount}{2pt plus 1pt minus .5pt}",dense)
        self.assertTrue(dense.endswith(src.split(r"\begin{document}")[1]))
        self.assertNotIn(r"\smallskipamount",T._tail_layout(src))

    def test_extra_width_only_for_lecture_without_writing_margin(self):
        src = r"\geometry{left=13mm,right=13mm}\jxDownload\begin{document}\setlength{\abovedisplayskip}{2pt plus 1pt}\[x+y\]"
        self.assertIn("left=11mm",T._tail_layout(src))
        self.assertIn("1.5pt plus 1pt",T._tail_layout(src))
        for other in (src.replace("right=13mm","right=68mm"),src.replace("left=13mm","left=10mm"),
                      src.replace(r"\jxDownload","")):
            self.assertEqual(T._tail_layout(other),other)

    def test_same_lecture_requires_text_art_and_link_targets(self):
        class Page:
            def __init__(self, text="AB", image="fig", links=("u",), top=60):
                self.text, self.image, self.links = text, image, links
                self.top = top
            def get_text(self, mode):
                return [(0,20,0,28,"page"),(0,self.top,0,90,self.text)]
            def get_image_info(self, hashes):
                return [{"digest": self.image}]
            def get_xobjects(self):
                return []
            def get_links(self):
                return [{"uri":u} for u in self.links]

        original = [Page(),Page()]
        self.assertTrue(T._same_lecture(original,[Page(),Page(top=41)]))
        self.assertFalse(T._same_lecture([Page(),Page(top=41)],[Page(),Page("B",top=41)]))
        self.assertTrue(T._same_lecture(original,[Page(),Page("A B", links=("u","u"))]))
        for p in (Page("B"),Page(image="other"),Page(links=("v",))):
            self.assertFalse(T._same_lecture(original,[Page(),p]))

    def test_numbered_archive_without_metadata_keeps_real_title(self):
        src = "\\documentclass{ctexart}\n\\title{线性映射}\n\\begin{document}\\maketitle"
        copy = T._lecture_layout(src,Path("课程资料/代数-老师/4/build/_styled_blue.tex"))
        for part in ("代数-老师","第 4 讲","线性映射"):
            self.assertIn(part,copy)

    def test_literal_error_does_not_start_a_paragraph_in_math(self):
        rows = [r"\[",r"z=\invalid{a}",r"\]"]
        self.assertTrue(T._preserve_at(rows,1).startswith(r"\vcenter"))
        self.assertIsNone(T._preserve_at([r"\input{file}"],0))
        self.assertEqual(T._preserve_at(["普通段落"],0),T._preserve_line("普通段落"))


class ExponentTest(unittest.TestCase):
    def test_denominator_requires_the_same_expression_as_evidence(self):
        good = r"e^{-\frac{\alpha q^2}{kT}}"
        bad = r"e^{-\frac{\alpha q^2}}{kT}"
        self.assertEqual(T._repair_exponent_fraction(bad),bad)
        self.assertEqual(T._repair_exponent_fraction(good + " " + bad),good + " " + good)
        self.assertEqual(T._repair_exponent_fraction(good + " " + good),good + " " + good)


class CompactFigureTest(unittest.TestCase):
    head = r"\documentclass{ctexart}\begin{document}" + "\n"

    def art(self, n, caption="粒子运动示意图"):
        return (r"\begin{center}" + "\n"
                r"\includegraphics[width=.55\linewidth,height=.22\textheight,keepaspectratio]"
                r"{pictures/fNUM.png}" + "\n"
                r"\\[2pt]{\small\textbf{图 NUM}\quad PPT：CAP \tstamp{01:00}{图}}\label{fig:NUM}"
                "\n" r"\end{center}" + "\n").replace("NUM", str(n)).replace("CAP", caption)

    def test_verified_full_grid_stays_large_with_its_link(self):
        src = self.head+self.art(9,"能级分布示意图，展示表中 20 种占据方案。")
        src = src.replace("f9.png","fig_0011_levels.png")
        out = T._SINGLE_ART.sub(T._bind_caption,T._compact_figures(src))
        self.assertIn(r"width=.78\linewidth,height=.39\textheight",out)
        self.assertIn(r"\tstamp{01:00}{图}}\label{fig:9}",out)

    def test_companion_plots_and_lattice_row(self):
        cap="能级占据图，蓝点对应 6 个粒子。"
        paragraph=r"\tsmarkcopy{12:34}{按能量从高到低读出各粒子的能量，故 \(W=120\)。}"+"\n"
        paper=self.head+self.art(1,cap)+paragraph+self.art(2,cap)+paragraph
        output=T._compact_figures(paper)
        self.assertEqual(output.count(paragraph.strip()),2)
        self.assertEqual(output.count(r"\begin{minipage}[t]{.48"),2)
        self.assertEqual(output.count(r"\label{fig:"),2)
        trio=self.head+"".join(self.art(i, "杂质原子在晶格中的示意图") for i in (1,2,3))
        self.assertEqual(T._compact_figures(trio).count(r"{.32\linewidth}"),3)
        self.assertNotIn(r"{.32\linewidth}",T._compact_figures(trio.replace("01:00","06:00",1)))

    def test_repeated_ladders_keep_both_time_links_and_captions(self):
        def ladder(n,axis,weight):
            cap = rf"能级占据示意图，纵轴{axis} $0$ 至 $8E$，蓝点表示粒子，微观态数 \(W={weight}\)。"
            links = " ".join(rf"\tstamp{{{t}}}{{图 · {t} · figure:fig\_{n}{i}}}\allowbreak"
                             for i,t in enumerate(("14:50","26:58")))
            return self.art(n,cap).replace(r"\tstamp{01:00}{图}",links)
        a,b = ladder(10,"刻度",120),ladder(11,"标度为",180)
        prose = r"\tsmarkcopy{14:31}{两图以纵轴能量展示粒子在各能级的占据情况。}"
        paper = self.head.replace(r"\begin{document}",
            r"\href{javascript:app.clipboard.setString('#1')}{#2}\begin{document}")+a+b+prose
        compact = T._compact_figures(paper)
        out = T._reading_stamps(compact)
        self.assertEqual(out.count(r"\begin{minipage}[t]{.48"),2)
        self.assertEqual(out.count(r"\tstamp{"),4)
        self.assertEqual(out.count(prose),1)
        for fig in T._SINGLE_ART.finditer(paper):
            self.assertEqual(compact.count(fig["caption"]+"}"+fig["label"]),1)
            for link in re.findall(r"\\tstamp\{[^}]+\}\{[^}]+\}",fig["caption"]):
                self.assertEqual(out.count(link),1)
        swapped = b.replace("26:58","tmp").replace("14:50","26:58").replace("tmp","14:50")
        for other in (swapped,b.replace("8E","9E"),b.replace("26:58","26:59"),
                      b.replace("能级占据","其他"),"说明如下。\n"+b):
            self.assertNotIn(r"{.48\linewidth}",T._compact_figures(self.head+a+other))

    def test_adjacent_incline_force_diagrams(self):
        src = self.head+self.art(1,"斜面上滑块的受力示意")+self.art(2,r"斜面受力示意图，含 $m_1a_1$ 及支持力。")
        self.assertIn(r"\hfill", T._compact_figures(src))
        self.assertNotIn(r"\hfill", T._compact_figures(src.replace("01:00","02:00",1)))
        self.assertNotIn(r"\hfill", T._compact_figures(src.replace("含","含数据")))
        src = (r"\href{javascript:app.clipboard.setString('#1')}{#2}\begin{document}"
               r"\tstamp{01:10}{图 · 01:10 · figure:fig\_0012}\allowbreak "
               r"\tstamp{01:10}{图 · 01:10 · figure:fig\_0016}\allowbreak")
        self.assertEqual(T._reading_stamps(src).count(r"\tstamp"),1)
        self.assertIn("0016", T._reading_stamps(src))
        self.assertEqual(T._reading_stamps(src.replace("01:10","02:10",2)).count(r"\tstamp"),2)

    def test_count_groups_keep_all_data(self):
        rows = [rf"\({i},0,0\) & 3 & 2 & 6 \\" for i in range(1,21)]
        source="\n".join([r"\begin{tabular}{lrrr}",r"\toprule",
                         r"个人票数（降序） & \(W\) & \(n_0\) & \(n_0 W\) \\",r"\midrule",
                         *rows,r"\midrule",r"合计（20 种） & 60 & & 120 \\",r"\bottomrule",r"\end{tabular}"])
        result=T._short_count_table(source)
        self.assertEqual(result.count("个人票数"),2)
        self.assertEqual(result.count("\n"),source.count("\n"))
        for row in rows:
            self.assertEqual(result.count(row[:-2]),1)
        self.assertIn("合计（20 种） & 60 & & 120",result)
        for other in [source.replace("20 种","19 种"),source.replace("3 &",r"\ref{3} &")]:
            self.assertEqual(T._short_count_table(other),other)

    def test_two_adjacent_vector_views_of_the_same_example(self):
        def sketch(n,what):
            return self.art(n,what).replace("PPT：","板书：").replace(".png","_vec.pdf")
        left=sketch(4,"函数 $y=x^2$ 的图像")
        right=sketch(5,"函数 $y=x^2$ 的图像和坐标系")
        out=T._compact_figures(self.head+left+right)
        self.assertIn(r"\hfill",out)
        self.assertEqual(out.count(r"\label{fig:"),2)
        self.assertEqual(out.count(r"\tstamp"),2)
        self.assertEqual(out.count("$y=x^2$"),2)
        for item in ("题目。\n"+right,right.replace("x^2","x^3"),right.replace("01:00","07:00"),
                     right.replace("图像","图像公式"),right.replace("_vec.pdf",".png")):
            self.assertNotIn(r"\hfill",T._compact_figures(self.head+left+item))

    def test_pair_same_axes_only_and_keep_labels(self):
        left = self.art(1, "$p-V$ 坐标系里的状态点")
        right = self.art(2, "$p-V$ 空间中的膨胀过程")
        out = T._compact_figures(self.head + left + right)
        self.assertIn(r"\hfill", out)
        self.assertEqual(out.count(r"\label{fig:"), 2)
        for other in [right.replace("p-V", "p-T"), right.replace("过程", "过程读数"),
                      "不能跨段落拼图。\n"+right]:
            self.assertNotIn(r"\hfill", T._compact_figures(self.head+left+other))

    def test_flow_keeps_simple_equation_but_stops_at_environment(self):
        s = self.head+self.art(1, "装置示意图")+"图中箭头表示能量传导的方向。"+ "\n"
        eq = r"\[Q_1=A+Q_2.\]"
        block = r"\[\begin{aligned}x&=0\end{aligned}\]"
        out = T._compact_figures(s+eq+"\n"+block)
        self.assertIn(r"\jxFlowMath{Q_1=A+Q_2.}", out)
        self.assertTrue(out.endswith(block))

    def test_explanation_after_art_has_measured_fallback(self):
        src = self.head + self.art(1, "机器示意图") + r"\tsmarkcopy{02:10}{图中箭头表示传热的方向。}" + "\n"
        body = T._compact_figures(src).split(r"\begin{document}")[-1]
        self.assertIn(r"\jxPlace\jxFlowPara{",body)
        self.assertEqual(body.count("图中箭头"),1)

    def test_layout_failure_retries_original_images_without_mutating_source(self):
        from unittest.mock import patch
        from subprocess import CompletedProcess

        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "notes.tex"
            src = self.head + self.art(1) + self.art(2) + r"\end{document}"
            tex.write_text(src, encoding="utf8")
            out = tex.parent / "build"
            attempts = []

            def compile_copy(cmd, **kwargs):
                target = Path(cmd[3])
                attempts.append(target.read_text("utf8"))
                (out / (target.stem + ".pdf")).write_bytes(b"%PDF-test")
                (out / (target.stem + ".log")).write_text(
                    r"Overfull \hbox (16.0pt too wide)" if len(attempts) == 1 else "", encoding="utf8")
                return CompletedProcess(cmd, 0, "", "")

            with patch.object(T, "find_tectonic", return_value="tectonic"), \
                    patch.object(T.subprocess, "run", side_effect=compile_copy):
                rc, pdf, _ = T.compile_tex(tex, out)
            self.assertEqual(rc, 0)
            self.assertTrue(pdf.is_file())
            self.assertEqual(len(attempts), 2)
            self.assertIn(r"\begin{minipage}", attempts[0])
            self.assertEqual(attempts[1], src)
            self.assertEqual(tex.read_text("utf8"), src)

    def test_neighbors_share_row_without_losing_links(self):
        s = self.head + self.art(1) + "\n" + self.art(2)
        out = T._compact_figures(s)
        self.assertEqual(out.count(r"\begin{minipage}"), 2)
        self.assertEqual(out.count(r"\tstamp"), 2)
        self.assertLess(out.index("f1.png"), out.index("f2.png"))
        self.assertEqual(out.count("\n"), s.count("\n"))
        self.assertEqual(T._compact_figures(out), out)

    def test_paragraphs_flow_until_next_heading(self):
        s = (self.head + "如图所示，比较两组粒子的分布。\n" + self.art(1)
             + "\n" + r"\tsmarkcopy{01:01}{进一步观察粒子的分布情况。}"
             + "\n\n此处恢复通栏并继续下一段。\n" + r"\section{下一节}")
        out = T._compact_figures(s)
        body = out.split(r"\begin{document}")[1]
        self.assertEqual(body.count(r"\jxFlowPara{"), 3)
        self.assertIn(r"\hangafter=-\jxLines", out)
        self.assertIn(r"\ifnum\jxLines>0", out)
        self.assertIn(r"\tsmarkcopy{01:01}", body)
        self.assertEqual(out.count("\n"), s.count("\n"))
        self.assertTrue(out.endswith(r"\section{下一节}"))

    def test_group_list_figures_and_keep_references(self):
        s = (self.head + "\\begin{enumerate}\n"
             + "\\item 第一类粒子在空间中均匀分布。\n" + self.art(1) + self.art(2)
             + "\\item 第二类粒子在空间中随机分布。\n" + self.art(3)
             + "\\end{enumerate}\n接下来讨论这两类粒子的共同性质。\n")
        out = T._compact_figures(s)
        body = out.split(r"\begin{document}")[1]
        self.assertEqual(body.count(r"\jxFlow{"), 1)
        self.assertEqual(body.count(r"\item "), 2)
        self.assertIn("图 1、2", body)
        self.assertIn(r"\jxFlowPara{接下来", body)
        self.assertEqual(body.count(r"\label{fig:"), 3)
        self.assertEqual(body.count(r"\includegraphics"), 3)
        self.assertEqual(body.count("\n"), s.count("\n"))
        self.assertEqual(T._compact_figures(out), out)
        narrow = s.replace(r"\begin{document}", r"\geometry{right=68mm}\begin{document}")
        self.assertEqual(T._compact_figures(narrow), narrow)

    def test_panel_list_keeps_page_break_fallback_for_short_captions(self):
        s = (self.head + "\\begin{enumerate}\n"
             + "\\item 容器内部具有更大的空间。\n" + self.art(1,"体积膨胀")
             + "\\item 解除约束后链可自由卷曲。\n" + self.art(2,"聚合物链卷曲")
             + "\\end{enumerate}\n")
        out = T._compact_figures(s)
        self.assertIn(r"\pagegoal-\pagetotal", out)
        self.assertEqual(out.count(r"\includegraphics"), 2)
        self.assertIn(r"\jxFlow{.435}", out)

    def test_simple_chalk_set_and_measured_drawing(self):
        raw = self.art(3, "板书：黑板手绘示意图：集合及其内部点").replace("PPT：", "")
        out = T._SINGLE_ART.sub(T._bind_caption, T._compact_figures(self.head + raw))
        self.assertIn("板书：集合及其内部点", out)
        self.assertIn("height=.15", out)
        self.assertEqual(out.count(r"\tstamp{"), 1)
        measured = raw.replace("内部点", "内部点和刻度读数")
        self.assertIn("height=.22", T._SINGLE_ART.sub(T._bind_caption, measured))

    def test_standalone_ppt_caption_stays_with_image(self):
        raw = self.art(6, "气缸中气体的体积变化")
        result = T._SINGLE_ART.sub(T._bind_caption,raw)
        self.assertLess(result.index(r"\begin{minipage}"), result.index(r"\includegraphics"))
        self.assertLess(result.index("图 6"),result.index(r"\end{minipage}"))
        self.assertIn(r"\def\jxArtLimit{.22\textheight}",result)
        self.assertIn(r"\ifdim\dimen0>.186\textheight",result)
        measured = self.art(1, "带刻度读数的表格")
        self.assertIn("height=.22", T._SINGLE_ART.sub(T._bind_caption,measured))
        self.assertEqual(T._SINGLE_ART.sub(T._bind_caption,result),result)

    def test_chalk_function_pair_respects_prose_and_section_boundaries(self):
        left = self.art(1, "板书：反函数图像").replace("PPT：", "")
        right = self.art(2, "板书：正切函数图像").replace("PPT：", "").replace("01:00", "02:03")
        gap = "\n" + r"\tsmarkcopy{02:04}{该函数严格单调。}" + "\n"
        out = T._compact_figures(self.head + left + gap + right)
        self.assertEqual(out.count(gap), 1)
        self.assertEqual(out.count(r"\begin{minipage}"), 2)
        trig = "\n".join(["", r"\tsmarkcopy{02:04}{故反正切}", r"\[y=\arctan x\]",
                          r"\tsmarkcopy{02:05}{严格递增且连续。}", ""])
        paired = T._compact_figures(self.head + left + trig + right)
        self.assertEqual(paired.count(trig), 1)
        self.assertEqual(paired.count(r"height=\jxChalkLimit"), 2)
        self.assertIn(r"\dimen0>.12\textheight", paired)
        self.assertEqual(paired.count(r"\begin{minipage}"), 2)
        for barrier in [r"\section{新内容}", r"\label{foo}", r"\tsmarkcopy{02:05}{见下图}"]:
            src = self.head + left + gap + barrier + "\n" + right
            self.assertEqual(T._compact_figures(src), src)

    def test_small_axis_caption_stays_with_its_partner(self):
        pair = (self.art(1, "板书：开球的中心与半径示意")
                + self.art(2, r"板书：数轴上 $x_0$ 的 $\delta$ 邻域").replace(".55", ".34"))
        out = T._compact_figures(self.head + pair.replace("PPT：",""))
        self.assertEqual(out.count(r"\begin{minipage}"), 2)
        self.assertIn(r"$\delta$", out)

    def test_neighbourhood_labels_are_not_long_formulas(self):
        first = self.art(1, r"板书：手绘开球示意图，包含中心点 $x_0$ 和半径 $\delta$")
        second = self.art(2, r"板书：手绘数轴示意图，标有 $x_0$、$x_0-\delta$ 和 $x_0+\delta$。")
        pair = self.head + (first + second).replace("PPT：", "")
        out = T._compact_figures(pair)
        self.assertIn(r"\hfill", out)
        self.assertEqual(out.count(r"\tstamp"), 2)
        self.assertIn(r"$x_0-\delta$", out)
        for expr in ("x_0=y", r"\frac{1}{2}", "x_0^n"):
            self.assertNotIn(r"\hfill", T._compact_figures(pair.replace(r"x_0-\delta", expr)))

    def test_only_pair_simple_consecutive_chalk_drawings(self):
        pair = (self.art(1, "板书：边界示意图") + self.art(2, "板书：数轴上的点与区间")
                .replace("01:00", "01:11")).replace("PPT：", "")
        out = T._compact_figures(self.head + pair)
        self.assertEqual(out.count(r"\begin{minipage}"), 2)
        self.assertEqual(out.count(r"\tstamp"), 2)
        for other in (pair.replace("01:11", "02:00"), pair.replace("边界", "受力")):
            self.assertEqual(T._compact_figures(self.head + other), self.head + other)

    def test_item_and_figure_stay_together(self):
        s = self.head + r"  \item \textbf{实验}：气体分子分散在容器中。" + "\n\n" + self.art(3)
        out = T._compact_figures(s)
        self.assertIn(r"\item \begin{minipage}", out)
        self.assertIn(r"\label{fig:3}", out)
        self.assertEqual(out.count("\n"), s.count("\n"))

    def test_never_pack_across_structure_or_shrink_dense_art(self):
        lead = "如图所示，比较不同条件下的粒子运动。\n"
        for caption in ["板书：示意图", "受力示意图", "三条分布曲线", "关键电路图", "手绘几何示意图"]:
            s = self.head + lead + self.art(1, caption) + self.art(2)
            self.assertEqual(T._compact_figures(s), s)
        for boundary in [r"\section{下一节}", r"\[x+y=0\]", r"\begin{theorem}", r"\end{example}"]:
            s = self.head + self.art(1) + boundary + "\n" + self.art(2)
            self.assertEqual(T._compact_figures(s), s)


class ReviewLayoutTest(unittest.TestCase):
    def test_shared_layout_uses_bound_recording_for_staged_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "信物_甲-唐老师" / "2026-11-25"
            folder.mkdir(parents=True)
            (folder / "pku_meta.json").write_text(
                '{"teacher":"唐老师","date":"2026-11-25 10:10:00","title":"第3-4节"}', encoding="utf8")
            src = (r"\documentclass{ctexart}\title{熵}\begin{document}\maketitle"
                   "\n" + r"\section{温度}\end{document}")
            for name in ("notes.tex", "build/_styled_brief-blue_123.tex"):
                result = T._lecture_layout(src, folder/name)
                for token in (r"信物\_甲", "唐老师", "10:10", "第3-4节", "熵", "STXingkai",
                              r"\fancyhead[C]", "http://59.110.126.113/", r"\clearpage"):
                    self.assertIn(token, result)
                self.assertEqual(result.split(r"\begin{document}")[1].count(r"\tableofcontents"), 1)
            self.assertEqual(T._lecture_layout(src, folder/"cheatsheet.tex"), src)

    def test_inline_keeps_steps_marks_and_line_numbers(self):
        head = "\\begin{document}\n"
        lead = r"\tsmarkcopy{02:12}{令}"+"\n"
        formula = r"u=2t,\qquad du=2\,dt."
        src = head+lead+"\\[\n"+formula+"\n\\]\n代入下式。\n"
        new = T._inline_steps(src)
        self.assertIn(lead.rstrip()[:-1]+r"\("+formula+r"\)}",new)
        self.assertEqual(new.count("\n"),src.count("\n"))
        self.assertEqual(T._inline_steps(new),new)
        for heavy in (r"\int_a^b f(x)dx",r"\sum_i a_i",r"x=0\tag{2}",
                      r"\boxed{x=1}",r"\begin{aligned}x&=0\end{aligned}",r"\lim_{x\to0}x"):
            guarded = src.replace(formula,heavy)
            self.assertEqual(T._inline_steps(guarded),guarded)
        for guarded in (src.replace("令","最终结论为"),src.replace(lead,""),
                        src.replace(lead,"\\begin{problem}\n"+lead),
                        src.replace(lead,"\\begin{verbatim}\n"+lead)):
            self.assertEqual(T._inline_steps(guarded),guarded)

    def test_display_after_math_condition_stays_separate(self):
        s = (r"\begin{document}" + "\n" + r"\tsmarkcopy{01:22}{对每个 \(n\ge 1\)}"
             + "\n" + r"\[x_n\notin I_n\]")
        self.assertEqual(T._inline_steps(s), s)

    def test_figure_stamp_after_explicit_space_does_not_print_nobreak(self):
        pre = r"\href{javascript:app.clipboard.setString('#1')}{#2}\begin{document}"
        link = r"\tstamp{11:39}{图 · 11:39 · figure:fig\_0030}\allowbreak"
        for space in [" ", "\\ ", "   "]:
            result = T._reading_stamps(pre + "参见图~{7}。" + space + link)
            self.assertTrue(result.endswith(r"参见图~{7}。\nobreak\," + link))
        self.assertTrue(T._reading_stamps(pre + r"\\ " + link).endswith(r"\\ " + link))

    def test_hide_only_nearby_duplicate_stamp_labels_and_keep_links(self):
        pre = r"\newcommand{\tsmarkcopy}[2]{\href{javascript:app.clipboard.setString('#1')}{#2\,\,[#1]}}"
        part = r"\tsmarkcopy{1:02:03}{任意 \(a^{b}\)}"
        s = pre + r"\begin{document}" + part * 2 + r"\section{下一个}" + part
        t = T._reading_stamps(s)
        self.assertEqual(t.count(part), 2)
        self.assertIn(r"\jxReplayText{1:02:03}{任意 \(a^{b}\)}", t)
        self.assertEqual(t.count("javascript:app.clipboard"), 2)
        self.assertEqual(T._reading_stamps(t), t)

    def test_interval_is_part_of_the_sentence(self):
        a = r"\left[-\frac{\pi}{2},\,\frac{\pi}{2}\right]"
        s = (r"\begin{document}" + "\n" + r"\tsmarkcopy{01:12}{正弦函数限制在}"
             + "\n\\[\n" + a + "\n\\]\n" + r"\tsmarkcopy{01:15}{上，有}"
             + "\n\\[\n" + r"f\!\left(" + a + r"\right)=[-1,1]," + "\n\\]\n")
        out = T._inline_steps(s)
        self.assertEqual(out.count(r"\tsmarkcopy"), 2)
        self.assertEqual(out.count(r"\("), 2)
        self.assertEqual(out.count(a), 2)
        self.assertEqual(T._inline_steps(s.replace("限制在", "的核心公式为")).count(r"\["), 1)

    def test_flat_fractions_only_when_working(self):
        s = "\\begin{document}\n代入得\n" + r"\[\frac{x}{a}+\frac{y}{b}=1\]"
        self.assertIn(r"\(\frac{x}{a}+\frac{y}{b}=1\)", T._inline_steps(s))
        for protected in [s.replace("代入得", "核心公式"),
                          s.replace("代入得", "热平衡条件的定义"),
                          s.replace(r"\frac{x}{a}",r"\frac{x}{\frac{a}{b}}")]:
            self.assertEqual(T._inline_steps(protected), protected)

    def test_old_displays_follow_the_same_importance_rules(self):
        src = (r"\begin{document}" + "\n" + r"\tsmarkcopy{07:13}{设 $E_{1}$ 已知，代入得}"
               "\n\n" r"\begin{center}" "\n" r"\adjustbox{max width=\linewidth}{$\displaystyle"
               "\n" r"E_2=E-E_1" "\n" r"$}" "\n" r"\end{center}" "\n")
        out = T._inline_steps(src)
        self.assertIn(r"\tsmarkcopy{07:13}{设 $E_{1}$ 已知，代入得\(E_2=E-E_1\)}", out)
        self.assertEqual(out.count("\n"), src.count("\n"))
        for cue in ("定理", "最终结论", "定义", "核心公式", "判据", "重要结果"):
            guarded = src.replace("代入得", cue)
            self.assertEqual(T._inline_steps(guarded), guarded)
        guarded = src.replace("E_2=E-E_1", r"\boxed{E_2=E-E_1}")
        self.assertEqual(T._inline_steps(guarded), guarded)

    def test_flat_long_display_wraps_without_new_pass_or_losing_terms(self):
        head = "\\usepackage{amsmath}\n\\begin{document}\n"
        expr = "+".join([r"\sin(\alpha+\theta)"]*5)
        src = head + "\\[\n"+expr+"\n="+expr+"\n="+expr+"\n\\]\n"
        out = T._prewrap_long_chains(src)
        self.assertIn(r"\begin{aligned}", out)
        self.assertEqual(out.count(expr), 3)
        self.assertEqual(out.count("\n"), src.count("\n"))
        self.assertEqual(T._prewrap_long_chains(out), out)
        for other in (src.replace("amsmath", "graphicx"),src.replace(expr,"x"),
                      src.replace(expr,r"\frac{x}{y}"+expr), src.replace(expr,"%"+expr)):
            self.assertEqual(T._prewrap_long_chains(other), other)

    def test_numeric_aligned_rows(self):
        body = r"""\begin{aligned}
&(12),\ (30),\ (6),
&(1),\ (4),\ (9).
\end{aligned}"""
        self.assertIn(r"(6),\\",T._wrap_numeric_rows(body))
        for bad in [body.replace("(1)","x"),body.replace("(6),","(6)"),body.replace("(6),",r"(6),\\")]:
            self.assertEqual(T._wrap_numeric_rows(bad),bad)

    def test_refit_wraps_only_chain_reported_at_display_end(self):
        body = ("\nv=\\sqrt{\\overline{x^2}}\n"
                "=\\sqrt{\\frac{\\sum_{i=1}^n a_i x_i^2}{\\sum_i a_i}}\n"
                "=\\sqrt{\\frac{2\\times1^2+4\\times2^2+6\\times3^2}{12}}\n"
                "=\\sqrt{\\frac{72}{12}}\n=\\sqrt{6}\\approx 2.45\\ \\text{m/s}.\n")
        head = "\\usepackage{amsmath,graphicx}\n\\begin{document}\n"
        display = r"\[" + body + "\\]\n"
        src = head + display + display
        line = len(src.splitlines())
        out = T._fit_review_copy(src, {line})
        self.assertEqual(out.count(r"\begin{aligned}{}&"), 1)
        self.assertEqual(out.count(r"\\ &\quad{}="), 2)
        self.assertEqual(out.count("\n"), src.count("\n"))
        self.assertIn(body, out)
        self.assertEqual(out.count(r"\sum_{i=1}^n"), 2)
        self.assertEqual(out.count(r"\approx 2.45\ \text{m/s}."), 2)
        self.assertNotIn(r"\begin{aligned}", T._fit_review_copy(src, {line - 1}))
        self.assertNotIn(r"\begin{aligned}", T._fit_review_copy(src.replace("amsmath,", ""), {line}))

    def test_chain_split_preserves_tokens_and_skips_nested_relations(self):
        body = r"f(x)=g(x=0)=\frac{\sum_{i=1}^n a_i}{n}"
        split = T._wrap_equality_chain(body)
        self.assertEqual(split, r"\begin{aligned}{}&f(x)=g(x=0)\\ &\quad{}=\frac{\sum_{i=1}^n a_i}{n}\end{aligned}")
        for body in (r"u=\sum_{k=1}^n u_k", r"x=f(a=b)", r"x=\left(a=b\right)=y",
                     r"x=\begin{matrix}a=b\end{matrix}=y", r"u=v\not=w",
                     r"a=b\stackrel{?}=c", r"x=y==z", r"x=\{a=b\}=z", r"x=y=z("):
            with self.subTest(body=body):
                self.assertEqual(T._wrap_equality_chain(body), body)

    def test_refit_preserves_markers_and_numbered_equations(self):
        src = (r"\usepackage{graphicx}" + "\n" + r"\begin{document}" + "\n" +
               r"\[a+b+c\]" + "\n" + r"\[x\tag{1}\]" + "\n" + r"\flag{2}")
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 1)
        self.assertIn(r"1.2\linewidth", out)
        self.assertIn(r"\[x\tag{1}\]", out)
        self.assertIn(r"\flag{2}", out)
        self.assertEqual(out.count("a+b+c"), 1)

    def test_refit_scales_display_math_with_inner_matrix_and_row_spacing(self):
        src = (
            "\\usepackage{amsmath,graphicx}\n"
            "\\begin{document}\n"
            "\\[\n"
            "U^*HU = \\begin{pmatrix}\n"
            "1 & 0\\\\[4pt]\n"
            "0 & T^*\n"
            "\\end{pmatrix}\n"
            "\\begin{pmatrix}\n"
            "\\lambda_1 & 0\\\\\n"
            "0 & B_1\n"
            "\\end{pmatrix}.\n"
            "\\]\n"
            "\\begin{equation*}\n"
            "f(x) = \\begin{cases} 1 & x > 0 \\\\ 0 & x \\le 0 \\end{cases}\n"
            "\\end{equation*}\n"
            "\\end{document}\n"
        )
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 2)
        self.assertEqual(out.count(r"1.35\linewidth"), 2)
        self.assertIn(r"1 & 0\\[4pt]", out)
        self.assertIn(r"\begin{cases}", out)

    def test_refit_skips_unsafe_envs_loose_linebreaks_and_unbalanced_envs(self):
        src = (
            "\\usepackage{amsmath,graphicx}\n"
            "\\begin{document}\n"
            "\\[\n"
            "a \\\\\n"
            "b\n"
            "\\]\n"
            "\\[\n"
            "\\begin{split} a &= b \\\\ c &= d \\end{split}\n"
            "\\]\n"
            "\\[\n"
            "\\begin{pmatrix} 1 & 0 \\end{bmatrix}\n"
            "\\]\n"
            "\\[\n"
            "\\begin{pmatrix} 1 & 0 \\\\ 0 & 1 \\end{pmatrix} \\label{eq:m}\n"
            "\\]\n"
            "\\end{document}\n"
        )
        out = T._fit_review_copy(src)
        self.assertEqual(out.count(r"\resizebox"), 0)
        self.assertIn(r"\begin{split}", out)
        self.assertIn(r"\label{eq:m}", out)


class PickTexTest(unittest.TestCase):
    def test_prefers_notes_tex(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "notes.tex").write_text("x", encoding="utf-8")
            (d / "other.tex").write_text("y", encoding="utf-8")
            self.assertEqual(T.pick_tex(d).name, "notes.tex")

    def test_single_tex_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "only.tex").write_text("x", encoding="utf-8")
            self.assertEqual(T.pick_tex(d).name, "only.tex")

    def test_missing_engine_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            tex = Path(td) / "notes.tex"
            tex.write_text("x", encoding="utf-8")
            rc, pdf, info = T.compile_tex(tex, Path(td) / "build",
                                          engine="/nonexistent/tectonic")
            self.assertIn(rc, (1, 2))
            self.assertIsNone(pdf)
            self.assertTrue(info)


if __name__ == "__main__":
    unittest.main()


class BadLinesTest(unittest.TestCase):
    def test_warnings_are_not_healed(self):
        out = "\n".join([
            "warning: notes.tex:90: Underfull \\hbox (badness 10000) in paragraph",
            "error: notes.tex:214: Missing $ inserted",
            "! Missing $ inserted.",
            "l.214 |a_",
        ])
        self.assertEqual(T._bad_lines(out), [214])


class StructLineTest(unittest.TestCase):
    def test_environment_lines_are_structural(self):
        for ln in ("\\end{example}", "  \\begin{theorem}[Cauchy]", "\\end{document}"):
            self.assertTrue(T._STRUCT_LINE.match(ln), ln)
        self.assertFalse(T._STRUCT_LINE.match("设 $x$ \\end{example} 之后还有字"))


class RescueDisplayTagsTest(unittest.TestCase):
    def test_single_line_tag_rescued(self):
        src = "$$N_1 \\sin \\theta = m_2 a_2. \\tag{1}$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out,
                         "\\begin{equation}N_1 \\sin \\theta = m_2 a_2.\\tag{1}\\end{equation}")

    def test_autohealed_tag_line_restored(self):
        src = "% [autoheal] $$a_2 = \\frac{g}{2}. \\tag{3}$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out, "\\begin{equation}a_2 = \\frac{g}{2}.\\tag{3}\\end{equation}")

    def test_plain_display_math_untouched(self):
        src = "$$x = y.$$\n正常文字 $$z$$ 行内不匹配"
        self.assertEqual(T._rescue_display_tags(src), src)

    def test_multiline_tag_rescued_without_align_conflict(self):
        src = "$$\nx^2 + y^2 = 1 \\tag{2}\n$$"
        out = T._rescue_display_tags(src)
        self.assertEqual(out, "\\begin{equation}\nx^2 + y^2 = 1 \\tag{2}\n\\end{equation}")

    def test_multiline_align_tag_not_touched(self):
        src = "$$\na \\\\\nb \\tag{2}\n$$"
        self.assertEqual(T._rescue_display_tags(src), src)


class ResourceErrorClassificationTest(unittest.TestCase):
    def test_missing_local_figure_is_not_tex_resource_error(self):
        out = "! LaTeX Error: File `pictures/fig_0001_vec.pdf' not found."
        self.assertFalse(T._is_tex_resource_error(out))

    def test_missing_sty_or_font_is_tex_resource_error(self):
        self.assertTrue(T._is_tex_resource_error("! LaTeX Error: File `extarrows.sty' not found."))
        self.assertTrue(T._is_tex_resource_error("Font \\TU/lmr/m/n/10=lmroman10-regular not loadable"))


class ResolvePdfNameTest(unittest.TestCase):
    def test_uses_date_dir_name_for_notes_tex(self):
        tex = Path("/tmp/course/2026-12-09/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "2026-12-09.pdf")

    def test_uses_parent_date_dir_for_audio_notes(self):
        tex = Path("/tmp/course/2026-12-09_2/audio-only/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "2026-12-09_2.pdf")

    def test_falls_back_to_today_for_non_date_dir(self):
        import datetime
        tex = Path("/tmp/course/1/notes.tex")
        today = datetime.date.today().strftime("%Y-%m-%d")
        self.assertEqual(T.resolve_pdf_name(tex), f"{today}.pdf")

    def test_keeps_non_notes_tex_stem(self):
        tex = Path("/tmp/course/2026-12-09/cheatsheet.tex")
        self.assertEqual(T.resolve_pdf_name(tex), "cheatsheet.pdf")

    def test_explicit_pdf_name_overrides(self):
        tex = Path("/tmp/course/2026-12-09/notes.tex")
        self.assertEqual(T.resolve_pdf_name(tex, "custom_out"), "custom_out.pdf")


class ComparisonTableTests(unittest.TestCase):
    def test_grouped_theory_rows_keep_symbols_and_conditions(self):
        labels = [f"运动光源与反射镜{i}" for i in range(13)]
        head = "理论 & & " + " & ".join(labels) + r"\\"
        first = "以太 & 固定" + r" & \(\times\)"*13 + r"\\"
        other = r" & 相对反射镜为 \(c/n\)" + r" & \(\checkmark\)"*13 + r"\\"
        body = "\n".join([r"\toprule",head,r"\midrule",first,other,r"\bottomrule"])
        result = T._comparison_table(body)
        self.assertIn(first,result)
        self.assertIn(other.strip(),result)
        for label in labels:
            self.assertIn(label,result)
        self.assertFalse(T._comparison_table(body.replace(other,other.replace("&","",1))))

    def test_wrapped_column_titles(self):
        header = " & 光行差" + " & 运动光源"*6 + r"\\"
        sub = " & 现象" + " & 与反射镜"*6 + r"\\"
        row = "理论" + r" & \(\times\)"*7 + r"\\"
        body = "\n".join([r"\toprule", header, sub, r"\midrule", row, row, r"\bottomrule"])
        result = T._comparison_table(body)
        self.assertIn("光行差现象", result)
        self.assertEqual(result.count("运动光源与反射镜"), 6)
        self.assertEqual(result.count(row), 2)
        self.assertFalse(T._comparison_table(body.replace(sub, "名字"+sub)))

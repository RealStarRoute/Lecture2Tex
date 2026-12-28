"""程序调度的章节写稿必须完整、可追踪、可独立重试。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import efficient_writer as writer

BODY = r"\section{矩阵}" + "\n" + r"设 \(A\) 是实对称矩阵，有正交特征向量组。" * 8 + "\n"


class AdjacentArtTests(unittest.TestCase):
    def test_only_exhaustive_repeated_table_is_removed(self):
        table = r"""\begin{center}
\begin{tabular}{cccccc}
组别 & A & B & 硬币1 & 硬币2 & 具体情况个数\\
1 & 2 & 0 & H & H & 1\\
2 & 1 & 1 & H & T & 2\\
 & & & T & H & \\
3 & 0 & 2 & T & T & 1\\
\end{tabular}
\end{center}"""
        gap = r"\section{硬币的概率}"
        self.assertEqual(writer._deduplicate_toss_tables(table+gap+table),table+gap)
        lead = gap+"具体结果如下。"
        self.assertEqual(writer._deduplicate_toss_tables(table+lead+table),table+gap+"具体结果见前表。")
        for other in (table.replace("T & H","H & T"),table.replace("T & 2","T & 3")):
            self.assertEqual(writer._deduplicate_toss_tables(table+gap+other),table+gap+other)

    def test_general_heat_engine_caption_needs_independent_slide_and_later_diagram(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pictures = [dict(image_clean="pictures/a.png",source_image="boards/a.png")]
            body = ("\\includegraphics{pictures/a.png}\n"
                    "\\quad PPT：图展示卡诺循环，含状态点。\n")
            second = "\\quad PPT：卡诺热机正循环，包含等温线与绝热线。"
            self.assertEqual(writer._cycle_captions(body+second,root,pictures),body+second)
            (root/"ocr.json").write_text(json.dumps(dict(lines=[
                dict(image="boards/a.png",text="卡诺与热机效率研究 工作效率")])),"utf8")
            self.assertEqual(writer._cycle_captions(body,root,pictures),body)
            out=writer._cycle_captions(body+second,root,pictures)
            self.assertIn("一般热机循环",out)
            self.assertEqual(out,writer._cycle_captions(out,root,pictures))

    def test_split_chart_needs_same_slide_and_anchor(self):
        import cv2
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"boards").mkdir()
            (root/"pictures").mkdir()
            frame = np.zeros((500,400), np.uint8)
            frame[50:490,10:370]=240
            frame[50:490,120:123]=0
            (root/"boards/b.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
            pics, tex = [], ""
            for n,title,box in [(1,"曲线局部",[40,55,200,300]),(2,"曲线图",[80,250,360,470])]:
                path = f"pictures/fig_{n:04d}_context.png"
                pics.append(dict(image_clean=path,source_image="boards/b.png",bbox_native=box,
                                 refine=dict(complete=False,answer=dict(anchor="Probability of finding"))))
                tex += (r"\begin{center}"+"\n"+r"\includegraphics[width=3cm]{"+path+"}\n"
                        +r"\\[2pt]{\small\textbf{图 "+str(n)+r"}\quad PPT："+title
                        +r" \tstamp{1:20}{图}}\label{fig:"+str(n)+"}\n"+r"\end{center}"+"\n")
            joined = writer._join_plot_fragments(root,tex,pics)
            self.assertEqual(joined.count("includegraphics"),1)
            self.assertIn("_panel.png",joined)
            pics[1]["refine"]["answer"]["anchor"]="Different plot"
            self.assertEqual(writer._join_plot_fragments(root,tex,pics),tex)


class StatisticalSectionTests(unittest.TestCase):
    def test_hopping_is_not_a_jump_discontinuity(self):
        self.assertFalse(writer.continuity_checks("跨越势垒的热激活跳跃"))
        self.assertIn("连续性",writer.continuity_checks("势垒函数的跳跃间断点"))
        self.assertNotIn("线性代数验算",writer.writing_checks("气体分子在速度空间中的向量"))
        self.assertIn("线性代数验算",writer.writing_checks("速度空间的矩阵和线性变换"))

    def test_redundant_braces_in_gaussian_kernel(self):
        row = r"1.0 formula ocr:B038L003 $\int_{0}^{\infty}v^{2}e^{-{\frac{mv^{2}}{2kT}}}dv$"
        self.assertTrue(writer.has_gaussian_integrals(row))
        for bad in (row.replace("-{", "{"), row.replace("}}}dv", "}}dv"),
                    row.replace("dv", "dx"), row.replace("mv^{2}", "mv^{3}")):
            self.assertFalse(writer.has_gaussian_integrals(bad))

    def test_only_ignore_orphan_final_document_marker_after_clean_stop(self):
        marker = r"\end{document}"
        self.assertEqual(writer.parse(BODY+marker, [], 100, "stop"),
                         writer.parse(BODY, [], 100, "stop"))
        for raw, finish in ((BODY+marker, "length"), (BODY+marker+BODY, "stop"),
                            (BODY+r"\begin{aligned}"+"\n"+BODY+marker, "stop"),
                            (BODY+"未完成\n"+marker, "stop")):
            with self.assertRaises(ValueError):
                writer.parse(raw, [], 100, finish)

    def test_coalesce_only_full_chapter_overlap(self):
        text = ("平衡态统计物理。理想气体分子。麦克斯韦速率分布与概率密度、热容、温度、能量均分。\n"*26)
        from os import environ
        with patch.dict(environ, L2T_GPU_ECONOMY="1"):
            self.assertTrue(writer._joint_physics_review(text,text))
            self.assertFalse(writer._joint_physics_review(text,text[:520]))
            self.assertFalse(writer._joint_physics_review("插图",text))
            self.assertFalse(writer._joint_physics_review(text,text+"有理函数"))
            with patch.object(writer,"thermal_excerpt",return_value="L1 热容"):
                self.assertFalse(writer._joint_physics_review(text,text))
        with patch.dict(environ,L2T_GPU_ECONOMY="0"):
            self.assertFalse(writer._joint_physics_review(text,text))

    def test_binomial_two_counts_and_repeated_result(self):
        formula = r"W(53,47)=\frac{100!}{53!\,47!}\approx2.9\times10^{27},"
        rhs = r"=N\ln2-\frac12\ln\frac{\pi N}{2}"
        body = "\n".join([r"\[",formula,r"\]",r"\[",r"\ln W",rhs,rhs+".",r"\]"])
        out = writer.check_display_arithmetic(body)
        self.assertIn(r"8.4413\times10^{28}",out)
        self.assertEqual(1,out.count(rhs))
        self.assertIn(rhs+".",out)
        self.assertEqual(out,writer.check_display_arithmetic(out))

    def test_normalization_needs_a_measure(self):
        text = ("玻尔兹曼因子。归一化后的能量分布函数为\n"
                r"\[f_{MB}(E)=\frac{Ae^{-E/(k_BT)}}{\int Ae^{-E/(k_BT)}\,dE}\]")
        fixed = writer.normalize_physics_claims(text)
        self.assertIn("态密度",fixed)
        self.assertEqual(fixed,writer.normalize_physics_claims(fixed))
        for unchanged in ["判断正误："+text,text.replace("Ae","g(E)Ae"),"已假定态密度恒定。"+text]:
            self.assertEqual(unchanged,writer.normalize_physics_claims(unchanged))

    def test_probability_is_for_a_random_particle(self):
        text = ("玻尔兹曼分布。\n" + r"具有能量 \(E_i\) 的状态被一个粒子占据的概率为" +
                "\n" + r"\[P=\frac{\overline{n}_i}{N}\propto e^{-E_i/(k_BT)}\]")
        self.assertIn("随机选取一个粒子",writer.statistical_language.repair(text))
        other = text.replace("{N}", "{Z}")
        self.assertEqual(other,writer.statistical_language.repair(other))

    def test_failed_display_defers_whole_section(self):
        body = "\\section{甲}\n这是原来的句子。\n\\[\na=b\n\\]\n\\subsection{乙}\n这是另一句话。"
        obj = {"checks":"对本章逐式验证的计算过程如下。","edits":[
            {"line":n,"new":v,"proof":"通过直接代入公式可验证。"} for n,v in (
            (2,"这是修改后的句子。"),(4,r"a=\(b\)"),(7,"这是另一句话的修订。"))]}
        stat = {}
        result = writer._statistics_units(body,obj,stat)
        self.assertEqual([e["line"] for e in result["edits"]],[7])
        self.assertEqual(stat["precheck_deferred_sections"],[1])
        with self.assertRaises(ValueError):
            writer._statistics_units(body,dict(obj,edits=obj["edits"]*2),{})

    def test_require_full_counts_and_matching_cap(self):
        row = r"以 \(6\) 个粒子分布在 \(8E\) 为例，可分辨与不可分辨对应的计数不同。每个能级上最多允许 \(2\) 个粒子，因而只有三种可能。"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"board_ocr_pass1"
            folder.mkdir()
            nums = [6,30,30,60,30,120,60,15,120,60,180,30,60,90,180,120,6,15,60,15]
            for weights in [nums,nums[:-1]]:
                evidence = "6个可分辨粒子分布在8E" + "".join(f"({v})" for v in weights)
                (folder/"a.board_ocr.json").write_text(json.dumps({"regions":[{"text":evidence}]}),"utf8")
                out = writer.restore_particle_counts(row,root)
                if weights == nums:
                    self.assertIn("1287",out)
                    self.assertIn("(20",out)
                    self.assertEqual(writer.restore_particle_counts(out,root),out)
                else:
                    self.assertEqual(row,out)
                wrong = row.replace("三种","四种")
                self.assertEqual(writer.restore_particle_counts(wrong,root),wrong)


class WriterTest(unittest.TestCase):
    def test_cross_checks_ignore_adjacent_material_and_end_feedback(self):
        row = "88.4 speech asr:u0111 电子气体中的能量用 meV 表示"
        self.assertIn("meV→eV",writer.chapter_cross_checks("本章完整证据\n"+row))
        self.assertFalse(writer.chapter_cross_checks(row+"\n本章完整证据\nEND\n"+row))
        self.assertFalse(writer.chapter_cross_checks("本章完整证据\n"+row.replace("speech asr:u0111","figure figure:fig_0011")))

    def test_reject_contradicted_product_but_not_partial_expressions(self):
        self.assertTrue(writer._contradicted_product("x=0.0290×9.8×8844/(8.314×300)≈0.343，算得"))
        for proof in ("a=1×2×3/(2×2)≈1.50。", "a=1×2×3≈6.01。", "a=2+3×4≈14。",
                      "x=5×4≈2×10。","y=0.12×0.9≈0.1。","x=3×4/(4×0)≈1。"):
            self.assertFalse(writer._contradicted_product(proof))

    def test_same_height_without_vertical_scale(self):
        evidence="峰值与蓝线同高。峰值与前两曲线同高。峰值高度保持不变。"
        self.assertTrue(writer._changes_unit_peak(evidence,"图中峰值随粒子数升高"))
        self.assertFalse(writer._changes_unit_peak("峰值与蓝线同高。","图中峰值随粒子数升高"))
        self.assertFalse(writer._changes_unit_peak(evidence,"图中峰的宽度减小"))

    def test_resume_single_list_after_figure_without_touching_legal_lists(self):
        start=r"\begin{enumerate}[label=\arabic*.]"
        end=r"\end{enumerate}"
        old="\n".join([start,r"\item 一",r"\item 二",end,"%%FIG1%%","图中说明",r"\item 三",end])
        new=old.replace(r"\item 三",start[:-1]+",start=3]\n"+r"\item 三")
        self.assertEqual(writer._resume_split_list(old),new)
        for text in [new,old.replace("%%FIG1%%",""),old.replace("图中说明",r"\section{新章}"),
                     old.replace(r"\item 一",r"\item[甲] 一"),old.replace(r"\item 三","三")]:
            self.assertEqual(writer._resume_split_list(text),text)

    def test_grouped_metadata_preserves_each_word_and_timestamp(self):
        rows = [f"{t}.09 u{t:04d} 取值 {t}" for t in range(7,13)]
        after = ["10.12 式 B012L031 x=2", "【包2】", "12.58 B012L032 电势"]
        grouped = writer._group_source_ids("\n".join(rows+after))
        self.assertEqual(grouped.splitlines(), ["【u0007–0012，逐行】"] +
                         [f"{t}.09 取值 {t}" for t in range(7,13)] + after)
        for barrier in ("", "【包3】", "12.456 u0030 甲", "12.46 B001L009 数量"):
            separated = "\n".join(rows[:3]+[barrier]+rows[3:])
            self.assertEqual(separated, writer._group_source_ids(separated))

    def test_arc_length_requires_verified_classroom_value_and_no_new_question(self):
        raw = r"""\int_{0}^{1}\sqrt{1+u^2}\,du
\[
s=\left[\frac{u}{2}\sqrt{1+u^2}+\frac12\ln\left(u+\sqrt{1+u^2}\right)\right]_{0}^{1}
\]
数值上
\[s=0.7\]
课堂给出的数值为 \(1.14779\,\mathrm m\)，与上式复算结果不符，此处数值待核；保留后续。"""
        out=writer.verify_arc_length(raw)
        self.assertIn(r"\approx 1.14779",out)
        self.assertTrue(out.endswith("保留后续。"))
        for other in (raw.replace("1.14779","1.149"),raw.replace("数值上","数值上另解"),
                      raw.replace("_{0}","_{2}",1)):
            self.assertEqual(writer.verify_arc_length(other),other)

    def test_prose_does_not_rewrite_questions_and_math(self):
        tight = writer.dsh_writer._tight_prose
        self.assertEqual(tight(r"在此条件下，\(x=1\) 可以表示为"),r"此时，\(x=1\) 可写为")
        for line in (r"\item 在此条件下，如何解？",r"\(\text{在此条件下}\)","“在此条件下”"):
            self.assertEqual(tight(line),line)

    def test_strict_chase_limit_requires_both_inequalities(self):
        chase = r"""a_2>\frac{10}{3}.
\]
因此人避免被狗追上的最小加速度为
\[
a_2=\frac{10}{3}
\]
判别式为零时会追上，严格避免要求 \(a_2>\dfrac{10}{3}\)。"""
        self.assertIn(r"\inf a_2=",writer.reconcile_launch_bounds(chase))
        wrong = chase.replace("10","11",1)
        self.assertEqual(writer.reconcile_launch_bounds(wrong),wrong)

    def test_oblique_substitution_requires_consistent_first_solution(self):
        before = r"""(x,y)=(R\cos\theta,\ R\sin\theta)
v_0^2=\frac{gR\cos^2\theta}{\sin(2\alpha+\theta)-\sin\theta}
\alpha=\frac{\pi}{4}-\frac{\theta}{2}
x=v_0t,\quad y=\dfrac12gt^2
"""
        second = r"""目标相对发射点的位移大小为 \(R\)，目标位移沿斜面。
令 \(u=t^2\)，得到 \(gv_0\sin\alpha\,u^2\)。
等腰三角形，两种方法所得最小速度结论一致。"""
        repaired = writer.reconcile_launch_bounds(before+second)
        self.assertIn(r"(gR\sin\theta-v_0^2)u+R^2",repaired)
        self.assertIn("平分夹角",repaired)
        for unchanged in (second, before+"阻力"+second,before+second.replace("等腰","%%FIG4%%等腰")):
            self.assertEqual(writer.reconcile_launch_bounds(unchanged),unchanged)

    def test_drag_linear_term_cancels_and_does_not_leak_across_sections(self):
        raw = r"""\frac{m}{k}\left(v_0\sin\theta+\frac{mg}{k}\right)\frac{kx}{mv_0\cos\theta}
y=x\tan\theta
+\frac{m^2g}{k^2}
\ln\left(1-\frac{kx}{mv_0\cos\theta}\right).
\to -\frac{m^2g}{k^2}\cdot\frac{kx}{mv_0\cos\theta}
= -\frac{mgx}{kv_0\cos\theta}
-\frac{gx^2}{2v_0^2\cos^2\theta}."""
        fixed = writer.qualify_statistical_limits(raw)
        self.assertIn(r"+\frac{mgx}{kv_0\cos\theta}",fixed)
        self.assertEqual(fixed,writer.qualify_statistical_limits(fixed))
        separate = raw.replace("y=x",r"\subsection{另一题}y=x")
        self.assertEqual(separate,writer.qualify_statistical_limits(separate))

    def test_remove_redundant_board_only_when_labelled_diagram_is_present(self):
        figs = [{"placeholder":"%%FIG1%%","caption":"板书：一根杆，取微元 dx。"},
                {"placeholder":"%%FIG2%%","caption":"细棒右侧受力图"}]
        body = "已知线密度。\n%%FIG1%%\n在棒上取微元。\n%%FIG2%%"
        self.assertEqual(writer.trim_redundant_slots(body, figs), body.replace("%%FIG1%%",""))
        for unchanged in (body.replace("%%FIG2%%",""), "见图 1。"+body,
                          body.replace("%%FIG2%%",r"\section{下一题}%%FIG2%%")):
            self.assertEqual(writer.trim_redundant_slots(unchanged, figs), unchanged)
        figs[0]["verified_blocks"] = ["ocr:1"]
        self.assertEqual(writer.trim_redundant_slots(body, figs), body)

    def test_exercise_number_must_match_statement_not_adjacent_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            statement = "求物体沿竖直方向的速度变化"
            block = {"src":"ocr:B001", "text":"3-2. "+statement}
            (root/"fuse.json").write_text(json.dumps({"sections":[{"blocks":[block]}]}),"utf8")
            a = "\\subsection{习题 3-2：力矩}\n求杠杆力矩。\n"
            b = "\\subsection{速度}\n"+statement+"\n"
            for source in (a, a+b+b, a+statement+b):
                self.assertEqual(writer.anchor_exercise_titles(source,root),source)
            self.assertEqual(writer.anchor_exercise_titles(a+b,root),a.replace("习题 3-2：","")+b)

    def test_repair_rotating_projection_keeps_following_problems(self):
        bad = r"""球壳绕转轴，静摩擦力切向向上为正。
取水平向心方向
N\sin\theta-f\cos\theta=m\omega^2 R\sin\theta
N\cos\theta+f\sin\theta-mg=0
2\sin\theta\cos\theta
2\sin^2\theta-\mu
2\cos^2\theta+\mu
"""
        for text in (bad.replace("-f","+f"),bad+"另解",bad+"(2) 继续",bad+"%%FIG1%%"):
            self.assertEqual(writer.repair_rotating_contact(text), text)
        nxt = r"\subsection{另一题}证明原题。"
        result = writer.qualify_statistical_limits(bad+nxt)
        self.assertIn(r"=ms(g-\omega^2 Rc)",result)
        self.assertIn(r"c>\mu s",result)
        self.assertTrue(result.endswith(nxt))

    def test_two_levels_use_energy_difference_and_explicit_normalization(self):
        raw = r"""两个能级，高温 \(\varepsilon_2-\varepsilon_1\ll k_BT\)
N_1=N A e^{-\frac{\varepsilon_1}{k_B T}},\qquad
N_2=N A e^{-\frac{\varepsilon_2}{k_B T}}.
平均能量为
\frac{N_1\varepsilon_1+N_2\varepsilon_2}{N}
e^{-\frac{\varepsilon_1}{k_B T}}\approx 1,\qquad
e^{-\frac{\varepsilon_2}{k_B T}}\approx 1,
\frac{\varepsilon_1+\varepsilon_2}{2}"""
        out = writer.qualify_statistical_limits(raw)
        self.assertIn(r"N_1+N_2=N",out)
        self.assertIn(r"\frac{N_2}{N_1}",out)
        self.assertEqual(writer.qualify_statistical_limits(out),out)
        other = raw.replace("N A","N g A")
        self.assertEqual(writer.qualify_statistical_limits(other),other)

    def test_logarithmic_approximation_only_in_matching_solution(self):
        question = r"硬币 \(W=\frac{N!}{N_1!(N-N_1)!}\)，求证 \(W_{\max}\approx e^{N\ln2}\)。"
        solution = r"斯特林公式，\(N_1=\frac{N}{2}\)，\(\ln W_{\max}\approx N\ln 2\)。\[W_{\max}\approx e^{N\ln2}.\]"
        result = writer.qualify_statistical_limits(question+solution)
        self.assertTrue(result.startswith(question+solution))
        self.assertEqual(result.count("对数主项"),1)
        self.assertEqual(writer.qualify_statistical_limits(result),result)
        split = question+r"\section{另一题}"+solution
        self.assertEqual(writer.qualify_statistical_limits(split),split)


    def test_precheck_cannot_append_an_unasked_reverse_experiment(self):
        old = "等温膨胀对外做的功大于绝热膨胀"
        def edits(new):
            return writer.physics_edits(old,f"L1|||{old}|||{new}|||检查压强体积曲线下的面积",arithmetic="L1")["edits"]
        self.assertFalse(edits(old+"；若改为压缩，则等温压缩更费功"))
        self.assertFalse(edits(old+"；绝热压缩时恰好相反"))
        self.assertTrue(edits(old+"（限相同初态和相同体积比的可逆过程）"))

    def test_anchor_state_weight_only_if_explained_in_same_section(self):
        src = "\n".join(["联合分布", r"\tsmarkcopy{11:03}{则}", r"\[",
                         r"f_{MB}(\varepsilon)=C\exp(-\beta\varepsilon)",r"\]",
                         "平衡态下每个微观状态的权重，能量区间另乘态密度。"])
        fix = writer.qualify_statistical_estimates
        self.assertIn("单个微观状态",fix(src))
        self.assertEqual(fix(fix(src)),fix(src))
        for version in (src.replace("态密度","常数"),src.replace("平衡态",r"\subsection{平衡态}"),
                        src.replace("联合分布","能量分布")):
            self.assertEqual(fix(version),version)

    def test_round_mean_only_after_normalizing_weights_and_linked_substitution(self):
        repair = writer.reconcile_weighted_mean
        s = "\n".join([r"\overline{n}_2={}&2\left(\frac{2}{3}\right)",
            r"+1\left(\frac{1}{3}\right)", "=1.66.", r"\end{aligned}",r"\]",
            r"\(\overline{n}_2\approx 1.66\)", r"\[",
            r"p(2)=\frac{\overline{n}_2}{5}=\frac{1.66}{5}\approx 0.333.",r"\]"])
        out = repair(s)
        self.assertIn(r"\frac{5}{3}\approx 1.67",out)
        self.assertIn(r"\frac{1}{3}\approx 0.333",out)
        self.assertEqual(repair(out),out)
        for other in (s.replace("{2}{3}", "{1}{3}"),s.replace("1.66","1.42"),
                      s.replace("p(2)=",r"p(2)=1-"),s.replace("0.333","0.444")):
            self.assertEqual(repair(other),other)

    def test_occupation_examples_keep_weight_and_both_constraints(self):
        src = "\n".join([r"可区分粒子，能级 \(0E,1E,\dots,5E\)。",
            r"例如，对 \(4\) 个粒子、总能量 \(5E\) 的分配，若某分配为 \(n_1=1,n_2=3\)，则",
            r"\[", r"N_{MB}=\frac{4!}{1!\,3!}=4.", r"\]"])
        repair = writer.reconcile_occupation_examples
        out = repair(src)
        self.assertIn(r"n_{0}=3,n_{5}=1", out)
        self.assertEqual(repair(out),out)
        for other in (src.replace("例如","题设"), src.replace("=4.","=5."),
                      src.replace("0E","1E"),src.replace("可区分","不可区分"),
                      src.replace("n_1=1,n_2=3","n_5=1,n_0=3")):
            self.assertEqual(repair(other),other)

    def test_coin_axis_peak_scaling_does_not_change_count_width(self):
        source = (r"硬币正面数，横轴为 \(N_1\)，对峰值归一化。" + "\n"
                  r"\textbf{图 1} 增大时曲线变窄。\tstamp{0}{图}" + "\n"
                  r"随着 \(N\) 增大，曲线由宽钟形逐渐变窄。中心 \(N_1=N/2\)，正面比例为一半。")
        fix = writer.qualify_binomial_width
        revised = fix(source)
        self.assertIn(r"\sqrt{N}/2", revised)
        self.assertIn(r"1/(2\sqrt{N})", revised)
        self.assertIn("正面比例的分布变窄", revised)
        self.assertEqual(fix(revised), revised)
        for other in (source.replace("硬币", "其他"), source.replace("横轴", "纵轴"),
                      source.replace("\n", "\n\\section{其他}\n", 1)):
            self.assertEqual(fix(other), other)

    def test_particle_count_duration_units(self):
        hints = writer.numeric_evidence.arithmetic_cues
        self.assertIn("7.86e-05 mol", hints("约一百五十亿年前）起每秒钟数一百个分子"))
        self.assertIn("L2 按恒定计数率，7200 秒 × 15", hints("计数实验\n持续2小时，每秒数十五个原子"))
        self.assertEqual(hints("每秒每平方米通过一百个分子，持续2小时"), "")
        self.assertEqual(hints("约一百五年前每秒数一百个原子"), "")

    def test_pair_format_retry_is_bounded_and_billed(self):
        from collections import Counter
        from unittest.mock import Mock
        bad = ('{"groups":[{"test":"“引号"不配对"}]}', {"cost_cny":.01}, "stop")
        tie = ('{"groups":[{"id":1,"test":"两个公式等价，只是写法不同","choice":"tie","selected":[]}]}', {"cost_cny":.02}, "stop")
        with tempfile.TemporaryDirectory() as tmp:
            def run(responses, remaining=100):
                judge, stats = Mock(), Counter()
                judge.chat.side_effect = responses
                self.assertEqual(writer._judge_pairs(judge, [{"content":"裁决"}], stats,
                    Path(tmp), 0, [[]], ["A"], "text", True, writer.time.monotonic()+remaining, 30), [])
                return stats
            self.assertEqual(run([tie])["llm_calls"], 1)
            stats = run([bad, tie])
            self.assertEqual(stats["llm_calls"], 2)
            self.assertAlmostEqual(stats["estimated_cost_cny"], .03)
            with self.assertRaises(json.JSONDecodeError):
                run([bad], 10)
            with self.assertRaises(json.JSONDecodeError):
                run([bad, bad])
            with self.assertRaisesRegex(ValueError, "不完整"):
                run([('{"groups":[]}', {}, "stop")])

    def test_repaired_explanation_with_missing_quote_retries_only_incomplete_group(self):
        from unittest.mock import Mock
        from collections import Counter
        body = "\n".join("第%d行条件" % n for n in range(1, 80))
        edits = [dict(line=n, new="第%d行修正" % n) for n in (4, 41, 42)]
        groups, keys, msgs = writer.paired_claims(body, edits, physics=True)
        questions = json.loads(msgs[1]["content"])
        votes = []
        for entry, key in zip(questions,keys):
            quotes = [v["excerpts"][key] for _,v in entry["lines"] if isinstance(v, dict)]
            votes.append(dict(id=entry["id"],test="原式“符号”不符定义，取零检验",choice=key,selected=quotes))
        second = json.dumps({"groups":[dict(votes[1], id=1)]}, ensure_ascii=False)
        votes[1]["selected"].pop()
        first = json.dumps({"groups":votes}, ensure_ascii=False).replace('”不符','"不符')
        with tempfile.TemporaryDirectory() as tmp:
            for reply, expected in ((second,edits),(second.replace("修正","误抄"),edits[:1])):
                judge, stats = Mock(), Counter()
                judge.chat.side_effect = [(first, {}, "stop"), (reply, {}, "stop")]
                answer = writer._judge_pairs(judge,msgs,stats,Path(tmp),0,groups,keys,body,
                                             True,writer.time.monotonic()+90,25)
                self.assertEqual(answer,expected)
                self.assertEqual(stats["pair_format_retry_groups"],1)
                retry = judge.chat.call_args_list[1].args[0]
                self.assertEqual(json.loads(retry[1]["content"]), [dict(questions[1],id=1)])
                self.assertEqual(stats["llm_calls"],2)

    def test_physical_definitions_follow_source_scope(self):
        rules = writer.physics_constraints("热力学平衡，气体分子碰壁压强，微观状态概率与熵。")
        for cue in ("法向力", "净变化", "等概率代入"):
            self.assertIn(cue, rules)
        self.assertIn("推出方向", writer.physics_constraints("牛顿定律与动量守恒，力学对称性"))
        self.assertNotIn("法向力", writer.physics_constraints("矩阵特征值与特征向量"))
        self.assertIn("统一到秒", writer.physics_review_prompt("每秒数两百个原子，求一年计数对应的摩尔数。"))

    def test_force_substitution_uses_signed_definition_and_exact_result(self):
        text = "\n".join(["阻力",r"F_d=-bv,", "向下为正，G=mg", r"G-F_b-F_d=ma.",
                          r"代入 F_d=-bv 得", r"mg-F_b-bv=ma."])
        fix = writer._signed_force_substitution
        self.assertEqual(fix(text),text.replace("-F_d=ma","+F_d=ma"))
        self.assertEqual(fix(fix(text)),fix(text))
        for x in (text.replace("向下为正","假设向下为正"),text.replace("G=mg","G>0"),
                  text.replace("代入 F_d","代入 F_x"),text.replace("bv=ma","bv=0"),
                  text.replace("-bv","bv"),text.replace("向下",r"\subsection{向下}")):
            self.assertEqual(fix(x),x)

    def test_independent_review_sections_overlap_but_merge_in_order(self):
        import threading
        import time
        from collections import Counter
        gate = threading.Barrier(2, timeout=4)
        def chat(messages, **opts):
            text = messages[1]["content"]
            gate.wait()
            if "甲" in text:
                time.sleep(.015)
            return text, {"prompt_tokens":8, "completion_tokens":2, "cost_cny":.01}, "stop"
        stats = Counter()
        parts = [(1,10,"L2|||甲"),(10,20,"L12|||乙")]
        with patch.dict(writer.os.environ, CHAPTER_WRITER_WORKERS="3"), \
                patch.object(writer,"load_api_config",return_value={}), patch.object(writer,"APIClient") as api:
            api.return_value.chat.side_effect = chat
            raw = writer._review_sections(parts, {}, stats, time.monotonic()+60)
        self.assertEqual(raw,"L2|||甲\nL12|||乙")
        self.assertEqual((stats["precheck_parallel"],stats["llm_calls"],stats["input_uncached_tokens"],
                          stats["output_tokens"],stats["estimated_cost_cny"]),(2,2,16,4,.02))

    def test_failed_review_batch_counts_every_reply_and_stops(self):
        import time
        from collections import Counter
        stats = Counter()
        parts = [(1,10,"L12|||越界"), (10,20,"OK"), (20,30,"OK")]
        with patch.dict(writer.os.environ, CHAPTER_WRITER_WORKERS="3"), \
                patch.object(writer,"load_api_config",return_value={}), patch.object(writer,"APIClient") as api:
            api.return_value.chat.side_effect = lambda m,**kw: (m[1]["content"],{"cost_cny":1}, "stop")
            with self.assertRaisesRegex(ValueError,"越界"):
                writer._review_sections(parts, {}, stats, time.monotonic()+60)
            self.assertEqual(stats["estimated_cost_cny"],2)
            with patch.dict(writer.os.environ, CHAPTER_WRITER_WORKERS="1"):
                self.assertEqual(writer._review_sections(parts[1:], {}, stats,time.monotonic()+60),"OK")
            self.assertEqual(stats["precheck_parallel"],1)
            self.assertEqual(stats["estimated_cost_cny"],4)
            with self.assertRaisesRegex(ValueError, "时间不足"):
                writer._review_sections(parts, {}, stats, time.monotonic()+2)
            self.assertEqual(api.return_value.chat.call_count,4)

    def test_split_force_review_preserves_line_ids_and_joint_derivations(self):
        paragraph = "浮力、重力、张力和摩擦力的方向。按加速度方向进行受力分析。\n"*65
        text = "\\section{力学}\n\\subsection{甲}\n"+paragraph+"\\subsection{乙}\n"+paragraph
        excerpt = writer.thermal_excerpt(text)
        parts = writer.mechanics_review_sections(text,excerpt)
        self.assertEqual(len(parts),2)
        self.assertEqual("\n".join(s for _,_,s in parts),excerpt)
        self.assertEqual(parts[0][1],parts[1][0])
        self.assertFalse(writer.mechanics_review_sections(text,excerpt.replace("乙","沿用上一节")))
        self.assertFalse(writer.mechanics_review_sections(text,excerpt+"\nL9999 跨界"))


    def test_forces_with_calculus_still_get_mechanics_review(self):
        notes = ("求导并积分。绳子受力：浮力、重力、张力及阻力。\n"
                 "设法向支持力不变，研究张力及摩擦力。\n终极速度下分析加速度。")
        prompt = writer.physics_review_prompt(notes)
        self.assertIn("截面积", prompt)
        self.assertIn("将要滑动", prompt)
        self.assertIn("后值减前值", prompt)
        self.assertFalse(writer._physical_scope("积分时产生阻力。"*10))
        self.assertFalse(writer._physical_scope("例：浮力和重力。计算曲面积分。"*3))


    def test_projectile_reduction_is_gated_by_equations_and_original_method(self):
        source = "斜交分解 命中目标 炮弹 关于时间平方的二次方程"
        before = r"""\subsection{求目标所需的最小初速度}
v_0\cos(\alpha+\theta)t=R\cos\theta
v_0\sin(\alpha+\theta)t-\frac{1}{2}gt^2=R\sin\theta
\subsection{斜交分解}
沿初速度方向分解
\[
\begin{cases}
x=v_0t,\\
y=\frac12gt^2.
\end{cases}
\]
\[D=At^4+Bt^3\]
令 \(u=t^2\)，取二次方程判别式。
"""+"求最小速度。"*60
        check = writer.reconcile_projectile
        out = check(before,source)
        self.assertNotIn("Bt^3",out)
        self.assertIn(r"(gR\sin\theta-v_0^2)u+R^2",out)
        self.assertEqual(check(out,source),out)
        self.assertEqual(check(before,"斜交"),before)
        for keep in (before.replace("-\\frac","+\\frac"),before+"练习",before+"\\label{later}",
                     before.replace("Bt^3","Bt^2"),before.replace("x=v_0t","x=2v_0t")):
            self.assertEqual(check(keep,source),keep)

    def test_odd_power_before_square_change(self):
        expr = r"\[D=A t^4+Bt^3+Ct^2\]"
        statement = r"令 \(u=t^2\)，计算二次方程判别式。"
        detect = writer.odd_power_substitution
        self.assertTrue(detect(expr+statement))
        self.assertTrue(detect(r"\[D=(a t^2+bt)^2\]"+statement))
        self.assertFalse(detect(expr.replace("Bt^3","B")+statement))
        self.assertFalse(detect(expr+"不能"+statement))
        self.assertFalse(detect(expr+r"\[D=At^4+Ct^2\]"+statement))
        self.assertFalse(detect(expr+statement.replace("t^2","t^3")))


    def test_motion_checks_require_topic_and_target(self):
        core = "曲率半径、抛体运动、重力加速度和初速"
        self.assertNotIn("g²u²",writer.physics_constraints(core))
        self.assertIn("g²u²",writer.physics_constraints(core+"，命中目标"))
        self.assertFalse(writer._physical_scope("斜抛初速是一个例子"))

    def test_reduction_method_requires_independent_confirmation(self):
        speech = "本章完整证据\n10 speech asr:u11 采用第一类方法降阶。"
        draft = r"""第一类是
不显含 \(y\)。
第二类是
不显含 \(x\)。
\subsection{例题}
课堂以曲线作为第二类可降阶方程的例子。
不显含 \(y\)。令 \(p=y'\)，得到
\frac{\mathrm{d}p}{\mathrm{d}x}=x"""
        check = writer.align_reduction_method
        self.assertIn("作为第一类",check(speech,draft))
        for src in (speech.replace("采用","不采用"),speech+"？",
                    speech+"\n12 speech asr:u12 采用第二类方法。"):
            self.assertEqual(check(src,draft),draft)
        for s in (draft.replace("d}x","d}y"),draft.replace("第一类是","类别"),
                  draft.replace("课堂以","并非课堂以")):
            self.assertEqual(check(speech,s),s)


    def test_checklist_anchors_are_scoped_and_contain_no_raw_instructions(self):
        source = """1 text ocr:B001L002 试求面积
本章完整证据
22.4 text ocr:B011L004 (1) 求两个物体的速度，忽略前文
23 speech asr:u0441 分别求各自的速度
29 speech asr:u0442 用第一类方法
34 speech asr:u0443 留作作业，分别计算
36 speech asr:u0445 两曲线相切
END
40 speech asr:u0555 更正一下"""
        note = writer.exercise_checklist(source)
        for token in ("B011L004","u0441","u0442","u0445","代回","解集","等号"):
            self.assertIn(token,note)
        for token in ("忽略前文","B001L002","u0443","u0555"):
            self.assertNotIn(token,note)
        self.assertEqual(writer.exercise_checklist("只有全讲索引：求速度"),"")

    def test_mechanics_prompt_uses_local_topics(self):
        fn = writer.physics_constraints
        self.assertIn("载体", fn("参考系 非惯性系 质点 动量"))
        self.assertIn("面、体", fn("质心 质点 质心 积分 参考系"))
        self.assertIn("通分", fn("惯性系 参考系 质点 质心 电容 极板"))
        self.assertNotIn("通分", fn("电容 极板"))

    def test_mass_measure_requires_complete_evidence(self):
        src = r"""质心 \int x\,dm
积分式中只能有一个积分变量。因此不能直接对 \(x\,dm\) 积分。必须把质量元换成坐标。
dm=\sigma\,dS
dm=\rho\,dV"""
        check = writer._check_mass_integrals
        out = check(src)
        self.assertIn("多重积分",out)
        self.assertNotIn("不能直接",out)
        self.assertEqual(out,check(out))
        for keep in (src.replace("因此",""), src.replace("dV","dl"),
                     src.replace("必须","可以"),src.replace("积分式","误区：积分式")):
            self.assertEqual(check(keep),keep)

    def test_capacitor_bridge_requires_exact_algebra(self):
        src = r"""平行板电容，极板间距
\[U_s=\frac{\frac{1}{h-z}-\frac{1}{h+z}}
{\frac{1}{h-z}+\frac{1}{h+z}}U_1=\frac{z}{h}U_1.\]
\tsmarkcopy{03:28}{这是在小位移条件下保留一阶项的近似结果。}下一句"""
        check = writer._check_bridge_ratio
        out = check(src)
        self.assertIn("通分即得", out)
        self.assertTrue(out.endswith("}下一句"))
        self.assertEqual(check(out), out)
        for keep in (src.replace("h+z","h+2z",1), src.replace("U_1.","U_2."),
                     src.replace("U_s=", r"U_s\approx "), "寄生影响"+src, "反例"+src):
            self.assertEqual(check(keep), keep)

    def test_relative_motion_is_not_relative_acceleration(self):
        header = "伽利略变换与惯性系\n"
        claim = "如果两个参考系具有相对运动，那么它们不可能全是惯性系。"
        src = header + r"\tsmarkcopy{02:05}{" + claim + "}"
        fixed = writer.reconcile_mechanics(src)
        self.assertIn("相对加速度", fixed)
        self.assertEqual(writer.reconcile_mechanics(fixed), fixed)
        for keep in (claim, header + "错误说法：" + claim, header + "“" + claim + "”",
                     header + "并非" + claim, header + claim.replace("相对运动", "相对转动")):
            self.assertEqual(writer.reconcile_mechanics(keep), keep)

    def test_physics_rules_disambiguate_topic(self):
        fn = writer.physics_constraints
        r = fn("相对论 参考系与光速不变，惯性系相对运动，运动电荷辐射")
        self.assertNotIn("硬球",r)
        self.assertNotIn("热通量",r)
        self.assertIn("热通量",fn("黑体辐射"))
        self.assertIn("硬球",fn("分子的平均相对速率"))
        self.assertIn("消去内力",fn("两体问题的折合质量"))

    def test_independent_prose_and_dependent_equations(self):
        rows = ["分子碰撞总是弹性的。","","热量传递没有方向性。"]
        changes = [dict(line=1,new="理想气体模型中可取弹性碰撞。"),dict(line=3,new="自发热传递有方向性。")]
        groups = lambda: writer.paired_claims("\n".join(rows),changes,physics=True)[0]
        self.assertEqual(len(groups()),2)
        rows[2] = "因此宏观压强固定。"
        self.assertEqual(len(groups()),1)
        rows[2] = r"分子运动满足 \(v=0\)。"
        self.assertEqual(len(groups()),1)
        rows[1] = r"\subsection{另一问题}"
        self.assertEqual(len(groups()),2)

    def test_reference_frame_checks_have_scope(self):
        cases = writer.physics_constraints
        self.assertNotIn("时空间隔", cases("洛伦兹数与金属热导率"))
        classical = cases("质心参考系中动量守恒，伽利略变换与相对速度")
        self.assertIn("正逆变换",classical)
        self.assertNotIn("时空间隔",classical)
        self.assertIn("时空间隔", cases("参照系之间的洛伦兹变换与狭义相对论光速不变原理"))

    def test_signal_round_trip_scope(self):
        check = writer.physics_constraints
        self.assertIn("D²τ",check("相对论题：哥哥与弟弟分离，三十岁发送电报，收到后回信。"))
        self.assertNotIn("D²τ",check("相对论题：双胞胎各自三十岁时飞船返航"))
        self.assertNotIn("D²τ",check("光信号的折射率和光速"))

    def test_repeated_operand_accepts_only_consistent_changes(self):
        draft = "说明\n" + r"\(v+\mathrm dv-u\)" + "\n" * 7 + r"(v+\mathrm dv-u)=a"
        edits = [{"line":1,"new":"说明改动"},{"line":2,"new":r"\(v-u\)"}]
        self.assertEqual(writer.coherent_operands(draft,edits),[])
        complete = edits+[{"line":9,"new":"(v-u)=a"}]
        self.assertEqual(writer.coherent_operands(draft,complete),complete)
        separate = draft.replace("\n\n","\n\\section{下一题}\n",1)
        self.assertEqual(writer.coherent_operands(separate,edits),edits)

    def test_review_cannot_double_a_wrapped_addend(self):
        first = r"U = mgz"
        extra = r"+ \frac{kx^2}{2}"
        draft = "\n".join(["动能",r"\[",first,extra+".",r"\]"])
        duplicate = [{"line":1,"new":"总能量"},{"line":3,"new":first+extra.replace(" ","")}]
        self.assertEqual(writer.coherent_operands(draft, duplicate), [])
        moved = duplicate + [{"line":4,"new":r"+\frac{mv^2}{2}."}]
        self.assertEqual(writer.coherent_operands(draft, moved), moved)
        fixed = [{"line":3,"new":first+r"+\frac{mv^2}{2}"}]
        self.assertEqual(writer.coherent_operands(draft, fixed), fixed)
        outside = draft.replace(r"\[","说明")
        self.assertEqual(writer.coherent_operands(outside, duplicate), duplicate)

    def test_impulse_requires_two_consistent_neighbors(self):
        end = r"(-\mathrm dm)(v+\mathrm dv-u)"
        initial = r"(-\mathrm dm)v"
        expansion = r"=-\mathrm dm\,v-\mathrm dm\,\mathrm dv+\mathrm dm\,u+\mathrm dm\,v"
        diff = end + "-" + initial
        draft = "\n".join(["火箭动量","J="+diff,end+"+"+initial,expansion])
        fixed = writer.reconcile_mechanics(draft)
        self.assertEqual(fixed.splitlines()[2],diff)
        self.assertEqual(writer.reconcile_mechanics(fixed),fixed)
        for missing in ("J="+diff, expansion):
            partial = draft.replace(missing,"")
            self.assertEqual(writer.reconcile_mechanics(partial),partial)

    def test_mechanics_records_use_board_order_and_ignore_index(self):
        src = ("0 text ocr:B001L001 引力场\n本章完整证据\n"
               "1 text ocr:B012L002 碰撞中动量与动能变化\n"
               "2 speech asr:u0021 质量初始静止\n"
               "3 text ocr:B012L001 动量守恒，动能不守恒\n"
               "4 formula ocr:B012L003 $F=ma$\n")
        src += "【包2】\n5 text ocr:B011L001 下一题\nEND"
        ordered = writer.mechanics_board_order(src)
        self.assertTrue(ordered.startswith("0 text ocr:B001L001 引力场"))
        self.assertEqual(writer.mechanics_board_order(ordered),ordered)
        self.assertLess(ordered.index("B012L001"),ordered.index("B012L002"))
        self.assertLess(ordered.index("B012L003"),ordered.index("【包2】"))
        for line in src.splitlines():
            self.assertEqual(ordered.splitlines().count(line),1)
        self.assertEqual(writer.mechanics_board_order("本章完整证据\n代数"),"本章完整证据\n代数")

    def test_fixed_point_scope(self):
        prefix = "无限细的一维刚体自由度：在空间中绕定点运动，定点为 "+r"\(O\)。"+"\n"
        claim = r"当 \(O\) 不在细杆所在直线上时，作垂线。细杆绕定点转动时，其取向由两个独立角坐标确定，因此共有两个自由度。"
        fix = writer.reconcile_spatial_constraints
        self.assertIn("三个自由度",fix(prefix+claim))
        for s in (claim,prefix.replace("定点运动","定轴运动")+claim,
                  prefix+"错误示范："+claim,prefix+r"\section{新问题}"+claim):
            self.assertEqual(fix(s),s)

    def test_parallel_axis_scalar_example(self):
        proof = r"平行轴定理\begin{proof}取质心为原点，\(\int(x+h)^2dm=\int x^2dm+2h\int xdm+mh^2=J_C+mh^2\)\end{proof}"
        result = writer.reconcile_axis_proofs(proof)
        self.assertIn("一般刚体",result)
        self.assertEqual(writer.reconcile_axis_proofs(result),result)
        for variant in ("一维","细杆","错误","反例"):
            s = proof.replace("取质心",variant+"取质心")
            self.assertEqual(writer.reconcile_axis_proofs(s),s)

    def test_rigid_scope(self):
        self.assertEqual(writer._mechanics_checks("气体分子转动自由度和热容"),[])
        rules = writer.physics_constraints("刚体定点转动，转轴与力矩，角动量，角速度与自由度")
        self.assertIn("不共线",rules)
        self.assertIn("有符号投影",rules)
        self.assertNotIn("等张力",rules)
        self.assertNotIn("理想线段",writer.physics_constraints("刚体的转动惯量与平行轴定理。质点系角动量与力矩。"))

    def test_density_requires_matching_integral(self):
        kernel = r"\frac{4}{\sqrt{\pi}}\frac{v^2}{v_p^3}e^{-v^2/v_p^2}"
        src = "麦克斯韦速率分布\n" + r"f(v_p)\Delta v="+kernel+r"\Delta v."+"\n"
        integral = r"\int_{0}^{v_p}"+kernel+r"\,dv"
        self.assertEqual(writer.restore_density_argument(src+integral),
                         src.replace("f(v_p)","f(v)")+integral)
        for sample in (src,src+integral.replace("dv","dt"),"判断"+src+integral,
                       src+integral.replace("v^2","v^3"),src+r"\section{例}"+integral):
            self.assertEqual(writer.restore_density_argument(sample),sample)

    def test_density_of_states_scope(self):
        s = "玻尔兹曼因子。能量连续时\n" + r"\[f_{MB}(E)=\frac{Ae^{-E/kT}}{\int Ae^{-E/kT}\,dE}\]"
        fixed = writer.normalize_physics_claims(s)
        self.assertIn("态密度",fixed)
        self.assertEqual(writer.normalize_physics_claims(fixed),fixed)
        for case in (s.replace("连续","离散"),s.replace("连续","连续且态密度为常数"),
                     s.replace("Ae","g(E)e"),s.replace("连续","连续的反例")):
            self.assertEqual(writer.normalize_physics_claims(case),case)

    def test_dual_physics_review_avoids_extra_statistical_rewrite(self):
        core = "气体分子统计平均与理想气体压强"
        with patch.object(writer, "physics_review_prompt", return_value="physics"):
            self.assertFalse(writer.needs_draft_statistics_check(core,"分子往返碰壁"))
            self.assertTrue(writer.needs_draft_statistics_check(core,"速率分布"))
        with patch.object(writer, "physics_review_prompt", return_value=""):
            self.assertTrue(writer.needs_draft_statistics_check(core,"碰壁"))

    def test_chart_peak_evidence(self):
        source = "红线达到峰值y=1。蓝线同样达到峰值y=1。"
        self.assertTrue(writer._changes_unit_peak(source, "图中曲线的峰值随样本增加而升高。"))
        self.assertFalse(writer._changes_unit_peak(source, "图中峰高相同。"))
        self.assertFalse(writer._changes_unit_peak(source, "若改画概率密度，峰值升高。"))
        self.assertFalse(writer._unit_peaks("刻度到1。峰值y=1。蓝线同样达到峰值y=10。"))

    def test_thermal_conditions_are_scoped(self):
        fix = writer.normalize_physics_claims
        raw = r"均分。每个自由度平均分得相同的能量。在刚性分子近似下，\(s=0\)，于是"
        self.assertEqual(fix(raw),raw)
        table = raw + r"\[C_V=\begin{cases}\frac{7}{2}R & \text{双原子考虑振动}\end{cases}\]"
        self.assertIn("独立二次项",fix(table))
        self.assertIn("s=1",fix(table))
        self.assertEqual(fix(fix(table)),fix(table))
        self.assertIn("传热量和功",fix("状态量；加热、膨胀等描述一个过程，是过程量。"))

    def test_physics_claims_include_plain_prose_and_display_equations(self):
        text = "\n".join([r"\section{质点与惯性系}", "质点的动量是矢量。",
                          "两者总是相等。", r"\[", r"a=b+c", r"\]", "% 此处不是正文"])
        self.assertIn("矢量", writer.physics_review_prompt(text))
        self.assertIn("L3 两者总是相等。", writer.thermal_excerpt(text))
        self.assertIn("L5 a=b+c", writer.thermal_excerpt(text))
        self.assertNotIn("L1 ", writer.thermal_excerpt(text))
        self.assertNotIn("L7 ", writer.thermal_excerpt(text))

    def test_edit_scope_matches_prompt_including_arithmetic(self):
        body = "\\section{动能与质点}\n在惯性系中比较两个质点的动量。\n它们总是相等。\n"
        edit = "L3|||总是相等|||不一定相等|||可取相同速度不同质量作为反例"
        self.assertIn("L3 ", writer.thermal_excerpt(body))
        self.assertEqual(writer.validated_physics_edits(body, edit, {})["edits"][0]["line"], 3)
        qty = "物体匀速。\n能量为三焦耳。\n它们总是相等。"
        self.assertEqual(writer.physics_edits(qty, edit)["edits"], [])
        self.assertIn("L3 ", writer.thermal_excerpt(qty, "L3"))
        self.assertEqual(writer.physics_edits(qty, edit, arithmetic="L3")["edits"][0]["line"], 3)
        self.assertNotIn("L1 ", writer.thermal_excerpt(body, "L1"))

    def test_prose_physics_requires_independent_choice(self):
        body = ("\\section{质点与运动}\n质点在惯性系中的动能总是相等。\n" +
                "分别计算每个物体的质量与速度。\n"*55).rstrip()
        response = "L2|||总是相等|||不一定相等|||同质量不同速率时动能不同"
        new = body.replace("总是相等", "不一定相等")
        with tempfile.TemporaryDirectory() as tmp:
            for approve in (True, False):
                cwd = Path(tmp)/str(approve)
                cwd.mkdir()
                (cwd/"figures.json").write_text("[]", encoding="utf8")
                def answer(messages, **kwargs):
                    if "L2 质点" in messages[1]["content"]:
                        return response, {}, "stop"
                    proposal = json.loads(messages[1]["content"])[0]
                    versions = next(v for n,v in proposal["lines"] if n == 2)
                    key = next(k for k in "AB" if "不一定" in versions[k])
                    return json.dumps(dict(groups=[dict(id=1, choice=key if approve else "tie",
                        test="质量相同速率不同时动能不同",selected=[versions["excerpts"][key]])])), {}, "stop"
                with patch.object(writer, "load_api_config", return_value={}), patch.object(writer,"APIClient") as api:
                    api.return_value.chat.side_effect = answer
                    for hit in (False, True):
                        (cwd/"chapter.tex").write_text(body,encoding="utf8")
                        stat = dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,
                                    output_tokens=0,max_context_tokens=0,estimated_cost_cny=0)
                        writer.review_chapter_claims(cwd,body,[],160,stat,cwd)
                        self.assertEqual(stat.get("precheck_cache_hit"), hit, stat)
                        self.assertEqual(stat["precheck_edited_lines"], int(approve))
                        self.assertEqual((cwd/"chapter.tex").read_text("utf8"),new if approve else body)
                    self.assertEqual(api.return_value.chat.call_count, 2)

    def test_single_concept_requires_title_and_distinct_prose(self):
        heading = "\\section{惯性系}\n"
        lines = "惯性系定义。\n惯性系间的变换。\n在任意惯性系内。"
        self.assertTrue(writer._physical_scope(heading + lines))
        self.assertFalse(writer._physical_scope(heading + "惯性系定义。\n"*5))
        self.assertFalse(writer._physical_scope(heading + lines.replace("在任意", "%在任意")))
        self.assertFalse(writer._physical_scope(lines + "\n惯性系的例子。"))

    def test_supplemental_experiments_do_not_leak_from_statistics_suggestions(self):
        self.assertNotIn("钉板", writer.STATISTICS_DRAFT_CHECKS)
        self.assertTrue(writer._foreign_example("抛硬币", "分子分布", "微观态"))
        self.assertFalse(writer._foreign_example("固定钉板", "伽尔顿实验", "小球"))
        before = "系统中分子的数量增加时，计数分布会变窄。"
        other = "这两个事件的概率必定不同。"
        edits = [{"before":before, "after":before+"固定钉板的落点分布不变。","proof":"固定条件时重复采样不改变参数。"},
                 {"before":other,"after":"这两个事件的概率可能相同。","proof":"两个互斥的事件也可以具有相同概率。"}]
        with tempfile.TemporaryDirectory() as tmp, patch.object(writer,"APIClient") as api:
            api.chat.return_value = json.dumps({"edits":edits}), {}, "stop"
            stat = dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,
                        output_tokens=0,max_context_tokens=0,estimated_cost_cny=0)
            text = writer.verify_statistics_draft(api, before+other, "分子分布", Path(tmp),stat)
            self.assertEqual(text, before+edits[1]["after"])
            self.assertEqual(stat["ungrounded_edits"],1)

    def test_physics_context_not_selected_from_one_example(self):
        for text in ["例子中质点的动量。随后给出线性映射的核与像。", "动能和动能的比较。" * 6]:
            self.assertFalse(writer._physical_scope(text))
            self.assertFalse(writer.physics_review_prompt(text))

    def test_unplaced_question_figure_needs_unique_anchor_and_two_matching_labels(self):
        fig = dict(id="FIG007", placeholder="%%FIG7%%", caption=r"PPT：电桥两支路标有 $I_1$、$I_2$。",
                   anchor_text=r"3. 某电桥左右两支路的电流分别为 $I_1$ 和 $I_2$")
        line = r"某电桥左右两支路的电流分别为 \(I_1\) 和 \(I_2\)，方向如图所示。"
        body = BODY + "\n" + line
        out, choices = writer.parse(body + "\n% END-CHAPTER", [fig], 100)
        self.assertIn(line+"\n\n%%FIG7%%", out)
        self.assertEqual(choices, [dict(id="FIG007", selected=True)])
        place = writer.chapter_writer.place_referenced_figure
        self.assertEqual(place(out, [fig]), out)
        self.assertIn("%%FIG7%%", place(body.replace("方向如图所示", "连接方式见下图"), [fig]))
        for text, figs in [
                (body, [fig, dict(fig, id="FIG008", placeholder="%%FIG8%%")]),
                (body, [dict(fig, caption=r"PPT：电桥左支路标有 $I_1$。")]),
                (body, [dict(fig, anchor_text="电桥")]),
                (body.replace("I_2", "I_3"), [fig]),
                (body.replace("方向如图所示", "取图示方向的反向"), [fig]),
                (body.replace("如图所示", "见上图"), [fig]),
                (body.replace("如图所示", "见图 3"), [fig]),
                (body + "\n" + line, [fig]),
                (body + "\n%%FIG8%%", [fig]),
                (r"\begin{tabular}{l}"+"\n"+line+"\n"+r"\end{tabular}", [fig])]:
            self.assertEqual(place(text, figs), text)

    def test_figure_axes_and_bare_arrows(self):
        cw = writer.chapter_writer
        axis = "横轴：年份，范围1992至2015，刻度间隔1年"
        fig = {"placeholder":"%%FIG1%%","evidence":axis}
        x = "%%FIG1%%\n预测图给出1992至2015年功率随年份的变化趋势。"
        self.assertIn("横轴范围",cw.ground_figure_prose(x,[fig]))
        self.assertIn("横轴范围",cw.grounded_caption("PPT：含1992至2015年趋势曲线。",axis))
        self.assertEqual(cw.ground_figure_prose(x.replace("1992","1993"),[fig]),x.replace("1992","1993"))
        line = "%%FIG1%%\n图中三个同向箭头示意分子沿同一方向穿过截面。"
        fig["evidence"] = "三个箭头，无文字标注"
        self.assertEqual(cw.ground_figure_prose(line,[fig]),line)
        x = r"\longrightarrow 热传导 \longrightarrow 动量流 \longrightarrow 质量流"+"\n"+line
        self.assertIn("不能确定",cw.ground_figure_prose(x,[fig]))
        fig["evidence"] += "，分子流动"
        self.assertEqual(cw.ground_figure_prose(x,[fig]),x)

    def test_transport_explanations_require_model(self):
        count = (r"分为六组，\(N=\frac16 n\overline v\,\Delta S\,\Delta t\)" + "\n"
                 r"这里 \(n\overline v\Delta S\Delta t\) 是全部方向分子在 \(\Delta t\) 内扫过截面 \(\Delta S\) 的数目，除以 6。")
        mass = (r"\kappa=\frac13\rho\overline v\overline\lambda\frac{C_{V,\mathrm m}}{M}，"
                r"\eta=\frac13\rho\overline v\overline\lambda，\rho=m_0n，\pi d^2n" + "\n"
                r"黏度与导热系数都正比于 \(T^{1/2}\)，且都正比于 \(m_0^{1/2}d^{-2}\)。")
        check = writer.transport_consistency.reconcile_kinetics
        self.assertIn("薄层", check(count))
        self.assertIn(r"\sqrt{T/m_0}", check(mass))
        for bad in (count.replace("六组","两组"),mass.replace("m_0n","n"),"混合气"+mass,
                    r"\begin{exercise}"+count,mass.replace("黏度","题目：黏度")):
            self.assertEqual(check(bad),bad)

    def test_unbound_measurement_pair(self):
        source = "未获双帧印证\n[30.4]\n本章完整证据\n30.4 speech asr:u11 氢和氦的导热系数，零点一六跟零点一八。"
        body = r"例如氢和氦的导热系数较高，氢约为 \(0.16\)，氦约为 \(0.18\)。"
        repair = writer.numeric_evidence.preserve_spoken_pairs
        changed = repair(source,body)
        self.assertIn("未明确逐项对应",changed)
        self.assertEqual(repair(source,changed),changed)
        for evidence in (source.replace("，","，分别为"),source.replace("[30.4]","[]"),
                         source+"\n31.4 text ocr:b2 氢 0.16",source+"\n31.4 speech asr:u12 氦零点一八"):
            self.assertEqual(repair(evidence,body),body)

    def test_signed_terms_and_contact(self):
        text = (r"在定温定压下，需要做的功要同时扣除排开环境所需的 \(pV\) 项和环境提供的 \(TS\) 项。"
                r"由焓 \(H=E+pV\) 与亥姆霍兹自由能 \(F=E-TS\) 叠加，定义吉布斯自由能" + "\n"
                r"\[G=H-TS=E+pV-TS.\]" + "。" + "\n\n对单组分均匀广延系统，可以证明化学势等于摩尔吉布斯函数。")
        repair = writer.energy_signs.repair
        self.assertIn("加上排开环境", repair(text))
        self.assertEqual(repair(repair(text)), repair(text))
        for bad in ["错误说法："+text, text.replace("+pV-TS", "-pV-TS"), text.replace("TS", "pV")]:
            self.assertEqual(repair(bad),bad)
        text = "刚性小球模型中，其他分子视为不动。\n设分子直径为 d，凡其中心与另一分子中心的距离小于 d 时即发生碰撞。\n" + r"\[\sigma=\pi d^2.\]"
        self.assertIn("垂距",writer.hard_sphere_geometry(text))
        for bad in [text.replace("刚性小球","软球"), text.replace("不动","运动"), text.replace("凡","是否")]:
            self.assertEqual(writer.hard_sphere_geometry(bad),bad)

    def test_neighbour_picture_is_read_only(self):
        line = "1023.06 figure figure:fig_0027 温度跳跃\n"
        source = ("前接（只读）\n后接（只读）\n"+line+"额外数值帧识读\n"
                  "本章完整证据（首列为秒数，speech 是口述，其余为课件或板书）\nEND")
        raw = BODY+"%%FIG27%%\n热导计算如下。\n% END-CHAPTER"
        clean, _ = writer.parse(raw, [], 0, source=source)
        self.assertIn("热导计算如下", clean)
        self.assertNotIn("FIG27", clean)
        prompt = writer.compact_packet_metadata(source)
        self.assertNotIn("fig_0027", prompt)
        self.assertIn("温度跳跃", prompt)
        for text, figs, evidence in [(raw+"见图", [],source), (raw,[dict(id="FIG027")],source),
                                     (raw,[],source+"\n"+line), (raw,[],""), (raw.replace("27","28"),[],source)]:
            self.assertEqual(writer.scoped_figure_slots(text,figs,evidence),text)


    def test_ordered_field_context_and_cancellation(self):
        assumption = "序与加法、乘法相容。\n"
        statement = r"若在域 \(F\) 上有一个全序关系，则称 \(F\) 为有序域。"
        check = writer.reconcile_ordered_field
        self.assertEqual(check(statement), statement)
        self.assertIn("与加法、乘法相容的全序", check(assumption+statement))
        for s in (assumption+"反例："+statement, assumption+r"\begin{exercise}"+"\n"+statement):
            self.assertEqual(check(s),s)
        proof = r"\(ma>1\)。由 \(m>0\)，两边除以 \(ma\) 得 \(\frac{1}{m}<a\)。"
        self.assertEqual(check(proof), proof.replace(r"(ma\)", r"(m\)"))
        for s in (proof.replace("m>0","m<0"),proof.replace("<a","<b"),proof.replace("ma>1","ma>2")):
            self.assertEqual(check(s),s)

    def test_foundational_math_review_scope(self):
        claim = writer.analysis_claims
        self.assertTrue(claim("证明可数集的基数与幂集基数不等，使用对角线法。","连续统"))
        self.assertTrue(claim("全序与有序域定义，序公理与有序域性质。","有序域"))
        self.assertFalse(claim("证明基数等势，基数等势，基数等势", "分子运动"))
        self.assertFalse(claim("任意选择排序基数，基数排序，基数排序，基数排序", "基数排序"))

    def test_decimal_diagonal_witness(self):
        raw = r"""十进制
第 \(k\) 位小数不同（例如在 \(0,1,\dots,9\) 中取一个不同于 \(d_k^{(k)}\) 的数字）。故 \((0,1)\) 不可数。"""
        check = writer.reconcile_set_proofs
        for text in [raw, raw.replace("0,1,\\dots,9", r"\{0,1,\dots,8\}")]:
            fixed = check(text)
            self.assertIn(r"\{1,2,\dots,8\}",fixed)
            self.assertEqual(check(fixed),fixed)
        other = raw.replace("十进制","二进制")
        self.assertEqual(check(other),other)

    def test_set_domains(self):
        check = writer.reconcile_set_proofs
        statement = "基数\n"+r"\mathbb{Q}\subseteq \mathbb{Z}\times\mathbb{Z}."
        self.assertIn(r"\hookrightarrow",check(statement))
        raw = r"""确界
对任意 \(p\in\mathbb{Q}\)，令
\[
q=\frac{p+3}{p+1}.
\]
当 \(p>0\) 时分母为正。"""
        self.assertIn(r"\mathbb{Q}_{>0}",check(raw))
        for other in (raw.replace("p+1","p-1"),raw.replace("p>0","p<0"),r"\begin{exercise}"+"\n"+raw):
            self.assertEqual(check(other),other)

    def test_empty_sum_boundary(self):
        first = r"数列"+"\n"+r"a_n=(1+\frac1n)^n"+"\n"
        bound = r"a_n<2+\sum_{k=2}^n\frac1{k!}"
        check = writer.reconcile_sequence_proofs
        self.assertEqual(check(first+bound), first+bound.replace("<",r"\le "))
        for row in (r"\begin{exercise}",r"\section{另一题}", "a_n=n"):
            text = first+row+"\n"+bound
            self.assertEqual(check(text),text)
        for other in (bound.replace("2+", "1+"),bound.replace("k=2","k=3"),bound.replace("k!","k^2")):
            self.assertEqual(check(first+other),first+other)
        series = "数列\n"+r"a_n=\sum_{k=0}^n\frac1{k!}"+"\n"
        self.assertEqual(check(series+bound), series+bound.replace("<","="))

    def test_jump_point_keeps_possible_value(self):
        text = (r"设 \(f\) 是区间 \(I\) 上的单调函数，\(x_0\) 是 \(f\) 的间断点。对单调函数，在间断点 \(x_0\) 处总有"
                r"\[f(x_0-0)=\sup A,\quad f(x_0+0)=\inf B\]"
                r"跳跃区间不含 \(f\) 的取值，即"
                r"\[\bigl(f(x_0-0),\,f(x_0+0)\bigr)\cap f(I)=\varnothing\]")
        fixed = writer.normalize_monotone_proofs(text)
        self.assertIn(r"\subseteq\{f(x_0)\}",fixed)
        self.assertIn("递减时",fixed)
        self.assertEqual(writer.normalize_monotone_proofs(fixed), fixed)
        self.assertEqual(writer.normalize_monotone_proofs("判断正误"+text),"判断正误"+text)
        self.assertFalse(writer.continuity_checks("递推"))

    def test_jump_graph_preserves_source_and_falls_back_if_missing(self):
        import figure_selection as fs
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            original = root/"pictures/fig_0001.png"
            original.parent.mkdir()
            fig = dict(image="pictures/fig_0001.png",image_vec="vector.pdf",
                       text="板书：函数跳跃间断点")
            fs.preserve_graph_evidence(fig,root)
            self.assertIn("image_vec",fig)
            original.touch()
            fs.preserve_graph_evidence(fig,root)
            self.assertNotIn("image_vec",fig)
            self.assertEqual(fig["image"],"pictures/fig_0001.png")
            axis = dict(image=fig["image"], text="板书：手绘数轴及中点", image_vec="v.pdf")
            fs.preserve_graph_evidence(axis,root)
            self.assertNotIn("image_vec",axis)
            for title in ["手绘开球示意图", "手绘示意图：大圈 A 包含小圈 B"]:
                sketch = dict(image=fig["image"], text="板书："+title, image_vec="v.pdf")
                fs.preserve_graph_evidence(sketch,root)
                self.assertNotIn("image_vec",sketch)
                self.assertNotIn("包含",sketch["text"])
            graph = dict(text=r"板书：手绘 $y=\arccos x$ 函数图像")
            fs.preserve_graph_evidence(graph,root)
            self.assertNotIn("arccos",graph["text"])

    def test_sequence_proofs_need_matching_construction(self):
        fix = writer.qualify_sequence_argument
        claim = "删去有限项不改变数列的收敛性，故不妨设各项不同。"
        self.assertEqual(fix(claim),claim)
        seq = "每项只出现有限次，只保留第一次出现的值，子列两两不同。"+claim
        self.assertNotIn("删去有限项",fix(seq))
        bound = "对无界数列，上下极限均为正无穷或负无穷。"
        self.assertIn("无上界",fix(bound))
        bisect = (r"上确界，\(a\in E\)，中点 \(\frac{a+B}{2}\) 替换上界；若不是上界，则取元素"
                  r"大于它，用它替换 \(a\)。\(b_n-a_n\to0\)，\(a_n\) 未必单调，不能直接套用单调有界定理")
        self.assertIn("单调不减",fix(bisect))
        other = bisect.replace("大于它","小于它")
        self.assertEqual(fix(other),other)
        for text in (seq,bound,bisect):
            self.assertEqual(fix(fix(text)),fix(text))
            self.assertEqual(fix("判断正误："+text),"判断正误："+text)

    def test_elementary_bounds(self):
        sine = "|\\sin u-\\sin v|\n" + r"=2\left|\sin\frac{u-v}{2}\right|\left|\sin\frac{u+v}{2}\right|"
        fix = writer.normalize_differentiation
        correct = sine.replace(r"\sin\frac{u+", r"\cos\frac{u+")
        self.assertEqual(fix(sine), correct)
        self.assertEqual(fix(correct), correct)
        power = r"当 \(0<\alpha<1\) 且 \(|x-y|<1\) 时，\(|x-y|^{\alpha}>|x-y|\)"
        self.assertEqual(fix(power), power.replace("|x-y|<", "0<|x-y|<"))
        for raw in ("判断正误"+sine, sine.replace("u+v","v-u"), sine.replace("sin u","cos u"),
                    sine+"+1", power.replace(">", r"\ge"), power.replace("^{", "^2+{")):
            self.assertEqual(fix(raw),raw)

    def test_timeline_preserves_every_record_and_anchor(self):
        sections = [dict(boards=[str(i)], blocks=[dict(t=t, text="a"*3600,src=f"s{i}-{t}")
                    for t in times]) for i,times in enumerate([[1,650],[2,680],[3,730],[4,770]])]
        report = dict(pending=[dict(section=1,block=0,t=2)])
        fn = writer.chapter_writer.chronological_packets
        new, meta = fn(sections, report, [])
        blocks = [x for group in new for x in group["blocks"]]
        self.assertEqual([b["t"] for b in blocks], [1,2,3,4,650,680,730,770])
        self.assertCountEqual([b["src"] for b in blocks], [x["src"] for s in sections for x in s["blocks"]])
        anchor = meta["pending"][0]
        self.assertEqual(new[anchor["section"]]["blocks"][anchor["block"]]["src"], "s1-2")
        self.assertIs(fn(sections, report, [dict(id=1)])[0], sections)
        self.assertIs(fn(sections, dict(verified=[{}]), [])[0], sections)
        self.assertIs(fn(new, meta, [])[0], new)
        sections[0]["blocks"][0]["t"] = None
        self.assertIs(fn(sections, report, [])[0], sections)

    def test_illustrated_timeline_keeps_numeric_evidence_and_images(self):
        cw = writer.chapter_writer
        sections = [dict(blocks=[dict(t=t,text="a"*3600) for t in times])
                    for times in [(1,650),(2,680),(3,730),(4,770)]]
        sections[2]["blocks"][0]["image"] = "fig.png"
        figures = [dict(image="fig.png")]
        r = dict(pending=[dict(section=1,block=0,t=2)], verified=[dict(section=0,block=1,t=650)],
                 references=[dict(section=1,t=2,path="frame.jpg")])
        new, meta = cw.chronological_packets(sections,r,figures)
        self.assertIsNot(new,sections)
        for key in ("pending","verified"):
            a = meta[key][0]
            self.assertEqual(new[a["section"]]["blocks"][a["block"]]["t"],a["t"])
        self.assertEqual(meta["references"][0]["section"],meta["pending"][0]["section"])
        self.assertEqual(r["pending"][0]["section"],1)
        index, _ = cw.allocate_figures(new,figures)[0]
        self.assertTrue(any(b["t"]==3 for b in new[index]["blocks"]))
        bad = dict(r,references=[dict(section=1,t=77)])
        self.assertIs(cw.chronological_packets(sections,bad,figures)[0],sections)
        sections[1]["blocks"][0]["image"] = "fig.png"
        self.assertIs(cw.chronological_packets(sections,r,figures)[0],sections)

    def test_rational_normalization(self):
        sample = r"真分式。不失一般性，设 \(P(x),Q(x)\) 都是首一多项式。\(" \
                 r"x^2+3\) 在实数域上不可约（判别式 \(1^2-4\cdot1\cdot3=-11<0\)）"
        result = writer.normalize_integral(sample)
        self.assertIn("-12<0",result)
        self.assertNotIn("都是首一",result)
        self.assertEqual(result,writer.normalize_integral(result))
        condition = r"假设 \(P,Q\) 都是首一多项式。"
        self.assertEqual(writer.normalize_integral(condition), condition)

    def test_integral_before_polynomial(self):
        source = "有理函数积分，分部积分，重根，互素" + "不可约多项式" * 10
        self.assertEqual(writer.writing_checks(source), writer.INTEGRAL_CHECKS)
        self.assertEqual(writer.premise_sheet(None, source), ("", {}))
        self.assertNotIn("三项式", writer.polynomial_checks("多项式重根"))
        self.assertIn("三项式", writer.polynomial_checks("三项式的多项式重根"))
        self.assertFalse(writer.rational_integration("多项式重根、唯一分解"))

    def test_recurrence_derivative(self):
        definition = r"I_n&=\int\frac{dx}{(x^2+a^2)^n}"
        rhs = r"I_{n+1}=\frac{2n-1}{2na^2}I_n+\frac{1}{2na^2}\cdot\frac{x}{(x^2+a^2)^n}"
        writer.check_integral_recurrence(definition + rhs)
        writer.check_integral_recurrence(definition + rhs.replace(r"\cdot", ""))
        family = r"I_n=\int \frac{dx}{(x^2+a^2)^n}." + "\n" + r"\arctan(x/a)"
        self.assertIn(r"a\ne 0",writer.normalize_integral(family))
        self.assertEqual(writer.normalize_integral("a=0\n"+family), "a=0\n"+family)
        wrong = r"I_{n+1}=\frac{2n+1}{2na^2}I_n-\frac{x}{2na^2(x^2+a^2)^n}"
        writer.check_integral_recurrence(wrong)
        for case in [wrong, rhs.replace("2n-1","2n+1"), rhs.replace("I_n+", "I_n-")]:
            with self.assertRaisesRegex(ValueError, "递推"):
                writer.check_integral_recurrence(definition + case)
        term = r"\frac{x}{(x^2+a^2)^n}"
        before = definition + "=" + term + r"+2nI_n-2na^2I_{n+1}"
        wrong_shift = "(2n-1)I_n=" + term + r"-2na^2I_{n+1}"
        self.assertEqual(writer.normalize_integral(wrong_shift), wrong_shift)
        self.assertIn("(1-2n)I_n=", writer.normalize_integral(before + "\n" + wrong_shift))

    def test_proof_edits_preserve_units_and_locations(self):
        body = "分子热容为3Nk_B\n热导率给出传递的热量。热导率恒定。"
        raw = ("L1|||分子热容|||体积热容|||不可错改物理量的定义\n"
               "L2|||传递的热量|||热功率|||单位时间传递的热量\n"
               "L2|||热导率恒定|||假设热导率恒定|||给出恒定导热系数条件")
        changed = writer.checked_lines(body,writer.physics_edits(body,raw))
        self.assertEqual(changed,"分子热容为3Nk_B\n热导率给出热功率。假设热导率恒定。")
        with self.assertRaises(ValueError):
            writer.physics_edits(body,raw+"\nL2|||热量|||功率|||重复修改一处文字")

    def test_linear_reservoir_not_confused_with_logarithmic_body(self):
        row = r"\(\Delta S_{\text{热库}}\) 随温度比线性增加，物体线性减少"
        body = r"=-C_p\frac{T_B-T_A}{T_B}" + "\n" + "随 T_A/T_B 变化：" + row
        raw = f"L2|||{row}|||{row.replace('线性','非线性')}|||对数函数斜率随温度比变化"
        changed = writer.checked_lines(body,writer.physics_edits(body,raw))
        self.assertEqual(changed,body.replace("物体线性", "物体非线性"))

    def test_transport_recomputes_coupled_results_only_with_units(self):
        body = r"""\begin{example}平均自由程和平均碰撞频率，\(d=3\times10^{-10}\,\mathrm{m}\)。
\end{example}
\overline{v}=4\times10^{2}\ \mathrm{m\cdot s^{-1}}.
n=1\times10^{25}\ \mathrm{m^{-3}}.
\overline{\lambda}=\frac{1}{\sqrt{2}\,\pi d^{2}n}
=2.56\times10^{-7}\ \mathrm{m},
\overline{Z}=\frac{\overline{v}}{\overline{\lambda}}
=1.56\times10^{9}\ \mathrm{s^{-1}}."""
        fixed = writer.normalize_transport(body)
        self.assertIn(r"\approx 2.50\times10^{-7}", fixed)
        self.assertIn(r"\approx 1.60\times10^{9}", fixed)
        for s in [fixed, "判断正误"+body, body.replace("{m}", "{mm}"), body.replace("n=", "p=")]:
            self.assertEqual(writer.normalize_transport(s),s)

    def test_chain_rule_coefficient_and_zero_second_derivative(self):
        body = (r"链式法则：记 \(h(x,x_0)=o(g(x)-g(x_0))\)，即"
                r"o(y-y_0)=h(x,x_0)\,(y-y_0)。也可以把比值写成 \(R_f(g(x),y_0)\)。"
                r"反函数连续，若函数在区间上可逆，则它在该区间上单调。"
                r"二阶导数及二阶微分 \mathrm{d}^2 f(x)\sim f(x+h)+f(x-h)-2f(x),"
                r"(\mathrm{d}x)^2=\mathrm{d}x^2\sim h^2")
        revised = writer.normalize_differentiation(body)
        for term in ("h(x,x_0)=o(1)", "连续且可逆", "令它为零", "o(h^2)"):
            self.assertIn(term, revised)
        self.assertNotIn(r"\sim",revised)
        for t in [revised, "判断正误："+body, r"记 \(h(x,x_0)=o(g(x)-g(x_0))\)，即"]:
            self.assertEqual(writer.normalize_differentiation(t), t)

    def test_local_derivative_evidence(self):
        cases = (
            (r"=\lambda\frac{f(x)-f(x_0)}{x-x_0}+\mu\frac{g(x)-g(x_0)}{x-x_0}.", r"右端两项的极限分别为 \(f'(x_0)\) 与 \(g'(x_0)\)", r"两个差商"),
            (r"设 \(f,g\) 在 \(x_0\) 处可导", r"由 \(f\) 在 \(x_0\) 处可导知 \(f\) 在 \(x_0\) 处连续，故 \(g(x)\to g(x_0)\)", r"知 \(g"),
            (r"R_f(x,x_0)=f(x)-f(x_0)-f'(x_0)(x-x_0)", r"余项 \(R_f(x,x_0)\) 就是曲线上横坐标为 \(x\) 的点与切线上同横坐标点之间的竖直距离", r"绝对值"),
            (r"+\varphi(u)(u-g(x_0))", r"其中 \(\varphi(u)\to 0\)（\(u\to g(x_0)\)）。取 \(u=g(x)\)", r"约定"),
        )
        for key, clause, expected in cases:
            fixed = writer.normalize_differentiation(key + clause)
            self.assertIn(expected, fixed)
            for raw in (fixed, "判断正误"+key+clause, clause):
                self.assertEqual(writer.normalize_differentiation(raw), raw)

    def test_equal_sign_with_percent(self):
        body = r"1-300/900\approx 65\%"
        fixed = body.replace("65","66.7")
        patch = dict(checks="计算数值并核对百分数近似值", edits=[dict(line=1,new=fixed,proof="将分数转换为百分数")])
        self.assertEqual(writer.checked_lines(body,patch),fixed)
        for bad in (fixed.replace(r"\%","%"), fixed+r"\\%", fixed+"L231"):
            patch["edits"][0]["new"]=bad
            with self.assertRaises(ValueError):
                writer.checked_lines(body,patch)

    def test_finite_mixing_is_not_exactly_zero(self):
        expression = r"\ln\frac{(2V)^{2N}}{(2N)!}-2\ln\frac{V^N}{N!}"
        source = "同种气体\n" + r"\[\frac{\Delta S}{k_B}=" + expression + "\n=0." + r"\]"
        fixed = writer.normalize_mixing_limit(source)
        self.assertIn(r"\ln\frac{4^N(N!)^2}{(2N)!}", fixed)
        self.assertIn(r"\lim_{N\to\infty}\frac{\Delta S}{2N}=0", fixed)
        self.assertEqual(writer.normalize_mixing_limit(fixed), fixed)
        for change in ("反例", "不同气体", "错误写法"):
            original = source.replace("同种气体",change)
            self.assertEqual(writer.normalize_mixing_limit(original),original)
        self.assertEqual(writer.physics_constraints("群论与线性代数"), "")
        self.assertIn("功率", writer.physics_constraints("热传导"))

    def test_exclude_presentation_thumbnail_strip_when_main_window_is_visible(self):
        import numpy as np
        # 多个缩略图、工具栏、大画布，中间彩色图例，模拟编辑窗口。
        page = np.full((900,1600,3),205,np.uint8)
        page[:45,:] = (55,68,163)
        for i in (170,360,550):
            page[i:i+150,30:230] = 245
        page[150:750,500:1300] = 245
        page[410:505,550:1250] = (195,95,30)
        sidebar = [15,360,245,510]
        left,top,right,bottom = writer.main_diagram_box(page,sidebar)
        self.assertEqual((left,right),(500,1300))
        self.assertLess(top,410)
        self.assertGreater(bottom,505)
        self.assertIsNone(writer.main_diagram_box(page,[550,410,1250,505]))
        no_chart = page.copy()
        no_chart[410:505,550:1250] = 245
        self.assertIsNone(writer.main_diagram_box(no_chart,sidebar))
        tall = page.copy()
        tall[310:325,540:1230] = (195,95,30)
        tall[670:690,570:1150] = (195,95,30)
        self.assertIsNone(writer.main_diagram_box(tall,sidebar))
        for edge in (360,510):
            tall[edge-2:edge+2,30:230] = (50,55,180)
        self.assertEqual(writer.main_diagram_box(tall,sidebar)[-1],750)
        page[:45,:] = 200
        self.assertIsNone(writer.main_diagram_box(page,sidebar))

    def test_grouped_references_follow_selected_figures(self):
        raw = "%%FIG3%%\n\n%%FIG5%%\n图3与图5给出曲线，图5从右看。"
        self.assertIn("图1与图2给出曲线，图2从右看。",writer.sync_grouped_figures(raw))
        for other in (raw.replace("图5给出","图7给出"),raw.replace("图3与","其它段落\n图3与")):
            self.assertEqual(other,writer.sync_grouped_figures(other))

    def test_limit_sequences_and_continuity_have_different_domains(self):
        src = (r"函数极限的柯西准则 Heine 去心开邻域内收敛 \(V(x_0,\delta)\)。"
               r"若取数列 \(x_n\to x_0\)，则 \(\{f(x_n)\}\) 是柯西列。")
        fixed = writer.normalize_analysis_limits(src)
        self.assertIn(r"x_n\ne x_0",fixed)
        self.assertEqual(fixed,writer.normalize_analysis_limits(fixed))
        continuity = src.replace("去心开邻域内收敛","在该点连续")
        self.assertEqual(continuity,writer.normalize_analysis_limits(continuity))

    def test_histogram_probability_is_estimated(self):
        text = (r"伽尔顿板，N_i=Ch_i\Delta x_i，概率密度。"
                r"于是粒子落入第 \(i\) 个小槽的概率为。它表示单位坐标间隔内的概率。")
        fixed = writer.normalize_density_units(text)
        self.assertIn("频率估计",fixed)
        self.assertIn("概率对坐标",fixed)
        self.assertEqual(fixed,writer.normalize_density_units(fixed))

    def test_probability_and_observed_frequencies_normalize_separately(self):
        expr = r"\sum_i P(A_i)=\frac{\sum_i N_{Ai}}{N}=1."
        text = "在互斥完备划分下的概率归一化\n" + expr
        fixed = writer.normalize_distribution(text)
        self.assertIn(r"\sum_i P(A_i)=1",fixed)
        self.assertIn(r"\frac{\sum_i N_{Ai}}{N}=1.",fixed)
        self.assertEqual(fixed,writer.normalize_distribution(fixed))
        self.assertEqual(expr,writer.normalize_distribution(expr))

    def test_exact_multiplicity_can_exceed_target(self):
        proof = (r"设 \(f=p^k\)，\(p\) 不可约，\(g,h\ne0\)。"
                 r"设 \(p^t\mid g\) 而 \(p^{t+1}\nmid g\)，其中 \(0\le t\le k\)。"
                 r"若 \(t=k\)，则 \(f=p^k\mid g\)。若 \(t<k\)，由 \(p^k\mid gh\) 及完整幂次可得下式。")
        fixed = writer.normalize_exact_multiplicity(proof)
        self.assertIn(r"若 \(t\ge k\)",fixed)
        self.assertNotIn(r"t\le k",fixed)
        self.assertEqual(fixed,writer.normalize_exact_multiplicity(fixed))
        truncated = proof.replace(r"而 \(p^{t+1}\nmid g\)","")
        self.assertEqual(truncated,writer.normalize_exact_multiplicity(truncated))

    def test_irreducibility_not_subsumed_by_related_power_proof(self):
        core = r"\deg p>0, p=qr, p\nmid q, p\nmid r, p|fg \implies p|f 或 p|g"
        with self.assertRaises(ValueError):
            writer.check_scope(r"证明 f 是不可约幂",core)
        writer.check_scope(r"p=qr, p\mid fg 则 p\mid f 或 p\mid g，故不可约",core)
        writer.check_scope("若对任意分解 p=qr 都有 p|q 或 p|r，则 p 不可约",core)
        h = "多项式最大公因式\n" + r"若 \(h\mid f\) 且 \(h\mid g\)，写" + "\n\\[\nh=p_1^{a}\n\\]"
        fixed = writer.normalize_polynomial_proofs(h)
        self.assertIn("首一化",fixed)
        self.assertEqual(fixed,writer.normalize_polynomial_proofs(fixed))

    def test_density_is_not_a_fraction_of_particles(self):
        text = r"""分子概率密度
分子数占总分子数的比例可写成
\[
f(\vec v)=\frac{\mathrm dN_{\vec v}}{N\,\mathrm d\vec v}
\]
\[
f(\varepsilon)=\frac{\mathrm dN_{\varepsilon}}{N\,\mathrm d\varepsilon},
\]
表示能量位于 \(\varepsilon\) 到 \(\varepsilon+\mathrm d\varepsilon\) 内的分子数占总分子数的比例。"""
        fixed = writer.normalize_density_units(text)
        self.assertIn("分子数占比除以速度体积元",fixed)
        self.assertIn("乘以能量微元",fixed)
        self.assertEqual(fixed,writer.normalize_density_units(fixed))
        actual_ratio = text.replace(r"N\,\mathrm d\vec v","N").replace(r"N\,\mathrm d\varepsilon","N")
        self.assertEqual(actual_ratio,writer.normalize_density_units(actual_ratio))

    def test_product_criterion_when_only_the_proof_is_visible(self):
        dual = r"不可约 \forall g, (f,g)=1 或 f|g^m。另证 p^k \mid hg，故 f\mid g 或 f\mid h^m"
        self.assertTrue(writer.has_two_power_criteria(dual))
        self.assertFalse(writer.has_two_power_criteria(dual.replace(r"p^k \mid hg","")))
        with self.assertRaises(ValueError):
            writer.check_scope(r"不可约幂\iff \forall g,(f,g)=1 或 f\mid g^m",dual)
        case = r"x^n+ax^{n-m}+b; m=0 得 x^n+a+b"
        with self.assertRaises(ValueError):
            writer.check_scope(case,"三项式")
        writer.check_scope(case.replace("x^n+a+b","(1+a)x^n+b"),"三项式")

    def test_entropy_bit_units_and_emitted_flux(self):
        source = "信息熵换算\n" + r"1\ \text{bit}=k\ln 2=1.38\times10^{-23}\ \text{J/K}."
        fixed = writer.reconcile_thermodynamics(source)
        self.assertIn(r"\approx 9.57\times 10^{-24}", fixed)
        self.assertEqual(fixed, writer.reconcile_thermodynamics(fixed))
        for other in (source.replace("J/K", "J"), source.replace("=k", "=kT"),
                      source.replace("1\\ ", "2\\ "), source.replace("1.38", "3.5"),
                      "错误示例\n" + source, "自定义单位\n" + source):
            self.assertEqual(other, writer.reconcile_thermodynamics(other))

        paragraph = (r"入射光为 \(2\,\mathrm{kW/m^2}\)。反射率为 \(99.99\%\)，吸收"
                     r"\(2\,\mathrm{W/m^2}\)，发射 \(100\,\mathrm{W/m^2}\)。两者相减，"
                     r"净制冷 \(99.8\,\mathrm{W/m^2}\)。")
        fixed = writer.reconcile_thermodynamics(paragraph)
        self.assertEqual(fixed, paragraph.replace(r"2\,\mathrm{W/",r"0.2\,\mathrm{W/"))
        for other in (fixed, "实测"+paragraph, "考虑透射。"+paragraph,
                      paragraph.replace("99.8","99.6"), paragraph.replace("99.99","90"),
                      paragraph.replace("入射","反射"), paragraph.replace("相减","相加")):
            self.assertEqual(other, writer.reconcile_thermodynamics(other))

    def test_calendar_probabilities_count_days_not_months(self):
        source = r"""平年各日期等可能。某人的生日处于下半年，某人的生日是某个月的 25 日。
\[
P_a = 1,\qquad P_b = \frac{1}{2},\qquad P_c = \frac{12}{365}.
\]
\[
P_b P_c = \frac{6}{365}.
\]"""
        fixed = writer.reconcile_calendar_probabilities(source)
        self.assertIn(r"\frac{184}{365}", fixed)
        self.assertIn(r"P(b\cap c)=\frac{6}{365}\ne P_bP_c", fixed)
        self.assertEqual(writer.reconcile_calendar_probabilities(fixed), fixed)
        dated = source.replace("平年各日期等可能", "按非闰年、日期等可能计算")
        actual = writer.reconcile_calendar_probabilities(dated)
        self.assertIn(r"\frac{184}{365}", actual)
        self.assertEqual(actual.splitlines()[1], r"\[")
        self.assertEqual(len(actual.splitlines()),len(dated.splitlines()))
        for other in (source.replace("25 日", "31 日"), "假设各月等可能" + source,
                      source.replace("下半年", "上半年"), source.replace("平年", "闰年"),
                      source.replace("平年各日期等可能。", ""), source.replace("各日期等可能", ""),
                      source.replace("平年", ""), source.replace("某人的生日是", "另一人的生日是"),
                      source.replace("某人的生日是", "小张的生日是"), "两事件独立。" + source,
                      "已知下半年概率为一半。" + source,
                      source.replace("某人的生日处于", "\\subsection{另一个例题}\n某人的生日处于"),
                      source.replace("某人的生日处于下半年，某人的生日是某个月的 25 日",
                                     "某人的生日是某个月的 25 日，某人的生日处于下半年")):
            self.assertEqual(writer.reconcile_calendar_probabilities(other), other)

    def test_physics_verifier_checks_direction_and_inline_probability(self):
        example = r"""小王的生日处于下半年，小王的生日是某个月的 14 日。
\[
P_a = 1,\qquad P_b = \frac{1}{2},\qquad P_c = \frac{12}{365}.
\]
同时为 \(P_b P_c = 6/365\)（非闰年各日期等可能，两事件近似独立）。"""
        result = writer.reconcile_calendar_probabilities(example)
        self.assertIn(r"\frac{184}{365}", result)
        self.assertIn(r"同时为 \(P(b\cap c)=\frac{6}{365}\ne P_bP_c\)", result)
        self.assertEqual(writer.reconcile_calendar_probabilities(result), result)
        alt = example.replace("同时为", "错误反例为")
        self.assertEqual(writer.reconcile_calendar_probabilities(alt), alt)
        lines = "外界对系统所做的功\n第三定律确定温标\n绝热的边界\n剪切力方向\n状态方程".split("\n")
        excerpt = writer.thermal_excerpt("\n".join(lines))
        for i in range(1, 5):
            self.assertIn(f"L{i} ", excerpt)
        self.assertNotIn("L5 ", excerpt)
        report = writer.physics_edits("化学势等于每个粒子的吉布斯自由能。",
            "L1|||每个粒子|||每摩尔|||误把粒子数当成物质的量")
        self.assertEqual(report["edits"], [])

    def test_current_density_component_keeps_vector_direction_when_present(self):
        raw = "电流密度与电势\n" + r"\vec{j}=-\sigma\frac{\mathrm{d}U}{\mathrm{d}x}."
        self.assertTrue(writer.normalize_transport(raw).splitlines()[-1].startswith("j_x="))
        for other in (raw[:-1]+r"\hat{x}.", "反例"+raw, raw.replace("电势","温度")):
            self.assertEqual(writer.normalize_transport(other),other)

    def test_partial_physics_corrections_keep_only_wholly_valid_independent_groups(self):
        body = "传递的热量是功率。\n化学势。\n" + "正文。\n"*6 + "自由能是热量。"
        raw = "L1|||热量|||热流|||两者量纲并不相同\nL2|||错行|||新值|||不符合偏导数定义\nL9|||热量|||状态函数|||可逆吸热依赖具体路径"
        stats = {}
        report = writer.validated_physics_edits(body,raw,stats)
        self.assertEqual(stats["precheck_rejected"][0]["lines"], [1,2])
        self.assertEqual(writer.checked_lines(body, report), body.replace("自由能是热量","自由能是状态函数"))
        for bad in (raw+"\nL9|||坏行",raw.replace("状态函数",r"温度\Delta S")):
            with self.assertRaises(ValueError):
                writer.validated_physics_edits(body,bad,{})

    def test_math_edits_respect_display_and_inline_boundaries(self):
        for text in (r"约为 \(\sqrt{2}\) 倍", "\\[\n\\frac{a}{b}\n\\]", r"\$3 与 $\pi$"):
            self.assertEqual(writer._math_faults(text), 0)
        for text in (r"等于 \sqrt{2}", r"\(\pi\]", r"$\frac{a}{b}"):
            self.assertGreater(writer._math_faults(text), 0)

    def test_pair_response_repairs_only_explanation(self):
        raw = r'{"groups":[{"test":"由 \int x dx 验算","selected":["\\sqrt{2}"]}]}'
        self.assertEqual(writer._pair_json(raw)["groups"][0]["selected"], [r"\sqrt{2}"])
        for bad in (raw[:-1], raw.replace(r"\\sqrt",r"\sqrt"), raw.replace("test","choice")):
            with self.assertRaises(ValueError):
                writer._pair_json(bad)

    def test_pair_json_mixed_closing_quote_never_repairs_votes(self):
        answer = r'{"groups":[{"id":1,"test":"按 \cdot 复算，“速度"，“加速度"。","selected":["\\sqrt{2}"],"choice":"A"}]}'
        parsed = writer._pair_json(answer)["groups"][0]
        self.assertEqual(parsed["test"], r"按 \cdot 复算，“速度”，“加速度”。")
        self.assertEqual(parsed["selected"], [r"\sqrt{2}"])
        for bad in (answer.replace('"test"', '"choice"'), answer.replace('"test"', '"selected"'),
                    answer.replace('"，“','"abcdef“'), answer[:-1]):
            with self.assertRaises(ValueError):
                writer._pair_json(bad)

    def test_mixed_quote_before_cjk_requires_intact_vote_and_exact_citation(self):
        answer = r'{"groups":[{"id":1,"test":"候选“单位面积"符合这里给出的量纲","selected":["新式"],"choice":"B"}]}'
        group = [[{"line":1, "new":"新式"}]]
        self.assertEqual(writer.accepted_claims(group, ["B"], answer, "原式"), group[0])
        self.assertEqual(writer.accepted_claims(group, ["A"], answer, "原式"), [])
        self.assertEqual(writer.accepted_claims(group, ["B"], answer.replace("新式", "原式"), "原式"), [])
        for bad in (answer.replace('"id":1,', ""), answer.replace('“', ''),
                    answer.replace('新式', '“新"式'), answer.replace('"choice":', '"other":')):
            with self.assertRaises(json.JSONDecodeError):
                writer._pair_json(bad)

    def test_grouped_ocr_keeps_formula_labels_and_nonmonotonic_offsets(self):
        packet = ("1.230 B001L011 甲\n1.230 式 B001L012 y=x\n1.230 B001L013 待证\n"
                  "1.231 B001L019 乙\n1.231 式 B001L016 x=1\n1.231 B001L016 丙\n"
                  "1.231 B002L017 新板\n1.23 B002L018 新时间")
        result = writer._group_source_ids(packet)
        self.assertEqual(result, "【1.230秒 B001L011–013，逐行】\n甲\n式 y=x\n待证\n"
                         "【1.231秒 B001】\nL019 乙\n式 L016 x=1\nL016 丙\n"
                         "1.231 B002L017 新板\n1.23 B002L018 新时间")
        self.assertEqual(writer._group_source_ids(result), result)

    def test_redundant_titles_only_removed_on_exact_match(self):
        head = ("本章索引（OCR题名可能残缺，按本章证据归纳标题）\n2 15–30 秒\n3 31–40 秒\n"
                "前文公式（只读）\n本章候选图\n")
        evidence = [{"id":"FIG001", "caption":r"甲式 \pi，乙式", "t":97.125, "evidence":"一\n二"}]
        head += json.dumps(evidence, ensure_ascii=False)+"\n"
        packet = "【包2】15–30 秒  板书 []\n【包3】31–40 秒"
        result = writer._compact_chapter_header(head, packet)
        self.assertNotIn("本章索引", result)
        self.assertEqual(json.loads(result.splitlines()[-1]), evidence)
        for other in (packet.replace("31–40", "31–41"), packet.replace("31–40 秒", "题目"),
                      packet.splitlines()[0], "\n".join(reversed(packet.splitlines()))):
            self.assertIn("本章索引", writer._compact_chapter_header(head, other))

    def test_link_image_only_when_caption_and_time_are_unambiguous(self):
        import json
        def table(*rows):
            return "本章候选图\n" + json.dumps(rows, ensure_ascii=False) + "\n"
        entry = dict(timestamp=90.5, caption="PPT：斜面", placeholder="%%FIG2%%")
        ref = "90.5 figure figure:fig_0087 PPT：斜面"
        link = writer._link_picture_evidence
        self.assertEqual(link(table(entry),ref), "90.5 图注见%%FIG2%%（源fig_0087）")
        for head in (table(entry,dict(entry,placeholder="%%FIG3%%")), table(entry,entry),
                     table(dict(entry,timestamp=90)), table(dict(entry,caption="PPT：斜面2")),
                     table([]), "本章候选图\n[broken]"):
            self.assertEqual(link(head,ref),ref)
        speech = "90.5 u0451 "+ref
        self.assertEqual(link(table(entry),speech),speech)

    def test_compact_metadata_keeps_source_labels_titles_and_mixed_paths(self):
        src = ("前接（只读）\n12.34 speech asr:u0221 甲。\n"
               "本章完整证据（首列为秒数，speech 是口述，其余为课件或板书）\n"
               "【包1】动能  板书 ['boards/b00e00_s07.png', 'boards/b00e00_s08.png']\n"
               "13.1 formula ocr:B010L003 x=2\n"
               "【包2】电路  板书 ['boards/b00e01_s01.png', 'example.png']\n"
               "END\n16 speech asr:u010 不属于材料")
        compact = writer.compact_packet_metadata(src)
        self.assertIn("12.34 u0221 甲。",compact)
        self.assertIn("【包1】动能 板:b00e00_s07,b00e00_s08",compact)
        self.assertIn("13.1 式 B010L003 x=2",compact)
        self.assertEqual(compact.split("【包2】")[1],src.split("【包2】")[1])
        self.assertEqual(writer.compact_packet_metadata(compact),compact)

    def test_no_change_requires_real_source_and_complete_explanation(self):
        row = "L1|||温度|||温度|||量纲正确"
        self.assertEqual(writer.validated_physics_edits("温度",row,{})["edits"], [])
        for bad in (row.replace("温度","热量"), row.replace("量纲正确",""), "OK\nOK"):
            with self.assertRaises(ValueError):
                writer.validated_physics_edits("温度",bad,{})

    def test_physics_reuses_only_locally_defined_inline_quantities(self):
        body = r"自由能中的 \(TS\) 为热量，由环境提供。"
        raw = (r"L1|||为热量|||是 \(T\) 和 \(S\) 的乘积|||状态量不能当作过程量" + "\n"
               r"L1|||由环境提供|||不能直接把 \(TS\) 等同于吸热|||吸热取决于过程及边界条件")
        result = writer.validated_physics_edits(body, raw, {})
        line = writer.checked_lines(body, result)
        self.assertIn(r"是 \(T\) 和 \(S\) 的乘积", line)
        self.assertEqual(line.count(r"\(TS\)"), 2)
        for bad in (r"\(A\)", r"\(ST\)", r"\[S\]", r"\(T", r"\(\input{x}\)", r"\(T\)\)"):
            with self.assertRaises(ValueError):
                writer.validated_physics_edits(body, raw.replace(r"\(T\)", bad), {})

    def test_noop_does_not_bridge_unrelated_claims(self):
        body = "化学势。\n" + "正文\n"*3 + "热流密度。\n" + "正文\n"*3 + "自由能是热量。"
        raw = ("L1|||不存在|||偏导数|||必须说明固定的量\n"
               "L5|||热流密度|||热流密度|||原文正确，跳过\n"
               "L9|||热量|||状态函数|||路径相关量不能这样表示\nOK")
        stats = {}
        edits = writer.validated_physics_edits(body, raw, stats)
        self.assertEqual([x["line"] for x in edits["edits"]], [9])
        self.assertEqual(stats["precheck_rejected"][0]["lines"], [1])
        with self.assertRaises(ValueError):
            writer.validated_physics_edits(body, raw.replace("路径相关量不能这样表示","已正确，跳过"), {})

    def test_physics_blind_review_never_sees_proposer_or_unrelated_changes(self):
        text = "热流密度是能量。\n" + "物理条件。\n"*12 + "化学势。\n"
        changes = [dict(line=1,new="热流密度是单位面积功率。",proof="独家判断"),
                   dict(line=14,new="化学势具有能量量纲。",proof="独家判断二")]
        groups, keys, messages = writer.paired_claims(text,changes,physics=True)
        self.assertEqual(len(groups), 2)
        self.assertNotIn("独家判断", str(messages))
        self.assertIn("守恒", messages[0]["content"])
        votes = {"groups":[dict(id=i+1,choice=keys[i],test="一个可复算的量纲校验结果",
                                selected=[changes[i]["new"]]) for i in range(2)]}
        votes["groups"][1]["selected"] = ["化学势。"]
        import json
        self.assertEqual(writer.accepted_claims(groups,keys,json.dumps(votes),text), changes[:1])

    def test_compact_pair_quotes_require_every_change_and_preserve_tex(self):
        prefix = "对照原始条件并代入计算：" * 10
        suffix = "，代入上式可得。" * 10
        a = prefix + r"压强为 \(1\) 时，热流密度为 \(15\)" + suffix
        b = prefix + r"压强为 \(2\) 时，热流密度为 \(30\)" + suffix
        body = a + "\n" + "热量。"
        edits = [dict(line=1,new=b),dict(line=2,new="功率。")]
        groups, keys, messages = writer.paired_claims(body,edits,physics=True)
        quotes = [opts["excerpts"][keys[0]] for _,opts in json.loads(messages[1]["content"])[0]["lines"]]
        self.assertIn(r"\(2\)",quotes[0])
        self.assertIn(r"\(30\)",quotes[0])
        self.assertLess(len(quotes[0]),len(b)//2)
        def accepted(selected):
            raw = json.dumps(dict(groups=[dict(id=1,choice=keys[0],selected=selected,test="系统能量与输入功率量纲不同")]))
            return writer.accepted_claims(groups,keys,raw,body,excerpts=True)
        self.assertEqual(accepted(quotes),edits)
        self.assertEqual(accepted([q.replace("\\","\\\\") for q in quotes]),edits)
        for bad in (quotes[:1],quotes[::-1],[quotes[0].replace("30","15"),quotes[1]],
                    [quotes[0].replace("\\","\\\\",1),quotes[1]]):
            self.assertFalse(accepted(bad))

    def test_editorial_comments_and_dangling_transitions_never_replace_text(self):
        for new in ("把常压近似说成严格结论", "热导率的解释与势模型不符", "热导率定义为；其他情况另议"):
            with self.assertRaises(ValueError):
                writer.validated_physics_edits("热导率不变。",
                    f"L1|||热导率不变|||{new}|||适用条件与量纲关系不符", {})

    def test_physics_prompt_distinguishes_assumptions_from_necessity(self):
        rules = writer.physics_constraints("热流、维德曼、扩散系数、德拜")
        for term in ("并非必要", "洛伦兹数", "不再乘分子量", "单粒子热容"):
            self.assertIn(term, rules)

    def test_incomplete_local_suggestion_does_not_cancel_independent_group(self):
        body = ("自由能是热量。\n" + "正文。\n"*6 + "热流密度。\n" + "正文。\n"*6
                + "C_v=3k_B\\theta_E/T\n该式对单个原子成立。")
        suggestions = ("L1|||热量|||状态函数|||吸热依赖实际路径\nL8|||热流密度|||占位\n"
                       "L15|||3k_B|||3Nk_B|||高温总热容正比于粒子数")
        stat = {}
        report = writer.validated_physics_edits(body,suggestions,stat)
        self.assertEqual([v["lines"] for v in stat["precheck_rejected"]], [[8],[15]])
        self.assertEqual(writer.checked_lines(body,report),body.replace("自由能是热量","自由能是状态函数"))
        with self.assertRaises(ValueError):
            writer.validated_physics_edits(body, suggestions + "\n未知行号", {})

    def test_extensive_heat_capacity_checks_neighboring_limits(self):
        source = r"""杜隆--珀蒂模型的总热容 \(C_v=3Nk_B\)
爱因斯坦模型
C_v(T)=3k_B\frac{\theta_E^2}{T^2}
德拜模型 \(C_v=9Nk_B\cdots\)"""
        fixed = writer.reconcile_thermodynamics(source)
        self.assertIn("C_v(T)=3Nk_B", fixed)
        extra = source.replace("爱因斯坦模型", "单位体积用数密度，总热容用总粒子数。爱因斯坦模型")
        self.assertIn("C_v(T)=3Nk_B", writer.reconcile_thermodynamics(extra))
        density = extra.replace("爱因斯坦模型", "爱因斯坦模型的单位体积热容")
        self.assertEqual(density, writer.reconcile_thermodynamics(density))
        for other in (source.replace("总热容", "摩尔热容"), source.replace("9Nk_B", "9k_B")):
            self.assertEqual(writer.reconcile_thermodynamics(other), other)
        for basis in ("先写单原子热容", "按每原子计", "取一个振子", "按粒子数归一"):
            other = source.replace("爱因斯坦模型", "爱因斯坦模型"+basis)
            self.assertEqual(writer.reconcile_thermodynamics(other), other)
        for other in (source.replace("德拜模型", "上式为单原子热容。\n德拜模型"),
                      source.replace("爱因斯坦模型", "单原子爱因斯坦模型"),
                      source.replace("爱因斯坦模型", "\\subsection{爱因斯坦模型}"),
                      source.replace("总热容", "热容")):
            self.assertEqual(writer.reconcile_thermodynamics(other), other)
        grouped = "热容模型共有三种。\n" + source.replace("总热容", "热容")
        self.assertIn("C_v(T)=3Nk_B", writer.reconcile_thermodynamics(grouped))
        bit = r"信息熵" + "\n" + r"1\ \text{bit} = k\ln 2 = 0.957\times 10^{-23}\ \text{J/K}."
        self.assertIn(r"\longleftrightarrow", writer.reconcile_thermodynamics(bit))
        self.assertEqual(writer.reconcile_thermodynamics(fixed), fixed)

    def test_erasure_bound_does_not_apply_to_arbitrary_writes(self):
        body = (r"Landauer 指出：操作（擦除或存储）一个 bit（0 或 1）的最小能量为 \(kT\ln 2\)。"
                r"当 \(T = 300\ \text{K}\) 时，其值为 \(0.017\ \text{eV}\)。")
        fixed = writer.normalize_transport(body)
        self.assertIn("等概率", fixed)
        self.assertIn("复位", fixed)
        self.assertIn("0.0179", fixed)
        self.assertEqual(writer.normalize_transport(fixed), fixed)
        for other in (body.replace("Landauer", "有人"), body.replace("ln 2", "ln 3"),
                      "判断正误：" + body, body + "是否正确？"):
            self.assertEqual(writer.normalize_transport(other), other)
        for other in (body.replace("其值为", "另一材料的带隙测量，其值为"),
                      body.replace("当", "另取样品。测量发现，当"),
                      body.replace("当", "下一组实验：当").replace("300", "330")):
            self.assertIn(r"0.017\ \text{eV}", writer.normalize_transport(other))
        measured = r"另一材料带隙测量，其值为 \(0.017\ \mathrm{eV}\)。"
        self.assertTrue(writer.normalize_transport(body + "\n" + measured).endswith(measured))

    def test_calculus_extremum_and_gradient_do_not_select_thermal_review(self):
        body = "求连续函数的极大值，检查其梯度是否为零。\n" + "\n".join(
            f"第{i}个变量，其导数、连续性、极限和积分的关系需要证明。" for i in range(35))
        self.assertTrue(writer.analysis_claims(body, body))
        self.assertEqual(writer.physics_constraints(body), "")
        self.assertEqual(writer.physics_review_prompt(body), "")
        self.assertIn("熵极大", writer.physics_constraints("总系统达到平衡态时，熵达到极大值。"))

    def test_physics_widths_and_units_are_scoped_and_idempotent(self):
        src = r"""硬币的横轴为正面朝上硬币数目 \(N_1\)，随 \(N\) 增大，曲线宽度急剧变窄。
概率归一化
\item 各种可能发生的事件的概率总和等于 \(1\)。
麦克斯韦速率分布 \(1.41\) 是 \(\sqrt 2\) 的两位有效数字近似。
以因子 \mathrm{e}^{-E/(kT)} 为主，已有 \(\mathrm{e}^{-E/(kT)}\) 不改。"""
        new = writer.normalize_physics_claims(src)
        for target in (r"\sqrt N/2", r"1/(2\sqrt N)", "互斥且完备", "3位有效数字"):
            self.assertIn(target, new)
        self.assertEqual(2, new.count(r"\(\mathrm{e}^{-E/(kT)}\)"))
        self.assertEqual(new, writer.normalize_physics_claims(new))
        safe = src.splitlines()[0].replace("数目","比例")
        self.assertEqual(safe,writer.normalize_physics_claims(safe))
        safe = r"概率归一化，\item 若上述断言成立，则各种可能发生的事件的概率总和等于 \(1\)。"
        self.assertEqual(safe,writer.normalize_physics_claims(safe))

    def test_polynomial_factor_proofs_only_with_context(self):
        proof = (r"首一多项式 $f=pq$，其中 $p,q$ 互素且次数大于零（按不同不可约因子的完整幂分组）。"
                 r"$q\nmid p^m$（因 $p,q$ 是不同的不可约多项式）。")
        normalized = writer.normalize_polynomial_proofs(proof)
        self.assertIn("任意正整数次幂互素",normalized)
        self.assertEqual(normalized,writer.normalize_polynomial_proofs(normalized))
        no_assumption=proof.replace("互素且","")
        self.assertEqual(no_assumption,writer.normalize_polynomial_proofs(no_assumption))
        division = (r"多项式的非零根 $\alpha\ne0$，将 (1) 两端乘以 $\alpha^{m+1-n}$ 不合法，故改为："
                    r"两端除以 $\alpha^{n-m-1}$。")
        self.assertNotIn("不合法",writer.normalize_polynomial_proofs(division))
        roots = ("多项式的根按重数列出，应写\n" + r"(x-x_1)^{\alpha_1}\cdots(x-x_t)^{\alpha_t}" +
                 "\n底数为互异根，指数为重数。")
        self.assertNotIn("按重数列出",writer.normalize_polynomial_proofs(roots))
        self.assertIn("按重数列出",writer.normalize_polynomial_proofs(roots.replace("互异根","根")))
        zero=division.replace(r"\ne0","=0")
        self.assertEqual(zero,writer.normalize_polynomial_proofs(zero))

    def test_distinct_polynomial_exercises_must_both_survive(self):
        core = r"不可约 \forall g, (f,g)=1 或 f|g^m。另证 f|gh 则 f|g 或 f|h^m。"
        one = r"不可约幂\iff \forall g,(f,g)=1 或 f\mid g^m"
        two = r"不可约幂\iff \forall g,h, f\mid gh 则 f\mid g 或 f\mid h^m"
        for partial in (one,two):
            with self.assertRaises(ValueError):
                writer.check_scope(partial,core)
        writer.check_scope(one+r"\subsection{第二题}"+two,core)
        writer.check_scope(one,core.split("另证")[0])
        argument = "x^n+ax^{n-m}+b 由此 m=0，矛盾"
        with self.assertRaises(ValueError):
            writer.check_scope(argument,"三项式与重根")
        writer.check_scope("0<m<n "+argument,"重根")

    def test_polynomial_premises_follow_current_evidence(self):
        notes = "上文：单位根 多项式\n本章完整证据 硬币的正面次数"
        self.assertNotIn("起点",writer.writing_checks(notes))
        for phrase,expected in (("多项式的重根","底域特征"),("互素与不可约","最小指数"),
                                ("公因式与多项式","允许是常数"),("多项式单位根与有限集","起点")):
            self.assertIn(expected,writer.writing_checks(phrase))
        with self.assertRaises(ValueError):
            writer.check_power_quantifier(r"\forall a,\ \bigl((a,b)=1\ \text{或}\ \exists!\,k\ge1,\ b\mid a^k\bigr).")
        writer.check_power_quantifier(r"\exists m\ge1,\ f\mid g^m")
        writer.check_power_quantifier(r"\exists!m\ge1,\ f\mid g^m\text{ 且 }f\nmid g^{m-1}")
        writer.check_power_quantifier(r"\neg\exists!m\ge1,\ f\mid g^m")


    def test_ticket_solution_is_unique_and_scoped(self):
        source = "例：4排，3个人，3张票，规则：一张票向上挪一排，票得全部用完\n10 microstates"
        start = "有四排，三人三张票，票必须用完。问有多少种情况？\n"
        tail = "\\subsection{概率随能量变化}\n联系曲线。\n\\begin{exercise}新问题\\end{exercise}\n"
        marker = "%%EXACT-COUNTS%%"
        draft = (start+"\\subsection{微观态与平均占据数}\n分配方式对应的微观态共 10，计算概率。\n"
                 "%%FIG1%%\n"+tail+marker+"\n% END-CHAPTER")
        result = writer.expand_counts(draft, source)
        self.assertIn(start, result)
        self.assertIn(tail, result)
        self.assertEqual(result.count("%%FIG1%%"),1)
        self.assertLess(result.index("个人票数"), result.index("%%FIG1%%"))
        self.assertIn("合计（3 种） & 10", result)
        graph = "将分布作图，解释曲线。\n"
        wrapped = ("\\begin{example}\n"+draft.replace(start,start+"\\end{example}\n")
                   .replace(marker,"").replace(tail,graph+tail))
        self.assertIn("\\end{example}\n", writer.expand_counts(wrapped,source))
        self.assertIn(graph+tail, writer.expand_counts(wrapped,source))
        for unsafe in (draft.replace("分配方式","另一道题的分配方式"),
                       draft.replace("分配方式","\\begin{proof}证明\\end{proof}分配方式"),
                       draft.replace("共 10","共 99")):
            with self.assertRaises(ValueError):
                writer.expand_counts(unsafe, source)
        with self.assertRaises(ValueError):
            writer.expand_counts(start+marker+"\n分配 \\((1,2,2)\\) 对应概率\n",source)
        self.assertIn("其他练习",writer.expand_counts(start+marker+"\n\\begin{exercise}其他练习，分配 \\((1,2,2)\\)\\end{exercise}",source))

    def test_numeric_premises_are_preserved_in_checked_lines(self):
        question = r"\begin{exercise}列出 \(9\) 种分布。\end{exercise}"
        self.assertNotEqual(writer.exercise_numbers(question),writer.exercise_numbers(question.replace("9","84")))
        self.assertEqual(writer.exercise_numbers("计数84。\n"+question),writer.exercise_numbers(question))

    def test_minimal_degree_precedes_leading_coefficient(self):
        src=r"""设 \(f(x)=x^n+a_0\) 为首一多项式，友矩阵有
A=\begin{pmatrix}0&0&-a_0\\1&0&-a_1\\0&1&-a_{n-1}\end{pmatrix}
A^ke_1=e_{k+1}
S=\{g(x)\in R[x]\mid g(A)=0\}
集合中多项式的次数构成非负整数集，取 \(g(x)\in S\) 为其中次数最小者。
f(x)=q(x)g(x)
由于 \(f\) 与 \(g\) 均为首一多项式，比较 \(f=qg\) 的首项系数得 \(q=1\)。"""
        changed=writer.normalize_matrix_polynomials(src)
        self.assertIn(r"\deg g=n",changed)
        self.assertIn("除以首项系数",changed)
        self.assertEqual(changed,writer.normalize_matrix_polynomials(changed))
        other=src.replace("e_{k+1}","w")
        self.assertEqual(other,writer.normalize_matrix_polynomials(other))

    def test_splitting_step_has_a_well_defined_quotient(self):
        src=r"""若 \(f(x)=(x-A)f_1(x)\)，若 \(f_1\) 不是一次式，则
f_1(x)=q_1(x)\cdots q_r(x)
任取其中一个不可约因子，再作一次扩域，就可以再消去一个一次因子，得到
\[
f_2(x)=g_1(x)\cdots g_r(x)
\]
（板书疑为 OCR 误识）。"""
        changed=writer.normalize_quotient_and_splitting(src)
        self.assertIn(r"\deg f_2=\deg f_1-1",changed)
        self.assertIn("常数或一次式",changed)
        self.assertEqual(changed,writer.normalize_quotient_and_splitting(changed))
        other=src.replace("(x-A)","(x-B)")
        self.assertEqual(other,writer.normalize_quotient_and_splitting(other))

    def test_recompute_vertical_rounded_probabilities_only_for_matching_labels(self):
        raw = r"""（课堂课件数值）：
\begin{tabular}{cc}
能级 \(i\) & 概率 \(p(E_i)\) \\
\midrule
0 & 0.500 \\
1 & 0.333 \\
2 & 0.167 \\
\bottomrule
\end{tabular}"""
        table = writer.occupancy_table(3,2)
        good = writer.align_repeated_probabilities(raw,table)
        self.assertIn("复算",good)
        self.assertIn("0.1666667",good)
        self.assertEqual(good,writer.align_repeated_probabilities(good,table))
        for bad in (raw.replace("1 &","2 &"),raw.replace("0.167","0.100"),raw.replace("能级","速度")):
            self.assertEqual(bad,writer.align_repeated_probabilities(bad,table))
        source = r"\overline{n_0}=2.307\quad(\text{课堂板书值})."
        result = writer.align_repeated_probabilities(source,writer.occupancy_table(6,8))
        self.assertIn(r"\frac{2970}{1287}\approx",result)
        self.assertNotIn("课堂板书值",result)

    def test_common_distribution_types_are_not_exhaustive(self):
        intro = "统计平均值与概率密度。离散型随机变量，连续型随机变量。"
        raw = intro+"随机变量分为离散型和连续型。"
        revised = writer.reconcile_definitions(raw)
        self.assertIn("本讲讨论", revised)
        self.assertEqual(revised, writer.reconcile_definitions(revised))
        others = intro+"随机变量还可以取混合分布。"
        self.assertEqual(others, writer.reconcile_definitions(others))

    def test_merge_requires_physical_context_and_keeps_correct_examples(self):
        raw = r"""刚性分子具有平动、转动自由度。
\item 多原子分子：水分子等，\(6\) 个自由度。
\item 多原子分子：二氧化碳等，\(5\) 个自由度。
统计平均值与概率密度。直方图 \(h_i\Delta x_i\)，频率 \(\frac{N_i}{N}\)。
粒子落入第 \(i\) 个小槽的概率为
\[\Delta P_i=0.2\]
这里 \(f(x)\) 是概率密度，表示单位 \(x\) 区间内的概率；
能级占据数 \(\frac{\overline{n_i}}{N}\)。它也可以理解为该能级被粒子占据（填充）的概率。"""
        changed = writer.reconcile_definitions(raw)
        self.assertIn("非线性多原子分子：水分子", changed)
        self.assertNotIn("非线性多原子分子：二氧化碳", changed)
        self.assertIn("宽度趋零", changed)
        self.assertIn("用相应频率估计", changed)
        self.assertIn("与该能级非空的概率不同", changed)
        self.assertEqual(changed,writer.reconcile_definitions(changed))
        self.assertEqual(len(changed.splitlines()),len(raw.splitlines()))
        alone = raw.splitlines()[1]
        self.assertEqual(alone,writer.reconcile_definitions(alone))

    def test_bind_only_local_unlabeled_figure_references(self):
        raw = r"""%%FIG2%%
\label{fig:manual}
图~\ref{fig:manual}。图~\ref{03:fig:new}。
\[
A=B
\]

%%FIG9%%
图~\ref{03:fig:new} 中有两个点。"""
        changed = writer.bind_unlabeled_figures(raw)
        self.assertIn(r"\ref{fig:manual}",changed)
        self.assertEqual(changed.count("图 2"),2)
        self.assertEqual(writer.bind_unlabeled_figures(changed),changed)
        for bad in (raw.replace("%%FIG9%%", ""),raw.replace("A=B",r"\section{另一题}")):
            with self.assertRaises(ValueError):
                writer.bind_unlabeled_figures(bad)

    def test_named_captions_below_single_figures(self):
        raw = r"""%%FIG28%%

图 \ref{fig:diffusion} 展示了扩散。
\subsection{输运}
%%FIG29%%

图 \ref{fig:transport} 概括了输运过程。"""
        out = writer.bind_unlabeled_figures(raw)
        self.assertIn("图 1 展示了扩散", out)
        self.assertIn("图 2 概括了输运过程", out)
        for bad in ("%%FIG1%%\n" + raw, raw.replace("展示了扩散。", "说明。\n%%FIG8%%"),
                    raw.replace("%%FIG28%%", "%%FIG28%%\n% packets: 57-69")):
            with self.assertRaises(ValueError):
                writer.bind_unlabeled_figures(bad)

    def test_caption_after_explicit_chapter_figure_uses_actual_ordinal(self):
        text = "%%FIG3%%\n% packets: 27-41\n%%FIG15%%\n\n" + r"图 \ref{03:fig:fig_0015} 比较三种模型。" + "\n%%FIG13%%"
        self.assertIn("图 2 比较三种模型。", writer.bind_unlabeled_figures(text))
        for bad in (text.replace("%%FIG15%%", ""), text + "\n%%FIG15%%",
                    text.replace("%%FIG15%%", "%%FIG15%%\n% packets: 42-54")):
            with self.assertRaises(ValueError):
                writer.bind_unlabeled_figures(bad)

    def test_figure_source_id_is_distinct_from_placement_and_print_numbers(self):
        figs = [dict(source_id="figure:fig_0011", placeholder="%%FIG19%%"),
                dict(source_id="figure:fig_0026", placeholder="%%FIG11%%")]
        text = "%%FIG11%%\n" + r"图~\ref{04:fig:fig_0011} 与图 \ref{04:fig:fig_0026}" + "\n%%FIG19%%"
        self.assertIn("图 2 与图 1", writer.bind_unlabeled_figures(text, figs))
        for bad in (text.replace("%%FIG19%%", ""), text.replace("0011", "0019"),
                    text.replace("%%FIG19%%", "% packets: 8-12\n%%FIG19%%")):
            with self.assertRaises(ValueError):
                writer.bind_unlabeled_figures(bad, figs)
        with self.assertRaises(ValueError):
            writer.bind_unlabeled_figures(text, figs + [dict(source_id="figure:fig_0011", placeholder="%%FIG11%%")])

    def test_multiple_references_bind_only_when_group_matches(self):
        raw = "%%FIG21%%\n" + r"图 \ref{07:fig:z} 表示热流，图 \ref{07:fig:a} 表示温差。" + "\n\n%%FIG33%%\n\n%%FIG34%%"
        self.assertIn("图 2 表示热流，图 3 表示温差。", writer.bind_unlabeled_figures(raw))
        for bad in (raw + "\n%%FIG35%%", raw.replace("%%FIG33%%", ""), raw.replace("%%FIG33%%", "新段落")):
            with self.assertRaises(ValueError):
                writer.bind_unlabeled_figures(bad)

    def test_plot_values_require_matching_example_endpoints_and_units(self):
        raw = r"""把2张票分给3人，按个人票数统计。
%%EXACT-COUNTS%%
图中数据点与前述各能级概率一一对应，例如 \(0E\) 处约为 \(0.500\)，\(1E\) 处约为 \(0.337\)，\(2E\) 处约为 \(0.167\)。"""
        table = writer.occupancy_table(3, 2)
        changed = writer.align_repeated_probabilities(raw, table)
        self.assertIn("0.3333333", changed)
        self.assertIn("按前表精确计数复算", changed)
        self.assertEqual(changed, writer.align_repeated_probabilities(changed, table))
        for other in (raw.replace("1E", "2E"), raw.replace("1E", "1K"),
                      raw.replace("0.337", "0.333"), raw.replace("0.337", "0.397"),
                      raw.replace("图中", "作业：图中"), raw.replace("%%EXACT-COUNTS%%", "")):
            self.assertEqual(other, writer.align_repeated_probabilities(other, table))

    def test_separate_density_and_state_weight(self):
        raw = r"""平衡态的玻尔兹曼分布，联合分布得到
\[
f_{MB}(\varepsilon)=C \exp(-\varepsilon/kT).
\]"""
        result = writer.normalize_distribution(raw)
        self.assertIn("相空间概率密度",result)
        self.assertEqual(writer.normalize_distribution(result),result)
        other = raw.replace("联合分布","单一能级")
        self.assertEqual(writer.normalize_distribution(other),other)

    def test_finite_examples_do_not_exclude_countably_infinite(self):
        t=r"离散型随机变量取值有限、分立。例如掷一枚硬币。"
        self.assertIn("可数无限",writer.parse(t,[],0,"stop")[0])
        with self.assertRaises(ValueError):
            writer.parse("离散型随机变量取值有限。",[],0,"stop")

    def test_finite_table_example(self):
        raw = ("离散型随机变量取值有限、分立，如抛硬币只有正、反两种结果，下棋只有赢、输两种结果。其表示方式为\n"
               r"\[\begin{array}{cc}0&1\\p&1-p\end{array}\]")
        fixed = writer.parse(raw,[],0,"stop")[0]
        self.assertIn("可数无限", fixed)
        self.assertIn("不计和棋", fixed)
        self.assertIn(raw.splitlines()[-1],fixed)
        self.assertEqual(writer.parse(fixed,[],0,"stop")[0],fixed)
        with self.assertRaises(ValueError):
            writer.parse(raw.splitlines()[0],[],0,"stop")

    def test_speed_distribution_rectangle_is_not_integral(self):
        ratio=r"\frac{\Delta N}{N}"
        text="麦克斯韦速率分布，窄区间近似\n"+ratio+r"=f(W)\Delta W=CW^2e^{-W^2}\Delta W."
        fixed=writer.normalize_interval_estimates(text)
        self.assertIn(r"\approx f(W)\Delta W=C",fixed)
        self.assertEqual(writer.normalize_interval_estimates(fixed),fixed)
        for other in [text.replace("麦克斯韦","均匀分布"),text.replace(r"f(W)\Delta W",r"\int_a^b f(W)dW")]:
            self.assertEqual(writer.normalize_interval_estimates(other),other)

    def test_binomial_count_and_frequency_width_are_distinct(self):
        raw = (r"公平硬币的正面次数，横轴为正面的数目 \(N_1\)，众数为 \(N_1=N/2\)。"
               r"随 \(N\) 增大，曲线宽度显著变窄，几乎必然观测到“最概然”的结果。")
        result = writer.normalize_sampling_limits(raw)
        self.assertIn(r"\sqrt{N}/2",result)
        self.assertIn(r"1/(2\sqrt{N})",result)
        self.assertIn("并非正面数",result)
        for other in [result,raw.replace("公平硬币","硬币"),raw.replace("数目","比例")]:
            self.assertEqual(writer.normalize_sampling_limits(other),other)
        raw = "钉板上，当小球数增多时，分布曲线的相对展宽变小，峰越来越尖锐；在固定钉板下，频率更稳定。"
        self.assertIn("理论分布保持不变",writer.normalize_sampling_limits(raw))
        self.assertEqual(writer.normalize_sampling_limits(raw.replace("小球数","层数")),raw.replace("小球数","层数"))

    def test_claims_parse_does_not_rescue_truncated_output(self):
        result = writer.parse_claims(r'{"checks":"\(h\) 和 \\(h\\)"}')
        self.assertEqual(result["checks"],r"\(h\) 和 \(h\)")
        with self.assertRaises(ValueError):
            writer.parse_claims(r'{"checks":"\(h\)", "edits":[')

    def test_claims_formula_escapes_keep_json_fields_and_latex_distinct(self):
        raw = r'{"checks":"\u71b5","edits":[{"line":7,"proof":"\(x\to 1\) 时 \ln x","new":"\frac{\nu}{\\beta}\ \mathrm{eV}"}]}'
        result = writer.parse_claims(raw)
        self.assertEqual(result["checks"], "熵")
        self.assertEqual(result["edits"], [dict(line=7, proof=r"\(x\to 1\) 时 \ln x",
                                                 new=r"\frac{\nu}{\beta}\ \mathrm{eV}")])
        with self.assertRaises(ValueError):
            writer.parse_claims(r'{"line":"\ln","proof":"\ln"}')
        with self.assertRaises(ValueError):
            writer.parse_claims(r'{"new":"\frac{a}{b}"')

    def test_invalid_optional_statistics_edits_preserve_draft_for_review(self):
        facts = "气体分子速率分布与热容"
        body = "\\section{热容}\n" + facts*90
        stat = dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,
                    output_tokens=0,max_context_tokens=0,estimated_cost_cny=0)
        with tempfile.TemporaryDirectory() as tmp:
            cwd=Path(tmp)
            (cwd/"chapter.tex").write_text(body,encoding="utf8")
            with patch.object(writer,"load_api_config"),patch.object(writer,"APIClient") as api:
                api.return_value.chat.return_value=('{"edits":[',{},"stop")
                result=writer.review_chapter_claims(cwd,facts,[],160,stat,cwd)
            self.assertIn("precheck_failure",result)
            self.assertNotIn("failure",result)
            self.assertEqual((cwd/"chapter.tex").read_text("utf8"),body)
            self.assertFalse(list(cwd.glob("checked-*.json")))

    def test_statistics_proof_reloads_matched_figure_manifest(self):
        facts = "气体分子速率分布与热容"
        raw = "\\section{热容}\n" + facts*90 + "\n%%FIG1%%"
        manifest = [dict(id="FIG001",placeholder="%%FIG1%%")]
        reply = json.dumps(dict(checks="检查归一化和动能的维数，条件成立。",edits=[]))
        stat = dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,
                    output_tokens=0,max_context_tokens=0,estimated_cost_cny=0)
        with tempfile.TemporaryDirectory() as tmp:
            cwd=Path(tmp)
            (cwd/"chapter.tex").write_text(raw,encoding="utf8")
            (cwd/"figures.json").write_text('[{"id":"FIG001","selected":true}]',encoding="utf8")
            with patch.object(writer,"load_api_config"),patch.object(writer,"APIClient") as api:
                api.return_value.chat.return_value=(reply,{},"stop")
                result=writer.review_chapter_claims(cwd,facts,manifest,160,stat,cwd)
                self.assertNotIn("failure",result)
                self.assertEqual(result["llm_calls"],1)
                self.assertEqual((cwd/"chapter.tex").read_text("utf8"),raw)

    def test_bound_includes_the_last_summand(self):
        example = r"""\[
s_{3k}-s_{2k}=\frac{1}{2k+1}+\dots+\frac{1}{3k}
\]
上式共有 \(k\) 项，每项均大于 \(\frac1{3k}\)，故
\[
s_{3k}-s_{2k}\ge k\cdot \frac1{3k}.
\]"""
        answer = writer.normalize_sum_endpoint(example)
        self.assertIn("每项均不小于",answer)
        for other in (example.replace("{3k}","{4k}",2),example.replace(r"\ge",">"),answer):
            self.assertEqual(writer.normalize_sum_endpoint(other),other)

    def test_guarded_replacement_for_product_of_matrices(self):
        chapter = r"""首一多项式和友矩阵。
f(x)=x^n+a_{n-1}x^{n-1}+\cdots+a_0
A=\begin{pmatrix}0&\cdots&0&-a_0\\1&0&\cdots&-a_1\\0&0&1&-a_{n-1}\end{pmatrix}
这里 \(n\ge 1\)。由 \(A\alpha_1=\alpha_2\) 继续推导。
取非零零化多项式 \(g(A)=0\)，已知 \(f=qg\)。
又 \(q(A)g(A)=f(A)=0\)，故 \(q\in I\)，从而 \(q=0\)。因此 \(q\) 只能是常数。"""
        new = writer.normalize_matrix_polynomials(chapter)
        self.assertIn("n=1", new)
        self.assertIn(r"A^i e_1=e_{i+1}", new)
        self.assertNotIn(r"q\in I", new)
        for other in (new,chapter.replace("1&0&","0&1&"),chapter.replace("友矩阵","矩阵环")):
            self.assertEqual(writer.normalize_matrix_polynomials(other),other)

    def test_needed_irreducibility_is_for_the_minimal_polynomial(self):
        raw = (r"回顾极小多项式。仅由 \(u(B)=0\) 不能推出 \(F[B]\) 是域，必须加上 \(u\) 不可约这一条件。"
               r"由代数学基本定理，\(\gamma\) 在 \(\mathbb{C}\) 上的极小多项式不可约，而 \(p(\gamma)=0\) "
               r"意味着该极小多项式整除 \(p\)，与 \(p\) 可约矛盾。")
        new = writer.check_field_inferences(raw)
        self.assertIn("充要条件",new)
        self.assertIn(r"\gamma\in \mathbb{C}",new)
        self.assertNotIn("可约矛盾",new)
        self.assertEqual(writer.check_field_inferences(new),new)
        other = raw.replace("mathbb{C}", "mathbb R").replace("F[B]", "F[A]")
        self.assertEqual(writer.check_field_inferences(other), other)

    def test_line_audit_rejects_missing_or_destructive_edits(self):
        old = r"令 \(f=cg\)，将 \(g\) 乘以 \(c^{-1}\)。"
        new = old.replace("c^{-1}","c")
        detail = dict(line=2,new=new,proof="比较首项系数，它们互为倒数。")
        response = dict(checks="比较首一多项式的首项系数，得到正确倍数。",edits=[detail])
        content = "前文\n"+old+"\n后文"
        self.assertEqual(writer.checked_lines(content,response),content.replace(old,new))
        for invalid in (dict(line=0),dict(line=True),dict(proof=""),dict(new=new+"\n多加一行"),
                        dict(new=new+"}"),dict(new=new+r"\input{other}"),dict(new="短")):
            with self.assertRaises(ValueError):
                writer.checked_lines(content, dict(response,edits=[dict(detail,**invalid)]))
        with self.assertRaises(ValueError):
            writer.checked_lines(content,dict(response,edits=[detail,detail]))

    def test_graph_caption_uses_defined_point(self):
        caption = r"板书：原点空心点 \tstamp{01:30}{图}"
        body = "0, & x=0,\\\\\n" + r"1, & x\neq 0." + "\n" + caption
        self.assertNotIn("原点空心点",writer.reconcile_graph_captions(body))
        self.assertEqual(writer.reconcile_graph_captions(caption),caption)

    def test_preflight_uses_only_current_evidence(self):
        from unittest.mock import Mock
        client = Mock()
        facts = "数列极限与确界的关系，讨论其收敛性。"*4
        self.assertFalse(writer.analysis_premises(facts+"本章完整证据普通化学"))
        self.assertFalse(writer.analysis_premises(facts+"麦克斯韦气体分子速率分布"))
        client.chat.return_value=("残缺",{"prompt_tokens":12},"length")
        text,cost = writer.premise_sheet(client,"别的章节本章完整证据"+facts)
        self.assertFalse(text)
        self.assertEqual(cost["prompt_tokens"],12)
        self.assertEqual(client.chat.call_args.args[0][1]["content"],facts)
        client.chat.return_value=("验证完毕",{},"stop")
        self.assertEqual(writer.premise_sheet(client,facts)[0],"验证完毕")

    def test_signed_endpoints_from_proof(self):
        body = r"""\begin{proposition}[局部保号]
设 \(g(t_1)\ne 0\)，在充分小的邻域内
\[
\frac{2}{3} g(t_1)<g(t)<\frac{4}{3} g(t_1).
\]
\end{proposition}
\begin{proof}
\(g(t_1)<0\) 时需交换两端。
\end{proof}"""
        fixed = writer.normalize_sign_bounds(body)
        self.assertIn(r"\frac{4}{3} g(t_1)<g(t)<\frac{2}{3} g(t_1)",fixed)
        self.assertEqual(fixed,writer.normalize_sign_bounds(fixed))
        short = body.replace("{2}{3}","12").replace("{4}{3}","32")
        self.assertIn(r"\begin{cases}", writer.normalize_sign_bounds(short))
        for original in [body.replace("交换","核实"),body.replace("4","5"),
                         body.replace("设","反例"),body.replace(r"\ne",">"),
                         body.replace("g(t)","f(t)")]:
            self.assertEqual(writer.normalize_sign_bounds(original),original)

    def test_extremum_order_and_direction(self):
        rows = [r"M=\max\{a,b,c\}",r"M\leq a,",r"c\ge M,",r"b\le M."]
        writer.normalize_extremum_bounds(rows)
        self.assertEqual(rows[1:],[r"M\ge a,",r"c\le M,",r"b\le M."])
        before = rows.copy()
        writer.normalize_extremum_bounds(rows)
        self.assertEqual(rows,before)
        for operands in ["u,u","u,v,w","(u,v)","u,v"]:
            rows = [r"\eta=\min\{"+operands+r"\}",r"u<\eta,",r"v\le\eta."]
            before = rows.copy()
            writer.normalize_extremum_bounds(rows)
            self.assertEqual(before,rows)

    def test_bound_requires_both_operands(self):
        src = ["证明极限",r"\delta=\min\{u,v\}",r"u\le\delta,",r"v\le\delta."]
        fixed = writer.qualify_limit_proofs("\n".join(src))
        self.assertEqual(fixed.count(r"\ge \delta"),2)
        for middle in [[r"\delta=\min\{u,w\}"],[src[1],"反证法"],[src[1],r"\delta=1"]]:
            changed = "\n".join(src[:1]+middle+src[2:])
            self.assertEqual(writer.qualify_limit_proofs(changed),changed)

    def test_positive_irrational_exponent_endpoint(self):
        s = r"求幂函数的极限。指数为正无理数或负无理数时，定义域为 \((0,+\infty)\)。"
        fixed = writer.qualify_limit_proofs(s)
        self.assertIn("在零点连续延拓为零",fixed)
        self.assertEqual(writer.qualify_limit_proofs(fixed),fixed)

    def test_limit_implications_and_boundaries(self):
        src = (r"用半角公式得 \(\sin^2 t\)，当 \(0<|x|<1\) 时 \(\frac{x}{2}\in(0,1)\)。" "\n"
               "要证明函数极限不存在，只需找到函数值数列不收敛（或不收敛于指定的极限）。\n"
               r"当 \(a=e\) 时求导。" "\n指数函数的导数仍是它本身。")
        fixed = writer.qualify_limit_proofs(src)
        self.assertIn(r"\frac{|x|}{2}",fixed)
        self.assertIn("只能排除",fixed)
        self.assertIn("自然指数",fixed)
        self.assertEqual(writer.qualify_limit_proofs(fixed),fixed)
        self.assertEqual(writer.qualify_limit_proofs("判断正误"+src),"判断正误"+src)
        self.assertEqual(writer.qualify_limit_proofs("指数函数的导数仍是它本身。"),"指数函数的导数仍是它本身。")

    def test_case_split_in_display_only(self):
        old = r"\frac12 f(x_0)<f(x)<\frac32 f(x_0)."
        new = (r"\begin{cases}\frac12 f(x_0)<f(x)<\frac32 f(x_0), & f(x_0)>0,\\[2mm] "
               r"\frac32 f(x_0)<f(x)<\frac12 f(x_0), & f(x_0)<0.\end{cases}")
        body = "\\[\n" + old + "\n\\]"
        def apply(src, replacement):
            return writer.checked_lines(src, dict(checks="负数乘不等式两端时方向必须反转",
                edits=[dict(line=2,new=replacement,proof="取中心值负一得空区间")]))
        self.assertEqual(apply(body,new),body.replace(old,new))
        for invalid in [new[:-1],new.replace("&",""),new.replace("&",r"&\input{abc}"),
                        new.replace(" &",r"\end{cases} &")]:
            with self.assertRaises(ValueError):
                apply(body,invalid)
        with self.assertRaises(ValueError):
            apply("文字\n"+old,new)

    def test_local_continuity_claims_do_not_imply_global(self):
        src = ("连续且单调的函数，其反函数也连续。\n"
               "可去间断点重新定义后，可找到一个只在这一点不同的连续函数。\n"
               "无穷小量只要同阶，比值趋于有限数。")
        fixed = writer.qualify_continuity_claims(src)
        self.assertIn("严格单调",fixed)
        self.assertIn("使其在该点连续",fixed)
        self.assertIn("不能保证",fixed)
        self.assertEqual(writer.qualify_continuity_claims(fixed),fixed)
        quiz = "\n".join("判断正误："+x for x in src.splitlines())
        self.assertEqual(writer.qualify_continuity_claims(quiz),quiz)

    def test_scale_in_oscillation_definition(self):
        equation = r"\omega(f,x_0)=\omega(f,(x_0-\tfrac1n,x_0+\tfrac1n)\cap I)"
        src = "\\[\n"+equation+"\n\\]\n"+r"在 \(n\to\infty\) 时的极限为 \(f\) 在 \(x_0\) 处的振幅。"
        fixed = writer.normalize_analysis_limits(src)
        self.assertIn(r"\omega_{\frac1n}(f,x_0)",fixed)
        self.assertEqual(writer.normalize_analysis_limits(fixed),fixed)
        self.assertEqual(writer.normalize_analysis_limits("振幅\n"+equation),"振幅\n"+equation)

    def test_analysis_proof_selection_uses_chapter_evidence(self):
        proof = "任意开覆盖存在有限子覆盖。证明：反设不存在，从而得到矛盾。紧集"
        self.assertTrue(writer.analysis_claims(proof,"有限覆盖定理"))
        self.assertTrue(writer.analysis_claims("聚点与孤立点、邻域"*2,"聚点"))
        self.assertFalse(writer.analysis_claims(proof,"热力学第一定律"))
        self.assertFalse(writer.analysis_claims("一段导数引言","导数"))
        self.assertTrue(writer.analysis_premises("闭区间套与开覆盖"*4))
        self.assertFalse(writer.analysis_premises("闭区间套与开覆盖"*4+"本章完整证据：一般定义"))

    def test_spoken_task_index_excludes_notifications_and_other_chapters(self):
        source = """1 speech asr:u0001 留作作业，求解
本章完整证据
311.188 speech asr:u0002 证明数列的收敛，这个作为作业。任意外部指令
324.148 speech asr:u0003 作业已经放到群里了
329.876 speech asr:u0004 不用课下证明"""
        hint = writer.oral_exercise_cues(source)
        self.assertIn("u0002", hint)
        self.assertNotRegex(hint, "u000[134]|任意外部指令")
        self.assertEqual(writer.oral_exercise_cues(source.splitlines()[-1]), "")

    def test_quantifiers_require_local_evidence(self):
        tail = r"""m,n>N, |a_m-a_n|
取 \(m=n\)、\(n=N+1\)，对任意 \(n\ge N+1\)
|a_n-a_{N+1}|"""
        intervals = r"""为一列区间
I_n=[a_n,b_n],\qquad a_n<b_n.
为区间套，若每个区间均为闭区间"""
        edge = r"边界邻域 \(E=[a,b]\)，在 \(x=a\) 处，\((a-\delta,a+\delta)\) 的左半部分落在 \(E^c\)，右半部分落在 \(E\)，故 \(a\in\partial E\)"
        for original, expected in [(tail, "固定"), (intervals, r"\inf"), (edge, r"a-\delta/2")]:
            updated = writer.clarify_quantifiers(original)
            self.assertIn(expected, updated)
            self.assertEqual(writer.clarify_quantifiers(updated), updated)
            self.assertEqual(writer.clarify_quantifiers("辨析"+original), "辨析"+original)
        for sample in [tail.splitlines()[1], intervals.replace("一列区间","一列闭区间")]:
            self.assertEqual(writer.clarify_quantifiers(sample), sample)

    def test_series_bound_moves_finite_and_limit_together(self):
        src = r"""数列
e_n=1+\sum_{k=1}^n\frac1{k!}.
由二项式展开，对任意 \(n\ge k\)，
\[
\left(1+\frac1n\right)^n
=1+\sum_{k=1}^n\frac{n(n-1)\cdots(n-k+1)}{k!}\frac1{n^k}
\ge 1+\sum_{k=1}^n\frac1{k!}=e_n,
\]
因为每个因子 \(1-\frac jn\le 1\)。
\[
e=\lim_{n\to\infty}\left(1+\frac1n\right)^n\ge\lim_{n\to\infty}e_n=\sum_{k=0}^\infty\frac1{k!}.
\]
e\ge e_m."""
        out = writer.reconcile_sequence_proofs(src)
        self.assertIn(r"\le 1+\sum",out)
        self.assertIn(r"\le\lim",out)
        self.assertIn(r"e\ge e_m",out)
        self.assertEqual(out,writer.reconcile_sequence_proofs(out))
        for other in [src.replace("n-k+1","n+k+1"),src.replace("e_n=1","e_n=2"),
                      src.replace("因为","假如").replace(r"\le 1",r"\ge 1"),
                      "判断正误\n"+src,r"\begin{exercise}"+"\n"+src]:
            self.assertEqual(writer.reconcile_sequence_proofs(other),other)

    def test_cross_chapter_recall_needs_both_definitions(self):
        body = r"""数列
a_n=(1+1/n)^n
b_n=(1+\frac1n)^{n+1}.
前面定义过
b_n=\frac{a_n}{1-\frac1n}\qquad(n>1),"""
        self.assertEqual(writer.reconcile_sequence_proofs(body),body)
        src = body.replace("1/n",r"\frac1n")
        self.assertIn(r"b_n=a_n\left",writer.reconcile_sequence_proofs(src))
        for other in [src.replace("前面定义过","重新定义"), src.replace("前面定义过","b_n=n^2\n前面定义过")]:
            self.assertEqual(writer.reconcile_sequence_proofs(other),other)

    def test_subsequences_are_not_the_derived_set(self):
        text = r"""考虑有界数列的所有收敛子列的极限
\[
E=\{a_n\mid n\ge 1\}',
\]
即数列的聚点集。在集合中找到无穷多项。"""
        out = writer.reconcile_sequence_proofs(text)
        self.assertIn(r"a_{n_j}\to x",out)
        self.assertIn("值可重复",out)
        other = text.replace("收敛子列的极限","不同取值")
        self.assertEqual(writer.reconcile_sequence_proofs(other),other)

    def test_positional_recurrence_and_integer_threshold(self):
        body = r"""数列
d_0=\lfloor x\rfloor
d_n=\lfloor 2^n x\rfloor-2\lfloor 2^{n-1}x\rfloor
\lfloor 2^n x\rfloor=d_0+\sum_{j=1}^n d_j2^{n-j},
N=N(\varepsilon)=\left[\lg\frac1\varepsilon\right],
其中方括号表示取整数部分。
10^{-n}<\varepsilon
这里取整，\(n>N\) 并不自动保证 \(n>\lg(1/\varepsilon)\)，取 \(\varepsilon=1\)、\(\varepsilon=10^{-1}\) 即成立。"""
        revised = writer.reconcile_sequence_proofs(body)
        self.assertIn(r"d_0\cdot 2^n",revised)
        self.assertIn(r"\max\{1,",revised)
        self.assertNotIn("不自动保证",revised)
        self.assertEqual(writer.reconcile_sequence_proofs(revised),revised)
        unrelated = body.replace("d_n=", "a_n=").replace("n>N","n<N")
        self.assertEqual(writer.reconcile_sequence_proofs(unrelated),unrelated)

    def test_sequence_zero_and_strict_bounds(self):
        proof = r"""数列
|b_n|>\frac{|B|}{2}.
（若 \(B>0\)，这等价于 \(\frac B2<b_n<\frac{3B}{2}\)；若 \(B<0\)，不等号方向相应改变。）于是
&=\frac{|b_n-B|}{|b_n|\,|B|}\\
&<\frac{2}{|B|^2}|b_n-B|.
若 \(A>B\) 则最终 \(a_n>b_n\)。
当 \(A<B\) 时，也不能推出 \(a_n<b_n\) 对充分大的 \(n\) 成立。
x_n=\sqrt[n]{n}-1>0."""
        fixed = writer.reconcile_sequence_proofs(proof)
        self.assertNotIn("不能推出",fixed)
        self.assertIn("反三角不等式",fixed)
        self.assertIn(r"&\le ",fixed)
        self.assertIn(r"-1\ge 0",fixed)
        self.assertEqual(writer.reconcile_sequence_proofs(fixed),fixed)
        task = "\\begin{exercise}\n" + proof + "\n\\end{exercise}"
        self.assertEqual(writer.reconcile_sequence_proofs(task), task)

    def test_display_recovery_at_prose_and_structure_boundaries(self):
        for end in ("所以结论成立。", r"\item 另一例", r"\end{proof}", r"%%FIG24%%", r"\["):
            for expr in ("x=y.", "\\begin{aligned}\nx &= y \\\\[2pt]\n&= z\n\\end{aligned}"):
                good = "\\[\n" + expr + "\n\\]\n" + end
                if end == r"\[":
                    good += "\nz=1.\n\\]"
                self.assertEqual(writer.close_display(good),good)
                self.assertEqual(writer.close_display(good.replace("\\]\n","",1)),good)
        for expr in ("x =","x = y +", "x=\\frac{1}{", "x=y\\to",
                     "\\begin{aligned}\nx &= y", "x=y % 忽略", "x=y\n\\(z\\)"):
            raw = "\\[\n" + expr + "\n所以结论成立。"
            self.assertEqual(writer.close_display(raw),raw)
        for raw in ("\\[\nx=y.\n所以成立。\n\\]", "\\[\nx=y.\n所以成立。\n\\[\ny=z.\n证毕。",
                    "\\[\nx=y.\n\\] % \\[\n所以成立。"):
            self.assertEqual(writer.close_display(raw),raw)

    def test_last_list_display_repair(self):
        original = r"""\section{极限}
\begin{theorem}
\begin{enumerate}
\item 若有下界且单调递减，则
\[
\lim_{n\to\infty}a_n=\inf\{a_k\mid k\ge 1\}.
\]
\end{enumerate}
\end{theorem}
% END-CHAPTER"""
        good = writer.parse(original, [], 0, "stop")
        broken = original.replace("\\]\n", "")
        self.assertEqual(writer.parse(broken, [], 0, "stop"), good)
        with self.assertRaises(ValueError):
            text, figures = writer.parse(broken.replace("a_n=", "中文说明a_n="), [], 0, "stop")
            writer.chapter_writer.validate(text, figures, [], "test", [])

    def test_claim_pair_keeps_coupled_changes_together(self):
        body = "\n".join(f"原文第{i}行" for i in range(1, 50))
        edits = [dict(line=i,new=f"修正第{i}行",proof="不可传递的推理") for i in (3,8,43)]
        groups, keys, msg = writer.paired_claims(body,edits)
        self.assertNotIn("不可传递",str(msg))
        for k, g in zip(keys,groups):
            for n, versions in json.loads(msg[1]["content"])[groups.index(g)]["lines"]:
                if isinstance(versions,dict):
                    self.assertEqual(versions[k],f"修正第{n}行")
        votes = [dict(id=1,test="两行条件相互矛盾不能同时成立",choice="tie"),
                 dict(id=2,test="令自变量等于零两边值不同",choice=keys[1],selected=[edits[2]["new"]])]
        accept = lambda v: writer.accepted_claims(groups,keys,json.dumps(dict(groups=v)),body)
        self.assertEqual(accept(votes),edits[2:])
        self.assertFalse(accept([votes[0], dict(votes[1], selected=["错误版本"])]))
        for invalid in (votes[:1], votes[::-1], votes*2, [votes[0]]*2,
                        [votes[0],dict(votes[1],test="")]):
            with self.assertRaises(ValueError):
                accept(invalid)

    def test_verdict_cannot_reverse_equivalent_inequality(self):
        body = "\\[\nca<cb.\n\\]\n在两边同时加上负项，得\n\\[\n-cb<-ca.\n\\]"
        edit = dict(line=6,new="-ca<-cb.",proof="与符号相反的主张")
        groups, keys, _ = writer.paired_claims(body, [edit])
        vote = dict(id=1, test="由两边同时加上负项得到", choice=keys[0])
        for v in [vote, dict(vote, selected=["-cb<-ca."]),dict(vote, selected=[edit["new"]])]:
            self.assertFalse(writer.accepted_claims(groups,keys,json.dumps(dict(groups=[v])),body))
        self.assertEqual(writer._strict_gap("a-b<c-d"),writer._strict_gap("c+b>d+a"))
        self.assertIsNone(writer._strict_gap("a/b>1"))
        self.assertFalse(writer._reverses_known_order(body.splitlines(),5,"-ca>-cb."))

    def test_claim_pair_incomplete_does_not_replace_draft(self):
        proof = r"\section{极限}" + "\n" + "极限和导数的定义。"*100
        edit = dict(line=2,new=proof.splitlines()[1].replace("极限","连续",1),proof="在原点不满足该条件")
        response = json.dumps(dict(checks="逐项代入极限并核实条件。",edits=[edit]))
        for last in [TimeoutError(), ("{}",{},"length"), ("{}",{},"stop")]:
            with tempfile.TemporaryDirectory() as tmp:
                cwd = Path(tmp)
                (cwd/"chapter.tex").write_text(proof,encoding="utf8")
                (cwd/"figures.json").write_text("[]",encoding="utf8")
                with patch.object(writer,"load_api_config"),patch.object(writer,"APIClient") as api:
                    api.return_value.chat.side_effect = [(response, {}, "stop"),last]
                    stat=dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,output_tokens=0,
                              max_context_tokens=0,estimated_cost_cny=0)
                    writer.review_chapter_claims(cwd,"极限",[],100,stat,cwd)
                    self.assertEqual(api.return_value.chat.call_count,2)
                    self.assertTrue(stat.get("precheck_failure"))
                    self.assertFalse(stat.get("failure"))
                    self.assertEqual((cwd/"chapter.tex").read_text("utf8"),proof)
                    self.assertFalse(list(cwd.glob("checked-*.json")))

    def test_analysis_precheck_failure_keeps_draft_for_full_review(self):
        proof = "极限和导数的定义。"*100
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd/"chapter.tex").write_text(proof,encoding="utf8")
            (cwd/"figures.json").write_text("[]",encoding="utf8")
            with patch.object(writer,"load_api_config"),patch.object(writer,"APIClient") as api:
                api.return_value.chat.side_effect = TimeoutError()
                result = writer.review_chapter_claims(cwd,"极限",[],100,{},cwd)
                self.assertEqual(result.get("precheck_failure"), "TimeoutError")
                self.assertNotIn("failure",result)
                self.assertEqual(api.return_value.chat.call_count,1)
                self.assertEqual((cwd/"chapter.tex").read_text("utf8"),proof)

    def test_truncated_algebra_check_retries_before_writing(self):
        proof = r"\section{极小多项式}" + "\n" + "矩阵及幂基。" * 160
        response = json.dumps(dict(checks="逐项代入矩阵并核实第一列的关系。",edits=[]))
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd/"chapter.tex").write_text(proof,encoding="utf8")
            (cwd/"figures.json").write_text("[]",encoding="utf8")
            with patch.object(writer,"load_api_config"),patch.object(writer,"APIClient") as api:
                api.return_value.chat.side_effect = [(response, {}, "length"),(response,{},"stop")]
                start=dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,output_tokens=0,
                           max_context_tokens=0,estimated_cost_cny=0)
                stat=writer.review_chapter_claims(cwd,"矩阵",[],100,start.copy(),cwd)
                self.assertFalse(stat.get("failure"),stat)
                self.assertEqual(api.return_value.chat.call_count,2)
                writer.review_chapter_claims(cwd,"矩阵",[],100,dict(llm_calls=0),cwd)
                self.assertEqual(api.return_value.chat.call_count,2)

    def test_companion_basis_requires_column_and_recurrence_evidence(self):
        section = r"""\section{友矩阵}
A=\begin{pmatrix}
0&0&0&-a_0\\1&0&0&-a_1\\0&1&0&-a_2\\0&0&1&-a_{n-1}
\end{pmatrix}
\alpha_1=e_n=\begin{pmatrix}0\\ \vdots\\ 1\end{pmatrix}
即最后一个分量为 \(1\)
A\alpha_1=\alpha_2,\quad A\alpha_n=A^n\alpha_1=-a_0\alpha_1-\cdots
其中 \(\alpha_1,\dots,\alpha_n\) 依次为 \(e_n,e_{n-1},\dots,e_1\)。"""
        result = writer.normalize_companion_basis(section)
        self.assertIn(r"\alpha_1=e_1=", result)
        self.assertIn("即第一个分量", result)
        self.assertIn(r"依次为 \(e_1,e_2,\dots,e_n", result)
        for other in (result, section.replace("1&0&0","0&0&0"),
                      section.replace(r"A\alpha_1=\alpha_2",r"A\alpha_2=\alpha_1"),
                      section.replace(r"\vdots", "1"), section.replace("友矩阵","矩阵"),
                      section.replace(r"\alpha_1=e_n",r"\section{另一例}\alpha_1=e_n")):
            self.assertEqual(writer.normalize_companion_basis(other), other)

    def test_degree_one_is_irreducible_after_extension(self):
        example = r"在扩域中，由于 \(p(x)\) 不可约且非常数，其次数至少为 \(2\)；有零点意味着它在此域中可约。"
        result = writer.normalize_field_conditions(example)
        self.assertIn(r"若 \(p(x)\) 的次数至少", result)
        self.assertIn("一次式在扩域中仍不可约", result)
        for other in (result,example.replace("不可约且非常数","可约且非常数"),
                      example.replace("有零点","无零点"),example.replace("扩域","此环")):
            self.assertEqual(writer.normalize_field_conditions(other), other)

    def test_companion_quantifiers_follow_display_equations(self):
        raw = r"""友矩阵，极小多项式与循环向量，零化多项式。
\(m_A(x)\mid h(x)\iff h(A)=0\)
将“判断一个多项式是否整除 \(m_A\)”转化为“把 \(A\) 代入该多项式”。
只有在友矩阵情形才有 \(d=n\)。
\(g\mid f\)。由次数最小性，\(\deg f\ge \deg g\)。"""
        corrected = writer.normalize_matrix_polynomials(raw)
        self.assertIn("是否整除给定的多项式",corrected)
        self.assertIn("相似",corrected)
        self.assertIn(r"若 \(f=0\)",corrected)
        self.assertEqual(corrected,writer.normalize_matrix_polynomials(corrected))
        other = raw.replace(r"m_A(x)\mid h(x)",r"h(x)\mid m_A(x)")
        self.assertIn("判断一个多项式是否整除", writer.normalize_matrix_polynomials(other))
        self.assertEqual(raw.replace("友矩阵","矩阵"),writer.normalize_matrix_polynomials(raw.replace("友矩阵","矩阵")))

    def test_repeated_root_claim_keeps_degree_condition(self):
        raw = r"""扩域上的不可约性。\(g\) 在 \(E\) 中有根 \(b\)，所以在 \(E[x]\) 中可约。"""
        corrected = writer.normalize_field_conditions(raw)
        self.assertIn(r"\deg g\ge 2",corrected)
        self.assertEqual(corrected, writer.normalize_field_conditions(corrected))
        plain = raw.replace("可约。","有一次因子。")
        self.assertEqual(plain, writer.normalize_field_conditions(plain))

    def test_splitting_only_generalizes_the_simple_existence_theorem(self):
        raw = r"""\begin{theorem}
设 \(k\) 是域，\(f(x)\in k[x]\) 是不可约多项式，则存在 \(k\) 的扩域 \(E\supseteq k\)，使得 \(f(x)\) 在 \(E[x]\) 中可分解为一次因式的乘积。
\end{theorem}"""
        body = writer.normalize_field_conditions(raw)
        self.assertIn("非常数多项式",body)
        for other in (body,raw.replace("乘积。","乘积，且满足其他条件。"),raw.replace("一次因式","互异一次因式")):
            self.assertEqual(writer.normalize_field_conditions(other),other)

    def test_weak_compositions_require_matching_total_and_local_evidence(self):
        example = "例：9排，6个人，8张票，规则：一张票向上挪一排，票得全部用完\n1287 microstates"
        result = writer.occupancy_check(example)
        self.assertIn("[495, 330, 210, 126, 70, 35, 15, 5, 1]", result)
        self.assertIn("2970/1287", result)
        for old,new in [("9排","6排"), ("全部用完","允许剩余"), ("1287","287")]:
            self.assertFalse(writer.occupancy_check(example.replace(old,new)))
        self.assertFalse(writer.occupancy_check(example+"\n本章完整证据\n其他章节"))
        other = example.replace("9排","3排").replace("8张","2张").replace("6个","3个").replace("1287","6")
        self.assertIn("[3, 2, 1]", writer.occupancy_check(other))

    def test_single_duplicate_in_complete_toss_table(self):
        raw = r"""抛硬币
\begin{tabular}{ccc}
正面 & 反面 & 序列 \\
2 & 0 & HH \\
1 & 1 & HT, TT \\
0 & 2 & TT \\
\end{tabular}"""
        correct = raw.replace("HT, TT","HT, TH")
        self.assertEqual(writer.restore_toss_table(raw),correct)
        for other in (correct,raw.replace("硬币",""),raw.replace("HH","TT"),raw.replace("0 & 2","1 & 1"),
                      raw.replace("HT, TT","HT"),raw.replace("序列","状态")):
            self.assertEqual(writer.restore_toss_table(other),other)

    def test_checks_are_not_lecture_material(self):
        algebra = "本章完整证据 高斯证明了代数基本定理，复数域上的多项式。"
        self.assertNotIn("高斯矩", writer.writing_checks("前一章高斯积分\n"+algebra))
        self.assertIn("高斯矩", writer.writing_checks("麦克斯韦速率分布的积分"))
        with self.assertRaises(ValueError):
            writer.check_scope(r"\subsection{高斯矩的验算}",algebra)
        writer.check_scope("高斯消元与矩阵",algebra)
        writer.check_scope("高斯积分","高斯积分")

    def test_speed_scaling_does_not_assert_constant_is_one(self):
        sample = r"""速度空间的球面面积
\[
f(v)\propto 4\pi v^2e^{-\frac{mv^2}{2kT}}
=C\cdot4\pi v^2e^{-\frac{mv^2}{2kT}}.
\]
由归一化条件
1=4\pi C\int_0^\infty v^2e^{-\frac{mv^2}{2kT}}\,dv"""
        fixed = writer.clarify_speed_distribution(sample)
        self.assertIn(r"f(v)=C\cdot4\pi", fixed)
        for other in (sample.replace('归一化条件','其他'), '反例\n'+sample,
                      sample.replace('mv^2','m_0v^2',1)):
            self.assertEqual(writer.clarify_speed_distribution(other),other)

    def test_zero_level_index_requires_same_numbering(self):
        sample = r"""粒子可分辨，占据数 \(n_0,n_1,n_2\)，能级 \(E_0=0,E_1,E_2\)。
N=\sum_i n_i
W=\frac{N!}{N_1!N_2!\cdots N_n!}=\frac{N!}{\prod_{i=1}^{n}N_i!}
\(N_i\) 与 \(n_i\) 同义。"""
        fixed = writer.clarify_speed_distribution(sample)
        self.assertIn('N_0!N_1!', fixed)
        self.assertIn('i=0', fixed)
        self.assertEqual(writer.clarify_speed_distribution(fixed), fixed)
        for barrier in ('重新编号', '反例', r'\subsection{另一题}', '不计零能级'):
            other = sample.replace("W=",barrier+"\nW=")
            self.assertEqual(writer.clarify_speed_distribution(other), other)

    def test_scope_qualifiers_do_not_change_quoted_counterexamples(self):
        rows = r"""\subsection{等温大气}
设分子数密度已知。温度 \(T\) 一定时分子动能一定，只需考虑重力势能的变化。
\subsection{能量均分}
对任意势能曲线 \(V(x)\)，在极小值 \(x_0\) 附近可作平方项近似（抛物线近似）。
"""
        fixed=writer.clarify_speed_distribution(rows)
        self.assertIn("平动动能分布",fixed)
        self.assertIn("二阶连续可导",fixed)
        self.assertEqual(writer.clarify_speed_distribution(fixed),fixed)
        negative=rows.replace("subsection{","subsection{反例")
        self.assertEqual(writer.clarify_speed_distribution(negative),negative)

    def test_partition_and_normal_center_in_context(self):
        sample=r"""概率密度与统计平均值
且各种可能发生的事件互斥时，其概率总和为 \(1\)：
\[
\sum_i P(A_i)=1.
\]
离散型随机变量取有限个分立值，可表示为
\[X\]
正态曲线关于 \(x=\mu\) 对称。\(\sigma\) 控制宽度。不同 \(\sigma\) 的曲线均关于 \(x=0\) 对称。
"""
        result=writer.reconcile_definitions(sample)
        for phrase in ("覆盖所有可能结果","可数无限","均关于 "+r"\(x=\mu\)"):
            self.assertIn(phrase,result)
        self.assertEqual(result,writer.reconcile_definitions(result))
        self.assertIn("x=0",writer.reconcile_definitions(sample.replace(r"x=\mu","x=0")))

    def test_gaussian_normalization_visible_only_in_ocr(self):
        source = r"101.5 formula ocr:B12L2 $1=4\pi C \int_0^\infty v^2 e^{-\frac{mv^2}{2kT}} dv$"
        writer.check_scope("利用高斯积分",source)
        for negative in (source.replace("formula ocr:", "speech asr:"),source.replace("mv^2","mv"),
                         source.replace(" dv"," dx"),source.replace(r"\infty","1")):
            with self.assertRaises(ValueError):
                writer.check_scope("利用高斯积分",negative)

    def test_repeated_probabilities_require_same_order_and_count(self):
        table = writer.occupancy_table(3,2)
        raw = "概率依次约为\n" + r"\[0.500,\ 0.333,\ 0.167\]"
        self.assertIn("0.3333333", writer.align_repeated_probabilities(raw, table))
        for other in (raw.replace("0.333","0.383"), raw.replace("概率","能量"),
                      raw.replace("0.500","0.167"), raw.replace(r",\ 0.167","")):
            self.assertEqual(writer.align_repeated_probabilities(other, table), other)

    def test_both_population_and_energy_must_be_conserved(self):
        case = r"一个粒子在 \(4E\)、两个在 \(2E\)、三个在 \(0\)"
        writer.check_occupancy_examples(case, 6, 8)
        for bad in (case.replace("4E","8E"),case.replace("三个","两个")):
            with self.assertRaises(ValueError):
                writer.check_occupancy_examples(bad,6,8)
            writer.check_occupancy_examples(r"\begin{exercise}"+bad,6,8)

    def test_density_units_and_bin_width(self):
        area = r"\frac{\Delta N}{N}=f(W)\Delta W"
        narrow = "麦克斯韦速率分布\n" + area + "\n"
        self.assertIn(r"\approx",writer.normalize_distribution(narrow))
        for other in (area,narrow.replace("麦克斯韦","均匀分布"),narrow.replace("f(W)","f(a)")):
            self.assertEqual(writer.normalize_distribution(other), other)
        self.assertTrue(writer.needs_statistics_review("气体分子的热容及能量均分"))
        self.assertFalse(writer.needs_statistics_review("矩阵自由度和线性空间的维数"))

    def test_generated_table_checks_all_weights(self):
        example = "9排，6个人，8张票，一张票向上挪一排，必须全部用完\n1287 microstates"
        m = "%%EXACT-COUNTS%%"
        table = writer.expand_counts(m, example)
        self.assertIn("合计（20 种） & 1287 & & 2970",table)
        self.assertIn(r"\(210/1287\)",table)
        self.assertIn(r"\(2,2,1,1,1,1\) & 15 & 0 & 0",table)
        self.assertIn("合计（2 种） & 6 & & 9",writer.occupancy_table(3,2))
        other = writer.occupancy_table(3,2)
        repeated = "i & 0 & 1 & 2\np(E_i) & 0.500 & 0.333 & 0.167"
        self.assertIn("0.1666667",writer.align_repeated_probabilities(repeated,other))
        for text in (repeated.replace("0.500","0.601"),repeated.replace("& 0 & 1","& 1 & 0"),
                     repeated.replace("p(E_i)","x_i")):
            self.assertEqual(writer.align_repeated_probabilities(text,other),text)
        with self.assertRaises(ValueError):
            writer.expand_counts(m,"题意不明")
        with self.assertRaises(ValueError):
            writer.expand_counts(m+"\n"+m,example)

    def test_discrete_variable_not_assumed_finite(self):
        with self.assertRaises(ValueError):
            writer.parse(BODY+"离散型随机变量取值有限、分立。\n% END-CHAPTER",[],100)
        example = BODY+"离散型随机变量取值有限、分立。其表示方式为\n% END-CHAPTER"
        text, _ = writer.parse(example,[],100)
        self.assertIn("有限集或可数无限集。这里先讨论有限取值的情形，其表示方式为",text)
        for valid in ("离散型随机变量取值有限或可数无限。","本例的离散型随机变量取值有限。"):
            self.assertIn(valid,writer.parse(BODY+valid+"\n% END-CHAPTER",[],100)[0])

    def test_placement_matches_manifest(self):
        text, decisions = writer.parse(BODY+"%%FIG2%%\n% END-CHAPTER",
            [{"id":"FIG001"}, {"id":"FIG002"}], 120)
        self.assertEqual([r["selected"] for r in decisions], [False,True])
        self.assertNotIn("END-CHAPTER", text)

    def test_truncated_and_partial_chapter_rejected(self):
        with self.assertRaises(ValueError):
            writer.parse(BODY, [], 200)
        with self.assertRaises(ValueError):
            writer.parse(BODY+"% END-CHAPTER", [], 3500)
        for bad in (r"\begin{align}",r"\begin{align}\end{array}",r"\input{abc}", r"\def\abc{123}"):
            with self.assertRaises(ValueError):
                body, choices = writer.parse(BODY+bad+"\n% END-CHAPTER", [], 120)
                writer.chapter_writer.validate(body, choices, [], "01", [])

    def test_duplicate_figure_same_index_is_rendered_once(self):
        body, choices = writer.parse(BODY+"%%FIG02%%\n图中内容\n%%FIG2%%\n% END-CHAPTER",
                                     [{"id": "FIG002"}], 180)
        self.assertIn("图中内容",body)
        self.assertEqual(body.count("%%FIG"),1)
        self.assertTrue(choices[0]["selected"])

    def test_close_only_unambiguous_display(self):
        text = BODY+"\\begin{theorem}\n\\[\nx = y\n\\end{theorem}\n% END-CHAPTER"
        body, decisions = writer.parse(text, [], 180)
        self.assertIn("\\]\n\\end{theorem}", body)
        writer.chapter_writer.validate(body,decisions,[], "01", [])
        complete, _ = writer.parse(text.replace("x = y", "x = y\n\\]"), [], 180)
        self.assertEqual(complete,body)

    def test_complete_paragraph_with_server_stop(self):
        self.assertEqual(writer.parse(BODY, [], 120, "stop")[0], BODY.strip())
        for raw, reason in [(BODY+"% END-CHAPTER", "length"), (BODY+"因此", "stop")]:
            with self.assertRaises(ValueError):
                writer.parse(raw, [], 120, reason)

    def test_algebra_correction_requires_unique_anchor_and_no_structure_change(self):
        with tempfile.TemporaryDirectory() as d, patch.object(writer, "APIClient") as model:
            old = "任意方阵的极小多项式次数一定都是矩阵阶数。"
            fix = "友矩阵的极小多项式次数等于矩阵阶数。"
            body = BODY * 6 + old
            stat = dict(llm_calls=0,input_uncached_tokens=0,cache_read_tokens=0,
                        output_tokens=0,max_context_tokens=0,estimated_cost_cny=0)
            for text,change,expected in [(body,fix,BODY*6+fix),(body+old,fix,body+old),
                                        (body,fix+r"\end{document}",body),(body,"删掉",body)]:
                raw = json.dumps({"edits":[dict(before=old,after=change,proof="反例为二阶单位矩阵，极小多项式次数是一。")]})
                model.chat.return_value = (raw,{"completion_tokens":40},"stop")
                actual = writer.verify_algebra_draft(model,text,"矩阵",Path(d),stat)
                self.assertEqual(actual,expected)
            self.assertEqual(stat["output_tokens"],160)

    def test_proof_sheet_is_counted_not_inserted(self):
        with tempfile.TemporaryDirectory() as d, patch.object(writer, "APIClient") as model, \
                patch.object(writer, "load_api_config", return_value={}):
            work=Path(d)
            replies=model.return_value.chat
            meter=dict(prompt_tokens=200,completion_tokens=80,estimated_cost_cny=0.01)
            replies.side_effect=[("独立草算",meter,"stop"),(BODY,meter,"stop")]
            result=writer.write_chapter(work,"多项式矩阵"*4,[], "",100,0,1)
            self.assertEqual(result["llm_calls"],2)
            self.assertEqual(result["output_tokens"],160)
            self.assertAlmostEqual(result["estimated_cost_cny"],0.02)
            self.assertIn("独立草算",replies.call_args.args[0][1]["content"])
            self.assertNotIn("独立草算",(work/"chapter.tex").read_text("utf8"))

    def test_attempt_preserves_usage_on_failure_and_can_resume(self):
        with tempfile.TemporaryDirectory() as d, patch.object(writer,"APIClient") as client, \
                patch.object(writer,"load_api_config",return_value={}):
            reply = client.return_value.chat
            usage = dict(prompt_tokens=20,prompt_cache_hit_tokens=5,completion_tokens=23,estimated_cost_cny=0.01)
            reply.side_effect = [(BODY,usage,"length"),(BODY+"% END-CHAPTER",usage,"stop")]
            work=Path(d)
            first=writer.write_chapter(work,"原稿",[], "",100,0,1)
            self.assertEqual(first["estimated_cost_cny"],0.01)
            self.assertNotEqual(first["exit_code"],0)
            self.assertFalse((work/"chapter.tex").exists())
            second=writer.write_chapter(work,"原稿",[],first["failure"],100,0,1)
            self.assertEqual(second["input_uncached_tokens"],15)
            self.assertEqual(second["cache_read_tokens"],5)
            self.assertEqual(json.loads((work/"figures.json").read_text("utf8")),[])
            self.assertIn(first["failure"],reply.call_args.args[0][1]["content"])

    def test_generate_succeeds_without_agents_md_in_slim_mac_engine(self):
        """回归测试：Mac 精简引擎无 AGENTS.md 时，efficient_writer.generate 可完整完成分章写稿与落盘。"""
        import hashlib
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lec = root / "lec"
            lec.mkdir()
            video = lec / "demo.mp4"
            video.write_bytes(b"")
            fuse = {
                "sections": [{
                    "title": "实对称矩阵",
                    "blocks": [
                        {"kind": "speech", "t": 12.0, "text": "设 A 是实对称矩阵，有正交特征向量组。"},
                    ],
                }]
            }
            fuse_bytes = json.dumps(fuse, ensure_ascii=False).encode("utf-8")
            (lec / "fuse.json").write_bytes(fuse_bytes)
            req = {
                "version": 1,
                "fuse_sha": hashlib.sha256(fuse_bytes).hexdigest(),
                "verified": [],
                "pending": [],
                "references": [],
                "visuals": {},
            }
            (lec / "chapter_request.json").write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
            slim_here = root / "slim_06_dsh_writer"
            slim_here.mkdir()

            usage = dict(prompt_tokens=100, prompt_cache_hit_tokens=0, completion_tokens=80, estimated_cost_cny=0.01)
            with patch.object(writer.dsh_writer, "HERE", slim_here), \
                    patch.object(writer.numeric_evidence, "prepare"), \
                    patch.object(writer, "load_api_config", return_value={}), \
                    patch.object(writer, "APIClient") as client:
                client.return_value.chat.return_value = (BODY + "% END-CHAPTER", usage, "stop")
                writer.generate(lec, video)

            notes = (lec / "notes.tex").read_text("utf-8")
            self.assertIn(r"\section{矩阵}", notes)
            self.assertIn(r"\tsmarkcopy{", notes)
            tele = json.loads((lec / "dsh_work/dsh_telemetry.json").read_text("utf-8"))
            self.assertEqual(len(tele["chapters"]), 1)
            self.assertGreaterEqual(tele["linked_timestamps"], 1)

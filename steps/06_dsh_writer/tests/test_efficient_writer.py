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


class WriterTest(unittest.TestCase):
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

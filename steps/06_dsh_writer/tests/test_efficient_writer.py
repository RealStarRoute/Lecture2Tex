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

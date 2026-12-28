import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import reconcile_physical_domains as fix


class PhysicalDomains(unittest.TestCase):
    def test_units_keep_original(self):
        src = r"单位面积电容约为 \(2\,\mu\mathrm{C}/\mathrm{m}^2\)" + "\n单位面积电容 " + r"C_A V^2f"
        self.assertIn(r"\mu\mathrm{F}", fix(src))
        self.assertIn(src.splitlines()[0], fix(src))
        self.assertEqual(fix(src), fix(fix(src)))
        for other in (src.replace("电容", "电荷"), src.replace("{C}", "{F}"), "辨析"+src):
            self.assertEqual(fix(other), other)

    def test_velocity_branch(self):
        src = r"""简谐振动
v^2=A-x^2
\[
v=\sqrt{A-x^2}
\]
\mathrm{d}x=v\,dt"""
        self.assertIn(r"v=\pm\sqrt", fix(src))
        self.assertEqual(fix(src), fix(fix(src)))
        for other in ("向右"+src, "速率"+src, src.replace("A", "B", 1), src.replace("v^2", "av^2")):
            self.assertEqual(fix(other), other)

    def test_speed(self):
        src = r"""瞬时速率
\frac{\Delta\vec r}{\Delta t}
=\lim_{\Delta t\to0}\frac{|\Delta\vec r|}{\Delta t}"""
        self.assertIn(r"\to0^+", fix(src))
        self.assertEqual(fix(src), fix(fix(src)))
        self.assertEqual(fix(src.splitlines()[-1]), src.splitlines()[-1])

    def test_titles_only_cover_assigned_packets(self):
        from chapter_writer import chapter_titles
        sections = [{"title": x} for x in ("前题", "本章", "本章续", "后题")]
        self.assertEqual(chapter_titles(sections, 1, 3), "2 本章\n3 本章续")

    def test_multiple_equalities_keep_one_copy_per_line(self):
        from efficient_writer import checked_lines
        body = "\\[\nP=Q\n=f(x)\n=g(y),\n\\]"
        def apply(first):
            return checked_lines(body, dict(checks="复算时补齐所有状态简并因子", edits=[
                dict(line=2, new=first, proof="两端均必须乘以相同的状态权重")]))
        self.assertEqual(apply("P=Q=hf(x)=hg(y),"), "\\[\nP=Q\n=hf(x)\n=hg(y),\n\\]")
        for bad in ("P=Q=hf(x),", "P=Q=hf(x)=ig(y),", "P=Q=hf(x)=hf(y),"):
            with self.assertRaises(ValueError):
                apply(bad)

    def test_preserve_math_delimiters(self):
        from efficient_writer import checked_lines
        for expr in (r"n_i", r"e^{-x}", r"\frac12 kT", r"\overline{n_i}"):
            with self.assertRaises(ValueError):
                checked_lines("粒子数为 \\("+expr+"\\)。", dict(checks="检查能量及粒子统计参数关系", edits=[
                    dict(line=1, new="粒子数为 "+expr+"。", proof="验证公式变量的取值")]))

    def test_proportionality_is_not_equality(self):
        from efficient_writer import reconcile_scaled_equations as check
        src = "\\[\nf(x)\\propto g(x)\n=C\\cdot g(x).\n\\]"
        self.assertIn(r"\qquad f(x)=C\cdot g(x)", check(src))
        other = src.replace("g(x).", "h(x).")
        self.assertEqual(check(other), other)

    def test_one_line_proportion_preserves_distinct_tex_tokens(self):
        from efficient_writer import reconcile_scaled_equations as check
        src=r"""\[
f(x)\propto 2\pi x e^{-x}=C\cdot2\pi x e^{-x}.
\]"""
        fixed=check(src)
        self.assertIn(r",\qquad f(x)=C\cdot",fixed)
        for other in (fixed,"错误写法\n"+src,src.replace("cdot2","cdot3"),
                      src.replace(r"cdot2\pi x",r"cdot2\pix")):
            self.assertEqual(check(other),other)

    def test_log_leading_order_exercise_retains_question(self):
        from efficient_writer import qualify_statistical_limits as check
        src=r"""斯特林公式
\begin{exercise}
硬币的 \(W=\frac{N!}{N_1!(N-N_1)!}\)，当 \(N_1=N/2\) 时，
求证 \(W_{\max}\approx e^{N\ln 2}\)。
\end{exercise}"""
        out=check(src)
        self.assertTrue(out.startswith(src))
        self.assertIn("对数主项",out)
        self.assertIn(r"\sqrt{2/(\pi N)}",out)
        for other in (out,src.replace("求证","判断是否正确"),src.replace("N/2","N/3"),
                      src.replace("N!","M!"),src.replace("硬币","分子")):
            self.assertEqual(check(other),other)

    def test_chain_rule_with_fixed_scale(self):
        from efficient_writer import reconcile_scaled_equations as check
        src = r"""y=\frac{U}{M\alpha},
A=\left(\frac{\partial F}{\partial U}\right)_M
由 \(y=U/(M\alpha)\)
\[
A
=\frac1{\alpha}\frac{\partial F}{\partial y}
\]"""
        self.assertIn(r"=\frac1{M\alpha}", check(src))
        self.assertEqual(check(check(src)), check(src))
        for other in (src.replace(")_M", ")_N"), src.replace("U/(", "E/("), "反例\n"+src):
            self.assertEqual(check(other), other)

    def test_relative_fluctuation_is_not_a_second_moment(self):
        from efficient_writer import qualify_statistical_estimates as fix
        src = r"""最概然分布
n_i=n_{i0}(1+\delta_i)
\frac12\sum_i\frac{(\Delta n_i)^2}{n_{i0}}
N=10^{12}，\overline{|\delta|}=10^{-5}
\[
\frac{W}{W_0}\sim e^{-150}
\]
"""
        self.assertIn(r"3\times 10^{-10}", fix(src))
        self.assertEqual(fix(src), fix(fix(src)))
        for other in (src.replace("150","25"), src.replace("150","151"),src.replace("n_i=", "m_i="),
                      src.replace("12","11",1), src.replace("overline", "sqrt")):
            self.assertEqual(fix(other),other)

    def test_ratio_is_only_for_equal_weights(self):
        from efficient_writer import qualify_statistical_estimates as fix
        src = r"""玻尔兹曼因子
对于两个状态区间，其粒子数之比为
\[
\frac{n_2}{n_1}=e^{-\frac{\Delta E}{k_BT}}
\]"""
        self.assertIn("等简并度",fix(src))
        self.assertEqual(fix(src),fix(fix(src)))
        for other in ("反例"+src, "不同态密度"+src, src.replace("=e",r"=\frac{g_2}{g_1}e")):
            self.assertEqual(fix(other),other)

    def test_particle_diagram_requires_whole_sequence(self):
        import json, tempfile
        from efficient_writer import restore_particle_counts
        src = r"""三个可分辨粒子分布在能量为 \(0,2E,4E\) 的能级上。不同分布对应的微观态数分别为
\[
\begin{array}{c|ccc}
\text{能量} & 4E & 2E & 0\\ \hline
\text{微观态数} & 3 & 6 & 3
\end{array}
\]
其中最大者为 \(6\)。"""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cache = root/"board_ocr_pass1"
            cache.mkdir()
            def apply(weights):
                (cache/"test.board_ocr.json").write_text(json.dumps(
                    {"regions":[{"text":"3个可分辨粒子分布在4E\n"+weights}]}),"utf8")
                return restore_particle_counts(src,root)
            self.assertEqual(apply("(3) (6) (3)"),src)
            self.assertEqual(apply("(3) (3) (6) (3)"),src)
            fixed=apply("(3) (6) (3) (3)")
            self.assertIn("每行是一种分布",fixed)
            self.assertIn(r"微观态总数为 \(15\)",fixed)
            self.assertIn("(2,1,1)",fixed)
            self.assertEqual(restore_particle_counts(fixed,root),fixed)

    def test_partial_particle_list_needs_the_complete_matching_slide(self):
        import json, tempfile
        from efficient_writer import restore_particle_counts
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            cache=root/"board_ocr_pass1"
            cache.mkdir()
            src=r"三个可分辨粒子分布在 \(4E\) 上的例子给出各分配对应的微观态数\[3,\quad 6,\quad 3.\]"
            def slide(weights):
                (cache/"a.board_ocr.json").write_text(json.dumps(
                    {"regions":[{"text":"3个可分辨粒子分布在4E\n"+weights}]}),"utf8")
            slide("(3) (6) (3)")
            self.assertEqual(restore_particle_counts(src,root),src)
            slide("(3) (6) (3) (3)")
            out=restore_particle_counts(src,root)
            self.assertIn(r"\binom{6}{2}=15",out)
            self.assertIn(r"3,\;6,\;3,\;3",out)
            for other in (out,"十"+src,src.replace("quad 6","quad 5"),"错误："+src,src+"另有一项"):
                self.assertEqual(restore_particle_counts(other,root),other)

    def test_entropy_direction(self):
        from efficient_writer import reconcile_entropy_slopes as fix
        problem = ("热接触且能量守恒。若一个系统的熵随能量增加而增加，另一个系统的熵随能量增加而减少，"
                   "则总熵可能有极大值；若两者都朝同一方向变化，则总熵不能达到极大。")
        self.assertIn("内部没有驻点",fix(problem))
        for other in ("判断下列说法"+problem,problem.replace("能量守恒","粒子交换")):
            self.assertEqual(fix(other),other)

    def test_echo_age_uses_proper_time(self):
        from numeric_evidence import _spoken_echo_check
        src = r"""兄弟均为二十岁，哥哥以0.6c离开地球。各自在自己三十岁时向对方发电报，收到后立即回电。
光速追上飞船。课堂口述弟弟收到回信时约四十岁，哥哥收到回电时也约四十岁。
"""
        src = src.replace("0.6c","0.60c").replace("光速",r"32.5+0.60\times 12.5\approx 40 光速")
        self.assertFalse(_spoken_echo_check(src)[1])
        src = src.replace("三十","四十").replace("32.5+0.60","45+0.60").replace("12.5","25").replace("approx 40","approx 60")
        self.assertIn("100.0",_spoken_echo_check(src)[0])
        self.assertFalse(_spoken_echo_check("加速"+src)[1])
        self.assertFalse(_spoken_echo_check(_spoken_echo_check(src)[0])[1])

    def test_reciprocal_axes_atomic(self):
        from numeric_evidence import _reciprocal_axes
        src = r"""y=b_{11}y'+b_{12}t'
t=b_{21}y'+b_{22}t'
相对性原理，坐标反向
y'=b_{11}(-y)+b_{12}t
t'=b_{21}(-y)+b_{22}t
y=b_{11}\bigl[-b_{11}y+b_{12}t\bigr]+b_{12}\bigl[-b_{21}y+b_{22}t\bigr]
t=b_{21}\bigl[-b_{11}y+b_{12}t\bigr]+b_{22}\bigl[-b_{21}y+b_{22}t\bigr]
"""
        out, records = _reciprocal_axes(src)
        self.assertEqual([r['line'] for r in records], [4,6,7])
        self.assertIn("-y'=",out)
        self.assertEqual(out.count("[b_{11}y-b_{12}t"),2)
        for other in (out,"反例"+src,src.replace("坐标反向",""),src.rsplit("\n",2)[0]):
            self.assertEqual(_reciprocal_axes(other),(other,[]))

    def test_keep_unanswered_discussion_questions(self):
        import json, tempfile
        from pathlib import Path
        from efficient_writer import restore_discussion_questions as restore
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slides = root/"board_ocr_pass1"
            slides.mkdir()
            q = "角动量在什么情况下守恒？"
            slide = slides/"a.board_ocr.json"
            slide.write_text(json.dumps({"regions":[{"text":"思考题\n• "+q}]}))
            blocks = [dict(kind="text",board="boards/a.png",text=t) for t in ("思考题","• "+q)]
            doc = r"\end{document}"
            def check():
                (root/"fuse.json").write_text(json.dumps({"sections":[{"blocks":blocks}]}))
                return restore(doc, root)
            self.assertEqual(check(),doc)
            blocks.append(dict(kind="speech",text="还有一个思考题"))
            out = check()
            self.assertIn(q,out)
            self.assertEqual(out,restore(out,root))
            blocks[1]["text"] = "如何从这里推出动量守恒？"
            self.assertEqual(check(),doc)
            blocks[1]["text"] = q+r"\input{evil}"
            self.assertEqual(check(),doc)
            for question, paraphrase in [
                ("如何从动量守恒出发来推导压强？","如何从动量守恒出发推导压强？"),
                ("此时的速率是最概然速率吗？","此时的速率是否就是最概然速率？"),
            ]:
                slide.write_text(json.dumps({"regions":[{"text":"思考题\n"+question}]}))
                blocks[1]["text"] = question
                doc = r"\paragraph{思考题} "+paraphrase+r"\end{document}"
                self.assertEqual(check(), doc)
                doc = doc.replace("速率是否", "速率不").replace("动量守恒","动量不守恒")
                self.assertIn(question, check())

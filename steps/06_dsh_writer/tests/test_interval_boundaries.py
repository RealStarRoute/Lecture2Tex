"""区间边界校正需要同一小节的证据，不能覆盖题目和反例。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import check_interval_boundaries as check


class IntervalBoundaries(unittest.TestCase):
    def test_heat_bath_checks_both_ends_of_the_integral(self):
        import energy_signs as e
        chain = (r"\Delta S_{\text{热库}}=\int_i^f\frac{\delta Q}{T}"
                 r"=\int_i^f\frac{C_p\,dT}{T_B}=\frac{1}{T_B}\bigl[-C_p(T_B-T_A)\bigr]")
        fixed=e._thermal_boundaries(chain)
        self.assertIn(r"\frac{-C_p",fixed)
        self.assertEqual(e._thermal_boundaries(fixed),fixed)
        for text in (chain.replace("热库","物体"),chain.replace("-C_p","C_p"),"辨析"+chain):
            self.assertEqual(e._thermal_boundaries(text),text)

    def test_surface_conductance_needs_an_area_convention(self):
        import energy_signs as e
        eq=r"J=G\Delta T,\qquad Q=\frac{\Delta T}{R}=G\Delta T,"
        decl=r"\(J\) 为热流密度，\(G\) 为界面热导，若总热导记作 G，则 \(J=(G/A)\Delta T\)。"
        self.assertTrue(e._thermal_boundaries(eq+"\n"+decl).startswith("J=(G/A)"))
        self.assertEqual(e._thermal_boundaries(eq),eq)
        disputed="判断正误：\n"+eq+"\n"+decl
        self.assertEqual(e._thermal_boundaries(disputed),disputed)

    def test_even_odd_modes_and_relative_width_only_for_symmetric_model(self):
        import energy_signs as e
        raw = (r"两室分子数为 \(n,N-n\)，全退回概率 \(\frac{1}{2^N}\)。"
               r"最概然分布对应 \(n=N/2\)。关系曲线在 \(n=N/2\) 处呈现极尖锐的峰值；"
               r"\(N\) 越大，峰越窄，偏离最概然分布的概率越小。")
        new = e._statistical_scope(raw)
        self.assertIn("奇数",new)
        self.assertIn("相对分布",new)
        self.assertEqual(e._statistical_scope(new),new)
        for bad in ("辨析", "两室体积不等", "含相互作用"):
            self.assertEqual(e._statistical_scope(bad+raw),bad+raw)

    def test_phase_space_weight_needs_complete_entropy_chain(self):
        import energy_signs as e
        source = (r"理想气体等温膨胀，1 个分子出现的热力学概率 \(W_1\)，\(W_1=cV\)，比例系数为 \(c\)。"
                  r"\(N\) 个分子同时在体积 \(V\) 中出现的概率为 \(W=(W_1)^N=(cV)^N\)，\(S=k\ln W\)。")
        self.assertIn("未归一化",e._statistical_scope(source))
        for bad in ("理想气体", "等温", r"S=k\ln W"):
            x=source.replace(bad,"")
            self.assertEqual(e._statistical_scope(x),x)

    def test_mass_loss_sign_requires_three_independent_cues(self):
        from transport_consistency import repair
        source = (r"\begin{example}试证明：蒸发速率为 \(W=4\pi D(\rho_0-\rho)R\)，"
                  r"蒸发完时间 \(t=\frac{M}{2D(\rho-\rho_0)}\)。\end{example}"
                  r"\[ W=4\pi D(\rho-\rho_0)R. \]"
                  r"\[ -\frac{dm}{dt}=W=4\pi D(\rho-\rho_0)r. \]")
        self.assertEqual(repair(source), source.replace(r"\rho_0-\rho", r"\rho-\rho_0"))
        for token in ("蒸发完", "dm", "2D", "试证明"):
            changed = source.replace(token, "")
            self.assertEqual(repair(changed), changed)
        disputed = source.replace("试证", "辨析正误，试证")
        self.assertEqual(repair(disputed), disputed)

    def test_bisection_requires_explicit_termination(self):
        rule = "保持异号，若中点函数值为零则结束。\n"
        claim = "若过程在有限步结束，则前一步的中点即为零点。"
        self.assertIn("终止时检验", check(rule + claim))
        for text in (claim, "判断正误：" + rule + claim, rule + r"\section{习题}" + claim):
            self.assertEqual(check(text), text)

    def test_strict_intermediate_value(self):
        hypothesis = r"介值定理：\(\xi\in(a,b)\)，\(f(\xi)=\mu\)。"
        claim = (r"若 \(f(a)=f(b)\)，则须把结论中的开区间改为闭区间，否则不成立："
                 r"常函数 \(f\equiv c\) 在此失去严格意义。")
        result = check(hypothesis + claim + "后文。")
        self.assertIn("x(1-x)", result)
        self.assertTrue(result.endswith("后文。"))
        self.assertEqual(check(claim), claim)

    def test_do_not_invent_a_closed_branch(self):
        before = "单调递增，" + r"\(x_0\in(a,b)\) 为跳跃间断点。" + "\n"
        line = r"图中左段曲线趋于空心圆，右段曲线从 \(x_0\) 右侧的实心点出发继续上升，两段在此不衔接。"
        self.assertEqual(check(line), line)
        result = check(before + line)
        self.assertIn("函数值", result)
        self.assertNotIn("实心点出发", result)
        self.assertTrue(result.endswith("两段在此不衔接。"))

    def test_reciprocals_in_open_interval(self):
        text = r"取 \(x_n=\frac{1}{n}\)，\(y_n=\frac{1}{n+1}\)，则 \(x_n,y_n\in(0,1)\)，且"
        self.assertIn(r"n\ge 2", check(text))
        self.assertEqual(check(check(text)), check(text))
        closed = text.replace("(0,1)", "(0,1]")
        self.assertEqual(check(closed), closed)

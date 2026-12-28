"""Local assertions, lookalike counterexamples and timestamp invariants."""
from pathlib import Path
import json
import re
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import append_assignments, repair


class SpeedMomentSteps(unittest.TestCase):
    sample = r"""速率分布的均方值
\[
\overline{v^2}
=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}
\frac{3\sqrt\pi}{8\left(\dfrac{m_0}{2kT}\right)^{5/2}}
=\frac{4\pi\cdot 3\sqrt\pi}{8\sqrt\pi}\cdot\frac{2kT}{m_0}
=\frac{3kT}{m_0}.
\]"""

    def test_proved_correction(self):
        fixed = self.sample.replace(r"8\sqrt\pi", r"8\pi^{3/2}")
        self.assertEqual(repair(self.sample), fixed)
        self.assertEqual(repair(fixed), fixed)

    def test_uncertain_or_deliberately_wrong(self):
        for example in ("反例：" + self.sample, self.sample.replace("3kT", "4kT"),
                        self.sample.replace("m_0", "u"), self.sample.replace("5/2", "5/0"),
                        self.sample.replace("2kT", "2+kT"), self.sample.replace("kT", "k-T"),
                        self.sample.replace("4\\pi", "4\\phi")):
            self.assertEqual(repair(example), example)


class AssignmentSlides(unittest.TestCase):
    tex = "\\section{正文}\n\\subsection{作业}\n例题已保留。\n\\end{document}\n"
    preview = ["建议课下提前预习补充参考讲义（在教学网上）", "统计物理部分的补充参考讲义（翻译版）的10.1小节"]

    def restore(self, tex, *slides):
        blocks = []
        for i, lines in enumerate(slides, 1):
            for j, line in enumerate(lines):
                blocks.append({"kind": "text", "t": 3600*(i-1) + 70.5,
                               "src": f"ocr:B{i}L{j}", "board": f"board{i}", "text": line})
                blocks.append({"kind": "speech", "src": "asr:x", "text": "• 7-13"})
        with TemporaryDirectory() as tmp:
            data = {"sections": [{"blocks": blocks}]}
            Path(tmp, "fuse.json").write_text(json.dumps(data), encoding="utf8")
            result = append_assignments(tex, Path(tmp))
            self.assertEqual(result, append_assignments(result, Path(tmp)))
            return result

    def test_separate_slides_one_heading_and_existing_references(self):
        tex = self.tex.replace("例题", r"\(5-5\) 例题")
        result = self.restore(tex, ["作业", "• 5-5", "• 5-8", *self.preview],
                              ["课后作业：", "• 5-8", "• 5-13", "• 假设有某系统", "• 6-1"])
        self.assertEqual(result.count("5-5"), 1)
        self.assertEqual(result.count("5-8"), 1)
        self.assertEqual(result.count(r"\subsection"), 1)
        self.assertIn(r"\tsmarkcopy{01:10}{课件所列作业题号：5-8。", result)
        self.assertIn(r"\tsmarkcopy{1:01:10}{课件所列作业题号：5-13。}", result)
        self.assertIn(self.preview[1], result)
        self.assertNotIn("6-1", result)
        self.assertNotIn("7-13", result)
        self.assertIn("例题已保留。", result)
        self.assertTrue(result.endswith("\\end{document}\n"))

    def test_no_inference_from_partial_or_invalid_evidence(self):
        self.assertEqual(self.tex, self.restore(self.tex,
            ["上次作业", "• 2-5"], ["作业", "• 2-5", "不用做"], ["作业"], ["• 4-1"],
            ["作业", "• 7-10 到 7-15"], [self.preview[0]], [self.preview[1]],
            [self.preview[0], r"讲义\input{bad}的10.1小节"]))
        self.assertEqual(append_assignments(self.tex, None), self.tex)
        self.assertEqual(self.restore("尚未完成", ["作业", "• 6-1"]), "尚未完成")

    def test_dual_projector_recap_not_assigned_again(self):
        def board(n):
            return [{"kind":"text","src":"ocr:slide","text":text,"board":str(n),
                     "t":60*n,"time_quality":"interpolated"} for text in ["作业", f"• 4-{n}"]]
        sections = [{"blocks":board(1)},{"title":"上节课内容复习","blocks":[]},
                    {"blocks":[]},{"blocks":board(2)+[{"kind":"speech","text":"今天的作业"}]}]
        with TemporaryDirectory() as tmp:
            p=Path(tmp,"fuse.json")
            p.write_text(json.dumps({"sections":sections}),encoding="utf8")
            out=append_assignments(self.tex,Path(tmp))
            self.assertNotIn("4-1",out)
            self.assertIn("4-2",out)
            sections[0]["blocks"].append({"kind":"speech","text":"本次作业"})
            p.write_text(json.dumps({"sections":sections}),encoding="utf8")
            self.assertIn("4-1",append_assignments(self.tex,Path(tmp)))

    def test_histogram_limit(self):
        import statistical_language
        statement = r"\tsmarkcopy{01:02}{随着分槽变窄、变密，直方图轮廓逐渐接近一条平滑曲线。}"
        corrected = statistical_language.repair(statement)
        self.assertIn("样本量",corrected)
        self.assertEqual(statistical_language.repair(corrected),corrected)
        self.assertEqual(statistical_language.repair("反例："+statement),"反例："+statement)

    def test_standalone_reading_no_fake_assignment(self):
        result = self.restore(self.tex.replace(r"\subsection{作业}", ""), self.preview)
        self.assertIn(self.preview[1], result)
        self.assertNotIn("作业题号", result)


class ThermalChecks(unittest.TestCase):
    def check(self, text, expected, *unchanged):
        out = repair(text)
        self.assertIn(expected, out)
        self.assertEqual(out, repair(out))
        self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}|[{}\r\n]", out),
                         re.findall(r"\\tsmarkcopy\{[\d:]+\}|[{}\r\n]", text))
        for other in unchanged:
            with self.subTest(other=other):
                self.assertEqual(repair(other), other)

    def test_mean_energy_is_not_temperature(self):
        prior = r"\[\overline{E}=\dfrac{3}{2} k_BT.\]" + "\n"
        line = "温度的不同“定义”小结：温度计的读数；物体内部大量分子热运动的动能统计平均值。"
        self.check(prior+line, "平均平动动能的量度", line,
                   prior.replace("{3}", "{5}")+line, prior + r"\section{其他}" + "\n"+line,
                   prior+"误区："+line, "% "+prior+line)

    def test_wind_and_thermal_speed(self):
        q = "北方的冬天寒风凛冽，风大表示空气分子的速度大；风柔表示温度低，即空气分子的速度小。"
        answer = "\n宏观风速与分子热运动速率不同。"
        self.check(q+answer, "热运动速率较小", q, "判断正误："+q+answer, "“"+q+"”"+answer)

    def test_rigid_linear_rotations(self):
        prior = "刚性分子自由度\n双原子分子\n"
        dof = r"\text{多原子分子：} i=6."
        self.check(prior+dof, "非线性多原子", dof, prior+dof.replace("6", "5"),
                   prior+dof.replace("多原子","线性多原子"))
        capacity = r"3R & \text{多原子刚性分子}."
        prior = "摩尔定容热容\n双原子刚性分子\n"
        self.check(prior+capacity, "非线性多原子", capacity,
                   prior+capacity.replace("3R","2R"), prior.replace("定容","定压")+capacity)

    def test_rigid_internal_energy_scope(self):
        definition = "理想气体内能：所有分子的平均动能的总和。"
        theory = "\n刚性分子与振动能的讨论。"
        self.check(definition+theory, "平均振动势能", definition, "反例："+definition+theory,
                   "刚性分子"+definition+theory)

    def test_extensive_to_molar_transition(self):
        extensive = "理想气体\n"+r"E=\frac{m}{M}E_0."+"\r\n"
        example = r"""\tsmarkcopy{01:20}{设平动、转动、振动自由度分别为 \(t,r,s\)，则}
\[
E=\frac{1}{2} RT(t+r+2s).
\]
\begin{itemize}
\item \(s=0\)
\end{itemize}"""
        self.check(extensive+example, "一摩尔理想气体", example, extensive+"取三摩尔\n"+example,
                   extensive+example.replace("RT","nRT"), extensive+example.replace("E=", "E_0="))

    def test_binomial_mode_is_not_concentration(self):
        setup = "独立抛掷公平硬币。\n"
        claim = r"\tsmarkcopy{04:18}{\(n\rightarrow\infty\) 时几乎必然观察到最概然结果。}"
        self.check(setup+claim, "命中众数的概率反而趋于零", claim, setup+"错误："+claim,
                   "不"+setup+claim, setup+claim.replace("结果", "结果附近"),
                   setup+"\\begin{verbatim}\n"+claim+"\n\\end{verbatim}")

    def test_fraction_of_total_mass(self):
        eq = r"""质心。\(m_i=n_im_0\)
\[\frac{n_i}{\sum_i n_i}\]
"""
        claim = r"对应“概率”：在全部质点中任取一个，它处于第 \(i\) 类位置的概率。"
        self.check(eq.replace(r"\sum_i n_i", r"\sum_{j} n_j")+claim, "单位质量份额")
        self.check(eq+claim, "单位质量份额", claim, eq.replace("n_im_0", "m_0")+claim,
                   eq.replace(r"\sum_i", r"\sum_j")+claim,
                   "拆成等质量质点。\n"+eq+claim, eq+"\\subsection{新问题}\n"+claim)

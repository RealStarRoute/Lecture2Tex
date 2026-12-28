import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair_basics


class BasicsTests(unittest.TestCase):
    def test_heat_engine_caption_needs_balance_equation(self):
        cap = r"\\[2pt]{\small\textbf{图 3}\quad PPT：热机示意图：热量 $Q_1$ 从高温热源流向低温热源，对外做功 $A$。}"
        self.assertEqual(repair_basics(cap),cap)
        self.assertIn("放热 $Q_2$",repair_basics(cap+"\nA=Q_1-Q_2"))

    def test_reservoir_flow_requires_both_transfers(self):
        flow = (r"无功冷机将热量 \(Q\) 从低温热源传向高温热源，\(Q_1=Q\)，对外做功 \(A\)，"
                r"放出热量 \(Q_2=Q_1-A\)。低温热源净放出热量 \(Q-Q_2=Q-(Q_1-A)=A\)")
        out = repair_basics(flow)
        self.assertIn("净吸热为",out)
        self.assertEqual(repair_basics(out),out)
        alt = flow.replace("Q_1=Q","Q_1=2Q")
        self.assertEqual(repair_basics(alt),alt)
        self.assertIn("总能量利用率",repair_basics("余热用于供暖，即热电联产，效率能达到90%。"))

    def test_explanations_are_unique(self):
        raw = "\\subsection{广延量与强度量}\n密度是强度量。"
        self.assertIn("合并两份",repair_basics(raw))
        self.assertEqual(repair_basics(raw),repair_basics(repair_basics(raw)))

    def test_numeric_carnot_substitution(self):
        src = "理论卡诺效率\n\\[\n" + r"\eta_c=1-\frac{300}{900}\approx 65\%," + "\n\\]\n"
        corrected = src.replace("65","66.7")
        self.assertEqual(repair_basics(src),corrected)
        for keep in [corrected,src.replace("65","67"),src.replace("理论","指出错误："),
                     src.replace("卡诺","实际"),src.replace("900","0")]:
            self.assertEqual(repair_basics(keep),keep)

    def test_overlapping_heat_and_diffusion_displays(self):
        pair = r"""\[
C\frac{\partial T}{\partial t}=\kappa T
\]
\[
\frac{\partial C}{\partial t}=DC
\]"""
        bridge = r"""
\tsmarkcopy{11:23}{传热方程}
\section{不可逆}
\tsmarkcopy{11:23}{摩擦、传热与扩散：}
\[
m\vec{x}=F
\]
"""
        text = pair+bridge+pair
        out = repair_basics(text)
        self.assertEqual(out.count(pair),1)
        self.assertEqual(out.count("11:23"),2)
        self.assertEqual(out,repair_basics(out))
        for alt in (text.replace("11:23","11:24",1),text.replace("=DC","=DkC",1)):
            self.assertEqual(repair_basics(alt),alt)

    def test_molar_scope_and_density(self):
        src = "按平动、转动、振动自由度分别记为\n\\[\n"+r"E=\frac{1}{2}RT(t+r+2s)"+"\n\\]"
        self.assertIn("一摩尔",repair_basics(src))
        self.assertNotIn("一摩尔",repair_basics(src.replace("RT","kT")))
        self.assertIn("局部变化率",repair_basics("概率密度表示单位间隔内的概率。"))
        quote = "误区：概率密度表示单位间隔内的概率。"
        self.assertEqual(repair_basics(quote),quote)

    def test_rigid_followup_does_not_hide_missing_intramolecular_energy(self):
        line = (r"\tsmarkcopy{01:10}{气体的内能是气体中所有分子的热运动动能和分子间相互作用势能的总和。}"
                r"\tsmarkcopy{01:20}{对刚性分子理想气体不计振动。}")
        self.assertIn("分子内势能", repair_basics(line))
        self.assertEqual(line.count("tsmarkcopy"),repair_basics(line).count("tsmarkcopy"))

    def test_declarations(self):
        text = (r"质心已定，欧拉角表示姿态：\(\theta\) 为 \(OC\) 与 z 轴的夹角，"
                r"\(\varphi\) 为 \(OC\) 在 xy 平面上的投影与 x 轴的夹角，\(\psi\) 为绕质心轴的转角。"
                "\n气体的内能是气体中所有分子的热运动动能和分子间相互作用势能的总和。"
                "理想气体内能是气体中所有分子的平均动能的总和。\n"
                r"\tsmarkcopy{20:31}{且所有可能发生的事件的概率总和等于 \(1\)。}")
        out = repair_basics(text)
        for keyword in ("随体轴", "分子内势能", "振动势能", "两两互斥", "整个样本空间", "20:31"):
            self.assertIn(keyword, out)
        self.assertEqual(repair_basics(out), out)
        quote = "\\begin{quote}\n"+text+"\n\\end{quote}"
        self.assertEqual(repair_basics(quote),quote)

    def test_complete_local_prompt(self):
        source = r"""\begin{example}
求氮气分子在下列温度下的平均平动动能和方均根速率：
\begin{enumerate}
\item 温度 \(t=0\,^\circ\mathrm C\)；
\item 温度 \(t=-150\,^\circ\mathrm C\)。
\end{enumerate}
取 \(M=28\times10^{-3}\ \mathrm{kg/mol}\)，\(R=8.31\)。
\end{example}
\tsmarkcopy{07:58}{\noindent\textbf{解：}}
\begin{enumerate}
\item \(T=273\ \mathrm K\)，\(k=1.38\times10^{-23}\)。
\item \(T=123\ \mathrm K\)。
\end{enumerate}"""
        prompt = ("试求氮气分子的平均平动动能和方均根速率" +
                  "".join(rf"$t={t}\ ^\circ\mathrm{{C}}$" for t in (100,0,-150)))
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(repair_basics(source,td), source)
            for evidence in (prompt.replace("-150","-140"), prompt.replace("氮","氧"),
                             prompt.replace("t=100",""), prompt):
                (Path(td)/"ocr.json").write_text(json.dumps({"lines":[{"text":evidence}]}),encoding="utf8")
                out = repair_basics(source,td)
                if evidence!=prompt:
                    self.assertEqual(out,source)
                    continue
                self.assertEqual(out.count(r"\item"),6)
                self.assertIn(r"7.72\times10^{-21}",out)
                self.assertIn("576",out)
                self.assertEqual(repair_basics(out,td),out)

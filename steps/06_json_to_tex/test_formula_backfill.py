"""档2公式补录与碎片过滤（_is_meaningful_formula / repair_missing_formulas）单测。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import json_to_tex as J2T  # noqa: E402


class FormulaFilterTest(unittest.TestCase):
    """覆盖全库 25 讲中真实出现的无意义/前后不搭碎片，同时确保高价值公式不被误杀。"""

    def test_rejects_dangling_and_meaningless_stubs(self):
        bad_cases = [
            # 队友截图原例：无谓词结论的黑板量词速记
            r"$A \exists g(x) \in R[x]$",
            r"\forall x \in X",
            # 裸属于/包含/约等于/箭头碎片
            r"$a \in \mathbb{R}$",
            r"$\sim 10^{-6}\ \mathrm{m}$",
            r"$f: X \to Y$",
            # 首部悬空运算符（缺左端主语）
            r"$- G\frac{M_e m}{R_e}$",
            r"= 8.31\times 10^{-3}\ (\text{m}^3)",
            # 多段并排零散草稿
            r"$(mvb)t$ $Q=It$",
            r"$pl$ $RIt^2$",
            r"$\int x^2 dx$ $\frac{dy}{dx}$",
            # 孤立记号/过短表达式
            r"$O_1$",
            r"$E_V$",
            r"$E_k=0$",
            r"$x=1$",
            # 尾部悬空与残损表格
            r"$0=$",
            r"+ & 0 & 1 \\",
            r"\hline",
        ]
        for raw in bad_cases:
            with self.subTest(raw=raw):
                self.assertFalse(J2T._is_meaningful_formula(raw), f"应拒绝碎片: {raw}")

    def test_accepts_genuine_complete_equations(self):
        good_cases = [
            r"$R = \frac{V}{I} = \frac{Fl}{I^2 t} = \frac{m l^2}{I^2 t^3}$",
            r"$\frac{1}{2}mv^2 = G\frac{Mm}{R_s}$",
            r"v_3' = \sqrt{\frac{2Gm_s}{r'}} = 42.2\times 10^3\ \mathrm{m\cdot s^{-1}}",
            r"x = x_0 + v_0 t + \frac{1}{2} a t^2",
            r"\forall \varepsilon > 0,\ \exists N,\ |a_m - a_n| < \varepsilon",
            r"\begin{aligned} a + b &= c \\ d + e &= f \end{aligned}",
        ]
        for raw in good_cases:
            with self.subTest(raw=raw):
                self.assertTrue(J2T._is_meaningful_formula(raw), f"应保留真公式: {raw}")

    def test_repair_missing_formulas_drops_quantifier_stub_and_formats_display(self):
        seg = {
            "t_start": 1000.0,
            "t_end": 1500.0,
            "lines": [
                {"is_latex": True, "text": r"$A \exists g(x) \in R[x]$", "t_first": 1379.0},
                {"is_latex": True, "text": r"$(mvb)t$ $Q=It$", "t_first": 1390.0},
                {"is_latex": True, "text": r"$\sim 10^{-6}\ \mathrm{m}$", "t_first": 1400.0},
            ],
        }
        txt = (
            "\\section{零化多项式}\n\n"
            "任意方阵 $A$ 是否都存在零化它的多项式 $f(x) \\in R[x]$。\n\n"
            "\\paragraph{本节小结}\n本节讨论了零化多项式。\n"
        )
        out, n = J2T.repair_missing_formulas(seg, txt)
        self.assertEqual(n, 0)
        self.assertNotIn(r"\exists g(x)", out)
        self.assertNotIn("mvb", out)

    def test_repair_missing_formulas_caps_per_section_and_wraps_display_math(self):
        # 5 条合法完整公式都引用同一组变量 x, v, a, t -> 单节最多补录 MAX_BACKFILL_PER_SECTION=3 条，且必须以行间公式排版
        eqs = [
            r"$x_1 = v_0 t + \frac{1}{2} a t^2$",
            r"$x_2 = v_0 t + \frac{1}{2} a t^2 + c_1$",
            r"$x_3 = v_0 t + \frac{1}{2} a t^2 + c_2$",
            r"$x_4 = v_0 t + \frac{1}{2} a t^2 + c_3$",
            r"$x_5 = v_0 t + \frac{1}{2} a t^2 + c_4$",
        ]
        seg = {
            "t_start": 0.0,
            "t_end": 100.0,
            "lines": [{"is_latex": True, "text": e, "t_first": 10.0 * (i + 1)} for i, e in enumerate(eqs)],
        }
        txt = (
            "\\section{匀变速运动}\n\n"
            "考虑初速度 $v_0$ 与加速度 $a$ 下随时间 $t$ 的位移 $x_1, x_2, x_3, x_4, x_5$ 与常数 $c_1, c_2, c_3, c_4$。\n\n"
            "\\paragraph{本节小结}\n本节给出位移公式。\n"
        )
        out, n = J2T.repair_missing_formulas(seg, txt)
        self.assertLessEqual(n, J2T.MAX_BACKFILL_PER_SECTION)
        self.assertGreaterEqual(n, 1)
        # 绝不以孤立行内 `$...$` 段落直接落盘
        for ln in out.splitlines():
            s = ln.strip()
            self.assertFalse(s.startswith("$") and s.endswith("$") and not s.startswith("$$"),
                             f"不应出现孤立行内公式段落: {s}")

    def test_strip_emphasis_underlines_and_reject_blank_placeholder(self):
        # 1) 强调性下划线（含嵌套花括号）全部剥离，保留内部表达式
        self.assertEqual(
            J2T.strip_emphasis_underlines(r"f_2(x)=\underline{g_1(x)\cdots g_s(x)}"),
            r"f_2(x)=g_1(x)\cdots g_s(x)",
        )
        self.assertEqual(
            J2T.strip_emphasis_underlines(r"$\underline{\mathbb{R}}\subseteq \mathbb{C}$"),
            r"$\mathbb{R}\subseteq \mathbb{C}$",
        )
        # 2) \underbrace 与 \underline{\lim} 保留不动
        self.assertEqual(
            J2T.strip_emphasis_underlines(r"\underbrace{a+\cdots+a}_{n} + \underline{\lim}_{n\to\infty} a_n"),
            r"\underbrace{a+\cdots+a}_{n} + \underline{\lim}_{n\to\infty} a_n",
        )
        # 3) 空白占位下划线（高等代数/3 L914）被 has_blank_underline 识别并被 _is_meaningful_formula 拒收
        blank_eq = r"f'L=\frac{g_1(x)\cdots g_l(x)}{\underline{\hspace{2cm}}}"
        self.assertTrue(J2T.has_blank_underline(blank_eq))
        self.assertFalse(J2T._is_meaningful_formula(blank_eq))
        # 4) repair_missing_formulas 自动脱掉 L776 的下划线并拒收 L914
        seg = {
            "t_start": 0.0, "t_end": 100.0,
            "lines": [
                {"is_latex": True, "text": r"f_2(x)=\underline{g_1(x)\cdots g_s(x)}", "t_first": 20.0},
                {"is_latex": True, "text": blank_eq, "t_first": 50.0},
            ],
        }
        txt = "\\section{分解}\n\n考虑多项式 $f_2(x)$ 与不可约因子 $g_1(x),\\dots,g_s(x)$。\n\n\\paragraph{本节小结}\n完。\n"
        out, n = J2T.repair_missing_formulas(seg, txt)
        self.assertEqual(n, 1)
        self.assertIn(r"g_1(x)\cdots g_s(x)", out)
        self.assertNotIn(r"\underline", out)


if __name__ == "__main__":
    unittest.main()

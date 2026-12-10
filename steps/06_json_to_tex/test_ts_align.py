"""正文两阶段单调 DP 对齐（ts_align.py）与 LaTeX 逐字节不变强回归测试。"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import json_to_tex as J  # noqa: E402
import ts_align as TA  # noqa: E402


def _strip_ts_marks(tex: str) -> str:
    """剥离所有 \\tsmarkcopy{t}{body} 与 \\tsmark{a}{t}{body}，还原裸 LaTeX 正文。"""
    out = []
    i = 0
    n = len(tex)

    def _read_braced(idx: int) -> tuple[str, int]:
        assert tex[idx] == "{"
        depth = 0
        start = idx + 1
        j = idx
        while j < n:
            ch = tex[j]
            if ch == "\\" and j + 1 < n:
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return tex[start:j], j + 1
            j += 1
        return tex[start:], n

    while i < n:
        if tex.startswith("\\tsmarkcopy{", i):
            _, j = _read_braced(i + len("\\tsmarkcopy"))
            body, j = _read_braced(j)
            out.append(body)
            i = j
        elif tex.startswith("\\tsmark{", i):
            _, j = _read_braced(i + len("\\tsmark"))
            _, j = _read_braced(j)
            body, j = _read_braced(j)
            out.append(body)
            i = j
        else:
            out.append(tex[i])
            i += 1
    return "".join(out)


class TsAlignTest(unittest.TestCase):
    def test_1_opening_chitchat_skipped_for_first_sentence(self):
        rows = [
            {"start": 0.0, "end": 30.0, "text": "大家好今天慢一点，少留点作业，大家可以开始复习了。"},
            {"start": 30.0, "end": 60.0, "text": "后排同学听得清吗，谢谢大家把作业交一下。"},
            {"start": 120.0, "end": 135.0, "text": "下面我们讲凸函数的等价刻画与导函数单调性。"},
            {"start": 140.0, "end": 160.0, "text": "如果是可导函数，凸性等价于导函数单调递增。"},
        ]
        units = [
            TA.AlignUnit("下面讨论凸函数的等价刻画与导函数单调性。", "prose", 0, 20, True),
            TA.AlignUnit("若函数可导，则凸性等价于导函数单调递增。", "prose", 21, 42, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        self.assertGreaterEqual(res[0].t, 115.0)
        self.assertGreaterEqual(res[1].t, res[0].t)

    def test_2_long_proof_environment_prevents_post_proof_drift(self):
        # 定理 1 分钟，证明 10 分钟，证明后的结论在第 11 分钟
        rows = [
            {"start": 0.0, "end": 30.0, "text": "下面我们陈述分裂域存在定理。"},
            {"start": 60.0, "end": 180.0, "text": "证明第一步对多项式次数做数学归纳法。"},
            {"start": 300.0, "end": 480.0, "text": "证明第二步构造商环并验证其为扩域。"},
            {"start": 500.0, "end": 600.0, "text": "证明第三步在扩域中分解出一次因式。"},
            {"start": 660.0, "end": 690.0, "text": "由此推论任何有限域的阶必为素数幂。"},
        ]
        tex = (
            "下面我们陈述分裂域存在定理。\n"
            "\\begin{proof}\n"
            "第一步对多项式次数做数学归纳法。\n"
            "第二步构造商环并验证其为扩域。\n"
            "第三步在扩域中分解出一次因式。\n"
            "\\end{proof}\n"
            "由此推论任何有限域的阶必为素数幂。"
        )
        units = TA.extract_align_units(
            tex,
            display_mask=[False] * len(tex.split("\n")),
            line_skip=J._LINE_SKIP,
            looks_bare_latex=J._looks_bare_latex,
            sent_split=J._SENT_SPLIT,
        )
        self.assertTrue(any(u.kind == "proof" and not u.emit_timestamp for u in units))
        res = TA.align_units_to_speech(units, rows)
        emitted = [(u, r) for u, r in zip(units, res) if u.emit_timestamp]
        self.assertEqual(len(emitted), 2)
        self.assertAlmostEqual(emitted[0][1].t, 0.0, delta=5.0)
        self.assertAlmostEqual(emitted[1][1].t, 660.0, delta=5.0)

    def test_3_repeated_math_terms_do_not_cluster_blindly(self):
        rows = [
            {"start": 10.0, "end": 20.0, "text": "连续函数在闭区间上有界并且取到最大值。"},
            {"start": 50.0, "end": 60.0, "text": "连续函数满足介值定理。"},
            {"start": 90.0, "end": 100.0, "text": "连续函数在紧集上是一致连续的。"},
            {"start": 130.0, "end": 140.0, "text": "连续函数的复合依然是连续函数。"},
            {"start": 170.0, "end": 180.0, "text": "连续函数的四则运算保持连续性。"},
        ]
        units = [
            TA.AlignUnit("连续函数在闭区间上有界且取最大值。", "prose", 0, 17, True),
            TA.AlignUnit("连续函数满足介值定理。", "prose", 18, 29, True),
            TA.AlignUnit("连续函数在紧集上一致连续。", "prose", 30, 43, True),
            TA.AlignUnit("连续函数的复合仍是连续函数。", "prose", 44, 58, True),
            TA.AlignUnit("连续函数的四则运算保持连续性。", "prose", 59, 74, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        times = [r.t for r in res]
        self.assertEqual(times, [10.0, 50.0, 90.0, 130.0, 170.0])

    def test_4_multiscale_window_matches_sentence_spanning_multiple_asr_rows(self):
        rows = [
            {"start": 100.0, "end": 110.0, "text": "先回顾一下上节课的记号。"},
            {"start": 200.0, "end": 204.0, "text": "这个我们可以用柯西的那个准则。"},
            {"start": 204.0, "end": 209.0, "text": "它满足柯西列的条件。"},
            {"start": 209.0, "end": 213.0, "text": "因为实数是完备的。"},
            {"start": 213.0, "end": 218.0, "text": "所以这个数列一定是收敛的。"},
            {"start": 300.0, "end": 310.0, "text": "接下来看另一个例题。"},
        ]
        units = [
            TA.AlignUnit("由 Cauchy 收敛准则可知，该数列在实数域中必然收敛。", "prose", 0, 30, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        # 应指向多条 ASR 讲解的起始时刻 200s，而非最后一条 213s
        self.assertAlmostEqual(res[0].t, 200.0, delta=5.0)
        self.assertEqual(res[0].source, "asr_match")

    def test_5_two_sentences_sharing_one_asr_row_allowed_by_mwlnds(self):
        rows = [
            {"start": 10.0, "end": 25.0, "text": "首先我们引入域扩张与极小多项式的定义，并证明其唯一性。"},
            {"start": 60.0, "end": 75.0, "text": "然后验证代数元的维数公式。"},
        ]
        units = [
            TA.AlignUnit("首先引入域扩张与极小多项式的定义。", "prose", 0, 17, True),
            TA.AlignUnit("并且证明极小多项式的唯一性。", "prose", 18, 31, True),
            TA.AlignUnit("然后验证代数元的维数公式。", "prose", 32, 45, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        self.assertEqual(res[0].t, 10.0)
        self.assertEqual(res[1].t, 10.0)
        self.assertEqual(res[2].t, 60.0)

    def test_6_spoken_math_normalization_and_asr_typos(self):
        rows = [
            {"start": 50.0, "end": 65.0, "text": "对于任意艾普西隆大于零，科西列在复数域上必收敛。"},
            {"start": 120.0, "end": 135.0, "text": "这里利用赫尔德不等式估计乘积求和。"},
        ]
        units = [
            TA.AlignUnit(r"对 $\forall \varepsilon > 0$，Cauchy 列在 $\mathbb{C}$ 上必收敛。", "prose", 0, 40, True),
            TA.AlignUnit(r"利用 Hölder 不等式估计乘积的 $\sum$ 求和。", "prose", 41, 70, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        self.assertEqual(res[0].t, 50.0)
        self.assertEqual(res[1].t, 120.0)

    def test_7_summary_sentence_interpolated_without_distorting_neighbors(self):
        rows = [
            {"start": 100.0, "end": 115.0, "text": "第一步由割线斜率单调性推出导函数递增。"},
            {"start": 160.0, "end": 175.0, "text": "中间略过若干计算步骤。"},
            {"start": 200.0, "end": 215.0, "text": "第二步借助拉格朗日中值定理证明充分性。"},
        ]
        units = [
            TA.AlignUnit("第一步由割线斜率单调性推出导函数递增。", "prose", 0, 20, True),
            TA.AlignUnit("综上本节完成了核心等价性的完整梳理。", "prose", 20, 40, True),
            TA.AlignUnit("第二步借助 Lagrange 中值定理证明充分性。", "prose", 40, 65, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        self.assertEqual(res[0].t, 100.0)
        self.assertEqual(res[2].t, 200.0)
        self.assertEqual(res[1].source, "asr_interpolation")
        self.assertGreater(res[1].t, 100.0)
        self.assertLess(res[1].t, 200.0)

    def test_8_reordered_llm_block_does_not_create_false_high_conf_match(self):
        # 老师先讲例题(100s)再讲定义(200s)再讲推论(300s)；LLM 重排把定义写到例题前面
        rows = [
            {"start": 100.0, "end": 120.0, "text": "先看绝对值函数不可导的经典反例。"},
            {"start": 200.0, "end": 220.0, "text": "下面正式给出凸函数的琴生不等式定义。"},
            {"start": 300.0, "end": 320.0, "text": "最后得到加权算术几何平均不等式推论。"},
        ]
        units = [
            TA.AlignUnit("正式给出凸函数的 Jensen 不等式定义。", "prose", 0, 22, True),
            TA.AlignUnit("经典反例：绝对值函数在原点不可导。", "prose", 23, 42, True),
            TA.AlignUnit("最后得到加权算术几何平均不等式推论。", "prose", 43, 62, True),
        ]
        res = TA.align_units_to_speech(units, rows)
        # 单调输出不倒退，且被重排的单元不得伪造高置信直接锚定
        self.assertLessEqual(res[0].t, res[1].t)
        self.assertLessEqual(res[1].t, res[2].t)
        self.assertEqual(res[2].t, 300.0)

    def test_9_empty_asr_degrades_safely(self):
        units = [TA.AlignUnit("任意一句数学推导。", "prose", 0, 9, True)]
        res = TA.align_units_to_speech(units, [])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].source, "fallback")

    def test_10_mandatory_byte_for_byte_latex_invariance(self):
        """强制回归测试：移除时间戳标记后，原始 LaTeX 正文必须逐字节完全一致。"""
        original_tex = (
            "\\section{凸函数与 Jensen 不等式}\n"
            "  设 $f$ 为区间 $(a,b)$ 上的连续可导函数。下面证明 $f$ 凸当且仅当 $f'$ 单调递增。\n"
            "\\begin{theorem}[凸性判定]\n"
            "若 $f''(x) \\ge 0$，则 $f$ 为凸函数。\n"
            "\\end{theorem}\n"
            "\\[\n"
            "f\\left(\\sum_{i=1}^n t_i x_i\\right) \\le \\sum_{i=1}^n t_i f(x_i).\n"
            "\\]\n"
            "利用 Hölder 不等式与 $\\alpha, \\beta \\in \\mathbb{R}$ 可得加权均值不等式！注意边界情形 $p=1$。\n"
        )
        seg = {
            "label": "1",
            "speech": [
                {"start": 10.0, "end": 20.0, "text": "设 f 为区间上的连续可导函数，凸当且仅当导函数单调递增。"},
                {"start": 60.0, "end": 80.0, "text": "二阶导大于等于零推出凸函数。"},
                {"start": 120.0, "end": 140.0, "text": "利用赫尔德不等式可得加权均值不等式，注意边界情形。"},
            ],
        }
        marked_copy = J.add_sentence_marks(original_tex, seg, clock=lambda s: f"{int(s//60):02d}:{int(s%60):02d}", mode="copy")
        marked_link = J.add_sentence_marks(original_tex, seg, clock=lambda s: f"{int(s//60):02d}:{int(s%60):02d}", mode="link")
        self.assertIn("\\tsmarkcopy{", marked_copy)
        self.assertIn("\\tsmark{", marked_link)
        self.assertEqual(_strip_ts_marks(marked_copy), original_tex)
        self.assertEqual(_strip_ts_marks(marked_link), original_tex)


if __name__ == "__main__":
    unittest.main()

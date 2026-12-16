# -*- coding: utf-8 -*-
"""Phase 0–5 核心单元测试：覆盖大讲次安全去重、全讲数学约定、无损中文标点/宏包及默认取消小结。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

STEP06 = Path(__file__).resolve().parents[1]
if str(STEP06) not in sys.path:
    sys.path.insert(0, str(STEP06))

import course_ledger as CL  # noqa: E402
import json_to_tex as J  # noqa: E402
import plan as P  # noqa: E402
import tex_commands as TC  # noqa: E402
import tex_preamble as TP  # noqa: E402


class PlanSafeDedupTest(unittest.TestCase):
    def test_protects_sign_exponent_subscript_and_relation_differences(self):
        pairs = [
            ("$x^2 + 1 = 0$", "$x^2 - 1 = 0$"),
            ("$x^n = y$", "$x^{n-1} = y$"),
            ("$a_i b_j = 0$", "$a_j b_i = 0$"),
            ("$f(x) \\leq g(x)$", "$f(x) < g(x)$"),
            ("$\\Delta_3 = 64$", "$\\Delta_3 = -64$"),
        ]
        for t1, t2 in pairs:
            b1 = {"src": "ocr:B001L001", "board": "boards/b01_s00.png", "t": 100.0, "text": t1}
            b2 = {"src": "ocr:B001L002", "board": "boards/b01_s01.png", "t": 110.0, "text": t2}
            self.assertFalse(P._is_safe_duplicate(b2, b1), f"误判重复: {t1} vs {t2}")

    def test_preserves_teacher_new_correction(self):
        b1 = {"src": "ocr:B001L001", "board": "boards/b01_s00.png", "t": 100.0, "text": "$f(x)=x^2+1$"}
        b2 = {
            "src": "ocr:B001L002", "board": "boards/b01_s01.png", "t": 110.0, "text": "$f(x)=x^2+1$",
            "teaching": {"k": {"writing": "new"}},
        }
        self.assertFalse(P._is_safe_duplicate(b2, b1))

    def test_large_board_still_deduplicates_exact_duplicates(self):
        board = []
        for i in range(600):
            # 每 300 条完全重复一次，模拟大讲次快照重复
            k = i % 300
            text = f"$f_{{{k}}}(x) = x^{{{k % 5}}} + {k % 7}$"
            board.append({
                "src": f"ocr:B{i // 20 + 1:03d}L{i % 20 + 1:03d}",
                "board": f"boards/b{i // 60:02d}_s00.png",
                "t": float(i),
                "text": text,
            })
        speech = [{"src": f"asr:u{k:04d}", "t": float(k * 10), "text": f"讲解 {k}"} for k in range(60)]
        raw = {
            "lecture_title": "测试大讲次",
            "sections": [
                {"title": "第一节", "start_unit": "u0000", "lines": ["B001L001"]},
                {"title": "第二节", "start_unit": "u0030", "lines": ["B008L001"]},
            ],
        }
        res, warns = P.validate(raw, board, speech)
        self.assertIsNotNone(res)
        kept_total = sum(len(s["lines"]) for s in res)
        self.assertEqual(kept_total, 300)
        self.assertTrue(any(w["code"] == "plan_dropped_duplicates" for w in warns))


class CourseLedgerTest(unittest.TestCase):
    def test_global_vs_local_scope_and_relevance(self):
        raw_json = """```json
        {
          "conventions": [
            {
              "id": "C1", "kind": "boundary_rule", "scope": "global",
              "statement": "零多项式不定义次数",
              "symbols": ["零多项式", "partial"],
              "source_section": 1, "source_time": "03:00", "valid_from_section": 1
            },
            {
              "id": "C2", "kind": "definition", "scope": "local",
              "statement": "本例设 n=3 且取特征 2",
              "symbols": ["n=3"],
              "source_section": 1, "source_time": "08:00", "valid_from_section": 1
            }
          ]
        }
        ```"""
        ledger = CL.parse_ledger_json(raw_json)
        self.assertEqual(len(ledger["conventions"]), 2)
        seg1 = {"label": 1, "_section": {"id": 1, "title": "例题"}, "lines": [], "speech": []}
        seg2 = {"label": 2, "_section": {"id": 2, "title": "带余除法"}, "lines": [{"text": "$\\partial(r)$"}], "speech": []}
        sel1 = CL.select_conventions_for_section(ledger, seg1)
        sel2 = CL.select_conventions_for_section(ledger, seg2)
        self.assertEqual([c["id"] for c in sel1], ["C1", "C2"])
        self.assertEqual([c["id"] for c in sel2], ["C1"])  # 局部条件不得污染第 2 节
        blk2 = CL.format_conventions_block(sel2)
        self.assertIn("零多项式不定义次数", blk2)
        self.assertNotIn("n=3", blk2)


class Phase4And5TexSafetyTest(unittest.TestCase):
    def test_default_disables_forced_section_summary(self):
        seg = {"label": 1, "_section": {"title": "测试"}, "lines": [], "speech": []}
        ctx_default = J._context_block(seg)
        self.assertNotIn(r"\paragraph{本节小结}", ctx_default)
        seg["_with_section_summary"] = True
        ctx_with = J._context_block(seg)
        self.assertIn(r"\paragraph{本节小结}", ctx_with)

    def test_wrap_cjk_in_math_handles_standalone_punct_and_parens(self):
        s1 = r"由定义得 $a_n \to 0。$"
        self.assertEqual(J.wrap_cjk_in_math(s1), r"由定义得 $a_n \to 0\text{。}$")
        s2 = r"注意 \(x \in A，y \in B\)"
        self.assertEqual(J.wrap_cjk_in_math(s2), r"注意 \(x \in A\text{，}y \in B\)")
        # 合法纯数学表达式绝不被误改
        valid_math = r"$$\Delta_3 = \begin{vmatrix}-5 & 2 & 2 \\ 2 & -6 & 0 \\ 2 & 0 & -4\end{vmatrix} = -80$$"
        self.assertEqual(J.wrap_cjk_in_math(valid_math), valid_math)

    def test_fix_bare_latex_preserves_paren_inline_math(self):
        line = r"不妨设 \(n\ge m\)，并约定 \(b_j=0\)（\(j>m\)），则"
        self.assertFalse(J._looks_bare_latex(line))
        self.assertEqual(J.fix_bare_latex(line), line)

    def test_preamble_and_commands_support_extarrows_and_mathdots(self):
        self.assertTrue(TC.is_standard_math_command("xlongequal"))
        self.assertTrue(TC.is_standard_math_command("iddots"))
        self.assertTrue(TC.is_standard_math_command("bm"))
        self.assertTrue(TC.is_standard_math_command("cancel"))
        h = TP.render_preamble(title="T", author="A", provenance="P", ts_macros="", body=r"\xlongequal{\text{L'H}}")
        self.assertIn(r"\usepackage{extarrows}", h)
        self.assertIn(r"\usepackage{mathdots}", h)
        self.assertNotIn(r"\usepackage{tikz}", h)
        h_tikz = TP.render_preamble(title="T", author="A", provenance="P", ts_macros="", body=r"\begin{tikzpicture}\end{tikzpicture}")
        self.assertIn(r"\usepackage{tikz}", h_tikz)


if __name__ == "__main__":
    unittest.main()

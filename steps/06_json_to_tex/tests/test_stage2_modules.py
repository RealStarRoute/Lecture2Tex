# -*- coding: utf-8 -*-
"""Stage 2 单元测试：内容清单、三级公式保护、四维动态推理、证据分级账本与 R 组结构化写稿。"""
from __future__ import annotations

import pathlib
import sys
import unittest

STEP06 = pathlib.Path(__file__).resolve().parents[1]
if str(STEP06) not in sys.path:
    sys.path.insert(0, str(STEP06))

import content_inventory as CI  # noqa: E402
import course_ledger as CL  # noqa: E402
import section_complexity as SC  # noqa: E402
import structured_writer as SW  # noqa: E402


class ContentInventoryTest(unittest.TestCase):
    def test_compact_inventory_and_formula_macro_resolution(self):
        seg = {
            "label": 1,
            "lines": [
                {"src": "ocr:B001L001", "env": "definition", "kind": "text", "text": "定义：最大公因式", "t": 10.0},
                {
                    "src": "math:F001", "kind": "formula", "text": "$f(x)=g(x)q(x)+r(x)$", "t": 20.0,
                    "teaching": {"k": {"mode": "ppt"}},
                },
                {"src": "ocr:B001L005", "kind": "formula", "text": "$x=[?]$", "t": 30.0},
            ],
            "figures": [{"text": "示意图", "t": 40.0}],
        }
        items, nxt = CI.build_section_inventory(seg)
        self.assertEqual(nxt, 4)
        self.assertEqual(items[1]["protection"], "strong")
        txt = CI.format_compact_inventory(items, enable_formula_macro=True)
        self.assertIn(r"\LectureFormula{M02}", txt)
        self.assertLess(len(txt), 400)  # 紧凑索引，不膨胀 Token

        body = "由带余除法得\n\\LectureFormula{M02}\n结论成立。"
        resolved, rep = CI.resolve_formula_macros(body, items)
        self.assertIn("f(x)=g(x)q(x)+r(x)", resolved)
        self.assertEqual(rep["resolved_count"], 1)
        self.assertEqual(rep["unresolved_macros"], [])
        self.assertEqual(rep["omitted_strong_ids"], [])


class SectionComplexityTest(unittest.TestCase):
    def test_background_gets_low_and_abstract_proof_gets_high(self):
        bg_seg = {
            "lines": [{"text": "课程介绍与参考书目"}],
            "speech": [{"text": "今天我们开始学习高等代数第一章，先介绍一下背景。"}],
        }
        r_bg = SC.score_section_complexity(bg_seg)
        self.assertEqual(r_bg["recommended_mode"], "low")

        pf_seg = {
            "lines": [
                {"env": "theorem", "text": "定理：实对称矩阵惯性定理唯一性"},
                {"text": r"证明：设 $p>q$，考察齐次线性方程组 $\forall x$，$\exists$ 非零解"},
            ],
            "speech": [{"text": "反证法证明唯一性，注意充分必要条件和反例，不能推广到除环。"}],
        }
        r_pf = SC.score_section_complexity(pf_seg, n_conventions=12)
        self.assertEqual(r_pf["recommended_mode"], "high")
        self.assertEqual(r_pf["recommended_budget"], 32768)


class LedgerEvidenceLevelTest(unittest.TestCase):
    def test_inferred_and_conflict_are_never_injected_and_end_section_respected(self):
        raw = """{
          "conventions": [
            {"id":"C1","kind":"field_domain","scope":"global","evidence_level":"explicit",
             "statement":"P为数域","source_section":1,"valid_from_section":1,"end_section":5},
            {"id":"C2","kind":"field_domain","scope":"global","evidence_level":"inferred",
             "statement":"模型猜测域有限","source_section":1,"valid_from_section":1,"end_section":10},
            {"id":"C3","kind":"boundary_rule","scope":"global","evidence_level":"conflict",
             "statement":"冲突约定","source_section":1,"valid_from_section":1,"end_section":10}
          ]
        }"""
        led = CL.parse_ledger_json(raw)
        seg3 = {"label": 3, "_section": {"id": 3, "title": "测试"}, "lines": [], "speech": []}
        seg7 = {"label": 7, "_section": {"id": 7, "title": "测试"}, "lines": [], "speech": []}
        self.assertEqual([c["id"] for c in CL.select_conventions_for_section(led, seg3)], ["C1"])
        self.assertEqual([c["id"] for c in CL.select_conventions_for_section(led, seg7)], [])


class StructuredWriterTest(unittest.TestCase):
    def test_parse_and_render_structured_lecture(self):
        raw = r"""```json
        {
          "title": "带余除法",
          "blocks": [
            {
              "type": "theorem",
              "name": "带余除法",
              "conditions": ["$f(x),g(x)\in P[x]$", "$g(x)\neq 0$"],
              "steps": [{"text": "存在唯一 $q(x),r(x)$ 使", "formula": "f(x)=g(x)q(x)+r(x)"}],
              "result": "其中 $r(x)=0$ 或 $\deg r < \deg g$。",
              "sources": ["B001L001"]
            }
          ]
        }
        ```"""
        doc, err = SW.parse_structured_json(raw)
        self.assertEqual(err, "")
        tex = SW.render_structured_to_tex(doc)
        self.assertIn(r"\section{带余除法}", tex)
        self.assertIn(r"\begin{theorem}[带余除法]", tex)
        self.assertIn("f(x)=g(x)q(x)+r(x)", tex)
        self.assertIn(r"\end{theorem}", tex)


if __name__ == "__main__":
    unittest.main()

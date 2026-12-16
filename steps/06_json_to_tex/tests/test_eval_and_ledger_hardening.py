# -*- coding: utf-8 -*-
"""评价体系严谨性与账本分层恢复单元测试。"""
from __future__ import annotations

import pathlib
import sys
import unittest

STEP06 = pathlib.Path(__file__).resolve().parents[1]
REPO = STEP06.parents[1]
for p in (str(STEP06), str(REPO / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

import audit_grounded as AG  # noqa: E402
import course_ledger as CL  # noqa: E402
import json_to_tex as J  # noqa: E402


class GroundedAuditStatusTest(unittest.TestCase):
    def test_empty_and_truncated_never_count_as_ok_zero_errors(self):
        r1 = AG.parse_grounded_audit("", finish_reason="stop")
        self.assertEqual(r1["audit_status"], "empty_response")
        self.assertFalse(r1["parse_success"])

        r2 = AG.parse_grounded_audit('{"errors": [{"category": "formula_error"', finish_reason="length")
        self.assertEqual(r2["audit_status"], "truncated")
        self.assertFalse(r2["parse_success"])

        r3 = AG.parse_grounded_audit("not json at all", finish_reason="stop")
        self.assertEqual(r3["audit_status"], "invalid_json")
        self.assertFalse(r3["parse_success"])

        r4 = AG.parse_grounded_audit('{"wrong_key": []}', finish_reason="stop")
        self.assertEqual(r4["audit_status"], "invalid_schema")
        self.assertFalse(r4["parse_success"])

    def test_valid_ok_audit_with_corrupted_board_source(self):
        raw = r'''{"errors": [{"tex_line": 93, "category": "formula_error", "severity": "severe",
            "error_source": "模型误改正确板书", "original_formula": "x^4-4=(x^2+2)(x^2-2)",
            "generated_formula": "x^4-4 不可约", "quote": "不可分解", "reason": "与前文矛盾"}]}'''
        res = AG.parse_grounded_audit(raw, finish_reason="stop")
        self.assertEqual(res["audit_status"], "ok")
        self.assertTrue(res["parse_success"])
        self.assertEqual(len(res["errors"]), 1)
        self.assertTrue(res["errors"][0]["corrupted_correct_board"])
        self.assertEqual(res["errors"][0]["original_formula"], "x^4-4=(x^2+2)(x^2-2)")


class LedgerLayeredRecoveryTest(unittest.TestCase):
    def test_recovers_unescaped_latex_backslashes_and_reports_stats(self):
        raw = '{"conventions": [{"id": "C1", "kind": "field_domain", "scope": "global", "evidence_level": "explicit", "statement": "底域 $P\\subseteq\\mathbb{C}$ 满足 $\\neq 0$", "source_section": 1}]}'
        doc = CL.parse_ledger_json(raw)
        self.assertEqual(len(doc["conventions"]), 1)
        self.assertEqual(doc["stats"]["status"], "recovered_backslash")
        self.assertEqual(doc["stats"]["accepted_count"], 1)
        self.assertTrue(doc["stats"]["fallback_used"])

    def test_distinguishes_empty_normal_from_invalid_json(self):
        d_ok = CL.parse_ledger_json('{"conventions": []}')
        self.assertEqual(d_ok["stats"]["status"], "empty_normal")
        d_bad = CL.parse_ledger_json("{broken")
        self.assertEqual(d_bad["stats"]["status"], "invalid_json")


class DomainMathRulesTest(unittest.TestCase):
    def test_rules_only_injected_for_matching_domain(self):
        seg_calc = {"lines": [{"text": "凸函数与导数单调性"}], "speech": [{"text": "先证必要性"}]}
        r_calc = J._domain_math_rules(seg_calc)
        self.assertIn("分析与不等式核验", r_calc)
        self.assertIn("课堂证明边界", r_calc)
        self.assertNotIn("代数术语", r_calc)

        seg_bg = {"lines": [{"text": "课程介绍"}], "speech": [{"text": "参考书目"}]}
        self.assertEqual(J._domain_math_rules(seg_bg), "")

    def test_build_prompt_does_not_inject_domain_rules_unless_enabled(self):
        seg = {
            "label": 1, "t0": 0.0, "t1": 10.0,
            "lines": [{"text": "凸函数与导数单调性"}],
            "speech": [{"start": 1.0, "text": "先证必要性"}],
        }
        p_off = J.build_prompt(seg, [], "{board}\n{asr}\n{extra}")
        self.assertNotIn("分析与不等式核验", p_off)
        seg["_enable_domain_rules"] = True
        p_on = J.build_prompt(seg, [], "{board}\n{asr}\n{extra}")
        self.assertIn("分析与不等式核验", p_on)


class CoverageSixLevelAndExperimentGuardTest(unittest.TestCase):
    def test_unknown_not_hit_and_figure_not_broadcast(self):
        import content_inventory as CI
        items = [
            {"id": "M01", "type": "formula", "preview": "x", "raw_formula": "x"},
            {"id": "M02", "type": "figure", "fig_index": 1, "fig_path": "pictures/fig_a.png", "preview": "图甲"},
            {"id": "M03", "type": "figure", "fig_index": 2, "fig_path": "pictures/fig_b.png", "preview": "图乙"},
            {"id": "M04", "type": "formula", "preview": r"\sin^2 2x = \frac{1-\cos 4x}{2}", "raw_formula": r"\sin^2 2x = \frac{1-\cos 4x}{2}"},
        ]
        tex = r"如图 \includegraphics{pictures/fig_a.png} 所示，公式为 $\sin^2 2x = \frac{1-\cos 4x}{2}$。"
        cov = CI.score_inventory_coverage(tex, items)
        self.assertEqual(cov["formula"]["status_counts"]["unknown"], 1)
        self.assertEqual(cov["formula"]["status_counts"]["exact_match"], 1)
        self.assertEqual(cov["figure"]["status_counts"]["exact_match"], 1)
        self.assertEqual(cov["figure"]["status_counts"]["missing"], 1)

    def test_experiment_guard_detects_prompt_collision(self):
        import experiment_guard as EG
        r1 = EG.build_preflight_record(group="A", item_id="Q1", system_prompt="sys", user_prompt="same", source_payload="src", reasoning_mode="high")
        r2 = EG.build_preflight_record(group="B", item_id="Q1", system_prompt="sys", user_prompt="same", source_payload="src", reasoning_mode="high")
        rep = EG.annotate_effective_differences([r1, r2], baseline_group="A")
        self.assertEqual(rep["collision_count"], 1)
        self.assertTrue(r1["effective_difference"])
        self.assertFalse(r2["effective_difference"])
        self.assertEqual(r2["identical_to_group"], "A")


if __name__ == "__main__":
    unittest.main()

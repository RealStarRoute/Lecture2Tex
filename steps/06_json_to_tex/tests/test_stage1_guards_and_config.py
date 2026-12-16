# -*- coding: utf-8 -*-
"""Stage 1 单元测试：后处理无损保护、完整命令集、双端统一配置与三态思考检测。"""
from __future__ import annotations

import argparse
import pathlib
import sys
import unittest

STEP06 = pathlib.Path(__file__).resolve().parents[1]
REPO = STEP06.parents[1]
if str(STEP06) not in sys.path:
    sys.path.insert(0, str(STEP06))

import json_to_tex as J  # noqa: E402
import stage_guard as SG  # noqa: E402


class Stage1CommandsAndTitlesTest(unittest.TestCase):
    def test_newly_added_latex_commands_are_preserved(self):
        for cmd in ("emph", "boldsymbol", "nonumber", "notag", "tag", "substack",
                    "overset", "underset", "stackrel", "boxed", "phantom", "texttt"):
            s = f"$x\\{cmd}{{y}}$"
            self.assertEqual(J.sanitize_llm_commands(s), s, f"误改命令: {cmd}")

    def test_unknown_command_preserved_in_math_and_fixed_in_text(self):
        anomalies: list[str] = []
        s = r"由 Cau\ch{y} 准则得 $x\mycustomop{y} = 0$。"
        out = J.sanitize_llm_commands(s, anomalies=anomalies)
        self.assertIn("Cauch{y}", out)
        self.assertIn(r"$x\mycustomop{y} = 0$", out)
        self.assertTrue(any("mycustomop" in a for a in anomalies))

    def test_sanitize_section_titles_recognizes_paren_math(self):
        t = r"\section{数列 \(a_n\) 的极限}"
        self.assertEqual(J.sanitize_section_titles(t), t)


class Stage1GuardTest(unittest.TestCase):
    def test_benign_formatting_passes_without_rollback(self):
        ledger: list[dict] = []
        before = "$$x^2 + 1 = 0$$"
        after = "\\[\nx^2 + 1 = 0\n\\]"
        out, rec = SG.guard_step(before, after, stage="math_env_normalize", ledger=ledger)
        self.assertEqual(out, after)
        self.assertFalse(rec["rolled_back"])
        self.assertEqual(rec["severity"], "ok")

    def test_critical_math_line_deletion_triggers_rollback(self):
        ledger: list[dict] = []
        before = "不妨设 $n \\ge m$，并约定 $b_j=0$。\n$$f(x)+g(x)=\\sum_{i=0}^n(a_i+b_i)x^i$$"
        after = "% [已省略 1 行无法排版的板书 latex 碎片]\n$$f(x)+g(x)=\\sum_{i=0}^n(a_i+b_i)x^i$$"
        out, rec = SG.guard_step(before, after, stage="fix_bare_latex", ledger=ledger)
        self.assertEqual(out, before)
        self.assertTrue(rec["rolled_back"])
        self.assertEqual(rec["severity"], "critical")

    def test_figure_ref_loss_triggers_rollback(self):
        ledger: list[dict] = []
        before = "见图：\n%%FIG1%%\n结束。"
        after = "见图：\n结束。"
        out, rec = SG.guard_step(before, after, stage="strip_fillers", ledger=ledger)
        self.assertEqual(out, before)
        self.assertTrue(rec["rolled_back"])
        self.assertTrue(any("figure_ref_lost" in a for a in rec["alerts"]))

    def test_high_risk_sign_or_condition_mutation_flagged(self):
        before = r"设 $g(x) \neq 0$，则 $x^2 - 1 = 0$。"
        after = r"设 $g(x) = 0$，则 $x^2 + 1 = 0$。"
        rec = SG.diff_stage(before, after, stage="custom")
        self.assertEqual(rec["severity"], "high_risk")
        self.assertTrue(any("condition_or_quantifier_lost" in a for a in rec["alerts"]))


class Stage1UnifiedConfigTest(unittest.TestCase):
    def _ns(self, **kw):
        defaults = dict(
            profile=None, reasoning_mode=None, no_course_ledger=False,
            course_ledger=False, section_summary=None, with_section_summary=False,
        )
        defaults.update(kw)
        return argparse.Namespace(**defaults)

    def test_profile_and_override_precedence(self):
        cfg = J.resolve_generation_config(self._ns(), env={"TIER2_PROFILE": "quality"})
        self.assertEqual(cfg["reasoning_mode"], "high")
        self.assertTrue(cfg["course_ledger"])
        self.assertEqual(cfg["section_summary"], "adaptive")

        cfg2 = J.resolve_generation_config(
            self._ns(reasoning_mode="low", no_course_ledger=True, section_summary="never"),
            env={"TIER2_PROFILE": "quality"},
        )
        self.assertEqual(cfg2["reasoning_mode"], "low")
        self.assertFalse(cfg2["course_ledger"])
        self.assertEqual(cfg2["section_summary"], "never")

    def test_windows_and_wsl_scripts_forward_same_unified_env_vars(self):
        run_sh = (REPO / "run.sh").read_text(encoding="utf-8")
        run_py = (REPO / "run_pipeline.py").read_text(encoding="utf-8")
        for var in ("TIER2_PROFILE", "TIER2_REASONING_MODE", "TIER2_COURSE_LEDGER", "TIER2_SECTION_SUMMARY"):
            self.assertIn(var, run_sh, f"run.sh 缺少 {var}")
            self.assertIn(var, run_py, f"run_pipeline.py 缺少 {var}")


if __name__ == "__main__":
    unittest.main()

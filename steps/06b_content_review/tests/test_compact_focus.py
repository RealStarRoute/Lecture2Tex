"""Offline checks for compact focus and defense materials."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proofgrader_lite as pgl


class CompactFocusTest(unittest.TestCase):
    def setUp(self):
        self.block = pgl.normalize_block(dict(
            title="不等式", context="前提 x>0",
            lines=[dict(line=86, text="x<y"), dict(line=87, text="y=2x")],
            evidence=[dict(src="ocr:b", clock="01:05", kind="text", text="板书依据")]))
        self.evidence = pgl._evidence_text(self.block)

    def test_candidate_sources_and_verification_contract(self):
        clues = [dict(tex_line=86, tex_line_end=87, quote="x<y",
                      reasons=["理由甲", "理由乙"], checks=["方法甲", "方法乙"],
                      categories=["formula_error"], had_unverified_evidence=True)]
        original = deepcopy(clues)
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            system, user = [m["content"] for m in pgl.build_focus_messages(
                self.block, clues, evidence_text=self.evidence)]
        self.assertEqual(original, clues)
        for text in ("[候选#1] L86–87", "引文：x<y", "理由甲", "理由乙", "方法甲", "方法乙",
                     "没过证据核验", "L86| x<y", "L87| y=2x", "前提 x>0", "不等式同加同减", self.evidence):
            self.assertIn(text, user)
        for text in ("全部前提", "即便同行", "逐字 quote", "定律", "reject",
                     "uphold", "verification", "counterexample", "check_type", "重复根因"):
            self.assertIn(text, system)

    def test_remote_gpu_defense_preserves_claims_and_issues_new_verdicts(self):
        calls = []
        def complete(messages):
            calls.append(messages)
            return json.dumps({"verdicts":[dict(id=2,verdict="defend",why="代入成立"),
                                            dict(id=3,verdict="confirm",why="验算不符")]})
        claims = [dict(id=i, verdict="uphold", tex_line=86, category="formula_error", quote="x<y",
                       reason=f"理由{i}", check=f"计算{i}", verification=f"验证{i}") for i in (2, 3)]
        for remote, gpu in [(False, "1"), (True, "0"), (True, "1")]:
            complete.is_remote_http = remote
            with patch.dict(os.environ, L2T_GPU_ECONOMY=gpu):
                verdicts = pgl._defend_focus_upheld(complete, self.block, claims, evidence_text=self.evidence)
            self.assertEqual([v["verdict"] for v in verdicts], ["reject", "uphold"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[0][1], calls[2][1])
        self.assertLess(len(calls[2][0]["content"]), len(calls[0][0]["content"]))
        for text in ("[指控#2]", "[指控#3]", "理由2", "计算2", "验证2", "验证3", self.evidence):
            self.assertIn(text, calls[2][1]["content"])

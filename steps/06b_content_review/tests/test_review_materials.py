"""Offline checks for compact read-only context and strict acceptance numbering."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


class CompactMaterials(unittest.TestCase):
    def test_ledger_keeps_repeated_facts_and_reopens_heading_after_gap(self):
        raw = "\n".join([
            r"L12 [同名节，节起 L8] \tsmarkcopy{00:03}{假设 \(x>0\)}",
            r"L13 [同名节，节起 L8] \tsmarkcopy{1:02:13}{假设 \(x>0\)}",
            r"L17 [同名节，节起 L15] 假设 \(x<0\)",
            r"题给量：A=1",
            r"L18 [同名节，节起 L15] \(y=/\tsmarkcopy{12:30}\)",
        ])
        self.assertEqual(policy._read_only_context(raw).splitlines(), [
            r"L12 [同名节，节起 L8] {假设 \(x>0\)}",
            r"L13 {假设 \(x>0\)}",
            r"L17 [同名节，节起 L15] 假设 \(x<0\)",
            r"题给量：A=1",
            r"L18 [同名节，节起 L15] \(y=/\tsmarkcopy{12:30}\)",
        ])

    def test_background_preserves_target_linked_and_evidence(self):
        raw = [rf"L{i} \tsmarkcopy{{12:34}}{{x_{i}=2}}" for i in range(5, 9)]
        target = {"前文": "L4 前提", "正文": raw, "验收行范围": [6, 7],
                  "原问题": {"linked_checks": {"lines": [8]}, "quote": raw[1]},
                  "验算分项": [raw[1], raw[2]], "原始证据": raw}
        before = copy.deepcopy(target)
        packed = policy._acceptance_background(target)
        self.assertEqual(target, before)
        self.assertEqual(packed, dict(before, 正文=["L5 {x_5=2}", *raw[1:]]))

    @patch.dict(os.environ, L2T_GPU_ECONOMY="1")
    def test_defense_only_compacts_read_only_rows_outside_exact_source_window(self):
        calls = []
        def judge(messages):
            calls.append(messages)
            return json.dumps(dict(decision="defend", proof="L9 计算得 1+1=2，原文无误。"))
        a, b = r"\tsmarkcopy{08:27}{假设 A=1}", r"\tsmarkcopy{08:29}{A+A=2}"
        material = dict(lines=[dict(text=a, line=8), dict(text=b, line=9)],
                        context="L7 约束", evidence=[dict(src="ocr:8", text=a)])
        prompt = {"材料": material, "原稿逐行复核": "L9 "+b, "指控": dict(quote=b)}
        before = copy.deepcopy(prompt)
        for remote in (True, False):
            judge.is_remote_http = remote
            policy.decision(judge, "独立判断", prompt, ("defend", "error"))
            payload = json.loads(calls[-1][-1]["content"])
            self.assertEqual(payload, dict(prompt, 材料=dict(material, lines="L8 "+("{假设 A=1}" if remote else a))))
            self.assertEqual(prompt, before)

    @patch.dict(os.environ, L2T_GPU_ECONOMY="1")
    def test_part_ids_remain_exact_and_each_requires_proof(self):
        clauses = [(45, "x"), (45, "y")]
        proof = "[1] L45 x=2；[2] L45 y=x+1=3"
        self.assertTrue(policy._check_parts(proof, clauses))
        for invalid in (proof+"；[3] L45 x+y=5", proof.split("；")[0], proof.replace("y=x+1=3", "无误")):
            self.assertFalse(policy._check_parts(invalid, clauses))
        def judge(messages):
            self.assertIn("从 [1] 至 [2] 每项恰好一次", messages[0]["content"])
            return json.dumps(dict(decision="fixed", proof=proof))
        self.assertEqual(policy.decision(judge, "验收", {"验算分项": ["x", "y"]}, ("fixed","open"))["proof"], proof)

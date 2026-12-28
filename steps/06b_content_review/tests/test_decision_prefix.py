"""只使用本地回调，检查远端定向审校输入等价性。"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


class DecisionPrefixTests(unittest.TestCase):
    ledger = "\n".join(f"L{i} [正文，节起 L1] 设变量取正值。" for i in range(1, 36))

    @patch.dict(os.environ, L2T_GPU_ECONOMY="1")
    def test_keep_evidence_and_independent_calls(self):
        calls = []

        def judge(messages):
            calls.append(messages[1]["content"])
            answer = "fixed" if len(calls) % 2 else "open"
            return json.dumps({"decision": answer, "proof": "L40 引用原文式子，代入 2+2=4。"})

        judge.is_remote_http = True
        for acceptance in (True, False):
            for n, expected in ((40, "fixed"), (49, "open")):
                row = rf"L{n} \tsmarkcopy{{01:15}} 设 \(x>0\)。"
                if acceptance:
                    prompt = {"验收行范围": [n, n], "前文": self.ledger,
                              "正文": [row], "原问题": {"tex_line": n}}
                else:
                    prompt = {"材料": dict(title="例题", lines=row, context=self.ledger,
                                         evidence=[dict(src="ocr:40", text="原始  证据")]),
                              "指控": {"tex_line": n}, "原稿逐行复核": row}
                before = deepcopy(prompt)
                result = policy.decision(judge, "独立核实", prompt, ("fixed", "open"))
                self.assertEqual(result["decision"], expected)
                self.assertEqual(prompt, before)
                self.assertEqual(json.loads(calls[-1]), before)
            self.assertGreater(len(os.path.commonprefix(calls[-2:])), len(self.ledger))
        self.assertEqual(len(calls), 4)

    def test_local_and_standard_unchanged(self):
        prompt = {"验收行范围": [40, 40], "前文": self.ledger}
        for economy, remote in (("0", True), ("1", False)):
            with patch.dict(os.environ, L2T_GPU_ECONOMY=economy):
                self.is_remote_http = remote
                self.assertEqual(policy._decision_payload(prompt, self),
                                 json.dumps(prompt, ensure_ascii=False))

"""Offline replay of long lists of independent review candidates."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proofgrader_lite as pgl


def sample(n):
    rows = [dict(line=100+i, text=f"x_{i}=0") for i in range(n)]
    clues = [dict(tex_line=r["line"], quote=r["text"], categories=["formula_error"],
                  reasons=["检验"], checks=["代入"], origins=["judge-1"]) for r in rows]
    return pgl.normalize_block(dict(title="演算", lines=rows)), clues


def reject(messages):
    ids = re.findall(r"\[候选#(\d+)\]", messages[-1]["content"])
    return json.dumps({"judgements": [dict(id=int(n),verdict="reject",why="原文正确")
                                      for n in reversed(ids)]})


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class TestFocusBatches(unittest.TestCase):
    def test_19_clues_keep_evidence_order_and_limit_concurrency_across_blocks(self):
        block, clues = sample(19)
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=4)
        active = peak = 0
        calls = []

        def complete(messages):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak,active)
                calls.append(messages[-1]["content"])
                first = len(calls) <= 2
            try:
                if first:
                    barrier.wait()
                time.sleep(.005)
                return reject(messages)
            finally:
                with lock:
                    active -= 1

        complete.is_remote_http = True
        def review(_):
            return pgl.focus_review(complete, block, clues, evidence_text="原板证据")
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(review,range(2)))
        self.assertEqual(peak,2)
        self.assertCountEqual([msg.count("[候选#") for msg in calls],[4,4,4,4,3]*2)
        for msg in calls:
            for evidence in ("原板证据","L100| x_0=0","L118| x_18=0"):
                self.assertIn(evidence,msg)
        for result in results:
            self.assertEqual(result["status"],"ok")
            self.assertEqual(result["attempts"],5)
            self.assertEqual([(j["id"],j["tex_line"]) for j in result["judgements"]],
                             [(i+1,100+i) for i in range(19)])

    def test_last_failure_is_not_success_and_does_not_repeat_good_batches(self):
        block, clues = sample(5)
        calls = []
        def complete(messages):
            calls.append(messages[-1]["content"].count("[候选#"))
            return reject(messages) if "[候选#2]" in messages[-1]["content"] else "{}"
        complete.is_remote_http = True
        outcome = pgl.focus_review(complete,block,clues)
        self.assertEqual(outcome["status"],"failed")
        self.assertEqual(outcome["failure"]["kind"],"format")
        self.assertEqual(calls.count(4),1)
        self.assertEqual([j["id"] for j in outcome["judgements"]],list(range(1,6)))
        self.assertIn("待复核",outcome["judgements"][-1]["why"])

    def test_cross_judge_defense_and_duplicate_root_preserved(self):
        block, clues = sample(6)
        clues[4] = clues[0].copy()
        clues[5] = clues[0].copy()
        calls = []
        def other(messages):
            items = json.loads(reject(messages))["judgements"]
            for j in items:
                if j["id"] == 1 or len(items)==2:
                    j.update(verdict="uphold", category="formula_error",
                             reason="与给定初值冲突", check="取 x=1，1 不等于 0")
            return json.dumps(dict(judgements=items))
        def primary(messages):
            ids = re.findall(r"\[指控#(\d+)\]",messages[-1]["content"])
            calls.append(ids)
            return json.dumps({"verdicts":[dict(id=int(n),verdict="confirm") for n in ids]})
        primary.is_remote_http = other.is_remote_http = True
        primary.second_judge = other
        result = pgl.focus_review(primary,block,clues,prefer_other=True,verify_upheld=True)
        self.assertEqual(result["status"],"ok")
        self.assertCountEqual(calls,[["1"],["1","2"]])
        self.assertEqual([j.get("same_root_as") for j in result["judgements"][-2:]],[1,1])

    def test_only_remote_gpu_economy_splits(self):
        block, clues = sample(8)
        for remote, gpu in ((False,"1"),(True,"0")):
            calls = []
            def complete(messages):
                calls.append(messages)
                return reject(messages)
            complete.is_remote_http = remote
            with patch.dict(os.environ,L2T_GPU_ECONOMY=gpu):
                result = pgl.focus_review(complete,block,clues)
            self.assertEqual(result["status"],"ok")
            self.assertEqual(len(calls),1)

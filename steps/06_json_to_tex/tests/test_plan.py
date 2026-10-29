"""plan.py：通读全课重新分节——校验与重排都是确定性的，这里不调模型。"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plan as P  # noqa: E402


def _b(src, text, t, board="boards/b00.png", kind="text"):
    return {"kind": kind, "src": src, "sources": [src], "text": text, "t": t,
            "t_span": [t, t + 1], "board": board}


def _u(i, t, text="讲话"):
    return {"kind": "speech", "src": "asr:u%04d" % i, "sources": ["asr:u%04d" % i],
            "text": text, "t": t, "t_span": [t, t + 2]}


def _fuse():
    # ⑤ 的分节：左板一节、右板一节，时间重叠；证明的续写落在右板
    return {"meta": {"duration": 100}, "sections": [
        {"id": 1, "title": "Thm", "t_start": 0, "t_end": 60, "blocks": [
            _b("ocr:B001L001", "定义（Cauchy 列）对于数列 $\\{a_n\\}$ 若 …", 5),
            _b("ocr:B001L002", "Thm（Cauchy 准则）数列收敛当且仅当是 Cauchy 列", 30),
            _u(1, 2), _u(2, 10), _u(3, 31)]},
        {"id": 2, "title": "即", "t_start": 20, "t_end": 90, "blocks": [
            _b("ocr:B002L001", "即 $\\varlimsup a_m \\le a_n + \\varepsilon$", 40, "boards/b01.png"),
            _b("ocr:B002L002", "定义（Cauchy 列）对于数列 $\\{a_n\\}$ 若 …", 41, "boards/b01.png"),
            _u(4, 41), _u(5, 70),
            {"kind": "figure", "src": "pic:1", "image": "pictures/1.png", "t": 72}]},
    ]}


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.fuse = _fuse()
        self.board, self.speech, self.figs = P.collect(self.fuse)

    def test_collect_orders_speech_by_time(self):
        self.assertEqual([b["src"] for b in self.speech],
                         ["asr:u0001", "asr:u0002", "asr:u0003", "asr:u0004", "asr:u0005"])
        self.assertEqual(len(self.board), 4)
        self.assertEqual(len(self.figs), 1)

    def test_prompt_lists_ids(self):
        prompt = P.build_prompt(self.board, self.speech)
        self.assertIn("B002L001", prompt)
        self.assertIn("u0004 [00:41]", prompt)

    def test_proof_continuation_joins_its_theorem(self):
        raw = {"sections": [
            {"title": "Cauchy 列的定义", "start_unit": "u0001", "lines": ["B001L001"]},
            {"title": "Cauchy 准则", "start_unit": "u0003",
             "lines": ["B001L002", "B002L001"]}],
            "drop": ["B002L002"]}
        plan, warns = P.validate(raw, self.board, self.speech)
        new = P.apply(self.fuse, plan, self.board, self.speech, self.figs)
        s1, s2 = new["sections"]
        self.assertEqual([b["src"] for b in s2["blocks"] if b["src"].startswith("ocr:")],
                         ["ocr:B001L002", "ocr:B002L001"])
        # 讲话按时间线性切分：u1,u2 | u3,u4,u5
        self.assertEqual([b["src"] for b in s1["blocks"] if b["kind"] == "speech"],
                         ["asr:u0001", "asr:u0002"])
        self.assertEqual([b["src"] for b in s2["blocks"] if b["kind"] == "speech"],
                         ["asr:u0003", "asr:u0004", "asr:u0005"])
        # 图跟着时间进第 2 节；时间来自讲话，不来自模型
        self.assertTrue(any(b.get("kind") == "figure" for b in s2["blocks"]))
        self.assertEqual(s2["t_start"], 31)
        # 擦除残留的重复行被丢掉（有一模一样的孪生行），并记了一笔
        codes = {w["code"] for w in warns}
        self.assertIn("plan_dropped_duplicates", codes)
        self.assertNotIn("plan_missing_lines", codes)

    def test_unique_missing_line_is_placed_by_time_not_dropped(self):
        raw = {"sections": [
            {"title": "A", "start_unit": "u0001", "lines": ["B001L001"]},
            {"title": "B", "start_unit": "u0004", "lines": ["B002L002"]}]}
        plan, warns = P.validate(raw, self.board, self.speech)
        new = P.apply(self.fuse, plan, self.board, self.speech, self.figs)
        lines = {s["title"]: [b["src"] for b in s["blocks"] if b["src"].startswith("ocr:")]
                 for s in new["sections"]}
        # B001L002 (t=30) 落在 A 的讲话范围里；B002L001 (t=40) 也在 A（B 从 u4@41s 起）
        self.assertIn("ocr:B001L002", lines["A"])
        self.assertIn("ocr:B002L001", lines["A"])
        self.assertIn("plan_missing_lines", {w["code"] for w in warns})

    def test_every_line_and_unit_kept_exactly_once(self):
        raw = {"sections": [
            {"title": "A", "start_unit": "u0002", "lines": ["B001L001", "B001L001"]},
            {"title": "B", "start_unit": "u0099", "lines": ["B009L009", "B002L001"]}]}
        plan, _ = P.validate(raw, self.board, self.speech)
        new = P.apply(self.fuse, plan, self.board, self.speech, self.figs)
        srcs = [b["src"] for s in new["sections"] for b in s["blocks"]]
        self.assertEqual(sorted(x for x in srcs if x.startswith("asr:")),
                         [b["src"] for b in self.speech])
        ocr = [x for x in srcs if x.startswith("ocr:")]
        self.assertEqual(len(ocr), len(set(ocr)))
        # 起点不认识的节并进前一节；第一节总从第一句讲话开始
        self.assertEqual(len(new["sections"]), 1)
        self.assertEqual(new["sections"][0]["t_start"], 2)

    def test_copied_line_lists_are_reassigned_by_time(self):
        # 本地小模型把同一张行表抄给每一节
        same = ["B001L001", "B001L002"]
        raw = {"sections": [
            {"title": "A", "start_unit": "u0001", "lines": same},
            {"title": "B", "start_unit": "u0004", "lines": same}]}
        plan, warns = P.validate(raw, self.board, self.speech)
        self.assertIsNotNone(plan)
        self.assertIn("plan_copied_lines", {w["code"] for w in warns})
        new = P.apply(self.fuse, plan, self.board, self.speech, self.figs)
        lines = {s["title"]: [b["src"] for b in s["blocks"] if b["src"].startswith("ocr:")]
                 for s in new["sections"]}
        self.assertIn("ocr:B001L002", lines["A"])          # t=30 < u4@41s

    def test_collapsed_plan_falls_back(self):
        speech = [_u(i, 10.0 * i) for i in range(1, 101)]
        fuse = {"meta": {"duration": 1000}, "sections": [
            {"id": 1, "title": "x", "t_start": 0, "t_end": 1000,
             "blocks": [_b("ocr:B001L001", "定义", 5)] + speech}]}
        board, sp, _ = P.collect(fuse)
        # data/1 断网实测的形态：4 节里 3 节同一起点
        raw = {"sections": [{"title": t, "start_unit": u, "lines": ["B001L001"]}
                            for t, u in (("A", "u0001"), ("B", "u0042"),
                                         ("C", "u0042"), ("D", "u0042"))]}
        plan, warns = P.validate(raw, board, sp)
        self.assertIsNone(plan)
        self.assertIn("plan_collapsed", {w["code"] for w in warns})
        # 均匀的四节照常通过
        raw = {"sections": [{"title": t, "start_unit": u, "lines": ["B001L001"] if t == "A" else []}
                            for t, u in (("A", "u0001"), ("B", "u0026"),
                                         ("C", "u0051"), ("D", "u0076"))]}
        plan, _ = P.validate(raw, board, sp)
        self.assertEqual(len(plan), 4)

    def test_bad_answer_falls_back_to_original(self):
        calls = []

        def chat(system, user):
            calls.append(user)
            return "抱歉，我无法完成"
        new, audit = P.replan(self.fuse, chat, log=lambda *_: None)
        self.assertIs(new, self.fuse)
        self.assertIn("fallback", audit)
        self.assertEqual(len(calls), 1)

    def test_replan_end_to_end_with_fake_model(self):
        answer = json.dumps({"sections": [
            {"title": "Cauchy 列", "start_unit": "u0001", "lines": ["B001L001"]},
            {"title": "Cauchy 准则", "start_unit": "u0003",
             "lines": ["B001L002", "B002L001"]}]}, ensure_ascii=False)
        new, audit = P.replan(self.fuse, lambda s, u: "```json\n%s\n```" % answer,
                              log=lambda *_: None)
        self.assertEqual([s["title"] for s in new["sections"]], ["Cauchy 列", "Cauchy 准则"])
        self.assertEqual(audit["n_sections_before"], 2)


if __name__ == "__main__":
    unittest.main()

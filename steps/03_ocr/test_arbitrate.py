"""③c 仲裁：分歧挑选与写回是确定性的，模型用假客户端代替。

    python -m unittest steps/03_ocr/test_arbitrate.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import arbitrate as A  # noqa: E402


def _doc(text: str) -> dict:
    return {"regions": [{"id": "r001", "text": text}]}


class FakeClient:
    def __init__(self, answer: dict):
        self.answer = answer
        self.prompts: list[str] = []

    def chat_image(self, prompt, image, max_tokens=None):
        self.prompts.append(prompt)
        return json.dumps(self.answer), {}


class MathTokensTest(unittest.TestCase):
    def test_layout_and_synonyms_are_not_disputes(self):
        self.assertEqual(A.math_tokens(r"$|a_n| \leq |a_n-a_{N+1}|$，"),
                         A.math_tokens(r"$|a_n| \le |a_n - a_{N+1}|$."))
        self.assertEqual(A.math_tokens(r"为 Cauchy 列 $\square$"),
                         A.math_tokens(r"为 Cauchy 列 $\boxed{证}$"))

    def test_digit_and_order_changes_are_disputes(self):
        self.assertNotEqual(A.math_tokens(r"$n=N+2,N+3,\cdots$"),
                            A.math_tokens(r"$n=N+1,N+2,\cdots$"))
        self.assertNotEqual(A.math_tokens(r"$\varlimsup a_n \le \varliminf a_n$"),
                            A.math_tokens(r"$\varliminf a_n \le \varlimsup a_n$"))


class DisputesTest(unittest.TestCase):
    def test_only_same_line_different_math(self):
        p1 = ["特别地，对于 $n=N+2,N+3,\\cdots$，", "于是对于 $n\\geq N+1$，有", "完全不同的一行字"]
        fin = ["特别地，对于 $n=N+1,N+2,\\cdots$，", "于是对于 $n \\ge N+1$，有", "终稿独有的行 $x$"]
        d = A.disputes(p1, fin)
        self.assertEqual([i for i, _, _ in d], [0])


class ArbitrateBoardTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import cv2
        self.tmp = tempfile.TemporaryDirectory()
        self.img = Path(self.tmp.name) / "b.png"
        cv2.imwrite(str(self.img), np.zeros((20, 40, 3), dtype=np.uint8))
        self.p1 = _doc("证：\n特别地，对于 $n=N+2,N+3,\\cdots$，\n再对 $a_n$ 取下极限得 $\\varlimsup a_n \\le \\varliminf a_n$")
        self.fin = _doc("证：\n特别地，对于 $n=N+1,N+2,\\cdots$，\n再对 $a_n$ 取下极限得 $\\varliminf a_n \\le \\varlimsup a_n$")

    def tearDown(self):
        self.tmp.cleanup()

    def test_native_ppt_preserves_full_resolution_and_chalk_zoom(self):
        import numpy as np
        from unittest.mock import Mock, patch
        for native, height, expected in ((True,1080,1080),(True,320,640),(False,1080,2160)):
            client=Mock(cfg={"jpeg_quality":90})
            client.chat_image.return_value=('{}',{})
            source=np.zeros((height,1200,3),dtype=np.uint8)
            with patch.object(A.cv_image_io,"imread",return_value=source):
                A.arbitrate_board(client,self.img,self.p1,self.fin,native_slide=native)
            _,image=client.chat_image.call_args.args
            self.assertEqual(image.shape[0],expected)
            if expected==height:
                self.assertEqual(client.chat_image.call_args.kwargs["jpeg_quality"],95)

    def test_choice_is_written_back_with_audit(self):
        # 第 1 处 A=终稿、B=首轮；第 2 处顺序交替：A=首轮、B=终稿
        client = FakeClient({"1": "B", "2": "B"})
        recs = A.arbitrate_board(client, self.img, self.p1, self.fin, upscale=1.0)
        text = self.fin["regions"][0]["text"].split("\n")
        self.assertEqual(text[1], "特别地，对于 $n=N+2,N+3,\\cdots$，")   # 改回首轮
        self.assertIn("\\varliminf a_n \\le \\varlimsup", text[2])          # 保留终稿
        self.assertEqual([r["changed"] for r in recs], [True, False])
        self.assertEqual(len(self.fin["regions"][0]["arbitration"]), 2)
        self.assertNotIn("讲话", client.prompts[0])

    def test_unusable_answer_keeps_final(self):
        before = self.fin["regions"][0]["text"]
        recs = A.arbitrate_board(FakeClient({"1": "两个都像", "7": "A"}), self.img,
                                 self.p1, self.fin, upscale=1.0)
        self.assertEqual(self.fin["regions"][0]["text"], before)
        self.assertFalse(any(r["changed"] for r in recs))

    def test_no_dispute_no_call(self):
        client = FakeClient({})
        self.assertEqual(A.arbitrate_board(client, self.img, self.fin, self.fin), [])
        self.assertEqual(client.prompts, [])


class SiblingDisputeTest(unittest.TestCase):
    def test_sibling_reading_is_used_when_passes_agree(self):
        wrong = r"再对 $a_n$ 取下极限得 $\varliminf a_n \le \varlimsup a_n + \varepsilon$."
        right = r"再对 $a_n$ 取下极限得 $\varlimsup a_n \le \varliminf a_n + \varepsilon$."
        d = A.disputes([wrong], [wrong], siblings=["无关的一行 $x=1$", right])
        self.assertEqual(d, [(0, wrong, right)])

    def test_loosely_similar_sibling_is_ignored(self):
        d = A.disputes(["由 $\\varepsilon$ 的任意性"], ["由 $\\varepsilon$ 的任意性"],
                       siblings=["由 $\\delta$ 的任意性，取 $N=1$"])
        self.assertEqual(d, [])


if __name__ == "__main__":
    unittest.main()

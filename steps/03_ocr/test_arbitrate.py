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
    def test_same_printed_notation_needs_no_third_image(self):
        for left, right in [
                ("注（$B=1$）", "注 ($B=1$)"), ("– 统计规律", "- 统计规律"),
                (r"$v_p \bar{v} \sqrt{\overline{v^2}}$",
                 r"$v_p \quad \overline{v} \quad \sqrt{\overline{v^2}}$"),
                (r"$\begin{array}{c}x_{1}\\x_{2}\end{array}$",
                 r"$\begin{matrix}x_1\\x_2\end{matrix}$")]:
            self.assertFalse(A.disputes([left], [right]))
        for left, right in [
                (r"$1\quad 2$", "$12$"), ("$a-b$", "$a+b$"),
                (r"$\begin{array}{c}x_{1}\\x_{2}\end{array}$",
                 r"$\begin{matrix}x_1\\x_3\end{matrix}$")]:
            self.assertFalse(A._same_notation(left, right))
        self.assertTrue(A.disputes(["注（$B=1$）"], ["注 ($B=0$)"]))

    def test_local_wrap_needs_all_fragments_and_still_checks_siblings(self):
        row = "液体的质量为$1$千克，温度为$300$开尔文。"
        wrap = ["液体的质量", "为$1$千克，温度为$300$", "开尔文。"]
        self.assertFalse(A.disputes([row, "标签甲"], wrap + ["标签乙"]))
        self.assertFalse(A.disputes(wrap + ["标签乙"], [row, "标签甲"]))
        self.assertTrue(A.disputes(wrap, [row.replace("300", "310")]))
        self.assertTrue(A.disputes(wrap, [row], [row.replace("300", "310")]))
        self.assertFalse(A._reflowed([row], wrap * 2))
        self.assertFalse(A._reflowed([row], wrap[:-1]))
        self.assertFalse(A._reflowed([row], wrap[::-1]))

    def test_identical_equation_moved_between_numbered_descriptions(self):
        one, two = "1) 能量", "2) 约束"
        eq = r" $\frac{1}{T}=\left(\frac{\partial S}{\partial E}\right)_{V,N}$"
        self.assertFalse(A.disputes([one + eq, two], [one, two + eq]))
        self.assertTrue(A.disputes([one + eq, two], [one, two + eq.replace("T", "V")]))
        self.assertTrue(A.disputes([one + eq], [one, two + eq]))
        self.assertTrue(A.disputes([one + eq, two], [two + eq]))

    def test_notation_only_and_real_changes(self):
        for a, b in [(r"$\bar{y} \implies B$", r"$\overline{y} \Longrightarrow B$"),
                     (r"$\bar{\alpha}$", r"$\overline{\alpha}$"),
                     ("> 性质：", "➤性质："), ("- 结论", "• 结论")]:
            self.assertFalse(A.disputes([a], [b]))
        for a, b in [(r"$\bar{y} \implies B$", r"$\overline{y} \implies C$"),
                     (r"$\bar{xy}$", r"$\overline{xy}$"),
                     ("$u > v$", "$u < v$"), ("$x-y$", "$x+y$"),
                     ("$p_1$", "$p_2$"), (r"$\Rightarrow x$", r"$\rightarrow x$")]:
            self.assertEqual(A.disputes([a], [b]), [(0, b, a)])

    def test_decimal_derivative_exponent_and_interval_boundaries(self):
        for left, right in [(r"$x^{n+1}=a$", r"$x^n+1=a$"),
                            (r"$f'(x)=2x$", r"$f(x)=2x$"),
                            (r"$v=0.735R$", r"$v=0735R$"),
                            (r"$I=[0,1)$", r"$I=[0,1]$"),
                            (r"$a_{i+j}+k$", r"$a_{i+j+k}$")]:
            self.assertEqual(A.disputes([left], [right]), [(0, right, left)])
        for left, right in [("（1）热机效率", "(1) 热机效率"),
                            ("（框内文字）给定 $x$ 与 $y$", "给定 $x$ 与 $y$"),
                            (r"$N_{\text{A}}$", r"$N_A$"),
                            (r"$a_{\alpha}x$", r"$a_\alpha x$"),
                            (r"$E_{0}=0$", r"$E_0=0$"),
                            (r"$T_1 \longrightarrow T_2$", r"$T_1 \rightarrow T_2$")]:
            self.assertFalse(A.disputes([left], [right]))

    def test_exact_row_is_reserved_but_duplicate_still_available(self):
        first, second = "$F_1=ma$", "$F_2=ma$"
        self.assertFalse(A.disputes([first], [first, second]))
        self.assertEqual(A.disputes([first, first], [first, second]), [(1, second, first)])

    def test_split_or_reordered_math_labels_do_not_steal_a_different_row(self):
        first = ["(1) $x_a > x_b > x_c$", "(2) $y_a > y_b > y_c$ $y_c=0$",
                 "$y_b=x_b$ $y_a=x_a+z_a$"]
        final = [first[0], "(2) $y_a > y_b > y_c$", "$y_b=x_b$", "$y_c=0$", "$y_a=x_a+z_a$"]
        self.assertFalse(A.disputes(first, final))
        self.assertFalse(A.disputes(final, first))
        axes = ["$a$ —— $b$", "$u_1$ $u_2$ —— $u_3$ —— $u_4$", "$b_3$"]
        split = ["$a$", "$b$", "$u_1$ $u_2$", "$u_3$", "$u_4$", "$b_3$"]
        self.assertFalse(A.disputes(axes, split))
        self.assertFalse(A._regrouped(["$u_1$"], ["$u_1$ + $u_2$"]))
        self.assertFalse(A._regrouped(["$u_1$"], ["$u_1$ $u_2$", "$u_1$"]))
        self.assertFalse(A._regrouped(["$u_1$ $u_3$"], ["$u_1$", "$u_2$"]))

    def test_line_wrap_is_not_a_missing_expression(self):
        one = ["假设区间 $I$ 中有 $n$ 个点，定义函数 $f(x)$。"]
        wrapped = ["假设区间 $I$ 中有 $n$", "个点，定义函数 $f(x)$。"]
        self.assertFalse(A.disputes(one, wrapped))
        self.assertFalse(A.disputes(wrapped, one))
        self.assertTrue(A.disputes(one, [one[0].replace("$n$", "$m$")]))

    def test_different_label_group_is_not_a_replacement(self):
        for a, b in [(r"$T_f$", r"$T_f$ $T_f$"), ("0 $V$", "$V$"),
                     ("$p_1V_1$", "$p_1V_1$ $p_2V_2$")]:
            self.assertFalse(A.disputes([a], [b]))
            self.assertFalse(A.disputes([b], [a]))
        self.assertTrue(A.disputes(["$p_1V_1$"], ["$p_2V_1$"]))

    def test_empty_text_matches_writeback_boundaries(self):
        doc = {"regions": [{"text": "", "latex": "a\nb"}, {"text": "$x$"}]}
        self.assertEqual(A._lines(doc), ["", "$x$"])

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

    def test_parallel_duplicate_boards_share_votes_but_keep_own_line_numbers(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        cache = A._VoteCache()
        client = FakeClient({"1": "B", "2": "B"})
        start = Barrier(3)
        docs = [_doc("\n" * i + self.fin["regions"][0]["text"]) for i in range(3)]

        def run(doc):
            start.wait(timeout=5)
            return A.arbitrate_board(client, self.img, self.p1, doc, cache=cache)

        with ThreadPoolExecutor(max_workers=3) as pool:
            records = list(pool.map(run, docs))
        self.assertEqual(len(client.prompts), 1)
        for i, (doc, recs) in enumerate(zip(docs, records)):
            self.assertEqual([r["line"] for r in recs], [i + 1, i + 2])
            self.assertIn("$n=N+2", doc["regions"][0]["text"])
            self.assertEqual(doc["regions"][0]["arbitration"], recs)

    def test_votes_never_cross_image_prompt_limit_or_run(self):
        from copy import deepcopy
        import cv2

        cache = A._VoteCache()
        client = FakeClient({"1": "A", "2": "B"})
        for changed, tokens, scope in [(False, 200, cache), (True, 200, cache),
                                        (False, 201, cache), (False, 200, A._VoteCache())]:
            p1 = deepcopy(self.p1)
            if changed:
                p1["regions"][0]["text"] = p1["regions"][0]["text"].replace("N+2", "N+4")
            A.arbitrate_board(client, self.img, p1, deepcopy(self.fin), max_tokens=tokens,
                              cache=scope, upscale=1.)
        image = A.cv_image_io.imread(str(self.img))
        image[0, 0, 0] = 1
        cv2.imwrite(str(self.img), image)
        A.arbitrate_board(client, self.img, self.p1, self.fin, max_tokens=200, cache=cache, upscale=1.)
        self.assertEqual(len(client.prompts), 5)

    def test_cli_cache_lives_one_run_and_respects_explicit_sampling(self):
        import api_base
        from unittest.mock import patch

        root = self.img.parent
        p1, fin = root / "pass1", root / "final"
        p1.mkdir()
        fin.mkdir()
        for name in ("first", "second"):
            (root / (name + ".png")).write_bytes(self.img.read_bytes())
            (p1 / (name + ".board_ocr.json")).write_text(json.dumps(self.p1), encoding="utf8")
            (fin / (name + ".board_ocr.json")).write_text(json.dumps(self.fin), encoding="utf8")
        for mode, temperature, expected in [("--no-think", 0, 1), ("--no-think", 0, 1),
                                            ("--think", 0, 2), ("--no-think", 0.3, 2)]:
            client = FakeClient({"1": "A", "2": "B"})
            cfg = {"extra_body": {"temperature": temperature}}
            with patch.object(api_base, "APIClient", return_value=client), \
                    patch.object(api_base, "load_api_config", return_value=cfg):
                self.assertEqual(A.main([str(p1), str(fin), "--images", str(root), mode]), 0)
            self.assertEqual(len(client.prompts), expected)

    def test_failed_or_partial_votes_are_not_shared_even_after_followup(self):
        from copy import deepcopy
        import os
        from unittest.mock import Mock, patch

        cache = A._VoteCache()
        client = Mock()
        client.chat_image.side_effect = [TimeoutError(), ('{"1":"B","9":"A"}', {}),
                                         ('{"2":"B"}', {}), ('{"1":"A","2":"A"}', {})]
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            failed, partial, fresh, shared = [
                A.arbitrate_board(client, self.img, self.p1, deepcopy(self.fin), cache=cache)
                for _ in range(4)]
        self.assertIn("error", failed[0])
        self.assertEqual([r["answer"] for r in partial], ["B", "B"])
        self.assertEqual([r["answer"] for r in fresh], ["A", "A"])
        self.assertEqual(shared, fresh)
        self.assertEqual(client.chat_image.call_count, 4)

    def test_gpu_short_reply_only_retries_missing_disputes(self):
        import os
        from unittest.mock import Mock, patch
        client = Mock()
        client.chat_image.side_effect = [('{"1":"B","2":"?"}', {}), ('{"1":"A","2":"B"}', {})]
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            recs = A.arbitrate_board(client, self.img, self.p1, self.fin, upscale=1.)
        first, second = client.chat_image.call_args_list
        self.assertLess(first.kwargs["max_tokens"], 2048)
        self.assertNotIn("第 1 处", second.args[0])
        self.assertIn("第 2 处", second.args[0])
        self.assertEqual([r["answer"] for r in recs], ["B", "B"])

    def test_missing_arbitration_never_overwrites_a_valid_vote(self):
        import os
        from unittest.mock import Mock, patch
        client = Mock()
        client.chat_image.side_effect = [('{"1":"B"}', {}), TimeoutError()]
        with patch.dict(os.environ, L2T_GPU_ECONOMY="1"):
            recs = A.arbitrate_board(client, self.img, self.p1, self.fin)
        self.assertEqual([r["changed"] for r in recs], [True, False])
        self.assertEqual(client.chat_image.call_count, 2)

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
    def test_ppt_requires_same_page_but_chalk_and_unknown_keep_sibling_check(self):
        page = ["向量空间中的基和线性映射", "$X_1$", "结论：有唯一的零元素"]
        unrelated = ["粒子在不同时间的位置坐标", "$Y_1$", "另一个例题的初始条件"]
        reveal = [page[0], "$Y_1$", page[2], "证明过程"]
        names = [f"b01e01_s{i:02}.board_ocr.json" for i in range(4)]
        snapshot = dict(zip(names, [page, unrelated, reveal, unrelated]))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "boards.json"
            old = A._sibling_lines(snapshot, path)
            self.assertEqual(old[names[0]], unrelated + reveal + unrelated)
            for mode in ("ppt", "classroom"):
                boards = [{"stem": name.split(".")[0], "mode": mode if i < 3 else "classroom"}
                          for i, name in enumerate(names)]
                path.write_text(json.dumps({"boards": boards}), encoding="utf-8")
                siblings = A._sibling_lines(snapshot, path)
                if mode == "ppt":
                    self.assertEqual(siblings[names[0]], reveal)
                    self.assertEqual(siblings[names[3]], [])
                    self.assertEqual(A.disputes(page, page, siblings[names[0]]),
                                     [(1, "$X_1$", "$Y_1$")])
                else:
                    self.assertEqual(siblings, old)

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

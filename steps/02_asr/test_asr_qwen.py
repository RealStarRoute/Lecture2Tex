"""asr_qwen 的纯函数单测（不加载模型、不用 GPU）。

    ~/venvs/asr/bin/python -m unittest steps/02_asr/test_asr_qwen.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asr_qwen as q


@dataclass
class _Item:  # ForcedAligner 的 item：一个汉字或一个西文词
    text: str
    start_time: float
    end_time: float


def _tok(s: str) -> list[str]:
    # 与对齐器同口径的简化版：汉字逐字、西文按词，标点丢掉
    import re
    return re.findall(r"[一-鿿]|[A-Za-z0-9']+", s)


class SplitSentencesTest(unittest.TestCase):
    def test_splits_on_sentence_end(self):
        self.assertEqual(q.split_sentences("好。我们开始了！对吧？"), ["好。", "我们开始了！", "对吧？"])

    def test_long_sentence_breaks_at_commas(self):
        long = "，".join(["这是一段很长的话"] * 8) + "。"
        parts = q.split_sentences(long)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), long)
        self.assertTrue(all(len(p) <= q.SENT_MAX_CHARS + 10 for p in parts))


class SentenceTimesTest(unittest.TestCase):
    def test_times_follow_aligned_items_in_order(self):
        text = "柯西列。必有界。"
        items = [_Item(c, i * 0.5, i * 0.5 + 0.4) for i, c in enumerate("柯西列必有界")]
        segs = q.sentences_with_times(text, items, _tok, offset=100.0, chunk=q.Chunk(100.0, 110.0))
        self.assertEqual([s.text for s in segs], ["柯西列。", "必有界。"])
        self.assertAlmostEqual(segs[0].start, 100.0)
        self.assertAlmostEqual(segs[0].end, 101.4)
        self.assertAlmostEqual(segs[1].start, 101.5)

    def test_missing_items_fall_back_to_chunk_bounds(self):
        segs = q.sentences_with_times("你好。", [], _tok, offset=5.0, chunk=q.Chunk(5.0, 9.0))
        self.assertEqual((segs[0].start, segs[0].end), (5.0, 9.0))


class ContextTest(unittest.TestCase):
    def _ocr(self) -> Path:
        doc = {"lines": [
            {"image": "boards/a.png", "t_start": 100.0, "t_done": 200.0,
             "text": "定义（Cauchy 列）对于数列 $\\{a_n\\}$"},
            {"image": "boards/b.png", "t_start": 2000.0, "t_done": 2100.0,
             "text": "区间套：设 $\\{I_n\\}$ 为一列闭区间"},
        ]}
        f = Path(tempfile.mkdtemp()) / "ocr.json"
        f.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        return f

    def test_local_context_only_includes_nearby_boards(self):
        boards = q.ocr_boards(self._ocr())
        near = q.local_ocr_text(boards, 150.0, 180.0)
        self.assertIn("Cauchy", near)
        self.assertNotIn("区间套", near)

    def test_far_chunk_gets_nearest_board(self):
        boards = q.ocr_boards(self._ocr())
        self.assertIn("区间套", q.local_ocr_text(boards, 2900.0, 2920.0))

    def test_latin_names_get_chinese_transliteration_once(self):
        flat = q.ocr_context(self._ocr())
        self.assertIn("Cauchy（柯西）", flat)
        self.assertEqual(flat.count("（柯西）"), 1)
        self.assertNotIn("\\", flat)          # 公式残渣不进上下文

    def test_load_terms_dedups_and_keeps_order(self):
        f = Path(tempfile.mkdtemp()) / "t.txt"
        f.write_text("集合\n集合\n映射,单射\n集合\n", encoding="utf-8")
        self.assertEqual(q.load_terms(f), ["集合", "映射", "单射"])


class EchoTest(unittest.TestCase):
    """短块上模型会把上下文原样吐出来（data/2 实测 53 段），要认出来重转。"""
    # 自编示例（不用真实课程内容）
    CTX = ("本节课板书：均值定理 设 在 上连续 在 内可导 则存在 使得 导数等于割线斜率\n"
           "术语：连续、可导、导数、区间、端点、割线、斜率、中值、定理、函数、极值、单调、凹凸")

    def test_term_list_echo(self):
        self.assertTrue(q.echoes_context("连续、可导、导数、区间、端点、割线、斜率、中值、定理、函数。", self.CTX))

    def test_board_echo_without_prefix(self):
        self.assertTrue(q.echoes_context("均值定理 设 在 上连续 在 内可导 则存在 使得 导数等于割线斜率", self.CTX))

    def test_prefix_echo(self):
        self.assertTrue(q.echoes_context("本节课板书：", self.CTX))

    def test_short_phrase_read_from_board_is_speech(self):
        for t in ("这就是均值定理。", "它在区间内可导，是吧？", "导数等于割线斜率。"):
            self.assertFalse(q.echoes_context(t, self.CTX), t)

    def test_no_context(self):
        self.assertFalse(q.echoes_context("连续、可导", ""))

    def test_token_budget(self):
        self.assertEqual(q.token_budget(30.0), q.TOKENS_MAX)
        self.assertLess(q.token_budget(1.0), 40)
        # 最快的正常讲话（~10.5 字/秒）不能被截
        for d in (0.8, 3.0, 12.0, 25.0):
            self.assertGreater(q.token_budget(d), 11 * d)


if __name__ == "__main__":
    unittest.main()

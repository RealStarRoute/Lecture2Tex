"""整板 OCR 切行 / 片头垃圾过滤的回归测试（test2 实测）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import ingest  # noqa: E402


class WholeBoardSplitTest(unittest.TestCase):
    def test_real_questions_survive_ocr_placeholder_filter(self):
        board = ingest.BoardInfo("B001", "boards/b00e00_s01.png", 0., 1.)
        for text in ("是否相等？", "x=?", r"\(y=?\)", "由原题的两个条件能否确定其唯一解？"):
            doc = {"regions": [{"text": text}]}
            lines = ingest._region_lines(doc, board, 1., "board.t_done", "B001L")
            self.assertEqual([line.text for line in lines], [text])
        for unknown in ("[?]", "【？】", r"\[?\]", r"$\text{？}$", "[?] 片段", "？？？"):
            doc = {"regions": [{"latex": unknown}]}
            self.assertFalse(ingest._region_lines(doc, board, 1., "board.t_done", "B001L"))

    def test_document_wrapper_and_display_math(self):
        src = r"""\documentclass{article}
\usepackage{amsmath}
\begin{document}

\text{注：前有限覆盖定理：}

\text{闭区间} [a,b] \text{的任意开覆盖都有有限子覆盖。}

\[
E \subseteq \bigcup_{k=1}^n U_{\alpha_k}
\]

\text{紧性：从局部到全局。}

\end{document}"""
        blocks = ingest._split_whole_board(src)
        self.assertEqual(len(blocks), 4)
        self.assertIn("注：", blocks[0])
        self.assertTrue(blocks[2].startswith("\\["))
        self.assertIn("U_{\\alpha_k}", blocks[2])
        self.assertFalse(any("documentclass" in b for b in blocks))

    def test_cases_environment_stays_whole(self):
        src = r"""\text{Prop. 局部有界} \\
\text{(locally bounded)}

\begin{cases}
(1) \ f(x)=x^2 \\
(2) \ f(x)=1/x
\end{cases}"""
        blocks = ingest._split_whole_board(src)
        self.assertEqual(len(blocks), 3)
        self.assertTrue(blocks[-1].startswith("\\begin{cases}"))
        self.assertIn("\\end{cases}", blocks[-1])

    def test_small_region_is_not_whole_board(self):
        doc = {"image_size": [1000, 200]}
        self.assertFalse(ingest._is_whole_board_region({"bbox": [0, 0, 500, 200]}, doc))
        self.assertTrue(ingest._is_whole_board_region({"bbox": [0, 0, 1000, 200]}, doc))

    def test_boilerplate_not_fed_to_units(self):
        doc = {"segments": [
            {"start": 0, "end": 30, "text": "字幕志愿者 杨茜茜"},
            {"start": 30, "end": 60, "text": "谢谢观看"},
            {"start": 60, "end": 90, "text": "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目"},
            {"start": 300, "end": 320, "text": "我们上节讲到有限覆盖定理"},
        ]}
        items, units, *_ = ingest.normalize_asr(doc)
        self.assertEqual(len(items), 1)
        self.assertIn("有限覆盖", units[0].text)


if __name__ == "__main__":
    unittest.main()

r"""部分擦除续页的重复行去除（ingest._drop_carried_lines）。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import ingest
from ingest import BoardInfo, OcrLine


def _line(key: str, text: str, t: float) -> OcrLine:
    return OcrLine(key=key, text=text, latex=None, t=t, t_source="board.t_done",
                   board=None, board_key=None, bbox=None, kind="text",
                   needs_review=False, raw_path="")


class CarriedLinesTest(unittest.TestCase):
    def _boards(self):
        # data/1 面板 1：1#1 写了左半板证明，1#2 擦掉右半板续写，左半板原样留着
        b1 = BoardInfo("B001", "boards/p1_s01.png", 1650.0, 1728.0, panel="1", lines=[
            _line("a1", "Prop Cauchy 列必为有界数列", 1728.0),
            _line("a2", "特别地，对于 $n=N+2,N+3,\\cdots$，", 1728.0),
            _line("a3", "证：", 1728.0)])
        b2 = BoardInfo("B002", "boards/p1_s02.png", 1769.0, 1820.0, panel="1", lines=[
            _line("b1", "Prop $Cauchy$ 列必为有界数列", 1820.0),         # 同一行，写法略异
            _line("b2", "特别地，对于 $n = N+2, N+3, \\cdots$", 1820.0),
            _line("b3", "证：", 1820.0),                                   # 太短，不判重复
            _line("b4", "于是对于 $n\\ge N+1$，有", 1820.0)])                # 新内容
        other = BoardInfo("B003", "boards/p0_s00.png", 900.0, 1830.0, panel="0", lines=[
            _line("c1", "Prop Cauchy 列必为有界数列", 1830.0)])              # 别的面板：不算
        return [b1, b2, other]

    def test_later_copy_on_same_panel_is_dropped(self):
        boards = self._boards()
        dropped = ingest._drop_carried_lines(boards)
        self.assertEqual(sorted(x.key for x in dropped), ["b1", "b2"])
        self.assertEqual([x.key for x in boards[1].lines], ["b3", "b4"])

    def test_first_occurrence_and_other_panels_are_kept(self):
        boards = self._boards()
        ingest._drop_carried_lines(boards)
        self.assertEqual([x.key for x in boards[0].lines], ["a1", "a2", "a3"])
        self.assertEqual([x.key for x in boards[2].lines], ["c1"])

    def test_boards_without_panel_are_untouched(self):
        boards = self._boards()
        for b in boards:
            b.panel = None
        self.assertEqual(ingest._drop_carried_lines(boards), [])

    def test_similarity_upper_bounds_preserve_boundary_and_same_page(self):
        def page(name, *texts):
            return BoardInfo(name, name, 0, 1, panel="1", lines=[
                _line(f"{name}{i}", text, 1) for i, text in enumerate(texts)])
        first = "abcdefghijklmnopqrst"
        second = first[:17] + "123"  # 17/20，恰好 0.85
        a = page("a", first, first)
        b = page("b", second, first[::-1], first)
        b.lines[-1].teaching["writing"] = "new"
        c = page("c", "456" + second[3:])  # 只与被去掉的 b0 相似
        self.assertEqual([x.key for x in ingest._drop_carried_lines([a, b, c])], ["b0", "c0"])
        self.assertEqual([x.key for x in a.lines + b.lines], ["a0", "a1", "b1", "b2"])


if __name__ == "__main__":
    unittest.main()

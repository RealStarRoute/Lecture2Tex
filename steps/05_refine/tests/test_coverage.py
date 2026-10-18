"""互证产物的**内容覆盖**回归测试（2026-10-18 集成实测的教训）。

背景：互证的第一版把 blocks 当「对齐证据」而不是「全课内容」——只输出被
OCR 行命中的 ASR 单元。真实课上 378 段讲稿只有 10 段进 fuse.json（覆盖
7.3%），档1/档2 只见零碎片段，而 14 例合成数据全绿完全没暴露这个问题。

这里用最小合成输入把「并集 + 归属制 + 节窗」三条钉死；任何一条被改回
「取交集」，这些断言立刻变红。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import fuse  # noqa: E402


def _asr(segments):
    return {"segments": [{"start": s, "end": e, "text": t} for s, e, t in segments]}


def _boards():
    return {"boards": [{"image": "boards/b00e00_s00.png", "t_start": 10.0, "t_done": 60.0},
                       {"image": "boards/b00e00_s01.png", "t_start": 70.0, "t_done": 120.0}]}


def _board_ocr(name, regions):
    return {"regions": regions}


class CoverageTest(unittest.TestCase):
    def _run(self, td: Path) -> dict:
        wd = td / "w"
        (wd / "board_ocr").mkdir(parents=True)
        (wd / "asr.json").write_text(json.dumps(_asr([
            # 首块板之前的开场（旧版会整段丢掉）
            (0.0, 9.0, "今天讲柯西准则，先复习一下收敛"),
            (9.5, 20.0, "任意收敛的数列都是柯西列"),
            (21.0, 35.0, "下证任意柯西列都收敛"),
            (36.0, 50.0, "先证明有界性，取伊普西龙等于一"),
            # 第二块板
            (61.0, 80.0, "对于级数我们定义部分和"),
            (81.0, 100.0, "调和级数的部分和不收敛"),
            (101.0, 119.0, "所以它不是柯西列"),
        ]), ensure_ascii=False), encoding="utf-8")
        (wd / "boards.json").write_text(
            json.dumps(_boards(), ensure_ascii=False), encoding="utf-8")
        # 一行板书：只有第 3 段讲稿在词面能对上（其余都对不上）
        (wd / "board_ocr" / "b00e00_s00.board_ocr.json").write_text(json.dumps(
            _board_ocr("b00e00_s00", [
                {"id": "r001", "bbox": [0, 0, 600, 200], "kind": "formula",
                 "latex": r"\[\text{任意柯西列都收敛}\]",
                 "text": r"\[\text{任意柯西列都收敛}\]", "source": "spotting"},
            ]), ensure_ascii=False), encoding="utf-8")
        (wd / "board_ocr" / "b00e00_s01.board_ocr.json").write_text(json.dumps(
            _board_ocr("b00e00_s01", []), ensure_ascii=False), encoding="utf-8")
        fuse.run(str(wd), profile="stub", video="t.mp4", outdir=str(td / "out" / "w"))
        return json.loads((td / "out" / "w" / "fuse.json").read_text(encoding="utf-8"))

    def test_all_speech_reaches_blocks(self):
        """并集：窗内所有 ASR 单元都必须出现在某个节的 blocks 里。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            speech = [b for s in doc["sections"] for b in s["blocks"]
                      if b.get("kind") == "speech"]
            self.assertEqual(len(speech), 7, "7 段讲稿应全部进产物")
            joined = "".join(b["text"] for b in speech)
            self.assertIn("今天讲柯西准则", joined, "首块板之前的开场不能丢")
            self.assertIn("所以它不是柯西列", joined, "末块板之后的收尾不能丢")

    def test_no_duplicate_units(self):
        """归属制：同一 ASR 单元只能进一节（相邻节窗口重叠也要去重）。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            ids = [b.get("src") for s in doc["sections"] for b in s["blocks"]
                   if b.get("kind") == "speech"]
            self.assertEqual(len(ids), len(set(ids)), f"重复来源：{ids}")

    def test_section_spans_not_collapsed(self):
        """节跨度取节窗口，不能因为块少就塌成一个点。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            for s in doc["sections"]:
                self.assertGreater(s["t_end"], s["t_start"],
                                   f"节{s['id']} 跨度塌成 {s['t_start']}")

    def test_title_not_placeholder(self):
        """没有标题行时退化成首行内容，不能全是「第N节」。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            titles = [s["title"] for s in doc["sections"]]
            self.assertTrue(any(not t.startswith("第") for t in titles), titles)

    def test_block_carries_board_and_bbox(self):
        """block 必须带来源板与 bbox（档2 批注 / ⑥ 嵌图要用）。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            ocr = [b for s in doc["sections"] for b in s["blocks"]
                   if b.get("kind") != "speech"]
            self.assertTrue(ocr)
            for b in ocr:
                self.assertEqual(b.get("board"), "boards/b00e00_s00.png")
                self.assertEqual(b.get("bbox"), [0, 0, 600, 200])

    def test_coverage_counts_reported(self):
        """每节要报 coverage（窗内单元 / 命中 / 进块），缺内容不能静默。"""
        with tempfile.TemporaryDirectory() as td:
            doc = self._run(Path(td))
            cov = [s["coverage"] for s in doc["sections"]]
            self.assertEqual(sum(c["block_units"] for c in cov), 7)
            self.assertEqual(sum(c["window_units"] for c in cov), 7)


if __name__ == "__main__":
    unittest.main()

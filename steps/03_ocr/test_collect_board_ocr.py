"""collect_board_ocr：重跑 ① 后板数变少，必须忽略旧板的 .board_ocr.json。

背景：data/3 重扫后从 121 张板变成 48 张，但 board_ocr/ 里旧文件还在；
收集器原来按目录里所有文件汇总，ocr.json 被写成 121 板，下游互证对不上。
这里用临时目录复现，断言只汇总 boards.json 里仍存在的板。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_board_ocr  # noqa: E402


def board(stem: str) -> dict:
    return {"stem": stem, "image": f"boards/{stem}.png",
            "t_start": 1.0, "t_done": 2.0}


def ocr_doc(stem: str) -> dict:
    return {"schema_version": 1, "model": "m", "mode": "whole", "task": "board",
            "regions": [{"id": "r001", "bbox": [0, 0, 10, 10],
                         "kind": "formula", "latex": f"\\[{stem}\\]",
                         "text": stem, "source": "api"}]}


class PlaceholderTest(unittest.TestCase):
    def test_question_is_content_in_both_text_and_latex_regions(self):
        content = ["如图所示，初始状态由两个参数给出。试求末态？\n再说明理由。",
                   "前面的条件相同，第二次测量会如何?", "是否相等？", "x=?", r"\(y=?\)"]
        placeholders = ["[?]", "【？】", r"\[?\]", r"$\text{？}$", "[?] 片段", "？？？"]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "board_ocr").mkdir()
            stem = "b00e00_s01"
            (d / "boards.json").write_text(json.dumps({"boards":[board(stem)]}), encoding="utf-8")
            doc = ocr_doc(stem)
            original = doc["regions"][0]
            doc["regions"] = [
                dict(original, id=f"r{i}", text=value if i%2 == 0 else "", latex=value if i%2 else None)
                for i,value in enumerate(content+placeholders)]
            (d / "board_ocr" / f"{stem}.board_ocr.json").write_text(json.dumps(doc), encoding="utf-8")
            self.assertEqual(collect_board_ocr.main([str(d)]), 0)
            actual = json.loads((d / "ocr.json").read_text(encoding="utf-8"))
            self.assertEqual([r["text"] for r in actual["lines"]], content)

    def test_placeholder_only_region_is_not_board_text(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td); (d / "board_ocr").mkdir()
            (d / "boards.json").write_text(json.dumps(
                {"boards": [board("b00e00_s00")]}), encoding="utf-8")
            doc = ocr_doc("b00e00_s00")
            doc["regions"][0]["latex"] = None
            doc["regions"][0]["text"] = "[?]"
            (d / "board_ocr" / "b00e00_s00.board_ocr.json").write_text(
                json.dumps(doc), encoding="utf-8")
            self.assertEqual(collect_board_ocr.main([str(d)]), 0)
            out = json.loads((d / "ocr.json").read_text(encoding="utf-8"))
            self.assertEqual(out["n_regions"], 0)


class StaleBoardTest(unittest.TestCase):
    def test_ignores_files_for_boards_no_longer_in_boards_json(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "board_ocr").mkdir()
            # 当前只剩 b00e00_s00 和 b00e00_s01；b00e01_s00 是上一轮的旧板
            (d / "boards.json").write_text(json.dumps(
                {"video": "x.mp4", "boards": [board("b00e00_s00"), board("b00e00_s01")]}),
                encoding="utf-8")
            for stem in ("b00e00_s00", "b00e00_s01", "b00e01_s00"):
                (d / "board_ocr" / f"{stem}.board_ocr.json").write_text(
                    json.dumps(ocr_doc(stem), ensure_ascii=False), encoding="utf-8")

            rc = collect_board_ocr.main([str(d)])
            self.assertEqual(rc, 0)
            out = json.loads((d / "ocr.json").read_text(encoding="utf-8"))
            self.assertEqual(out["n_boards"], 2)
            self.assertEqual(out["n_regions"], 2)
            images = {line["image"] for line in out["lines"]}
            self.assertNotIn("boards/b00e01_s00.png", images)


if __name__ == "__main__":
    unittest.main()

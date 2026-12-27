"""⑤ 内嵌图的单元测试：图片时间只作兜底，定位以 ASR 证据为主。

钉住四件事：
1. 板窗口里有 ASR 单元时，图块时间取该单元（不是图片自带的 t_picked）；
2. 图落在**该 ASR 单元所属的那一节**，不是按图片时间就近猜；
3. 没有语音时才退到板的 t_done；连板都没有才进「未定位」附录；
4. 重复跑幂等，不叠加图块。
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import figures as F  # noqa: E402


def _bundle(units):
    return SimpleNamespace(
        boards=[SimpleNamespace(image="boards/b1.png", t_start=0.0, t_done=40.0),
                SimpleNamespace(image="boards/b2.png", t_start=50.0, t_done=95.0)],
        asr_units=[SimpleNamespace(id=uid, start=a, end=b, text="")
                   for uid, a, b in units],
    )


def _fuse() -> dict:
    return {
        "meta": {"video": "t.mp4", "duration": 100.0},
        "sections": [
            {"id": 1, "title": "第一节", "t_start": 0.0, "t_end": 50.0,
             "boards": ["boards/b1.png"], "blocks": [
                 {"kind": "speech", "text": "开场", "src": "asr:u0001",
                  "sources": ["asr:u0001"], "t": 10.0, "t_span": [10.0, 12.0],
                  "time_quality": "unit"},
             ]},
            {"id": 2, "title": "第二节", "t_start": 50.0, "t_end": 100.0,
             "boards": ["boards/b2.png"], "blocks": [
                 {"kind": "speech", "text": "后半段", "src": "asr:u0002",
                  "sources": ["asr:u0002"], "t": 80.0, "t_span": [80.0, 82.0],
                  "time_quality": "unit"},
             ]},
        ],
        "warnings": [],
    }


def _pictures(extra=None) -> dict:
    return {"pictures": [
        {"id": 7, "image": "pictures/f7.png", "source_image": "boards/b2.png",
         "bbox_native": [1, 2, 3, 4], "type": "diagram", "figure": True,
         "t_picked": 5.0, **(extra or {})},
    ]}


class FigureTimingTest(unittest.TestCase):
    def _run(self, units, pictures=None, fuse=None):
        td = tempfile.TemporaryDirectory()
        wd = Path(td.name)
        (wd / "pictures.json").write_text(
            json.dumps(pictures or _pictures(), ensure_ascii=False), encoding="utf-8")
        fuse = fuse or _fuse()
        warnings = []
        stats = F.attach_figures(fuse["sections"], _bundle(units),
                                 wd / "pictures.json", warnings)
        return td, fuse, stats, warnings

    def test_asr_time_wins_over_picture_time(self):
        td, fuse, stats, warnings = self._run([("u0001", 10.0, 12.0),
                                               ("u0002", 80.0, 82.0)])
        with td:
            self.assertEqual(stats["placed"], 1)
            fig = [b for s in fuse["sections"] for b in s["blocks"]
                   if b["kind"] == "figure"][0]
            self.assertEqual(fig["t"], 80.0)
            self.assertEqual(fig["t_source"], "asr")
            self.assertEqual(fig["time_evidence"], "u0002")
            self.assertEqual(fig["picture_t"], 5.0)
            # 该图进了 u0002 所在的第 2 节，而不是按 t_picked=5 落到第 1 节
            sec2 = [s for s in fuse["sections"] if s["id"] == 2][0]
            self.assertTrue(any(b["kind"] == "figure" for b in sec2["blocks"]))
            self.assertTrue(any(w["code"] == "figure_time_from_asr" for w in warnings))

    def test_board_time_fallback_without_asr(self):
        td, fuse, stats, _ = self._run([])
        with td:
            fig = [b for s in fuse["sections"] for b in s["blocks"]
                   if b["kind"] == "figure"][0]
            self.assertEqual(fig["t"], 95.0)
            self.assertEqual(fig["time_quality"], "board_only")
            self.assertEqual(fig["t_source"], "board")

    def test_unknown_board_goes_to_appendix(self):
        pics = _pictures({"source_image": "boards/unknown.png"})
        td, fuse, stats, _ = self._run([("u0002", 80.0, 82.0)], pictures=pics)
        with td:
            self.assertEqual(stats["appendix"], 1)
            app = [s for s in fuse["sections"] if s["title"] == F.APPENDIX_TITLE]
            self.assertEqual(len(app), 1)

    def test_idempotent(self):
        units = [("u0002", 80.0, 82.0)]
        td, fuse, stats, _ = self._run(units)
        with td:
            n1 = sum(1 for s in fuse["sections"] for b in s["blocks"]
                     if b["kind"] == "figure")
            stats2 = F.attach_figures(
                fuse["sections"], _bundle(units), Path(td.name) / "pictures.json", [])
            n2 = sum(1 for s in fuse["sections"] for b in s["blocks"]
                     if b["kind"] == "figure")
            self.assertEqual(n1, n2)
            self.assertEqual(stats2["removed_previous"], n1)

    def test_no_pictures_is_noop(self):
        with tempfile.TemporaryDirectory() as td:
            stats = F.attach_figures(_fuse()["sections"], _bundle([]),
                                     Path(td) / "pictures.json", [])
            self.assertEqual(stats["figures"], 0)


class FigureAnchorTest(unittest.TestCase):
    """④b 给了锚点（所配板书行）时：跟着那一行走，带上说明与纸面图。"""

    def test_caption_respects_edits_and_preserves_whole_anchor(self):
        raw = "测量结果" + "、".join(rf"$k_{i}=\frac{{a_{i}}}{{b_{i}}}$" for i in range(7))
        pic = {"caption": raw[:80], "refine": {"answer": {"caption": raw}}}
        self.assertEqual(F._caption(pic), "板书：" + raw)
        self.assertEqual(F._caption(dict(pic, caption="另一张图")), "板书：另一张图")
        self.assertEqual(F._caption(dict(anchor_text=raw)), "板书：" + raw)
        self.assertEqual(F._caption(dict(anchor_text=raw[:120], refine={"answer":{"anchor":raw}})), "板书：" + raw)

    def _fuse_with_line(self):
        fuse = _fuse()
        # 板 b2 的例题行被 ⑤ 分进了第一节（板窗口时间会把图猜到第二节）
        fuse["sections"][0]["blocks"].append(
            {"kind": "text", "text": "(2) $f(x)=\\frac{1}{x}$ 在 $(0,1)$ 上局部有界",
             "src": "ocr:B002L003", "sources": ["ocr:B002L003"], "t": 30.0,
             "t_span": [30.0, 33.0], "board": "boards/b2.png"})
        return fuse

    def test_anchor_line_decides_section(self):
        pics = _pictures({"anchor_text": "(2) f(x) = \\frac{1}{x} 在 (0, 1) 上局部有界",
                          "caption": "函数 $y=1/x$ 的图像",
                          "image_clean": "pictures/f7_clean.png"})
        td, fuse, stats, _ = TestHelper._run(self, [("u0002", 80.0, 82.0)], pics,
                                             self._fuse_with_line())
        with td:
            fig = [b for b in fuse["sections"][0]["blocks"] if b["kind"] == "figure"]
            self.assertEqual(len(fig), 1)
            self.assertEqual(fig[0]["anchor_src"], "ocr:B002L003")
            self.assertEqual(fig[0]["t"], 30.0)
            self.assertEqual(fig[0]["text"], "板书：函数 $y=1/x$ 的图像")
            self.assertEqual(fig[0]["image_clean"], "pictures/f7_clean.png")
            self.assertEqual(stats.get("anchored"), 1)

    def test_unmatched_anchor_falls_back_to_time(self):
        pics = _pictures({"anchor_text": "完全无关的一行字，没有出现在板书里"})
        td, fuse, stats, _ = TestHelper._run(self, [("u0002", 80.0, 82.0)], pics,
                                             self._fuse_with_line())
        with td:
            self.assertFalse(stats.get("anchored"))
            self.assertTrue(any(b["kind"] == "figure" for b in fuse["sections"][1]["blocks"]))


TestHelper = FigureTimingTest


if __name__ == "__main__":
    unittest.main()

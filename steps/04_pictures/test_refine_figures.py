"""④b 精修的确定性部分：补框、纸面化、TikZ 白名单、整张图的精修流程（假客户端）。

    python -m unittest steps/04_pictures/test_refine_figures.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import refine_figures as R  # noqa: E402

BG = (70, 90, 60)        # 绿板
CHALK = (235, 235, 235)


def _board() -> np.ndarray:
    img = np.full((120, 300, 3), BG, np.uint8)
    cv2.line(img, (40, 60), (160, 60), CHALK, 2)          # 数轴
    cv2.line(img, (100, 55), (100, 82), CHALK, 2)         # 刻度+标签，伸出候选框下沿
    cv2.putText(img, "TEXT ROW", (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, CHALK, 1)
    return img


class ParseMathTest(unittest.TestCase):
    def test_latex_escapes_preserve_existing_and_reject_partial(self):
        data = R.parse_json(r'{"is_figure":true,"caption":"\alpha \\beta \frac{1}{2}"}')
        self.assertEqual(data["caption"], r"\alpha \beta \frac{1}{2}")
        for raw in (r'{"caption":"角 $\theta$ 与 $\frac{\rho}{\beta}$"}',
                    r'{"caption":"角 $\\theta$ 与 $\\frac{\\rho}{\\beta}$"}'):
            self.assertEqual(R.parse_json(raw)["caption"], r"角 $\theta$ 与 $\frac{\rho}{\beta}$")
        self.assertEqual(R.parse_json(r'{"caption":"a\nb\u4e00"}')["caption"], "a\nb一")
        self.assertIsNone(R.parse_json(r'{"caption":"\alpha", "is_figure":'))


class GrowBoxTest(unittest.TestCase):
    def test_stroke_cut_by_box_edge_is_pulled_in(self):
        box = R.grow_box(_board(), [30, 40, 170, 72])
        self.assertGreaterEqual(box[3], 80)               # 刻度被收进来
        self.assertLess(box[3], 100)                      # 下一行正文没被收

    def test_box_inside_ink_is_unchanged(self):
        self.assertEqual(R.grow_box(_board(), [30, 30, 170, 90])[:3], [30, 30, 170])


class PaperTest(unittest.TestCase):
    def test_chalk_becomes_dark_on_white(self):
        paper = R.chalk_to_paper(_board()[30:90, 30:170], scale=2)
        self.assertEqual(paper.shape, (120, 280))
        self.assertGreater(np.median(paper), 240)         # 底是白的
        self.assertLess(paper[60, 140], 80)               # 数轴是黑的（60*2/2=60 行）


class TikzWhitelistTest(unittest.TestCase):
    def test_only_plain_tikzpicture_passes(self):
        ok = "前言\n\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture}\n后记"
        self.assertEqual(R.clean_tikz(ok),
                         "\\begin{tikzpicture}\\draw (0,0)--(1,1);\\end{tikzpicture}")
        for bad in ("\\begin{tikzpicture}\\input{x}\\end{tikzpicture}",
                    "\\begin{tikzpicture}\\immediate\\write18{rm}\\end{tikzpicture}",
                    "\\begin{tikzpicture}\\usetikzlibrary{calc}\\end{tikzpicture}",
                    "没有图"):
            self.assertIsNone(R.clean_tikz(bad), bad)


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []
        self.usage = {"requests": 0}

    def chat(self, messages, max_tokens=None):
        self.prompts.append(messages[0]["content"][0]["text"])
        self.usage["requests"] += 1
        return self.answers.pop(0), {"completion_tokens": 10}


class RefineOneTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.v = Path(self.tmp.name)
        (self.v / "boards").mkdir()
        (self.v / "pictures").mkdir()
        cv2.imwrite(str(self.v / "boards" / "b1.png"), _board())
        self.pic = {"id": 1, "image": "pictures/fig_0001.png",
                    "source_image": "boards/b1.png", "bbox_native": [30, 40, 170, 72]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_hd_slide_not_upsampled_twice(self):
        from unittest.mock import patch
        page = np.full((1080, 1432, 3), 250, dtype=np.uint8)
        cv2.imwrite(str(self.v / "boards" / "b1.png"), page)
        pic = dict(self.pic, board_mode="ppt", bbox_native=[100,120,1200,800])
        for flag, shape in (("1", (round(1080*960/1432),960,3)), ("0", (2160,2864,3))):
            with patch.dict(R.os.environ,L2T_GPU_ECONOMY=flag), patch.object(
                    R, "ask", return_value={"is_figure": True}) as ask:
                R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
                full, detail = ask.call_args.args[2]
                self.assertEqual(full.shape,shape)
                self.assertGreaterEqual(detail.shape[1],1100)
                if flag=="1":
                    self.assertLessEqual(max(detail.shape),1600)

    def test_caption_anchor_and_clean_image(self):
        ans = json.dumps({"is_figure": True, "caption": "数轴示意图", "anchor": "例 (0,1)"})
        out = R.refine_one(FakeClient(["好的：" + ans]), self.v, self.pic,
                           tikz=False, tectonic=None, max_tokens=100)
        self.assertEqual(out["caption"], "数轴示意图")
        self.assertEqual(out["anchor_text"], "例 (0,1)")
        self.assertTrue((self.v / out["image_clean"]).is_file())
        self.assertIn("bbox_refined", out)

    def test_bad_json_retried_and_single_not_figure_is_rechecked(self):
        client = FakeClient(["思考到一半", json.dumps({"is_figure": False}),
                             json.dumps({"is_figure": True, "caption": "数轴"})])
        out = R.refine_one(client, self.v, self.pic, tikz=False, tectonic=None,
                           max_tokens=100)
        self.assertEqual(client.usage["requests"], 3)
        self.assertNotIn("figure", out)                    # 复问说是图 → 保留
        self.assertEqual(out["caption"], "数轴")
        self.assertNotIn("error", out["refine"])

    def test_two_not_figure_answers_reject(self):
        client = FakeClient([json.dumps({"is_figure": False})] * 2)
        out = R.refine_one(client, self.v, self.pic, tikz=False, tectonic=None,
                           max_tokens=100)
        self.assertIs(out["figure"], False)


if __name__ == "__main__":
    unittest.main()

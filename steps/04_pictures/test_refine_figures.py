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
    def test_bounded_restoration(self):
        box = [120, 80, 300, 250]
        self.assertEqual(R.full_figure_box([100, 160, 320, 550], box, 1000, 500),
                         [95, 75, 325, 280])
        for bad in (None, [0, 0, 1000, 1000], [500, 200, 550, 300], [120,160,300,500]):
            self.assertIsNone(R.full_figure_box(bad, box, 1000, 500))

    def test_model_rect_cannot_absorb_sibling(self):
        self.assertIsNone(R.full_figure_box([100,160,380,550], [120,80,300,250],1000,500,
                                            [[310,100,380,240]]))

    def test_sibling_fragment_can_only_be_removed_across_full_gutter(self):
        page=np.full((300,500,3),240,np.uint8)
        cv2.rectangle(page,(50,80),(180,240),(0,0,0),2)
        cv2.rectangle(page,(250,80),(420,240),(0,0,0),2)
        original=[30,60,270,260]
        siblings=[[220,60,440,260]]
        rect=R.complete_diagram_box(page, original, siblings)
        self.assertIsNotNone(rect)
        self.assertLess(rect[2],250)
        self.assertGreater(rect[2],180)
        cv2.line(page,(180,140),(250,140),(0,0,0),2)
        # A joining line is evidence against splitting.
        self.assertIsNone(R.complete_diagram_box(page, original, siblings))

    def test_repeated_projection_cannot_cross_first_blank_gutter(self):
        page=np.full((500,600,3),240,np.uint8)
        cv2.rectangle(page,(130,90),(420,440),(0,0,0),2)
        cv2.rectangle(page,(210,446),(240,462),(0,0,0),-1)
        cv2.rectangle(page,(0,471),(599,498),(0,0,0),-1)
        rect=R.complete_diagram_box(page,[105,75,380,405])
        self.assertGreater(rect[3],462)
        self.assertLessEqual(rect[3],471)
        self.assertGreater(rect[0],0)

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
    def test_parallel_ocr_uses_only_available_current_board(self):
        import os
        with tempfile.TemporaryDirectory() as folder:
            v = Path(folder)
            first, final = [v / d / "a.board_ocr.json" for d in ("board_ocr_pass1", "board_ocr")]
            first.parent.mkdir()
            final.parent.mkdir()
            def write(path, t, text):
                path.write_text(text, encoding="utf8")
                os.utime(path, (t, t))
            write(v / "a.png", 100, "")
            write(first, 200, '{"regions":[{"text":"首轮"}]}')
            self.assertEqual(R.board_ocr_lines(v, "a.png"), ["首轮"])
            for t, body in [(150, '{"regions":[{"text":"旧终稿"}]}'), (250, '{"regions":[')]:
                write(final, t, body)
                self.assertEqual(R.board_ocr_lines(v, "a.png"), ["首轮"])
            write(final, 300, '{"regions":[{"text":"终稿"}]}')
            self.assertEqual(R.board_ocr_lines(v, "a.png"), ["终稿"])
            from unittest.mock import patch
            with patch.dict(os.environ, L2T_FIGURE_FIRST_ONLY="1"):
                self.assertEqual(R.board_ocr_lines(v, "a.png"), ["首轮"])
            write(v / "a.png", 400, "")
            self.assertEqual(R.board_ocr_lines(v, "a.png"), [])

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

    def test_severed_axis_and_bad_locator(self):
        page = np.full((400,640,3),245,np.uint8)
        cv2.line(page,(65,50),(65,300),(0,0,0),2)
        cv2.line(page,(65,300),(505,300),(0,0,0),2)
        cv2.putText(page,"1000",(480,323),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,0),2)
        cv2.imwrite(str(self.v/"boards"/"b1.png"),page)
        pic = dict(self.pic,board_mode="ppt",bbox_native=[40,60,350,335])
        answer = {"is_figure":True,"complete":False,"role":"数据"}
        result = R.refine_one(FakeClient([json.dumps(answer)]),self.v,pic,tikz=False,tectonic=None,max_tokens=300)
        l,t,r,b = result["bbox_refined"]
        self.assertGreater(r,521)
        self.assertLess(t,50)
        np.testing.assert_array_equal(cv2.imread(str(self.v/result["image_clean"])),page[t:b,l:r])
        self.assertIsNone(R.complete_diagram_box(page,pic["bbox_native"],[[360,65,525,340]]))
        answer["role"]="装饰"
        result=R.refine_one(FakeClient([json.dumps(answer)]),self.v,pic,tikz=False,tectonic=None,max_tokens=300)
        self.assertFalse(result["figure"])

    def test_hd_slide_not_upsampled_twice(self):
        from unittest.mock import patch
        page = np.full((1080, 1432, 3), 250, dtype=np.uint8)
        cv2.imwrite(str(self.v / "boards" / "b1.png"), page)
        pic = dict(self.pic, board_mode="ppt", bbox_native=[100,120,1300,800])
        for flag, shape in (("1", (round(1080*960/1432),960,3)), ("0", (2160,2864,3))):
            with patch.dict(R.os.environ,L2T_GPU_ECONOMY=flag), patch.object(
                    R, "ask", return_value={"is_figure": True}) as ask:
                R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
                full, detail = ask.call_args.args[2]
                self.assertEqual(full.shape,shape)
                self.assertGreaterEqual(detail.shape[1],1200)
                if flag=="1":
                    x, y, right, bottom = pic["bbox_native"]
                    self.assertEqual(max(detail.shape), max(1120, right-x, bottom-y))

    def test_caption_anchor_and_clean_image(self):
        ans = json.dumps({"is_figure": True, "caption": "数轴示意图", "anchor": "例 (0,1)"})
        out = R.refine_one(FakeClient(["好的：" + ans]), self.v, self.pic,
                           tikz=False, tectonic=None, max_tokens=100)
        self.assertEqual(out["caption"], "数轴示意图")
        self.assertEqual(out["anchor_text"], "例 (0,1)")
        self.assertTrue((self.v / out["image_clean"]).is_file())
        self.assertIn("bbox_refined", out)

    def test_keep_complete_math_and_units_in_long_caption_and_anchor(self):
        description = r"图中三个向量 " + "、".join(
            rf"$\vec{{v}}_{i}={i}\,\mathrm{{m\,s^{{-1}}}}$" for i in range(1,4))
        anchor = "求三个向量的模，已知" + description + r"，取 $t=1\,\mathrm{s}$。"
        answer = {"is_figure": True, "caption": description, "anchor": anchor}
        out = R.refine_one(FakeClient([json.dumps(answer)]), self.v, self.pic,
                           tikz=False, tectonic=None, max_tokens=256)
        self.assertGreater(len(description), 80)
        self.assertGreater(len(anchor), 120)
        self.assertEqual(out["caption"], description)
        self.assertEqual(out["anchor_text"], anchor)

    def test_question_caption_follows_saved_crop_and_preserves_original_answer(self):
        from unittest.mock import patch
        page = np.full((600, 920, 3), 237, np.uint8)
        page[210:450, 140:144] = 25
        page[430:434, 133:810] = 25
        page[253:451, 333:721] = (190, 215, 201)
        R.cv_image_io.imwrite(self.v / self.pic["source_image"], page)
        anchor = "两条路线的长度如图，哪条更短？"
        answer = dict(is_figure=True, caption="一条折线。", anchor=anchor)
        pic = dict(self.pic, source="trained-diagram", board_mode="ppt", bbox_native=[120,250,380,455])
        with patch.object(R, "board_ocr_lines", return_value=[anchor, "x=25, y=30"]), \
                patch.object(R, "ask", return_value=answer) as ask:
            out = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
            ask.assert_called_once()
            self.assertEqual(out["caption"], "两条路线的长度及课件标注。")
            self.assertEqual(out["anchor_text"], anchor)
            self.assertEqual(out["refine"]["answer"], answer)
            recovered = R.cv_image_io.imread(self.v / out["image_clean"])
            np.testing.assert_array_equal(recovered, page[209:456, 120:815])
            with patch.object(R.cv_image_io, "imwrite", return_value=False):
                fallback = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
            self.assertEqual(fallback["caption"], answer["caption"])
            self.assertNotIn("image_clean", fallback)

    def test_cropped_endpoint_uses_verified_heading_and_keeps_raw_answer(self):
        from unittest.mock import patch
        page = np.full((650, 860, 3), 235, np.uint8)
        page[85:215, 420:790] = 155
        page[366:496, 420:790] = 135
        page[195:419, 537:544] = 15
        R.cv_image_io.imwrite(self.v / self.pic["source_image"], page)
        caption = r"文件复制示意图：磁盘 $A$ 写入 $C$，再从 $B$ 读取。"
        answer = {"is_figure": True, "caption": caption}
        pic = dict(self.pic, source="trained-diagram", board_mode="ppt", bbox_native=[400,72,810,401])
        with patch.object(R, "board_ocr_lines", return_value=["文件复制"]), \
                patch.object(R, "ask", return_value=answer) as ask:
            out = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
            ask.assert_called_once()
            self.assertEqual(out["caption"], "文件复制示意图。")
            self.assertEqual(out["refine"]["answer"]["caption"], caption)
            recovered = R.cv_image_io.imread(self.v / out["image_clean"])
            np.testing.assert_array_equal(recovered, page[72:501, 400:810])
            pic["bbox_native"][3] = 510
            out = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
            self.assertEqual(out["caption"], caption)
            self.assertNotIn("image_clean", out)

    def test_chart_context_derivative_preserves_source_and_recovers_axis(self):
        from unittest.mock import patch
        page = np.full((600, 860, 3), 235, np.uint8)
        cv2.rectangle(page, (130, 110), (660, 395), (0, 0, 0), 2)
        cv2.putText(page, "2014  2016", (280, 425), cv2.FONT_HERSHEY_SIMPLEX, .65, 0, 2)
        page[430:448, 305:315] = 0
        page[430:448, 330:340] = 0
        page[462:475, 300:500] = 0
        pic = dict(self.pic, source="trained-diagram", board_mode="ppt", bbox_native=[90, 80, 750, 440])
        R.cv_image_io.imwrite(self.v / pic["source_image"], page)
        raw = self.v / pic["image"]
        raw.write_bytes(b"preserve")
        with patch.object(R, "board_ocr_lines", return_value=["器件功耗演化"]), \
                patch.object(R, "ask", return_value={"is_figure": True, "caption": "器件功耗演化折线图"}) as ask:
            out = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
        ask.assert_called_once()
        self.assertEqual(raw.read_bytes(), b"preserve")
        self.assertEqual(pic["bbox_native"], [90, 80, 750, 440])
        self.assertEqual(out["bbox_refined"], [90, 80, 750, 452])
        recovered = R.cv_image_io.imread(self.v / out["image_clean"])
        np.testing.assert_array_equal(recovered, page[80:452, 90:750])

    def test_editor_locator_keeps_slide_and_detail_pixels_and_unique_anchor_lines(self):
        from unittest.mock import patch
        page = np.full((1064, 1920, 3), 212, np.uint8)
        page[:48] = (50, 60, 160)
        page[161:981, 533:1625] = 190
        page[162:980, 534:1624] = 235
        page[360:461, 542:1618] = 0
        page[610:700, 790:960] = (188, 81, 2)
        cv2.imwrite(str(self.v / "boards/b1.png"), page)
        pic = dict(self.pic, board_mode="ppt", bbox_native=[568, 300, 1540, 815])
        with patch.dict(R.os.environ, L2T_GPU_ECONOMY="1"), \
                patch.object(R, "board_ocr_lines", return_value=["标题一", "标题一", "标题二"]), \
                patch.object(R, "ask", return_value={"is_figure": True, "anchor": "标题一"}) as ask:
            expected = R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100)
            prompt = ask.call_args.args[1]
            locator, detail = ask.call_args.args[2]
            self.assertIn("仅描述图二可见内容", prompt)
            self.assertEqual(prompt.count("标题一"), 1)
            self.assertIn("标题二", prompt)
            self.assertNotIn("figure_source", prompt)
            self.assertEqual(expected["figure_source"], "ppt")
            self.assertEqual(expected["anchor_text"], "标题一")
            with patch.object(R, "_slide_locator", side_effect=lambda board, ctx, box, ratio: ctx):
                self.assertEqual(R.refine_one(None, self.v, pic, tikz=False, tectonic=None, max_tokens=100), expected)
            full, uncropped = ask.call_args.args[2]
        np.testing.assert_array_equal(locator, full[76:495, 262:817])
        np.testing.assert_array_equal(detail, uncropped)
        expected_detail = cv2.resize(page[300:815, 568:1540], None, fx=1120/972, fy=1120/972, interpolation=cv2.INTER_CUBIC)
        np.testing.assert_array_equal(detail, expected_detail)
        self.assertIs(R._slide_locator(page, full, [45, 300, 600, 800], .5), full)
        page[:48] = 122
        self.assertIs(R._slide_locator(page, full, pic["bbox_native"], .5), full)

    def test_bad_json_retried_and_single_not_figure_is_rechecked(self):
        client = FakeClient(["思考到一半", json.dumps({"is_figure": False}),
                             json.dumps({"is_figure": True, "caption": "数轴"})])
        out = R.refine_one(client, self.v, self.pic, tikz=False, tectonic=None,
                           max_tokens=100)
        self.assertEqual(client.usage["requests"], 3)
        self.assertTrue(out["refine"]["answer"]["is_figure"])
        self.assertFalse(out["refine"]["initial_answer"]["is_figure"])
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

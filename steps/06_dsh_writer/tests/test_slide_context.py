"""公式分支完整性检查只使用本地图片和同页 OCR。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from slide_context import chart_companions, formula_diagram_box


def tree(*, branches=True, boxes=True):
    frame = np.full((640, 960, 3), 238, np.uint8)
    color = (160, 50, 30)
    cv2.line(frame, (480, 210), (480, 320), color, 3)
    cv2.line(frame, (120, 320), (840, 320), color, 3)
    for x in (120, 360, 600, 840):
        if branches:
            cv2.line(frame, (x, 320), (x, 360), color, 3)
        if boxes:
            cv2.rectangle(frame, (x-80, 470), (x+80, 550), color, 3)
            cv2.putText(frame, "p=mv", (x-48, 519), cv2.FONT_HERSHEY_SIMPLEX, 1, (5, 5, 5), 2)
    return frame


class SlideContextTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lecture = Path(tmp.name)
        self.ocr = self.lecture / "board_ocr" / "slide.board_ocr.json"
        self.ocr.parent.mkdir()
        self.ocr.write_text(json.dumps({"regions": [
            {"text": "物理量 Q 的输运\np=mv\nW=Fs\nF=ma\nI=U/R"}]}), "utf8")
        self.pic = dict(source_image=r"boards\slide.png", bbox_native=[105, 118, 685, 502],
                        caption="物理量Q的输运概念结构图", anchor_text="物理量 $Q$ 的输运",
                        figure_mode="ppt-direct")

    def box(self, frame, others=(), **changes):
        pic = dict(self.pic, **changes)
        return formula_diagram_box(frame, pic, [pic, *others], self.lecture)

    def test_both_themes_and_path_separators(self):
        for frame in (tree(), 255-tree()):
            with self.subTest(background=frame[0, 0, 0]):
                original = frame.copy()
                self.assertEqual(self.box(frame, [dict(source_image="boards/slide.png", figure=False)],
                                          caption="物理量 Q 的输运及其分类示意图"), (0, 0, 960, 640))
                self.assertTrue(np.array_equal(original, frame))

    def test_already_complete_sidebar_and_unrelated_content(self):
        frame = tree()
        for bbox in ([40, 100, 950, 589], [15, 200, 175, 510], [50, None, 610, 450]):
            with self.subTest(bbox=bbox):
                self.assertIsNone(self.box(frame, bbox_native=bbox))
        self.assertIsNone(self.box(frame, [dict(source_image="boards/slide.png", figure=True)]))
        self.assertIsNone(self.box(frame, caption="电子跃迁的概念结构图"))
        self.assertIsNone(self.box(frame, figure_mode="hand-drawn"))
        self.assertIsNone(self.box(frame, source_image="boards/../slide.png"))
        self.assertIsNone(self.box(frame, anchor_text="电子跃迁", caption="电子跃迁的概念结构图"))
        frame[:35] = (50, 35, 156)
        self.assertIsNone(self.box(frame))

    def test_must_have_both_formula_boxes_and_branching(self):
        self.assertIsNone(self.box(tree(boxes=False)))
        self.assertIsNone(self.box(tree(branches=False)))
        self.assertIsNone(self.box(np.full_like(tree(), 245)))

    def test_missing_damaged_or_insufficient_ocr(self):
        frame = tree()
        for content in ("{}", "{", '{"regions":[{"text":"物理量 Q 的输运 F=ma"}]}'):
            self.ocr.write_text(content, "utf8")
            self.assertIsNone(self.box(frame))
        self.ocr.unlink()
        self.assertIsNone(self.box(frame))

    def test_chart_row_uses_labels_and_native_overlap_without_adjacent_rows(self):
        page = "(a) 初态\n(b) 过渡阶段\n(c) 稳定阶段\nFig. 1 Three samples"
        self.ocr.write_text(json.dumps({"regions":[{"text":page}], "image_size":[960,640]}), "utf8")
        pic = dict(self.pic, caption="三个 $u-t$ 曲线图", bbox_native=[25, 230, 700, 460],
                   anchor_text="Fig. 1 Three samples", image="pictures/a.png")
        last = dict(self.pic, caption="稳定阶段", bbox_native=[664, 245, 948, 444],
                    anchor_text="(c) 稳定阶段", image="pictures/b.png")
        upper = dict(self.pic, bbox_native=[60, 32, 330, 195])
        frame = np.full((640,960,3), 240, np.uint8)
        for x in (46, 360, 670):
            cv2.line(frame, (x,258), (x,418), (0,0,0), 3)
            cv2.line(frame, (x,418), (x+220,418), (0,0,0), 3)
        pictures = [pic,last,upper]
        (self.lecture/"pictures.json").write_text(json.dumps({"pictures":pictures}), "utf8")
        self.assertEqual(chart_companions(self.lecture, pictures), {pic["image"]:last["image"]})
        self.assertEqual(formula_diagram_box(frame, pic, pictures, self.lecture), (0,230,960,460))
        self.assertIsNone(formula_diagram_box(frame, last, pictures, self.lecture))
        self.assertIsNone(formula_diagram_box(frame[:-1], pic, pictures, self.lecture))
        for extra in (dict(last, anchor_text="(b) 过渡阶段"), dict(last, anchor_text="(c) 无关图"),
                      dict(last, source_image="boards/other.png"), dict(last, figure_mode="photo"),
                      dict(last, bbox_native=[711,245,948,444]), dict(last, bbox_native=[664,410,944,500])):
            self.assertIsNone(formula_diagram_box(frame, pic, [pic, extra], self.lecture))
        self.assertIsNone(formula_diagram_box(frame, pic, [*pictures, dict(last)], self.lecture))
        for change in (dict(caption="三个实验装置照片"), dict(caption="四个 $u-t$ 曲线图"),
                       dict(figure_mode="hand-drawn"), dict(anchor_text="Fig. 2 Other samples")):
            alt = dict(pic, **change)
            self.assertIsNone(formula_diagram_box(frame, alt, [alt,last], self.lecture))
        self.ocr.write_text(self.ocr.read_text("utf8").replace("(b)", "(d)"), "utf8")
        self.assertIsNone(formula_diagram_box(frame, pic, pictures, self.lecture))

    def chart_pair(self):
        frame = np.full((640, 960, 3), 235, np.uint8)
        ink = (20, 20, 20)
        cv2.rectangle(frame, (80, 126), (455, 420), ink, 2)
        cv2.line(frame, (93, 397), (431, 145), ink, 2)
        cv2.line(frame, (478, 165), (478, 387), ink, 2)
        cv2.line(frame, (478, 387), (787, 387), ink, 2)
        cv2.line(frame, (478, 387), (709, 201), ink, 2)
        cv2.putText(frame, "v", (793, 397), cv2.FONT_HERSHEY_SIMPLEX, .9, ink, 2)
        title = "电动机额定效率随电压的变化"
        self.ocr.write_text(json.dumps({"image_size":[960,640], "regions":[{"text":
            title + "\n效率随电压变化曲线\n两种设计的实验结果"}]}), "utf8")
        self.request = self.lecture/"chapter_request.json"
        self.reading = title + "\n变化曲线。右侧独立小图（部分可见）：纵轴可见，横轴只显示左半段。"
        self.request.write_text(json.dumps({"visuals":{"pictures/graph.png":self.reading}}), "utf8")
        self.pic.update(anchor_text=title, bbox_native=[43,82,561,473], caption="电动机效率曲线",
                        board_mode="ppt", image="pictures/graph.png", source="trained-diagram")
        return frame

    def test_cut_right_plot_recovers_axis_label_with_abbreviated_caption(self):
        frame = self.chart_pair()
        original = frame.copy()
        x, y, right, bottom = self.box(frame)
        self.assertEqual((x, y, bottom), (43, 82, 473))
        self.assertTrue(806 <= right < 830)
        self.assertTrue(np.array_equal(frame, original))

    def test_right_plot_requires_same_page_title_local_reading_and_crossing_axes(self):
        frame = self.chart_pair()
        for change in (dict(image_clean="pictures/complete.png"), dict(source="manual"),
                       dict(image="pictures/other.png"), dict(board_mode="classroom"),
                       dict(anchor_text="另一种设备的效率对比实验"), dict(caption="另一种温度变化曲线"),
                       dict(caption="电动机效率曲线实物照片"), dict(bbox_native=[43,82,467,473]),
                       dict(bbox_native=[43,82,840,473]), dict(bbox_native=[43,82,None,473])):
            with self.subTest(change=change):
                self.assertIsNone(self.box(frame, **change))
        self.assertIsNone(self.box(frame, [dict(self.pic,image="pictures/second.png")]))
        self.assertIsNone(self.box(frame[:-1]))
        no_axis = frame.copy()
        no_axis[380:399, 529:586] = 235
        self.assertIsNone(self.box(no_axis))
        for content in ("{", "{}", *(json.dumps({"visuals":{"pictures/graph.png":
                self.reading.replace("部分可见", desc)}}) for desc in ("完整可见", "未被截断"))):
            self.request.write_text(content, "utf8")
            self.assertIsNone(self.box(frame))
        self.request.unlink()
        self.assertIsNone(self.box(frame))


if __name__ == "__main__":
    unittest.main()

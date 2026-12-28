import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_context import source_panel


class SourcePanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lecture = Path(tmp.name)
        for name in ("boards", "board_ocr"):
            (self.lecture / name).mkdir()
        self.page = np.full((720, 1280, 3), 235, np.uint8)
        self.pic = dict(source_image="boards/a.png", figure=True, board_mode="ppt",
                        source="trained-diagram", figure_mode="ppt-direct")

    def evidence(self, name, text):
        path = self.lecture / "board_ocr" / (name + ".board_ocr.json")
        path.write_text(json.dumps({"image_size": [1280, 720], "regions": [{"text": text}]}), "utf8")

    def test_exact_sibling_and_masked_border_required(self):
        self.pic.update(bbox_native=[810, 160, 1130, 460], refine={"complete": False})
        alt = dict(self.pic, source_image="boards/b.png", bbox_native=[760, 98, 1160, 515])
        text = "方框标签 Alpha\n$x_1$\n$y=x_1+x_2$\n$x_2$\n方框标签 Beta"
        self.evidence("a", text)
        self.evidence("b", text)
        cv2.rectangle(self.page, (820, 138), (970, 444), (174, 174, 174), -1)
        self.page[138:445, 967:971] = 25
        cv2.putText(self.page, "X + Y", (844, 302), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        original = self.page.copy()
        self.page[:180, 960:] = 10
        self.page[:178:2, 962:] = 200

        def recover(other):
            (self.lecture / "boards/b.png").write_bytes(cv2.imencode(".png", other)[1].tobytes())
            return source_panel(self.page, self.pic, [self.pic, alt], self.lecture, "")

        np.testing.assert_array_equal(recover(original), original[132:460, 810:1130])
        for x, y in ((1030, 320), (1030, 153)):  # 新添记号在可见处、遮挡处均拒绝
            changed = original.copy()
            changed[y:y+3, x:x+16] = 0
            self.assertIsNone(recover(changed))
        self.evidence("a", "上游区域 $x_1$\n$Q_1=A+Q_2$\n$A$\n$Q_2$\n下游区域 $x_2$")
        moved = "上游区域 $x_1$\n$Q_1$\n$A=Q_1-Q_2$\n$Q_2$\n下游区域 $x_2$"
        self.evidence("b", moved)
        np.testing.assert_array_equal(recover(original), original[132:460, 810:1130])
        self.assertIsNone(recover(changed))
        for bad in (moved.replace("-", "+"), moved.replace("x_2", "x_3"), moved.replace("$Q_2$", "$B$")):
            self.evidence("b", bad)
            self.assertIsNone(recover(original))
        self.evidence("a", text)
        self.evidence("b", text.replace("+", "-"))
        self.assertIsNone(recover(original))
        self.assertIsNone(source_panel(self.page, self.pic, [self.pic], self.lecture, ""))

    def test_referenced_table_requires_values_order_and_full_rules(self):
        self.pic.update(bbox_native=[50, 120, 380, 460])
        table = dict(self.pic, bbox_native=[810, 160, 1100, 385], figure=False)
        self.evidence("a", "数据表\nA 2.11\nB 3.22\nC 4.33")
        self.page[150:290, 100:305] = 75
        self.page[180:420, 420:670] = 20  # 中间另有独立图，不能一并裁入
        self.page[[170, 205, 370], 820:1090] = 0
        for y in (235, 275, 315):
            self.page[y:y+16, 840:902] = 40
            self.page[y:y+16, 1010:1066] = 40
        text = "表中可见 A 2.11，B 3.22，C 4.33。"

        def recover(body):
            return source_panel(self.page, self.pic, [self.pic, table], self.lecture, body)

        expected = np.concatenate((self.page[120:460, 50:380], self.page[120:460, 810:1100]), axis=1)
        np.testing.assert_array_equal(recover(text), expected)
        for body in ("", text.replace("表中", "图中"), text.replace("4.33", "4.44"),
                     "表中 A 2.11，C 4.33，B 3.22"):
            self.assertIsNone(recover(body))
        self.page[205] = 235
        self.assertIsNone(recover(text))
        self.page[205, 820:1090] = 0
        self.page[315:331, 1010:1066] = 235
        self.assertIsNone(recover(text))

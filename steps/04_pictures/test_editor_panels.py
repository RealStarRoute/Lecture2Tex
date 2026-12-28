"""离线合成编辑窗口，不依赖课程数据、网络或视觉模型。"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from editor_panels import editor_obstruction, reconcile_editor_plots


def editor():
    image = np.full((1080, 1920, 3), 214, np.uint8)
    image[:35] = (43, 64, 178)
    image[162:913, 580:1581] = 236
    cv2.rectangle(image, (580, 162), (1580, 912), (183,)*3)
    for y in range(240, 900, 150):
        image[y:y+127, 40:209] = 235
        cv2.rectangle(image, (40, y), (208, y+126), (186,)*3)
    image[:266, 1440:] = 22
    image[2:264, 1442:-2] = 195
    image[110:208, 1442:-2] = 44
    return image


class EditorPanelsTest(unittest.TestCase):
    def setUp(self):
        ocr = str(Path(__file__).resolve().parents[1] / "03_ocr")
        search = patch.object(sys, "path", [ocr, *sys.path])
        search.start()
        self.addCleanup(search.stop)
        self.board = editor()

    def test_both_controls_and_intact_slide_are_unchanged(self):
        self.board.flags.writeable = False
        for rect, expected in [
            ((20, 740, 233, 971), "thumbnail"),
            ((1150, 189, 1524, 522), "pip"),
            ((620, 210, 940, 490), None),
            ((615, 220, 1460, 850), None),  # 相交太小
            ((1100, 262, 1570, 540), None),  # 仅擦过下边
            ((1180, 271, 1580, 600), None),
            ((140, 610, 750, 950), None),  # 横跨画布和编辑区
        ]:
            with self.subTest(rect=rect):
                self.assertEqual(editor_obstruction(self.board, rect), expected)

    def test_wider_rail_with_partial_neighbor_pages(self):
        self.board[138:, :330] = 214
        for y in (165, 381, 597, 813):
            self.board[y:y+196, 36:297] = 235
            cv2.rectangle(self.board, (36, y), (296, y+195), (186,)*3)
        for rect in ([0, 228, 348, 789], [32, 381, 363, 605], [43, 604, 270, 798]):
            self.assertEqual(editor_obstruction(self.board, rect), "thumbnail")
        self.assertIsNone(editor_obstruction(self.board, [225, 301, 355, 810]))
        self.assertIsNone(editor_obstruction(self.board, [32, 381, 688, 605]))

    def test_only_one_small_frame_is_not_a_thumbnail_rail(self):
        self.board[380:, :250] = 214
        self.assertIsNone(editor_obstruction(self.board, [20, 231, 230, 374]))

    def test_dark_rail_preserves_previous_table_and_requires_verified_main(self):
        modules = Path(__file__).resolve().parents[1]
        search = patch.object(sys, "path", [str(modules/"06_dsh_writer"),str(modules/"common"),*sys.path])
        search.start()
        self.addCleanup(search.stop)
        from copy import deepcopy
        from cv_image_io import imread, imwrite
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root/"boards").mkdir()
        (root/"pictures").mkdir()
        frame = np.full((1280,2240,3),230,np.uint8)
        frame[280:1080,704:1824] = 15
        cv2.rectangle(frame,(840,402),(1658,960),(236,235,20),8)
        cv2.line(frame,(850,428),(1630,914),(0,0,235),12)
        cv2.putText(frame,'FITTED CURVE',(850,370),0,1.8,(230,235,240),4)
        cv2.rectangle(frame,(30,720),(348,956),(50,66,180),4)
        frame[740:940,50:330] = cv2.resize(frame[280:1080,704:1824],(280,200),interpolation=cv2.INTER_AREA)
        rail = frame[420:680,8:328]
        rail[:40,55:260] = 15
        rail[68:255,45:268] = 15
        rail[86:205,50:130] = 220
        rail[87:250,146:260] = 232
        source = "boards/board.png"
        imwrite(str(root/source),frame)
        records = []
        for i,(x,y,u,v) in enumerate([(664,320,1814,1112),(8,420,328,680),(8,706,380,984)]):
            image = f"pictures/fig_{i:04}.png"
            imwrite(str(root/image),frame[y:v,x:u])
            records.append(dict(figure=True,source="trained-diagram",figure_mode="ppt-direct",
                                source_image=source,board_mode="ppt",image=image,bbox_native=[x,y,u,v],
                                caption="拟合曲线",anchor_text="Fit the predicted distribution"))
        with patch("board_ocr._editor_overflow_view",side_effect=lambda a:a[:,560:1960]):
            for mutation in ({"figure":False},{"anchor_text":"unrelated"},{"image_clean":"other.png"}):
                case = [dict(records[0],**mutation),*records[1:]]
                original = deepcopy(case)
                reconcile_editor_plots(root,case)
                self.assertEqual(case,original)
            with patch("cv_image_io.imwrite",return_value=False):
                reconcile_editor_plots(root,records)
                self.assertTrue(records[2]["figure"])
            reconcile_editor_plots(root,records)
            main,table,thumb = records
            self.assertFalse(thumb["figure"])
            self.assertTrue(table["figure"])
            np.testing.assert_array_equal(imread(str(root/main["image_clean"])),frame[280:1080,704:1824])
            np.testing.assert_array_equal(imread(str(root/table["image_clean"])),rail[68:255,45:268])
            np.testing.assert_array_equal(imread(str(root/thumb["image"])),frame[706:984,8:380])
            original = deepcopy(records)
            reconcile_editor_plots(root,records)
            self.assertEqual(records,original)

    def test_camera_can_only_be_removed_from_verified_empty_space(self):
        import refine_figures as rf
        from editor_panels import recover_pip_plot
        board = self.board
        box = [1192,193,1543,533]
        cv2.line(board,(1205,210),(1205,520),(10,10,10),4)
        cv2.line(board,(1205,520),(1530,520),(10,10,10),4)
        cv2.line(board,(1210,275),(1470,470),(23,25,143),4)
        cv2.putText(board,'math plot',(611,475),0,3,(11,21,80),7)
        canvas = board.copy()
        canvas[:266,1440:] = 236
        board[240:367,40:209] = cv2.resize(canvas[164:910,582:1578],(169,127),interpolation=cv2.INTER_AREA)
        self.assertIsNone(recover_pip_plot(board,box))
        cv2.rectangle(board,(38,238),(210,368),(25,31,172),3)
        self.assertEqual(editor_obstruction(board,box),"pip")
        view,rect = recover_pip_plot(board,box)
        self.assertEqual(rect,box)
        self.assertFalse(view[:73,248:].any())
        np.testing.assert_array_equal(view[73:,:,:3],board[266:533,1192:1543])
        # 字母被摄像头覆盖，缩略图不能用作补画素材。
        with_label = board.copy()
        with_label[246:252,192:198] = 30
        self.assertIsNone(recover_pip_plot(with_label,box))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'pictures').mkdir()
            (root/'boards').mkdir()
            source = root/'boards/slide.png'
            rf.cv_image_io.imwrite(str(source),board)
            pic = dict(source='trained-diagram',board_mode='ppt',image='pictures/fig_0002.png',
                       source_image='boards/slide.png',bbox_native=box)
            def refine(complete):
                answer = dict(is_figure=True,caption='坐标图',role='数据',complete=complete)
                with patch.object(rf,'ask',return_value=answer):
                    return rf.refine_one(None,root,pic,tikz=False,tectonic=None,max_tokens=240)
            result = refine(True)
            self.assertTrue(result['figure'])
            data = np.fromfile(str(root/result['image_clean']),np.uint8)
            np.testing.assert_array_equal(cv2.imdecode(data,cv2.IMREAD_UNCHANGED),view)
            self.assertFalse(refine(False)['figure'])
            with patch('cv_image_io.imwrite',return_value=False):
                self.assertFalse(refine(True)['figure'])
            rf.cv_image_io.imwrite(str(source),with_label)
            with patch.object(rf,'ask',side_effect=AssertionError("不得将遮挡图送审")):
                result = rf.refine_one(None,root,pic,tikz=False,tectonic=None,max_tokens=240)
            self.assertFalse(result['figure'])
            self.assertTrue(result['refine']['reference_only'])

    def test_without_editor_title_bar_nothing_is_rejected(self):
        self.board[:35, :1350] = 230
        self.assertIsNone(editor_obstruction(self.board, [20, 740, 233, 971]))
        self.assertIsNone(editor_obstruction(self.board, [1150, 189, 1524, 522]))

    def test_unverified_video_borders_and_blank_rectangles(self):
        rect = (1140, 200, 1570, 520)
        self.board[240:244, 1440:1442] = 255
        self.assertIsNone(editor_obstruction(self.board, rect))
        self.board = editor()
        self.board[2:264, 1442:-2] = 231
        self.assertIsNone(editor_obstruction(self.board, rect))

    def test_unrecognized_formats_keep_the_original(self):
        for rect in [None, [15, 12, 15, 12], [500, 150, 2500, 950], [10, 70]]:
            self.assertIsNone(editor_obstruction(self.board, rect))
        self.assertIsNone(editor_obstruction(self.board[:, :, 0], [20, 740, 233, 971]))
        self.assertIsNone(editor_obstruction(self.board[:, :1432], [20, 740, 233, 971]))
        with patch.dict(sys.modules, {"board_ocr": None}):
            self.assertIsNone(editor_obstruction(self.board, [20, 740, 233, 971]))

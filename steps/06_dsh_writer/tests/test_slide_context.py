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
from slide_context import chart_row_box, chalk_axis_box, chart_companions, comparison_box, formula_diagram_box, recover_clipped_slide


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

    def test_chalk_axes_ignore_board_rails_and_keep_tick_labels(self):
        board = np.full((210,820,3), (70,100,30), np.uint8)
        board[:17] = 200
        crop = [60,0,760,200]
        self.assertIsNone(chalk_axis_box(board, crop))
        ink = (235,235,235)
        cv2.line(board,(500,97),(670,97),ink,2)
        self.assertIsNone(chalk_axis_box(board,crop))
        cv2.line(board,(560,39),(560,164),ink,2)
        left, top, right, bottom = chalk_axis_box(board,crop)
        self.assertLess(left,500)
        self.assertGreater(left,340)
        self.assertGreater(right,670)
        self.assertLessEqual(top,39)
        self.assertGreater(bottom,164)
        self.assertIsNone(chalk_axis_box(board,[50,-1,750,203]))

    def test_small_chalk_sketch_keeps_edge_labels(self):
        from figure_selection import _restore_chalk_axes
        import cv2, tempfile
        from pathlib import Path
        import numpy as np
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"pictures").mkdir()
            (root/"boards").mkdir()
            pic = dict(figure_source="hand_drawn", source_image="boards/x.png",
                       bbox_native=[3,8,103,88],caption="手绘数轴")
            src = np.zeros((120,160,3),dtype=np.uint8)
            src[91,108] = 255
            (root/"boards/x.png").write_bytes(cv2.imencode(".png",src)[1].tobytes())
            fig = dict(image="pictures/fig_0010.png")
            _restore_chalk_axes(fig,pic,root)
            data = cv2.imdecode(np.fromfile(root/fig["image_clean"],np.uint8),1)
            self.assertTrue(data[91,108].all())
            self.assertLess(data.shape[1],src.shape[1])

    def test_recover_number_line_on_upper_crop_edge(self):
        board = np.full((230,680,3), (70,100,30), np.uint8)
        ink = (240,240,240)
        cv2.line(board,(380,100),(518,100),ink,2)
        for x in (400,441,490):
            cv2.line(board,(x,96),(x,105),ink,1)
            cv2.putText(board,'x',(x,121),cv2.FONT_HERSHEY_SIMPLEX,.4,ink,1)
        l,t,r,b = chalk_axis_box(board,[395,102,560,226],True)
        self.assertLess(l,380)
        self.assertGreater(r,518)
        self.assertLess(t,96)
        self.assertGreater(b,121)

    def test_expand_comparison_only_with_matching_arrow(self):
        frame = np.full((400, 640, 3), 240, np.uint8)
        for x in (60, 350):
            cv2.rectangle(frame, (x, 70), (x+140, 210), 0, 2)
        box = (55, 65, 205, 215)
        self.assertIsNone(comparison_box(frame, box))
        cv2.arrowedLine(frame, (240, 140), (310, 140), 0, 2, tipLength=.1)
        self.assertGreater(comparison_box(frame, box)[2], 490)
        self.assertLess(comparison_box(frame, (345, 65, 495, 215))[0], 60)

    def test_plot_with_two_cut_radicals_requires_exact_source_and_both_fractions(self):
        from slide_context import _linked_formula_plot
        frame = np.full((600,800,3),236,np.uint8)
        for x in (175,485):
            cv2.line(frame,(x,175),(x+86,175),0,2)
            cv2.line(frame,(x,175),(x,268),0,2)
            cv2.line(frame,(x+9,220),(x+80,220),0,2)
        cv2.line(frame,(185,300),(185,520),0,2)
        cv2.line(frame,(185,520),(670,520),0,2)
        pic = dict(self.pic,board_mode="ppt",figure=True,source="trained-diagram",
                   refine={"complete":False}, bbox_refined=[115,229,745,568])
        crop = frame[229:568,115:745].copy()
        self.assertIs(_linked_formula_plot(frame,crop,pic,[pic]),frame)
        self.assertIsNone(_linked_formula_plot(frame,crop,pic,[pic,dict(pic)]))
        self.assertIsNone(_linked_formula_plot(frame,255-crop,pic,[pic]))
        frame[215:225,490:580] = 236
        self.assertIsNone(_linked_formula_plot(frame,crop,pic,[pic]))

    def test_stacked_plots_keep_labels_and_exclude_neighboring_axes(self):
        from slide_context import _stacked_histograms
        frame = np.full((600,800,3),235,np.uint8)
        for top in (40,160,280,400):
            cv2.line(frame,(465,top+96),(740,top+96),0,2)
            cv2.line(frame,(600,top),(600,top+96),0,2)
            cv2.rectangle(frame,(759,top+12),(773,top+20),0,2)
            cv2.rectangle(frame,(720,top+101),(725,top+105),0,1)
        cv2.rectangle(frame,(397,297),(469,308),0,-1)
        first = dict(self.pic,board_mode="ppt",figure=True,caption="直方图",
                     bbox_native=[423,21,747,298])
        second = dict(first,bbox_native=[420,248,788,535])
        def recover(pic):
            return _stacked_histograms(frame,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),
                                       pic['bbox_native'],pic,[first,second])
        before = frame.copy()
        for pic in (first,second):
            fixed = recover(pic)
            self.assertTrue((fixed[:55,:20]==235).all())
            self.assertEqual(np.sum((fixed[:,:,0]<100).sum(1)>245),6)
            self.assertEqual((fixed[:,-45:,0]<100).sum(),(before[:280,-45:,0]<100).sum())
            self.assertTrue((fixed[-10:,:,0]<100).any())
        np.testing.assert_array_equal(frame,before)
        frame[391:] = 235
        self.assertIsNone(recover(first))
        self.assertIsNone(recover(second))

    def test_editor_rail_requires_matching_selected_thumbnail_and_unique_anchor(self):
        from slide_context import _editor_plot
        frame = np.full((640,1120,3),230,np.uint8)
        frame[140:540,352:912] = 15
        cv2.rectangle(frame,(420,201),(829,480),(236,235,20),4)
        cv2.line(frame,(425,214),(815,457),(0,0,235),6)
        cv2.putText(frame,'FITTED CURVE',(425,185),0,.9,(230,235,240),2)
        cv2.rectangle(frame,(15,360),(174,478),(50,66,180),2)
        frame[370:470,25:165] = cv2.resize(frame[140:540,352:912],(140,100),interpolation=cv2.INTER_AREA)
        frame[216:318,25:169] = 28
        old = frame[210:325,4:190].copy()
        pic = dict(self.pic,figure=True,board_mode='ppt',caption='数据与拟合曲线',
                   anchor_text='Fit data to the predicted distribution',bbox_native=[4,210,190,325])
        peer = dict(pic,image='pictures/chart.png',bbox_native=[332,160,907,556])
        def recover(others,tex='',crop=old):
            return _editor_plot(frame,crop,pic,[pic,*others],tex)
        np.testing.assert_array_equal(recover([peer]),frame[140:540,352:912])
        self.assertIsNone(recover([peer,dict(peer)]))
        self.assertIsNone(recover([dict(peer,anchor_text='different')]))
        self.assertIsNone(recover([peer],tex=peer['image']))
        self.assertIsNone(recover([peer],crop=255-old))
        from slide_context import _combine_editor_fit
        selected = dict(pic,image="pictures/fig_0002.png",bbox_native=[4,353,190,492])
        peer = dict(peer,image="pictures/fig_0001.png")
        tex = r"""\begin{center}
\includegraphics{pictures/fig_0001.png}
\\[2pt]{\small\textbf{图 1}\quad PPT：概率拟合曲线。 \tstamp{10:20}{图 A}\allowbreak}\label{fig:1}
\end{center}
\begin{center}
\includegraphics{pictures/fig_0002.png}
\\[2pt]{\small\textbf{图 2}\quad PPT：概率与拟合红线。 \tstamp{10:20}{图 B}\allowbreak}\label{fig:2}
\end{center}
"""
        thumb = frame[353:492,4:190].copy()
        thumb[-1] = 0
        def merge(text):
            return _combine_editor_fit(text,frame,thumb,selected,[selected,peer])
        view,key,out = merge(tex)
        np.testing.assert_array_equal(view,frame[140:540,352:912])
        self.assertEqual(key,peer["image"])
        self.assertEqual(out.count("includegraphics"),1)
        self.assertIn("图 A",out)
        self.assertIn("图 B",out)
        self.assertIsNone(merge(tex.replace("10:20","10:22",1)))
        self.assertIsNone(merge(tex+r"\ref{fig:2}"))
        self.assertIsNone(merge(tex+r"参见图~{2}"))
        thumb[60,60] = 255
        self.assertIsNone(merge(tex))
        frame[370:470,25:165] = 15
        self.assertIsNone(recover([peer]))

    def test_rail_table_keeps_both_panels_but_excludes_previous_slide(self):
        from slide_context import _rail_table
        old = np.full((260,320,3),232,np.uint8)
        old[:40,55:260] = 15
        old[68:255,45:268] = 15
        old[86:205,50:130] = 220
        old[87:250,146:260] = 232
        np.testing.assert_array_equal(_rail_table(old),old[68:255,45:268])
        self.assertIsNone(_rail_table(old[:-8]))
        old[86:205,50:130] = 15
        self.assertIsNone(_rail_table(old))

    def test_video_recovery_requires_matching_pixels_and_ppt_neighbors(self):
        from unittest.mock import patch
        frame = np.random.default_rng(1).integers(0, 255, (540, 960, 3), dtype=np.uint8)
        board = frame[80:280, 160:470]
        base = dict(mode="ppt", rect=[0,0,720,540], board_id=0, image="other.png")
        page = dict(base, image="boards/b.png", mode="classroom", t_picked=14)
        pic = dict(source_image=page["image"], caption="温度曲线", board_mode="classroom",
                   figure_source="ppt", t_start=12, t_done=15)
        (self.lecture / "x.mp4").touch()
        meta = self.lecture / "boards.json"
        def write(after):
            meta.write_text(json.dumps(dict(video="x.mp4", boards=[base,page,after])), "utf8")
        write(base)
        with patch.object(cv2, "VideoCapture") as capture:
            capture.return_value.read.return_value = True, frame
            slide = recover_clipped_slide(self.lecture, pic, board)
            np.testing.assert_array_equal(slide, frame[:,:720])
            self.assertIsNone(recover_clipped_slide(self.lecture, pic, 255-board))
            write(dict(base, rect=[0,0,950,540]))
            self.assertIsNone(recover_clipped_slide(self.lecture, pic, board))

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


class ChartRows(unittest.TestCase):
    def test_only_covered_adjacent_panels_are_removed(self):
        from efficient_writer import _redundant_slide_panels
        def art(n):
            return (r"\begin{center}" + "\n" + rf"\includegraphics{{pictures/fig_{n}.png}}" +
                    "\n" + r"\\[2pt]{\small\textbf{图 " + str(n) + r"}\quad PPT：坐标图}" +
                    "\n" + r"\end{center}" + "\n")
        pics = [dict(image="pictures/fig_2.png",source_image="a",bbox_native=[60,0,95,60])]
        rows = {"pictures/fig_1.png": ("a", [0,0,100,60])}
        raw = art(1) + art(2)
        result = _redundant_slide_panels(raw,rows,pics)
        self.assertEqual(result.count(r"\includegraphics"), 1)
        for src in (raw+"见图 2", art(1)+"下图是放大图。\n"+art(2)):
            self.assertEqual(_redundant_slide_panels(src,rows,pics), src)
        pics[0]["source_image"] = "b"
        self.assertEqual(_redundant_slide_panels(raw,rows,pics), raw)

    def test_plot_needs_a_frame_before_growing_to_a_legend(self):
        from slide_context import framed_plot_box
        frame = np.full((500,650,3),235,np.uint8)
        box = [84,120,480,310]
        cv2.rectangle(frame, (120,90), (520,330), (0,0,0), 2)
        cv2.putText(frame, "YEAR", (240,350), 0, .6, (0,0,0), 1)
        cv2.putText(frame, "T1", (555,230), 0, .6, (0,0,0), 2)
        rect = framed_plot_box(frame, box, "增长曲线")
        self.assertGreater(rect[2],570)
        self.assertGreater(rect[3],350)
        self.assertIsNone(framed_plot_box(frame,box,"实验照片"))
        frame[80:100] = 235
        self.assertIsNone(framed_plot_box(frame,box,"增长曲线"))

    def test_count_and_edge_are_both_required(self):
        frame = np.full((240, 820, 3), 230, np.uint8)
        for x in range(40, 800, 200):
            cv2.line(frame, (x, 40), (x, 175), (0,0,0), 3)
            cv2.line(frame, (x, 175), (x+137, 175), (0,0,0), 3)
        cut = (20, 20, 665, 200)
        caption = "四幅坐标图"
        result = chart_row_box(frame, cut, caption)
        self.assertGreater(result[2], 777)
        self.assertEqual([result[1], result[3]], [20, 200])
        self.assertIsNone(chart_row_box(frame, result, caption))
        for desc in ("第三幅坐标图", "三个坐标图", "四个粒子"):
            self.assertIsNone(chart_row_box(frame, cut, desc))
        frame[20:200,400:600] = 230
        self.assertIsNone(chart_row_box(frame, cut, caption))


if __name__ == "__main__":
    unittest.main()

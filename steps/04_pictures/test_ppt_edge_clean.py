# -*- coding: utf-8 -*-
"""验证 PPT 裁片边缘半截孤立文字擦除：只擦贴边半行残字，不伤主图与内部文字。"""
from __future__ import annotations

import unittest
import cv2
import numpy as np

from ppt_edge_clean import clean_ppt_edge_text, ppt_context_box, question_context


class PptContextTest(unittest.TestCase):
    def setUp(self):
        self.page = np.full((800, 1200, 3), 240, np.uint8)

    def test_question_keeps_connected_diagrams_and_outside_labels_only(self):
        p = self.page
        p[165:181, 105:1050] = 10
        p[492:513, 86:1090] = 10  # 下一题只隔两行留白
        for x in (160,710):
            p[190:440,x:x+3] = 10
            p[420:423,x-10:x+300] = 10
            p[191:209,x-35:x-10] = 10
        p[261:490, 330:871] = (205,180,220)
        p[321:361, 410:700] = 10
        p[413:428, 1020:1053] = 10
        anchor = "1. 两组样本的分布如图所示，怎样比较？"
        labels = r"$y_1$ \(y_2\)"
        cut = [138,241,354,445]
        def get(ocr, box=cut, name="坐标图", others=()):
            return question_context(p, box, name, anchor, ocr, others)
        expect = ([120,189,1058,491], "两组样本的分布及课件标注。")
        self.assertEqual(get([anchor, labels]), expect)
        self.assertEqual(get([anchor, "a < b"]), expect)
        self.assertIsNone(get([anchor, labels], expect[0]))
        self.assertIsNone(get(["其他题目中给出如图所示的数据，求面积？", labels]))
        self.assertIsNone(get([anchor, "2. 下列哪一项成立？", labels]))
        self.assertIsNone(get([anchor, r"$y_1$ \(y_1\)"]))
        self.assertIsNone(get([anchor, labels, anchor]))
        self.assertIsNone(get([anchor, labels], name="一幅实物照片"))
        self.assertIsNone(get([anchor, labels], others=[[705,165,1020,486]]))
        p[481:495, 501:510] = 10  # 与下一题连在一起，不能把两题都补进来
        self.assertIsNone(get([anchor, labels]))

    def test_isolate_a_cut_row_only_when_count_topic_and_group_agree(self):
        p = self.page
        for y,n in [(120,4), (280,3), (440,4)]:
            for x in range(80, 80+260*n, 260):
                p[y:y+102, x:x+240] = 165
                p[y+50:y+70, x+55:x+80] = 15
        cap = "甲组样本的四种组织结构示意图。"
        ocr = ["甲组样本，组织结构数：4", "乙组样本，组织结构数：3"]
        cut = [235,83,910,427]
        inside = [861,116,1090,231]
        rect = [75,115,1105,227]
        self.assertEqual(ppt_context_box(p, cut, cap, ocr, [inside]), rect)
        self.assertEqual(ppt_context_box(p, cut, cap.replace("四", "4"), ocr), rect)
        short = cap.replace("四种", "")
        self.assertEqual(ppt_context_box(p, cut, short, ocr), rect)
        self.assertIsNone(ppt_context_box(p, cut, cap.replace("四", "三"), ocr))
        self.assertIsNone(ppt_context_box(p, cut, short, ocr+["甲组样本，组织结构数：3"]))
        for invalid in (["乙组样本，组织结构数：4"], ["甲组样本，组织结构数：3"],
                        ["甲组样本", "组织结构数：4"]):
            self.assertIsNone(ppt_context_box(p, cut, cap, invalid))
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr, [[833,85,1090,390]]))
        self.assertIsNone(ppt_context_box(p, [235,83,910,565], cap, ocr))  # 两排均符合
        self.assertIsNone(ppt_context_box(p, [65,83,1110,427], cap, ocr))  # 两侧未截断
        self.assertIsNone(ppt_context_box(p, cut, cap.replace("样本","样本照片"), ocr))
        p[147:158, 326:331] = 10  # 框间混有别的内容
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr))

    def test_recover_paired_blocks_only_when_connected_and_clear(self):
        p = self.page
        p[110:235, 620:990] = (115, 125, 165)
        p[398:523, 620:990] = (167, 115, 110)
        p[190:422, 800:805] = 15
        cap, ocr = "数据传输流程图。", ["数据传输"]
        cut = [600,90,1010,433]
        self.assertEqual(ppt_context_box(p, cut, cap, ocr), [600,90,1010,528])
        self.assertIsNone(ppt_context_box(p, cut, cap, ["数据压缩"]))
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr, [[620,397,990,523]]))
        self.assertIsNone(ppt_context_box(p, [600,90,1010,528], cap, ocr))
        p[525:546, 708:800] = 30
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr))
        p[525:546, 708:800] = 240
        p[350:355, 800:805] = 240
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr))

    def test_cut_framed_row_needs_matching_panel_count_and_clear_margins(self):
        p = self.page
        cv2.rectangle(p, (215, 370), (960, 616), (15, 15, 15), 2)
        for x in (333, 584, 834):
            cv2.circle(p, (x, 476), 74, (22, 22, 22), 8)
            p[575:591,x-35:x+35] = 5
        # 同一幻灯片上方有别的内容，不能要求整页只有这一张图。
        p[80:200,100:450] = 40
        other = [[100, 80, 450, 200]]
        cap, ocr = "三种细胞结构示意图", ["不同细胞结构示意图"]
        cut = [152, 339, 831, 605]
        rect = ppt_context_box(p, cut, cap, ocr, other)
        self.assertEqual(rect, [214, 369, 962, 618])
        self.assertEqual(ppt_context_box(p, [318,339,1045,652], cap, ocr, other), rect)
        self.assertIsNone(ppt_context_box(p, rect, cap, ocr, other))
        self.assertIsNone(ppt_context_box(p, cut, cap.replace("三", "两"), ocr, other))
        self.assertIsNone(ppt_context_box(p, cut, cap, ["本页另一个标题"], other))
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr, other+[[751,386,923,578]]))
        p[500:510,160:180] = 0  # 原框另有标注，不能丢失
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr, other))
        p[500:510,160:180] = 240
        p[383:600,950:970] = 240  # 外框并未闭合
        self.assertIsNone(ppt_context_box(p, cut, cap, ocr, other))

    def test_open_axes_recover_only_the_isolated_figure_band(self):
        p = self.page
        p[70:115, 75:1035] = 10  # 页标题
        p[660:690, 75:1035] = 10  # 相邻正文
        p[180:591, 349:352] = 5
        p[588:591, 350:986] = 5
        p[241:271, 90:330] = 5
        p[370:398, 740:1040] = 5
        p[165:198, 375:395] = 5
        p[580:611, 998:1030] = 5
        box = [265, 176, 830, 600]
        cap, ocr = "各材料吸收曲线", ["各材料吸收曲线", "甲", "乙"]
        out = ppt_context_box(p, box, cap, ocr)
        self.assertEqual(out, [86,161,1044,615])
        self.assertIsNone(ppt_context_box(p, box, cap, ocr, [[90, 175, 345, 431]]))
        self.assertIsNone(ppt_context_box(p, box, cap, ["光路示意图"]))
        self.assertIsNone(ppt_context_box(p, box, cap+"照片", ocr))
        self.assertIsNone(ppt_context_box(p, out, cap, ocr))
        # 断开的横线不算一根轴；侧边没有切过标签也不向外取图。
        p[588:591, 826:898] = 240
        self.assertIsNone(ppt_context_box(p, box, cap, ocr))
        p[588:591, 826:898] = 5
        p[241:271, 90:330] = 240
        self.assertIsNone(ppt_context_box(p, box, cap, ocr))

    def test_short_subscript_cut_under_repeated_panels(self):
        p = self.page
        for x in [90, 355]:
            cv2.rectangle(p, (x, 246), (x+165, 421), (20, 40, 30), 4)
        p[447:480, 380:403] = 15
        p[472:496, 408:415] = 15
        p[535:560, 5:995] = 5
        box = [15, 168, 590, 485]
        caption, ocr = "电路初态 $U_0$ 和终态 $U_1$", ["电路初态", "$U_0$", "$U_1$"]
        self.assertEqual(ppt_context_box(p, box, caption, ocr), [15, 168, 590, 500])
        self.assertEqual(ppt_context_box(p, box, r"电路初态 \(U_0\) 和终态 \(U_1\)", ocr),
                         [15, 168, 590, 500])
        for bad in (ocr[:-1], [ocr[0], "$U_0$ 和 $U_1$"]):
            self.assertIsNone(ppt_context_box(p, box, caption, bad))
        self.assertIsNone(ppt_context_box(p, box, caption+"实物", ocr))
        self.assertIsNone(ppt_context_box(p, box, caption, ocr, [[620, 165, 860, 450]]))
        self.assertIsNone(ppt_context_box(p, [15,168,590,504], caption, ocr))
        p[240:430, 80:265] = 240
        self.assertIsNone(ppt_context_box(p, box, caption, ocr))

    def test_formula_tree_allows_its_own_branch_but_not_independent_images(self):
        p = self.page
        p[280:401, 598:602] = 0
        p[400:404, 149:1052] = 0
        for x in (150, 450, 750, 1050):
            p[401:480, x-1:x+2] = 0
            cv2.rectangle(p, (x-95, 620), (x+95, 710), (0, 0, 190), 3)
            p[660:669, x-50:x+50] = 0
        box = [120, 168, 860, 610]
        caption = "四种输运过程示意图及公式"
        ocr = ["输运过程", "x=1", "y=2", "z=3"]
        label = [47, 608, 250, 730]
        self.assertEqual(ppt_context_box(p, box, caption, ocr, [label]), [0, 0, 1200, 800])
        self.assertIsNone(ppt_context_box(p, box, caption, ocr, [label, [0, 20, 225, 310]]))
        self.assertIsNone(ppt_context_box(p, box, caption, ocr[:2]))
        self.assertIsNone(ppt_context_box(p, box, "无关的导图", ocr))
        self.assertIsNone(ppt_context_box(p, [12, 12, 1170, 770], caption, ocr))
        p[400:405] = 240
        self.assertIsNone(ppt_context_box(p, box, caption, ocr))

    def test_second_coordinate_plot_requires_cut_axis_and_shared_topic(self):
        p = self.page
        cv2.rectangle(p, (150, 210), (680, 570), (0, 0, 0), 2)
        p[265:550, 700:703] = 0
        p[547:550, 700:1080] = 0
        box = [115, 180, 780, 605]
        caption, ocr = "三种材料实验曲线", ["三种材料实验结果"]
        out = ppt_context_box(p, box, caption, ocr)
        self.assertGreater(out[2], 1080)
        self.assertLess(out[2], 1120)
        self.assertIsNone(ppt_context_box(p, box, caption, ocr, [[690, 260, 1090, 560]]))
        self.assertIsNone(ppt_context_box(p, box, "三种材料照片及曲线", ocr))
        self.assertIsNone(ppt_context_box(p, [115, 180, 688, 605], caption, ocr))
        p[547:550, 740:840] = 240
        self.assertIsNone(ppt_context_box(p, box, caption, ocr))

    def test_clipped_formula_labels_grow_only_to_first_white_gap(self):
        p = self.page
        p[180:350, 85:151] = 0
        p[220:230, 169:194] = 0
        p[275:286, 169:194] = 0
        box = [177, 160, 780, 600]
        caption, ocr = "三种传热方式及公式", ["三种传热方式", "x=1", "y=2"]
        rect = ppt_context_box(p, box, caption, ocr)
        self.assertTrue(151 < rect[0] < 169)
        p[260:300, 169:194] = 240
        self.assertIsNone(ppt_context_box(p, box, caption, ocr))
        p[155:610, 165:780] = np.random.default_rng(5).integers(
            0, 255, size=(455, 615, 3), dtype=np.uint8)
        self.assertIsNone(ppt_context_box(p, box, caption, ocr))


class PptEdgeCleanTest(unittest.TestCase):
    def test_clipped_sentence_only_with_separate_hollow_stop(self):
        img = np.full((480, 560, 3), 236, np.uint8)
        img[201:241, :4] = 15
        for y in (200, 210, 220, 230, 240):
            img[y:y+2, 10:53] = 15
        img[201:241, 21:24] = 15
        cv2.circle(img, (66, 234), 5, (15,)*3, 2)
        img[80:350, 120:140] = 30
        expected = img.copy()
        expected[:, :90] = 236
        for direction in (1, -1):
            out, n = clean_ppt_edge_text(img[:, ::direction])
            self.assertEqual(n, 3)
            np.testing.assert_array_equal(out, expected[:, ::direction])
        for rows, cols, value in [
                (slice(None), slice(4), 236),    # 完整标注无断笔
                (slice(None), slice(58, 78), 236),  # 无句号
                (slice(229,240), slice(61,72), 15),  # 实心点
                (slice(230,232), slice(33,50), (200,0,0)),  # 彩色曲线
                (slice(220,222), slice(80,150), 15)]:  # 主体紧邻
            other = img.copy()
            other[rows, cols] = value
            self.assertEqual(clean_ppt_edge_text(other)[1], 0)

    def test_erases_top_truncated_chars_but_preserves_main_shape(self):
        img = np.full((300, 400, 3), 240, dtype=np.uint8)
        # 模拟顶部被截断的 3 个孤立字符块（y=0..18）
        for x in (10, 45, 80):
            img[0:18, x:x + 20] = 30
        # 模拟右侧宽顶板（y=10..28，不贴顶且宽度超 18%）
        img[10:28, 220:360] = 60
        # 模拟主体图形
        img[60:240, 80:320] = 50

        cleaned, n = clean_ppt_edge_text(img)
        self.assertEqual(n, 3)
        # 顶部 3 个残字被背景色填平
        self.assertGreater(int(cleaned[5, 15, 0]), 220)
        # 顶板和主体图形像素完全保留
        self.assertEqual(int(cleaned[18, 280, 0]), 60)
        self.assertEqual(int(cleaned[120, 150, 0]), 50)

    def test_no_change_when_top_touches_large_connected_diagram(self):
        img = np.full((200, 200, 3), 245, dtype=np.uint8)
        # 模拟吊臂接触顶边但本身是大连通域
        img[0:150, 80:130] = 70
        cleaned, n = clean_ppt_edge_text(img)
        self.assertEqual(n, 0)
        self.assertTrue(np.array_equal(cleaned, img))


if __name__ == "__main__":
    unittest.main()

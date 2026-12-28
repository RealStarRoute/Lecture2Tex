"""独立图组必须有原页标签、完整分隔带和一致的两侧标识。"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ppt_edge_clean import _paired_flow_panel, ppt_context_box


class FlowPanelTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((840,1240,3),235,np.uint8)
        self.image[181:200,705:775]=45
        self.image[181:200,835:900]=50
        self.image[207:410,680:939]=90
        self.image[275:338,552:670]=[40,80,175]
        self.image[275:338,950:1040]=[190,172,10]
        self.box = [678,188,966,420]
        self.cap = r"介质 Liquid P 和 Liquid Q 接触时的示意图，标出 $\Delta T$。"
        self.ocr = ["示意图", "Liquid P Liquid Q"]
        self.peers = [[231,202,410,370]]

    def test_recover_labels_and_side_markers(self):
        self.assertEqual(ppt_context_box(self.image,self.box,self.cap,self.ocr,self.peers),
                         [546,175,1046,420])

    def test_reject_inconsistent_and_duplicate_evidence(self):
        for ocr in ([], ["Liquid Q Liquid P"], self.ocr*2):
            self.assertIsNone(_paired_flow_panel(self.image, self.box, self.cap, ocr, self.peers))
        for peers in ([[543,225,631,328]],[[920,441,990,560],[958,326,965,378]]):
            self.assertIsNone(_paired_flow_panel(self.image,self.box,self.cap,self.ocr,peers))
        for cut in ((slice(270,358),slice(949,1061)),(slice(173,206),slice(705,775))):
            img = self.image.copy()
            img[cut] = 235
            self.assertIsNone(_paired_flow_panel(img,self.box,self.cap,self.ocr,self.peers))
        self.image[178,899]=0
        self.assertIsNone(_paired_flow_panel(self.image,self.box,self.cap,self.ocr,self.peers))

class DistinctPanelTests(unittest.TestCase):
    def test_restore_label_with_outside_gutter(self):
        from ppt_edge_clean import distinct_panel
        im = np.full((800,1100,3),236,np.uint8)
        im[320:350,80:295]=im[604:634,80:295]=50
        im[330:615,175:196]=80
        im[390:411,324:341]=im[391:410,350:363]=50
        args = ([30,310,335,629],"从低温热源吸热",[[660,100,990,450]])
        rect = distinct_panel(im,*args)
        self.assertGreater(rect[2],363)
        self.assertGreater(rect[3],634)
        self.assertIsNone(distinct_panel(im,*args[:-1]))
        im[490:545,359:393]=80
        self.assertIsNone(distinct_panel(im,*args))

    def test_overlapping_panels_must_be_isolated(self):
        from ppt_edge_clean import distinct_panel
        im = np.full((800,1100,3),236,np.uint8)
        im[130:500,125:272]=80
        args=([20,108,665,530],"单元剖面结构图",[[600,160,1020,555]])
        self.assertEqual(distinct_panel(im,*args),[115,120,282,510])
        im[190:199,110:121]=0
        self.assertIsNone(distinct_panel(im,*args))

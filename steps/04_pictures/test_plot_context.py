"""只读原图补全上标和横向分组标题。"""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ppt_edge_clean import ppt_context_box, context_crop


class PlotScaleTest(unittest.TestCase):
    def setUp(self):
        self.page = np.full((650,910,3),241,np.uint8)
        self.desc = "输出电压随输入频率变化曲线"
        self.notes = ["输出电压随输入频率变化"]
        for x in range(238,779,90):
            self.page[230:443,x:x+2]=45
        for y in range(230,444,53):
            self.page[y:y+2,238:780]=45
        self.page[204:222,248:255] = 50
        self.page[204:222,261:268] = 40
        self.page[204:222,272:281] = 40
        self.page[197:207,283:290] = 60
        self.page[302:336,169:185] = 50
        self.page[456:471,770:780] = 30
        self.page[488:511,509:523] = 30
        self.page[501:514,524:531] = 33
        self.box = [170,211,766,510]

    def test_extends_axis_exponent_and_partial_tick(self):
        source = self.page.copy()
        rect = ppt_context_box(self.page,self.box,self.desc,self.notes)
        self.assertIsNotNone(rect)
        x,y,r,b=rect
        self.assertLess(x,169)
        self.assertLess(y,197)
        self.assertGreater(r,780)
        self.assertGreater(b,514)
        self.assertLess((r-x)*(b-y),1.24*596*299)
        np.testing.assert_array_equal(self.page,source)
        self.assertIsNone(ppt_context_box(self.page,rect,self.desc,self.notes))

    def test_foreign_strokes_at_corners_only(self):
        self.page[210:219,157:176]=65
        self.page[511:542,239:250]=15
        original=self.page.copy()
        cuts=[]
        rect=ppt_context_box(self.page,self.box,self.desc,self.notes,clipped=cuts)
        self.assertEqual(len(cuts),2)
        x,y,r,b=rect
        out=context_crop(self.page,rect,cuts)
        self.assertTrue((out[210-y:219-y,:176-x]==241).all())
        self.assertTrue((out[511-y:,239-x:250-x]==241).all())
        np.testing.assert_array_equal(out[197-y:490-y,238-x:781-x],original[197:490,238:781])
        np.testing.assert_array_equal(original,self.page)

    def test_no_guess_from_text_or_unrelated_figures(self):
        for cap,notes,other in ((self.desc,[],()),(self.desc,["测量值"],()),
                                (self.desc+"照片",self.notes,()),(self.desc,self.notes,[[793,186,884,350]])):
            self.assertIsNone(ppt_context_box(self.page,self.box,cap,notes,other))
        for rows,cols,value in ((slice(191,210),slice(282,299),241),
                                (slice(229,237),slice(340,492),241),
                                (slice(197,203),slice(415,433),33),
                                (slice(118,206),slice(457,532),55)):
            image=self.page.copy()
            image[rows,cols]=value
            self.assertIsNone(ppt_context_box(image,self.box,self.desc,self.notes))


class PanelCaptionTest(unittest.TestCase):
    def setUp(self):
        self.page=np.full((600,900,3),233,np.uint8)
        for t in (95,327):
            self.page[t:t+188,86:414]=93
            self.page[t:t+188,485:814]=145
        self.desc="四类结构的示意图，齿轮、轴承、转轴和叶轮"
        self.notes=["齿轮","轴承","转轴","叶轮"]
        self.box=[217,76,811,535]

    def test_recover_match_from_both_sides_but_respect_top_and_bottom(self):
        for box in (self.box,[85,76,730,535]):
            rect=ppt_context_box(self.page,box,self.desc,self.notes)
            self.assertEqual(rect,[79,76,821,535])
            np.testing.assert_array_equal(context_crop(self.page,rect,[]),self.page[76:535,79:821])

    def test_partial_match_or_unrelated_material_keeps_input(self):
        for cap,notes,other in ((self.desc,self.notes[:-1],()),(self.desc+"照片",self.notes,()),
                                (self.desc,self.notes,[[100,130,183,198]])):
            self.assertIsNone(ppt_context_box(self.page,self.box,cap,notes,other))
        for rows,cols,value in ((slice(327,515),slice(86,179),233),
                                (slice(530,540),slice(120,329),0),
                                (slice(330,392),slice(78,86),20)):
            im=self.page.copy()
            im[rows,cols]=value
            self.assertIsNone(ppt_context_box(im,self.box,self.desc,self.notes))

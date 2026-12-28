"""投影画面跨过局部黑板轨迹时，只补空缺时段的稳定页。"""
import unittest
from unittest.mock import patch

import numpy as np
import paginate


class GapTest(unittest.TestCase):
    def setUp(self):
        self.cal = dict(size=(1920,1080), sidebar_width=1440, ppt_layout="sidebar", rois=[])
        dark = np.zeros((40,135,240), np.uint8)
        dark[:10,10:24,4:23] = dark[30:,10:24,4:23] = 6
        dark[10:30,64:96,68:102] = 6
        self.sc = dict(t=np.arange(40), gray=np.where(dark,130,233).astype("uint8"), dark=dark)
        self.pages = [dict(mode="ppt",i0=a,i1=b) for a,b in [(0,9),(30,39)]]

    def extra(self):
        with patch.object(paginate,"layout_modes",return_value=np.ones(40,bool)):
            return paginate._sidebar_gaps(self.cal,self.sc,self.pages)

    def test_only_add_whole_slide_in_gap(self):
        p, = self.extra()
        self.assertEqual(p["t0"],10)
        self.assertLess(p["i1"],30)
        self.assertGreaterEqual(p["t1"]-p["t0"],8)
        self.assertEqual(p["grid"].shape[1],180)
        self.assertEqual(self.extra_with_coverage(),[])

    def extra_with_coverage(self):
        self.pages.append(dict(mode="ppt",i0=10,i1=29))
        return self.extra()

    def test_skip_repeat_and_noise(self):
        self.sc["dark"][10:30] = self.sc["dark"][0]
        self.assertEqual(self.extra(),[])
        self.sc["dark"][10:30] = 0
        self.sc["dark"][15:17] = 7
        self.assertEqual(self.extra(),[])

"""Slide label guards: require alignment, a quiet gutter and the same source."""
from pathlib import Path
import json
import tempfile
import sys
import unittest

import numpy as np
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import slide_context as sc


class PlotLabels(unittest.TestCase):
    rect = (100, 100, 400, 400)

    def setUp(self):
        self.frame = np.full((600, 600), 234, np.uint8)
        self.frame[107:362, 130:132] = 0
        self.frame[360:362, 130:396] = 0
        self.frame[72:91, 110:150] = 0
        self.frame[350:370, 410:422] = 0

    def test_recovers_y_and_x_symbols(self):
        self.assertEqual(sc._label_bounds(self.frame,self.rect,'势能曲线'),(100,67,427,400))

    def test_skip_heading_and_nearby_text(self):
        self.frame[72:91, 155:386] = 0
        self.frame[140:150, 410:420] = 0
        self.assertIsNone(sc._label_bounds(self.frame,self.rect,'坐标图'))

    def test_clip_disconnected_leader_only(self):
        frame = np.full_like(self.frame, 245)
        frame[140:325,120:380:8] = 0
        frame[339:410,146:148] = 0
        self.assertEqual(sc._label_bounds(frame,self.rect,'晶格图'),(100,100,400,337))
        frame[325:344,146:148] = 0
        self.assertIsNone(sc._label_bounds(frame,self.rect,'晶格图'))

    def test_diagonal_axis_subscript(self):
        self.frame[391:405, 148:155] = 0
        self.assertEqual(sc._label_bounds(self.frame,self.rect,'速度空间球壳')[-1],409)
        self.frame[391:406, 225:244] = 0
        self.assertEqual(sc._label_bounds(self.frame,self.rect,'速度空间球壳')[-1],400)

    def test_derived_crop_preserves_pixels_and_skips_unrelated_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/'boards').mkdir()
            (root/'pictures').mkdir()
            crop = root/'pictures/fig_0001_slide.png'
            board = root/'boards/board.png'
            orig = cv2.cvtColor(self.frame,cv2.COLOR_GRAY2BGR)
            pic = dict(caption='势能曲线', image='pictures/fig_0001.png', figure_mode='ppt-direct',
                       bbox_native=self.rect,source_image='boards/board.png')
            (root/'pictures.json').write_text(json.dumps(dict(pictures=[pic])),encoding='utf8')
            tex = r'\includegraphics{pictures/fig_0001_slide.png}'
            board.write_bytes(cv2.imencode('.png',orig)[1].tobytes())
            crop.write_bytes(cv2.imencode('.png',255-orig[100:400,100:400])[1].tobytes())
            self.assertEqual(sc.recover_axis_labels(root,tex),tex)
            old = cv2.imencode('.png',orig[100:400,100:400])[1].tobytes()
            crop.write_bytes(old)
            new = sc.recover_axis_labels(root,tex)
            self.assertEqual(new,tex.replace('_slide','_labels'))
            self.assertEqual(sc.recover_axis_labels(root,new),new)
            self.assertEqual(crop.read_bytes(),old)
            result = cv2.imdecode(np.fromfile(root/'pictures/fig_0001_labels.png',np.uint8),1)
            np.testing.assert_array_equal(result,orig[67:400,100:427])

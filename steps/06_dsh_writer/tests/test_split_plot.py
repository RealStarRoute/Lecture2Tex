"""Old slide caches can describe two boards cut from the same chart."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"06_json_to_tex"))
from slide_context import recover_axis_labels


class SplitPlot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"boards").mkdir()
        (self.root/"pictures").mkdir()
        (self.root/"s.mp4").touch()
        self.image = np.full((540,960,3),236,np.uint8)
        self.image[92:440,252:730] = 15
        cv2.rectangle(self.image,(320,141),(674,385),(209,223,77),2)
        cv2.line(self.image,(323,160),(661,379),(50,50,230),3)
        self.pair = [
            dict(image=f"boards/b{i}.png",rect=[230,y,700,y+194],board_id=i,
                 mode="classroom",cause="slide",keep=True,t_start=17,t_picked=21,t_done=22)
            for i,y in enumerate((66,264))]
        self.pic = dict(image="pictures/fig_0012.png",figure_mode="ppt-direct",
                        board_mode="classroom",figure_source="ppt",caption="拟合曲线",
                        source_image=r"boards\b1.png",bbox_native=[24,0,470,150])
        self.tex = r"\includegraphics{pictures/fig_0012_slide.png}"
        self.out = self.root/"pictures/fig_0012_panel.png"
        self.write_crops()

    def write_crops(self):
        for row in self.pair:
            l,t,r,b = row["rect"]
            board = self.image[t-3:b+3,l-3:r+3]
            cv2.imencode(".png",board)[1].tofile(self.root/row["image"])
        cv2.imencode(".png",board[:154,20:474])[1].tofile(self.root/"pictures/fig_0012_slide.png")

    def generate(self, video="s.mp4"):
        (self.root/"pictures.json").write_text(json.dumps(dict(pictures=[self.pic])),encoding="utf8")
        (self.root/"boards.json").write_text(json.dumps(dict(boards=self.pair,video=video)),encoding="utf8")
        with patch.object(cv2,"VideoCapture") as cap:
            cap.return_value.read.return_value = True,self.image
            out = recover_axis_labels(self.root,self.tex)
            if out!=self.tex and (self.root/video).is_file():
                cap.return_value.set.assert_called_once_with(cv2.CAP_PROP_POS_MSEC,21000)
                cap.return_value.release.assert_called_once()
            return out

    def test_actual_pixels_and_legacy_cache_preserved(self):
        originals = {p:p.read_bytes() for p in self.root.rglob("*.png")}
        tex = self.generate()
        self.assertIn("_panel.png",tex)
        np.testing.assert_array_equal(cv2.imdecode(np.fromfile(self.out,np.uint8),1),self.image[92:440,252:730])
        self.assertEqual(recover_axis_labels(self.root,tex),tex)
        self.assertTrue(all(p.read_bytes()==data for p,data in originals.items()))

    def test_no_recovery_without_verified_pair(self):
        row = self.pair[0]
        for field,value in (("t_picked",21.1),("t_start",16),("rect",[229,66,700,260]),
                            ("rect",[230,56,700,250]),("board_id",1),("cause","change"),
                            ("image","boards/../b0.png"),("mode","ppt")):
            with self.subTest(field=field), patch.dict(row,{field:value}):
                self.assertEqual(self.generate(),self.tex)
        self.assertEqual(self.generate("../s.mp4"),self.tex)
        self.pair.append(dict(row))
        self.assertEqual(self.generate(),self.tex)
        self.assertFalse(self.out.exists())

    def test_modified_peer_or_missing_chart(self):
        self.image[120:175,367:522] = 230
        self.assertEqual(self.generate(),self.tex)
        self.image[92:440,317:325] = 15
        self.write_crops()
        self.assertEqual(self.generate(),self.tex)

    def test_cache_only_requires_exact_overlap_and_complete_margins(self):
        self.pair[1]["rect"] = [230,262,700,456]
        self.image[:,697:730] = 236
        self.write_crops()
        # Four shared rows must be identical, not merely visually similar.
        path = self.root/self.pair[0]["image"]
        upper = cv2.imdecode(np.fromfile(path,np.uint8),1)
        upper[-1,208] = 100
        cv2.imencode(".png",upper)[1].tofile(path)
        self.assertEqual(self.generate("absent.mp4"),self.tex)
        self.write_crops()
        self.assertNotEqual(self.generate("absent.mp4"),self.tex)
        view = cv2.imdecode(np.fromfile(self.out,np.uint8),1)
        np.testing.assert_array_equal(view,self.image[92:440,252:697])
        self.image[92:440,697:730] = 15
        self.write_crops()
        self.assertEqual(self.generate("absent.mp4"),self.tex)

    def test_preserve_title_but_never_copy_overlay(self):
        self.image[92:98,650:730] = 198
        self.image[95:103,390:420] = 212
        self.write_crops()
        self.assertNotEqual(self.generate(),self.tex)
        view = cv2.imdecode(np.fromfile(self.out,np.uint8),-1)
        self.assertEqual(view.shape,(348,478,4))
        self.assertTrue(np.all(view[:6,-80:]==0))
        np.testing.assert_array_equal(view[:,:380,:3],self.image[92:440,252:632])

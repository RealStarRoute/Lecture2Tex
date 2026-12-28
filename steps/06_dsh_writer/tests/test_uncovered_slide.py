"""Offline, generated slide fixtures and a local mock video reader."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uncovered_slide import uncovered_diagram


class UncoveredSlideTests(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"sample.mp4").touch()
        self.board = dict(image="boards/board.png", mode="ppt", rect=[0,0,600,380],
                          time_spans=[[10,59]], t_start=50, t_picked=58)
        self.manifest = dict(video="sample.mp4", boards=[self.board])
        self.pic = dict(board_mode="ppt", source_image=r"boards\board.png",
                        bbox_native=[100,150,210,290], bbox_refined=[80,115,530,348],
                        anchor_text="思考题：变化趋势如何？", refine={"role":"题设"})
        self.early = np.full((380,600,3),235,np.uint8)
        cv2.putText(self.early, "What is the graph?", (64,65),0,1,(0,0,0),2)
        cv2.line(self.early,(95,300),(510,300),(0,0,0),2)
        cv2.line(self.early,(95,300),(95,130),(0,0,0),2)
        cv2.line(self.early,(95,300),(500,150),(0,0,0),2)
        self.late = self.early.copy()
        cv2.rectangle(self.late,(165,156),(432,315),(175,180,130),-1)
        for y in (201,249,289):
            cv2.putText(self.late,"Answer:",(182,y),0,1.2,(0,0,0),3)

    def restore(self, late=None, early=None):
        (self.root/"boards.json").write_text(json.dumps(self.manifest),"utf8")
        with patch("cv2.VideoCapture") as video:
            cap = video.return_value
            cap.read.return_value = (True, self.early if early is None else early)
            result = uncovered_diagram(self.root, self.late if late is None else late, self.pic)
            if video.called:
                cap.release.assert_called_once()
            return result

    def test_returns_original_pixels_only(self):
        import numpy as np
        self.assertTrue(np.array_equal(self.restore(), self.early[107:356,72:538]))
        self.board["rect"] = [0, 0, 300, 190]
        self.assertTrue(np.array_equal(self.restore(), self.early[107:356,72:538]))

    def test_rejects_unrelated_slide_same_graph_and_wrong_graph_same_title(self):
        for box in ((0,98,0,600),(116,350,80,160),(156,316,165,433)):
            first = self.early.copy()
            a,b,c,d = box
            first[a:b,c:d] = 235
            self.assertIsNone(self.restore(early=first))
        self.assertIsNone(self.restore(early=self.late))

    def test_do_not_decode_without_an_overlay_or_provenance(self):
        with patch("cv2.VideoCapture") as video:
            (self.root/"boards.json").write_text(json.dumps(self.manifest),"utf8")
            self.assertIsNone(uncovered_diagram(self.root,self.early,self.pic))
            lecture_fig = dict(self.pic, anchor_text="两个函数", refine={"role":"结构"})
            self.assertIsNone(uncovered_diagram(self.root,self.late,lecture_fig))
            self.manifest["video"] = "../outside.mp4"
            (self.root/"boards.json").write_text(json.dumps(self.manifest),"utf8")
            self.assertIsNone(uncovered_diagram(self.root,self.late,self.pic))
            self.manifest["video"] = "sample.mp4"
            self.board["time_spans"] = [[50,59]]
            (self.root/"boards.json").write_text(json.dumps(self.manifest),"utf8")
            self.assertIsNone(uncovered_diagram(self.root,self.late,self.pic))
            video.assert_not_called()

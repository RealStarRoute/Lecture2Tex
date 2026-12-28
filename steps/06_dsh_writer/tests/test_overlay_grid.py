import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slide_context import recover_overlay_grid


class TestOverlayGrid(unittest.TestCase):
    def setUp(self):
        import cv2
        import numpy as np
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lecture = Path(temp.name)
        self.pic = dict(board_mode="ppt", source_image=r"boards\lesson.png", bbox_native=[20,350,280,510])
        self.board = dict(mode="ppt", image="boards/lesson.png", rect=[36,0,756,540],
                          t_start=40, t_picked=43, t_done=44)
        self.manifest = dict(video="test.mp4", boards=[self.board])
        (self.lecture/"test.mp4").touch()
        self.clean = np.full((540,720,3),231,np.uint8)
        # Deliberately use a different number of panels, colors and time range.
        for y in (30,205,380):
            for x in (70,235,400):
                cv2.rectangle(self.clean,(x,y),(x+111,y+104),(60,60,60),1)
                for offset in range(12,100,12):
                    cv2.line(self.clean,(x+10,y+offset),(x+101,y+offset),(60,60,60))
                for dx,dy in ((20,24),(56,72),(84,84)):
                    cv2.circle(self.clean,(x+dx,y+dy),5,(30,45,219),-1)
        self.late = self.clean.copy()
        self.late[186:326,:] = (190,130,116)
        cv2.putText(self.late, "RESULT", (65,280),0,2,(0,0,0),4)

    def recover(self, candidate):
        import numpy as np
        (self.lecture/"boards.json").write_text(json.dumps(self.manifest),"utf8")
        whole = np.zeros((540,960,3),np.uint8)
        whole[:,36:756] = candidate
        with patch("cv2.VideoCapture") as video:
            cap = video.return_value
            cap.read.return_value = (True, whole)
            result = recover_overlay_grid(self.lecture,self.pic,self.late)
            if video.called:
                cap.release.assert_called_once()
                for call in cap.set.call_args_list:
                    self.assertTrue(40000 <= call.args[1] < 43000)
            return result

    def test_returns_unmodified_pixels(self):
        import numpy as np
        result = self.recover(self.clean)
        self.assertIsNotNone(result)
        self.assertGreater(result.shape[1],511)
        self.assertTrue(np.array_equal(result,self.clean[:,:result.shape[1]]))

    def test_reject_overlay_missing_center_and_mismatches_on_either_side(self):
        self.assertIsNone(self.recover(self.late))
        for area in ((186,326,0,720),(41,64,80,98),(394,414,80,98),(204,318,222,351)):
            with self.subTest(area=area):
                candidate = self.clean.copy()
                y,b,x,r = area
                candidate[y:b,x:r] = 231
                self.assertIsNone(self.recover(candidate))

    def test_no_recovery_if_crop_unrelated_or_metadata_untrusted(self):
        self.pic["bbox_native"] = [550,0,700,500]
        self.assertIsNone(self.recover(self.clean))
        self.pic["bbox_native"] = [20,350,280,510]
        self.manifest["video"] = "../unexpected.mp4"
        self.assertIsNone(self.recover(self.clean))
        with patch("cv2.VideoCapture") as video:
            self.assertIsNone(recover_overlay_grid(self.lecture,self.pic,self.clean))
            video.assert_not_called()

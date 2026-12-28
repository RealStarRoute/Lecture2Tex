"""筛选数学图时保留不同证据和正文引用。"""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_selection as fs


class SketchSelectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/"pictures").mkdir()

    def fig(self, number, title):
        value = dict(text="板书："+title, caption="板书："+title, id=str(number), t=number*18,
                     image=f"pictures/fig_{number:04d}.png")
        fs.preserve_graph_evidence(value, self.root)
        return value

    def test_two_different_numeric_axes_have_different_titles(self):
        x = self.fig(1, r"手绘数轴，标有 $x_0$、$x_0+\delta$、$x_0-\delta$")
        beta = self.fig(2, r"手绘数轴，标有 $0$、$\beta$ 及区间")
        self.assertIn(r"\delta", x["text"])
        self.assertIn(r"\beta", beta["text"])
        self.assertNotEqual(x["text"], beta["text"])
        self.assertNotIn("原函数", self.fig(3, r"手绘 $y=\arccos x$ 函数图像")["text"])

    def test_only_drop_unreferenced_unrelated_marks(self):
        marks = self.fig(1, "手绘大圈与小圈，内有带圈数字")
        for text in ["图中曲线\n%%FIG1%%", "%%FIG1%%\n上图", "边界上的点\n%%FIG1%%",
                     "%%FIG1%%\n见图 1", r"%%FIG1%% \ref{fig:1}"]:
            self.assertEqual(fs._filter_sketches(text,[marks],self.root)[0],text)
        self.assertEqual(fs._filter_sketches("函数的性质\n%%FIG1%%",[marks],self.root)[1],[])

    def test_matching_shifted_chalk_but_not_added_strokes_or_missing_files(self):
        import cv2
        import numpy as np
        a,b = (self.fig(i, "手绘函数图像及辅助线") for i in [1,2])
        c = self.fig(3, "手绘间断点与曲线")
        def check(extra=""):
            return fs._filter_sketches("%%FIG1%%\n%%FIG2%%"+extra+"\n%%FIG3%%",[a,b,c],self.root)
        self.assertEqual(check()[2],[])
        board = np.full((100,150),60,np.uint8)
        cv2.line(board,(25,5),(25,90),225,2)
        cv2.line(board,(15,55),(120,55),220,2)
        cv2.ellipse(board,(63,60),(32,42),0,180,350,211,2)
        def save(fig, data):
            (self.root/fig["image"]).write_bytes(cv2.imencode(".png", data)[1].tobytes())
        save(a,board)
        save(b,board[:,10:])
        text, kept, skipped = check()
        self.assertEqual([k["id"] for k in kept], ["1","3"])
        self.assertEqual(kept[1]["_n"],2)
        self.assertTrue(text.endswith("%%FIG2%%"))
        self.assertEqual(skipped,[{"id":"2","reason":"repeated_chalk"}])
        self.assertFalse(check("上图说明")[2])
        b["t"] = 1000
        self.assertFalse(check()[2])
        b["t"] = 45
        cv2.rectangle(board,(50,12),(140,71),220,3)
        save(b,board[:,10:])
        self.assertFalse(check()[2])

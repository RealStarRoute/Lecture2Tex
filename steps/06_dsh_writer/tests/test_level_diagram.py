from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from level_diagram import repair


TEX = r"""\begin{tabular}{lrrr}
个人票数（降序）
\(4,0,0\) & 3 & 2 & 6 \\
\(3,1,0\) & 6 & 1 & 6 \\
\(2,2,0\) & 3 & 1 & 3 \\
\(2,1,1\) & 3 & 0 & 0 \\
\end{tabular}
\tsmarkcopy{0:30}{能级示意图给出一个具体占据情形：纵轴为能量，刻度 \(0,2E,4E\)，图中两个粒子在 \(2E\)，一个在 \(0\)。}
\begin{center}
\includegraphics{pictures/example.png}
\end{center}"""


class LevelDiagramTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root/"pictures").mkdir()

    def draw(self, points, labels=True):
        img = Image.new("RGB",(180,150),"white")
        pen = ImageDraw.Draw(img)
        for i in range(5):
            y = 120-i*20
            pen.line((55,y,170,y), fill="black")
            if i%2==0 or not labels:
                pen.rectangle((15,y-3,25,y+3),fill="black")
        for j,i in enumerate(points):
            x,y = 70+j*22,120-i*20
            pen.ellipse((x-6,y-6,x+6,y+6),fill="cyan")
        img.save(self.root/"pictures/example.png")

    def test_alternate_measured_states(self):
        for points,w in [((3,1,0),6),((2,2,0),3)]:
            self.draw(points)
            out = repair(TEX,self.root)
            self.assertIn(str(points).replace(" ",""),out)
            self.assertIn(rf"\({w}\) 个微观态",out)
            self.assertIn("每隔两级",out)
            self.assertEqual(out,repair(out,self.root))
            self.assertEqual(out.count("\n"),TEX.count("\n"))

    def test_require_unambiguous_evidence(self):
        self.assertEqual(repair(TEX,self.root),TEX)
        for points in [(3,0,0),(3,1),(3,1,.45)]:
            self.draw(points)
            self.assertEqual(repair(TEX,self.root),TEX)
        self.draw((3,1,0),False)
        self.assertEqual(repair(TEX,self.root),TEX)
        self.draw((3,1,0))
        for bad in [TEX.replace("3 & 2 & 6","3 & 2 & 9"),TEX.replace("0,2E","0,1E"),
                    TEX.replace("2,2,0","2,2,1"),TEX.replace("能级示意图","反例：能级示意图")]:
            self.assertEqual(repair(bad,self.root),bad)

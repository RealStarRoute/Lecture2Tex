"""Offline grid and chapter-ownership tests with synthetic, unrelated readings."""
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class SparseMeasurementsTest(unittest.TestCase):
    title = "测站读数汇总"
    source = ["测站 年度 间隔 (天) 实测值 测量误差 速率上限",
              "东区 2001 2.4 0.98", "西区 2002 3.5 < 0.2 7 m/s",
              "南区 2006–2008 3.5 0.2 0.005 4 m/s", "北区 2010 9.7 0.3"]
    grid = r"""\begin{center}
\begin{tabular}{llccc}
\toprule
测站 & 年度 & 间隔（天） & 实测值 & 测量误差 \\
\midrule
东区 & 2001 & 2.4 & 0.98 & \\
西区 & 2002 & 3.5 & \(<0.2\) & 7 m/s \\
南区 & 2006--2008 & 3.5 & 0.2 & 0.005，4 m/s \\
北区 & 2010 & 9.7 & 0.3 & \\
\bottomrule
\end{tabular}
\end{center}"""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lecture = Path(directory.name)
        (self.lecture/"boards").mkdir()
        self.path = self.lecture/"boards/test.png"
        self.section = dict(title=self.title,blocks=[
            dict(kind="text", text=line, src=f"ocr:B052L{n:03}",board="boards/test.png")
            for n,line in enumerate(self.source,4)])
        self.render()

    def render(self, extra=False):
        im = Image.new("L",(900,530),240)
        d = ImageDraw.Draw(im)
        d.rectangle((60,48,840,106),fill=232)
        for j in range(1,6):
            x=60+j*130
            d.line((x,48,x,426),fill=220,width=2)
        for i in range(5):
            y=106+i*80
            d.line((60,y,840,y),fill=230,width=2)
        for i in range(4):
            for j in range(6):
                if j==5 and i not in (1,2) or j==4 and i!=2 and not (extra and i==1):
                    continue
                x,y=73+130*j,126+80*i
                d.text((x,y),str(25*i+j),fill=20)
        im.save(self.path)

    def read(self):
        return c.sparse_table(self.lecture,self.section)

    def test_recovers_all_omitted_and_collapsed_tail_columns(self):
        table=self.read()
        self.assertEqual([r[-2:] for r in table["rows"]],
                         [["",""],["","7 m/s"],["0.005","4 m/s"],["",""]])
        short="\n".join(
            line.rsplit("&",1)[0].rstrip()+r" \\" if "&" in line else line.replace("llccc","llcc")
            for line in self.grid.splitlines())
        for original in (short,self.grid):
            fixed=c._confirmed_table_body(original,table)
            self.assertIn(r"测量误差 & 速率上限 \\",fixed)
            self.assertIn(r"\(<0.2\) &  & 7 m/s \\",fixed)
            self.assertIn(r"0.2 & 0.005 & 4 m/s \\",fixed)
            self.assertEqual(c._confirmed_table_body(fixed,table),fixed)
            self.assertEqual(fixed.count("&"),25)

    def test_missing_board_unaligned_cells_and_mixed_units_are_not_guessed(self):
        self.path.unlink()
        self.assertIsNone(self.read())
        self.render(extra=True)
        self.assertIsNone(self.read())
        self.render()
        self.section["blocks"][2]["text"]=self.source[2].replace("m/s","kg")
        self.assertIsNone(self.read())
        self.section["blocks"][2]["text"]=self.source[2]
        self.section["blocks"][3]["src"]="ocr:B053L001"
        self.assertIsNone(self.read())

    def test_mismatch_preserves_existing_tex(self):
        evidence=self.read()
        for source in (self.grid.replace("7 m/s","5 m/s"), self.grid.replace("南区","中区"),
                       self.grid.replace("0.98","0.97"), self.grid.replace("实测值","期望值"),
                       self.grid.replace("北区",r"北区\label{keep}"),self.grid+"\n"+self.grid):
            self.assertEqual(c._confirmed_table_body(source,evidence),source)

    def test_ownership_requires_confirmed_table_at_both_ends(self):
        table=self.read()
        prior = "\\section{观测条件}\n保留推导。\n\\subsection{"+self.title+"}\n下表汇总了试验结果。\n"
        old=prior+self.grid+"\n表中记录的是现场读数。"
        new=c._confirmed_table_body(self.grid,table)
        shorter=c._drop_duplicate_table(old,new,table)
        self.assertIn("保留推导",shorter)
        self.assertIn("现场读数",shorter)
        self.assertNotIn("tabular",shorter)
        for unsafe in (old+"\n%%FIG4%%",old+r"\[p=mv\]",old.replace("西区","东区"),
                       old.replace(self.title,"其他表格"),old+"另附 12345 个数据。"):
            self.assertEqual(c._drop_duplicate_table(unsafe,new,table),unsafe)
        self.assertEqual(c._drop_duplicate_table(old,self.grid,table),old)
        self.assertEqual(c._drop_duplicate_table(old,"",table),old)

    def test_neighbor_keeps_speech_and_equations(self):
        section=c.packet([self.section],0,1)+"\n21 speech asr:123 口述\n25 formula ocr:B053L05 公式"
        reduced=c._neighbor_table(section,self.read())
        self.assertIn("测量误差",reduced)
        self.assertIn("口述",reduced)
        self.assertIn("公式",reduced)
        self.assertNotIn("2002",reduced)
        self.assertIn("2002",section)

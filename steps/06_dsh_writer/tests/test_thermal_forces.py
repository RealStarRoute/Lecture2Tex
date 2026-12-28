"""Pair-force graph and conservative thermal evidence recovery."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair_forces


class ThermalForces(unittest.TestCase):
    doc = (r"\tsmarkcopy{03:00}{热量。}" "\n" r"\tsmarkcopy{04:02}{热容是……}" "\n"
           r"\subsection{例题}" "\n" r"\tsmarkcopy{08:05}{例8-11}" "\n" r"\end{document}")

    def replay(self, content, kind, picked=None):
        with tempfile.TemporaryDirectory() as tmp:
            if picked:
                (Path(tmp)/"boards.json").write_text(json.dumps({"boards":[{"image":"slide","t_picked":picked}]}),encoding="utf8")
            blocks = [dict(kind=kind, text=line, t=200+i if kind == "speech" else 450+i,
                           board="slide", src="ocr:1") for i, line in enumerate(content)]
            (Path(tmp)/"fuse.json").write_text(json.dumps({"sections":[{"blocks":blocks}]}),encoding="utf8")
            result = repair_forces(self.doc, tmp)
            self.assertEqual(result, repair_forces(result, tmp))
            return result

    def test_attraction_vs_net(self):
        text = (r"分子间 Lennard-Jones 势。斥力递减；引力 \(F_2\) 位于第四象限，其绝对值随 \(r\) 增大先增后减并趋于零；"
                "合力在极小值后上升，其绝对值先增后减。")
        self.assertEqual(repair_forces(text,None), text.replace("先增后减","单调减小",1))
        for other in ("判断正误："+text, text.replace("Lennard-Jones","其他"),text.replace("引力","合力")):
            self.assertEqual(repair_forces(other,None),other)

    def test_numbered_slide_not_example(self):
        result = self.replay(["作业","8-11","42"],"text")
        self.assertIn(r"\tsmarkcopy{07:30}{课件所列作业题号：8-11。}",result)
        self.assertLess(result.index("作业"),result.index("例题"))
        self.assertIn(r"\tsmarkcopy{07:59}",self.replay(["作业","8-11"],"text",479))
        for bad in (["作业","8-11","取消"],["作业","8-11-12"],["上次作业","8-11"]):
            self.assertEqual(self.replay(bad,"text"),self.doc)

    def test_density_and_units_required(self):
        data = ["致密材料","体积热容约二乘十的六次方，每立方米每开尔文。","水是四点二乘十的六次方。","水的热容与氢键有关"]
        result = self.replay(data,"speech")
        self.assertIn(r"\tsmarkcopy{03:21}",result)
        self.assertIn(r"4.2\times10^6",result)
        self.assertIn("氢键",result)
        for i in range(3):
            self.assertEqual(self.replay(data[:i]+data[i+1:],"speech"),self.doc)

"""Conservative heat-cycle corrections; new passages require matching audio."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from heat_cycles import repair


class HeatCycles(unittest.TestCase):
    def replay(self, text, speech=()):
        with tempfile.TemporaryDirectory() as root:
            items = [dict(start=t,text=s) for t,s in speech]
            (Path(root)/"asr.json").write_text(json.dumps(dict(segments=items)),encoding="utf8")
            result = repair(text,root)
            self.assertEqual(repair(result,root),result)
            for stamp in re.findall(r"\\tsmarkcopy\{[\d:]+\}",text):
                self.assertIn(stamp,result)
            return result

    def test_heat_capacity(self):
        claim = r"热扩散系数 \(\kappa\) 对应粒子扩散系数 \(D\)。"
        equation = r"\[C\frac{\partial T}{\partial t}=\kappa\nabla^2 T\]"
        self.assertIn(r"\kappa/C",self.replay(equation+claim))
        for other in (claim, equation[0:2]+equation[3:]+claim,"判断正误："+equation+claim):
            self.assertEqual(self.replay(other),other)

    def test_engine_efficiency(self):
        text = r"高温热源和低温热源之间的热机 \(\eta<1\)；温度越高，效率越好。"
        self.assertIn("冷源温度固定",self.replay(text))
        self.assertEqual(self.replay("辨析："+text),"辨析："+text)
        cop = "制热与制冷系数。空调一度电可转换四度热量，约为三四倍的制冷效率。"
        self.assertIn("供热系数为 4",self.replay(cop))
        self.assertNotIn("三四倍",self.replay(cop))

    def test_strokes(self):
        text = "内燃机的工作过程为进气、喷油、点燃、燃烧、膨胀做功、排气，再吸气，分为两冲程与四冲程。飞机油放在机翼中以平衡重量，迫降前需放油。"
        fixed = self.replay(text)
        self.assertIn("压缩",fixed)
        self.assertNotIn("迫降前",fixed)

    def test_exercise_must_have_nearby_evidence(self):
        text = (r"\subsection{绝热线不相交的证明}" "\n"
                r"\tsmarkcopy{02:28}{反证法，作等温线。故两绝热线不能相交。}" "\n\n% packets: 1-3\n")
        msg = "思考题，如果等温线画在下方，如何证明？"
        fixed = self.replay(text,[(162,msg)])
        self.assertIn(r"\tsmarkcopy{02:42}{思考题",fixed)
        self.assertTrue(fixed.endswith("% packets: 1-3\n"))
        for speech in ([],[(1020,msg)],[(162,"不用做"+msg)],[(162,"下面讨论另一个思考题")]):
            self.assertEqual(self.replay(text,speech),text)

    def test_apparatus(self):
        text = "\\tsmarkcopy{03:00}{制冷机原理。}\n\n\\tsmarkcopy{03:47}{制冷系数。}"
        speech = [(200,"制冷机有压缩机"),(203,"两个换热器，一个毛细管。")]
        self.assertIn(r"\tsmarkcopy{03:20}{典型蒸气",self.replay(text,speech))
        self.assertEqual(self.replay(text,speech[:1]),text)

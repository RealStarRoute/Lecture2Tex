import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair_sampling


SAMPLE = r"""\subsection{少数分子的温度}
真空容器内仅有几个分子，有温度吗？
\tsmarkcopy{02:08}{没有。}\tsmarkcopy{02:20}{温度是大量气体分子热运动的集体表现。}\tsmarkcopy{02:30}{对个别分子或少数几个分子，说它有温度是没有意义的。}\tsmarkcopy{02:32}{只有当分子数足够多时，统计平均值才有确定意义，涨落才相对较小。}"""

SPEED = r"""\subsection{方均根速率}
摩尔质量 \(M=28\times10^{-3}\,\mathrm{kg/mol}\)，\(T=373\,\mathrm{K}\)
\[
\sqrt{\overline{v^2}}=\sqrt{\frac{3RT}{M}}
=\sqrt{\frac{3\times8.31\times373}{28\times10^{-3}}}
=5.74\times10^{2}\,\mathrm{m/s}.
\]"""


class SamplingTest(unittest.TestCase):
    def test_spoken_exception(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"asr.json"
            words = "几个分子也想得到温度，时间上面做平均，时间特别长，类似情况下也可以得到温度。"
            for start, phrase in [(150,words), (900,words), (150,"几个分子也想得到温度。")]:
                path.write_text(json.dumps({"segments":[{"start":start,"text":phrase}]}),encoding="utf8")
                result = repair_sampling(SAMPLE,temp)
                if start == 150 and phrase == words:
                    self.assertIn("时间采样能代表平衡分布",result)
                    self.assertNotIn("没有。",result)
                    self.assertEqual(result,repair_sampling(result,temp))
                    self.assertEqual(re.findall(r"\d+:\d+",SAMPLE),re.findall(r"\d+:\d+",result))
                else:
                    self.assertEqual(result,SAMPLE)

    def test_speed_and_decimals(self):
        self.assertEqual(repair_sampling(SPEED,None),SPEED.replace("5.74","5.76"))
        oxygen = SPEED.replace("28","32").replace("373","300")
        self.assertEqual(repair_sampling(oxygen,None),oxygen.replace("5.74","4.83"))
        for tex in (SPEED.replace("5.74","5.76"), SPEED.replace("T=373","T=300"),
                    SPEED.replace("M=28","M=32"), SPEED.replace("m/s","km/h"),
                    SPEED.replace("方均根速率","反例：方均根速率"), SAMPLE):
            self.assertEqual(repair_sampling(tex,None),tex)

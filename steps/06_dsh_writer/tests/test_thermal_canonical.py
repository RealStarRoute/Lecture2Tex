import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair_canonical


WEIGHT = r"在温度为 \(T\) 的平衡态下，经典正则系综的粒子按微观状态（如速度、位置）的分布，即在某一状态区间的粒子数与该状态区间内一个粒子的能量 \(\varepsilon\) 有关，且与 \(e^{-\varepsilon/(kT)}\) 成正比。"
EVENT = r"""对某个粒子而言，具有能量值 \(\varepsilon_i\) 的概率，或该能量（能级）被粒子占据（填充）的概率为}
\[
P_i=\frac{\overline{n_i}}{N},
\]"""


class CanonicalTest(unittest.TestCase):
    def test_preserve_math_anchors(self):
        src = r"\tsmarkcopy{05:28}{" + WEIGHT + "}\n" + r"\tsmarkcopy{12:10}{" + EVENT
        out = repair_canonical(src)
        self.assertIn("态密度", out)
        self.assertIn("随机选取一个粒子", out)
        self.assertIn(r"\tsmarkcopy{05:28}{经典", out)
        self.assertIn(r"\tsmarkcopy{12:10}{能级", out)
        self.assertTrue(out.endswith(EVENT[EVENT.index("}") :]))
        self.assertEqual(out, repair_canonical(out))

    def test_paraphrase(self):
        text = r"经典正则系综的粒子按微观状态的分布，在某状态区间内的粒子数与 \(e^{-\epsilon/(kT)}\) 成正比。"
        self.assertIn("态密度", repair_canonical(text))
        text = EVENT.replace("能量（能级）", "能级").replace("（填充）", "").replace("}", "", 1)
        self.assertIn("随机选取", repair_canonical(text))

    def test_leave_exceptions(self):
        for src in ("反例。\n" + WEIGHT, WEIGHT + "对吗？", WEIGHT.replace("某一", "相同体积的"),
                    WEIGHT.replace("正则", "巨正则"), EVENT.replace("{N}", "{Q}"),
                    "判断正误。\n" + EVENT, EVENT.splitlines()[0], "% " + WEIGHT):
            self.assertEqual(repair_canonical(src), src)


if __name__ == "__main__":
    unittest.main()

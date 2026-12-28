from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transport_consistency import repair


class TransferTests(unittest.TestCase):
    def test_require_same_emission_law_and_no_fixed_conditions(self):
        law = "\\[\nq=\\epsilon\\sigma T^{4}\n\\]\n发射率定义。"
        note = "辐射热流密度一般很小，常规散热问题中不优先考虑热辐射。"
        plain = law + note
        self.assertIn("换热系数", repair(plain))
        self.assertEqual(repair(plain), repair(repair(plain)))
        for control in (note, law+"本例采用强制对流。"+note, law+"假设"+note,
                        plain.replace("^{4}", "^2"),r"\begin{example}"+plain+r"\end{example}"):
            self.assertEqual(repair(control), control)

    def test_preserve_reset_and_measurement_distinction(self):
        note = "麦克斯韦妖。获取并记录信息时小妖的记忆熵降低，环境熵增加。注意擦除。"
        self.assertIn("等概率", repair(note))
        for control in (note.replace("获取并记录信息时", "擦除时"), "判断正误："+note,
                        note.replace("麦克斯韦妖", "讨论条件熵")):
            self.assertEqual(repair(control), control)

    def test_isolation_requires_neighboring_law(self):
        a = "可逆绝热过程是等熵过程，孤立系统有相应规律。凡涉及不可逆的过程，都是熵增过程。"
        self.assertEqual(repair(a), a)
        self.assertIn("总熵增加",repair(a+"\n熵增加原理"))
        self.assertNotIn("总熵增加",repair(a+"\n反例：熵增加原理"))

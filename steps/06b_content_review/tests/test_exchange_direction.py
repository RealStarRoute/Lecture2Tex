"""分系统的熵变已推导时，局部修订不能暗中换掉能量交换的正方向。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import local_patch as lp


class ExchangeDirectionTest(unittest.TestCase):
    def test_changes_need_consistent_direction(self):
        proof = [r"\Delta S=(-\frac{1}{T_1}\Delta E)+(\frac{1}{T_2}\Delta E)",
                 r"&=\left(\frac{1}{T_2}-\frac{1}{T_1}\right)\Delta E"]
        before = r"\Delta S=\left(\frac{1}{T_2}-\frac{1}{T_1}\right)\Delta E."
        changed = r"\Delta S=(\dfrac{1}{T_{1}}-\frac{1}{T_2})\Delta E."
        def check(context, new):
            lp._check_linked_scope({"lines": context+[before]}, {}, len(context)+1, len(context)+1, new)
        with self.assertRaises(lp.PatchError):
            check(proof, changed)
        check([], changed)
        check(proof[1:], changed)
        check(proof, before+" ")
        check(proof, r"此处改用 \(\Delta E=dE_1\)。"+changed)
        check(proof, changed.replace(r"\Delta E",r"\Delta U"))
        check(["以下为反例"]+proof, changed)

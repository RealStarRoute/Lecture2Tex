"""本地 SymPy 确定性符号验算（sympy_check.py）单元测试。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
if str(STEP) not in sys.path:
    sys.path.insert(0, str(STEP))

import sympy_check as SC  # noqa: E402


class SympyCheckTest(unittest.TestCase):
    def test_graceful_when_unavailable_or_non_equation(self):
        self.assertEqual(SC.verify_equality("纯中文句子")["status"], "skipped")
        self.assertEqual(SC.verify_equality(r"$F = m a$")["status"], "skipped")
        self.assertEqual(SC.verify_equality(r"$y = x^2$")["status"], "skipped")

    @unittest.skipUnless(SC.available(), "sympy not installed in this python")
    def test_identity_holds_and_false_detection(self):
        # 恒成立：陀螺进动 sin(theta) 约去
        r1 = SC.verify_equality(r"$\frac{m g r \sin\theta}{J \omega \sin\theta} = \frac{m g r}{J \omega}$")
        self.assertEqual(r1["status"], "identity_holds", r1)
        # 恒成立：平方差公式
        r2 = SC.verify_equality(r"$a^2 - b^2 = (a-b)(a+b)$")
        self.assertEqual(r2["status"], "identity_holds", r2)
        # 恒成立：根式有理化正确版
        r3 = SC.verify_equality(r"$\sqrt{\frac{2}{5}} = \frac{\sqrt{10}}{5}$")
        self.assertEqual(r3["status"], "identity_holds", r3)
        # 确凿算错：根式有理化错误版（信物/2 L733 真实错误）
        r4 = SC.verify_equality(r"$\sqrt{\frac{2}{5}} = \frac{\sqrt{10}}{2}$")
        self.assertEqual(r4["status"], "identity_false", r4)
        # 确凿算错：平方差错写为完全平方
        r5 = SC.verify_equality(r"$a^2 - b^2 = (a+b)^2$")
        self.assertEqual(r5["status"], "identity_false", r5)


if __name__ == "__main__":
    unittest.main()

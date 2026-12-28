"""只免除整板仅有排版差异的第三次识图。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arbitrate as ar  # noqa: E402


class DisplayEquivalenceTest(unittest.TestCase):
    def test_whole_board_equivalent(self):
        for a, b in (
            ("增大 (为保证面积为 1 , 高度降低),", "增大（为保证面积为1，高度降低），"),
            (r"$\vec{F} + \vec{F}_{\mathrm{I}}=m\vec{a}'$",
             r"$\vec{F}+\vec{F}_{\mathrm{I}}=m\vec{a}^{\prime}$"),
            (r"$m_2:\quad F_{\text{N}}=m_2 a'_2\sin\alpha$",
             r"$m_{2}: F_{\mathrm{N}}=m_{2} a_{2}'\sin\alpha$"),
            (r"$d=x_2-x'_2$", r"$d=x_{2}-x_{2}^{\prime}$"),
            (r"$f(x)\Bigg | _ { - \infty } ^ { + \infty }$",
             r"$f(x)\bigg|_{-\infty}^{+\infty}$"),
            (r"坐标系 $\begin{cases}\text{直角}\\\text{自然}\end{cases}$",
             r"坐标系 $\left\{\begin{array}{l}\text { 直角 } \\ \text { 自然 }\end{array}\right.$"),
        ):
            with self.subTest(a=a, b=b):
                self.assertTrue(ar._display_equivalent(a, b))
                self.assertEqual(ar.disputes([a], [b]), [])
                self.assertEqual(ar.disputes([b], [a]), [])

    def test_readings_not_identical(self):
        for a, b in (
            ("增大(面积为 1 2)", "增大（面积为12）"),
            ("增大(面积为1)", "减小（面积为1）"),
            (r"$d=x_2-x'_2$", r"$d=x_{2}-x_{1}^{\prime}$"),
            (r"$d=x_2-x'_2$", r"$d=x_{2}-x_{2'}$"),
            (r"$x'_1$", r"$x_{1}$"), (r"$x''_1$", r"$x_{1}^{\prime}$"),
            (r"$x'_{12}$", r"$x_1'2$"), (r"$x^{\prime n}$", r"$x'n$"),
            (r"$x'+1\quad 2$", r"$x^{\prime}+12$"),
            (r"$x'\text{a b}$", r"$x^{\prime}\text{ab}$"),
            (r"$F_N=m a'_2$", r"$F_{\text{N}}=m a_{2}'$"),
            (r"$f(x)\Bigg|_{-1}^{+1}$", r"$f(x)\bigg|_{+1}^{-1}$"),
            (r"$\begin{cases}\text{甲}\\\text{乙}\end{cases}$",
             r"$\left\{\begin{array}{l}\text{乙}\\\text{甲}\end{array}\right.$"),
            (r"$x' = 0", r"$x^{\prime} = 0"),
        ):
            with self.subTest(a=a, b=b):
                self.assertFalse(ar._display_equivalent(a, b))

    def test_mixed_board_preserves_original_vote_and_order(self):
        a = [r"$\vec{a}'=0$", r"$x_1+x_2=3$"]
        b = [r"$\vec{a}^{\prime}=0$", r"$x_1+x_2=4$"]
        with patch.object(ar, "_display_equivalent", return_value=False):
            before = ar.disputes(a, b)
        self.assertEqual(len(before), 2)
        self.assertEqual(ar.disputes(a, b), before)
        self.assertTrue(ar.disputes(a[1:], b[1:]))


if __name__ == "__main__":
    unittest.main()

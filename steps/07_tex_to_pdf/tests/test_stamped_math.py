import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tex_to_pdf import _repair_stamped_scripts as repair


class StampedMathTest(unittest.TestCase):
    def test_repair_only_plain_prose(self):
        stamp = r"\tsmarkcopy{11:47}{因子 e^{-E_i/(kT)}。}"
        body = stamp + "\n" + r"这里 E_2-E_1=\Delta E 为能量差。" + "\n" + r"能量为 \frac12 kT。"
        fixed = repair(body)
        for term in (r"e^{-E_i/(kT)}", r"E_2-E_1=\Delta E", r"\frac12 kT"):
            self.assertIn(r"\("+term+r"\)", fixed)
        self.assertEqual(fixed, repair(fixed))

    def test_code_and_display_untouched(self):
        stamp = r"\tsmarkcopy{11:47}{这里 \(n_i\) 是占据数。}"
        body = "\n".join([stamp, r"\[", r"\overline{n_i}=\text{粒子数}", r"\]",
                          r"在此 \url{file_x}。", r"这里 $a_i$。", r"% 这里 x_i。",
                          r"\begin{verbatim}", "这是 a_i", r"\end{verbatim}"])
        self.assertEqual(body, repair(body))


class StampedRepeatTest(unittest.TestCase):
    def test_only_identical_stamped_display_and_explanation(self):
        from tex_to_pdf import _collapse_stamped_repeats as collapse
        pair = "\n".join([r"\[",r"\frac{P(x)}{Q(x)}=\sum_{i=1}^{r}\frac{A_i}{x-a_i}",r"\]",
                          r"\tsmarkcopy{11:47}{其中一次因子的分子是常数。}"])
        middle = r"\tsmarkcopy{11:47}{反复应用引理，得到上述分解。}"
        tail = r"\tsmarkcopy{11:47}{结合以上计算即可。}"
        start = pair+middle+"\n"
        result = collapse(start+pair+tail)
        self.assertEqual(result, pair+middle+tail)
        self.assertEqual(result, collapse(result))
        for other in (pair.replace("47","48"), pair.replace("A_i","B_i"), pair.replace("常数","常量")):
            self.assertEqual(collapse(start+other+tail), start+other+tail)
        self.assertEqual(collapse(start+pair), start+pair)

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statistical_language import repair, _MARK


class EntropyLimits(unittest.TestCase):
    def checked(self, text):
        fixed = repair(text)
        self.assertNotEqual(text, fixed)
        self.assertEqual(_MARK.findall(text), _MARK.findall(fixed))
        self.assertEqual(fixed, repair(fixed))
        return fixed

    def test_board(self):
        for a,b in ((100,1500),(12,40)):
            text = rf"""棋盘共 \({a+b}\) 个格点，中间区域 \({a}\) 个格点，外围区域 \({b}\) 个格点。有 \({a}\) 个不可分辨的棋子，初始时全部在中间。求总熵。
W_{{\mathrm I}}=\frac{{{a}\times{a-1}}}{{2}}
W_{{\mathrm{{II}}}}=\frac{{{b}\times{b-1}}}{{2}}
\tsmarkcopy{{10:04}}{{除以 \(2\) 是消除两个棋子先后顺序造成的重复计数。}}"""
            result = self.checked(text)
            counts = [math.comb(a,i)*math.comb(b,i) for i in range(a+1)]
            self.assertIn(f"{math.log(counts[2]):.2f}k",result)
            self.assertIn(f"m={counts.index(max(counts))}",result)
            for other in (text.replace("不可分辨","可分辨"),text.replace(r"\times","+",1),
                          text+"\n"+r"S=k\ln W",text.replace("求总熵","允许重复，求总熵")):
                self.assertEqual(repair(other),other)

    def test_fluctuations(self):
        text = r"""考虑偏离。\(n_i=n_{i0}(1+\delta_i),|\delta_i|\ll1\)
\sum_i n_{i0}\delta_i=0,\sum_i\varepsilon_i n_{i0}\delta_i=0
\tsmarkcopy{40:30}{MB分布，求 \(\ln\dfrac{W}{W_0}\)（留作思考题）。}
若 \(N=10^{23}\)、\(\overline{|\delta|}=10^{-10}\)，将上述展开代入可得
\frac{W}{W_0}\sim e^{-1000}"""
        out = self.checked(text)
        self.assertIn(r"\delta_i^2",out)
        self.assertIn("-500",out)
        self.assertIn("不能唯一",out)
        for other in (text.replace("MB","BE"),text.replace("23","22"),
                      text.replace(r"\varepsilon_i",""),"反例\n"+text):
            self.assertEqual(other,repair(other))

    def test_peak(self):
        text = r"""硬币。\(W=\frac{N!}{N_1!(N-N_1)!}\)
\frac12\ln(2\pi n)
\ln W_{\max}\approx N\ln 2
\tsmarkcopy{00:10}{故 \(W_{\max}\approx e^{N\ln 2}\)。}"""
        result = self.checked(text)
        self.assertIn("奇数",result)
        self.assertIn(r"\sqrt{2/(\pi N)}",result)
        other = text.replace("硬币","其他")
        self.assertEqual(other,repair(other))

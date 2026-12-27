"""Offline regressions for figure-grounded force conventions."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class ForceDirections(unittest.TestCase):
    reading = r"左子图：$F_T > F'_T$。右子图：水平绳，向右箭头，$F_T < F'_T$。"
    prev = r"右图水平绳，向右拉力 \(F'_{\mathrm T}\) 大于向左拉力 \(F_{\mathrm T}\)。"
    body = r"""竖直悬挂：
\[
F_T>F'_T.
\]
水平绳受到向右、向左的拉力，产生向右的加速度。
\[
F_T-F'_T=(\Delta m)a.
\]
因此
\[
F_T>F'_T.
\]"""

    def test_keep_vertical_convention(self):
        result = c._rope_balance(self.prev, self.body, self.reading)
        self.assertEqual(result, self.body.replace("F_T-F'_T", "F'_T-F_T").replace(
            "因此\n\\[\nF_T>F'_T", "因此\n\\[\nF'_T>F_T"))
        self.assertEqual(result, c._rope_balance(self.prev, result, self.reading))

    def test_ambiguous(self):
        for original in ("另设" + self.body, self.body.replace("向右的加速度","向左的加速度"),
                         self.body.replace("=(\\Delta m)a", "=0")):
            self.assertEqual(c._rope_balance(self.prev, original, self.reading), original)
        self.assertEqual(c._rope_balance(self.prev, self.body, self.reading.replace("<", ">")), self.body)
        self.assertEqual(c._rope_balance("", self.body, self.reading), self.body)

    def test_projection(self):
        row = dict(placeholder="%%FIG8%%", evidence=r"沿斜面向上，斜坡 $\alpha$，与竖直夹角 $\theta'$")
        body = r"""%%FIG8%%
沿斜面向上和垂直斜面向上为正方向，倾角 \(\alpha\)，绳偏 \(\theta'\)。
拉力方向与斜面方向之间的夹角为 \(\alpha+\theta'\)。
拉力沿斜面方向的分量为 \(F_T\sin(\alpha+\theta')\)，垂直斜面方向的分量为 \(F_T\cos(\alpha+\theta')\)。
\[
F_T\sin(\alpha+\theta')-mg\sin\alpha=ma,\\
F_T\cos(\alpha+\theta')-mg\cos\alpha=0.
\]"""
        self.assertEqual(c._incline_reference(body,row), body.replace("斜面方向之间","斜面外法线之间"))
        for original in ("", body.replace("拉力方向", "误以为拉力方向"),
                         body.replace("cos", "sin", 1), body.replace("mg", "T"),
                         body.replace("FIG8", "FIG9")):
            self.assertEqual(c._incline_reference(original,row), original)

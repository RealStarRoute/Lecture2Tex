"""Hydrogen shell versus state counts in raw and timestamped solutions."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import statistical_language as sl


TITLE = r"""\subsection{氢原子能级}
能谱为 \(E_n=-\frac{13.6}{n^2}\)。
求基态与第一激发态的原子数比。
"""
INTRO = r"按 MB 分布，处于能量 \(E\) 的原子数正比于 \(e^{-E/(k_{\mathrm B}T)}\)，于是"
WORK = r"""
\[
\frac{n_2}{n_1}
=\frac{Ae^{-E_2/(k_{\mathrm B}T)}}{Ae^{-E_1/(k_{\mathrm B}T)}}
=e^{(E_1-E_2)/(k_{\mathrm B}T)}.
\]
取 \(T=300\,\mathrm K\)，再取 \(T=20000\,\mathrm K\)
\[
\frac{n_2}{n_1}=e^{-10.2/1.72}\approx 0.003.
\]
"""
END = "温度升高时，高能级的占据数增加，低能级的占据数相应减少；只有在高温下才有足够的概率占据激发态能级。"


class HydrogenOccupations(unittest.TestCase):
    def test_compatible_state_ratios(self):
        for intro in (INTRO, INTRO.replace("按 MB", "根据玻尔兹曼").replace("原子数", "粒子数"),
                      INTRO.replace("E", "E_i").replace("于是", "故")):
            for stamped in (False, True):
                def wrap(text):
                    return r"\tsmarkcopy{12:22}{" + text + "}" if stamped else text
                sample = TITLE + "\n"*24 + wrap(intro) + WORK + wrap(END)
                result = sl.repair(sample)
                self.assertEqual(sl.repair(result), result)
                self.assertIn(WORK, result)
                self.assertIn(r"g_n\propto n^2", result)
                self.assertIn("4n_2/n_1", result)
                self.assertIn(r"4e^{-10.2/1.72}\approx 0.011", result)
                self.assertNotIn("只有在高温下", result)
                self.assertEqual(re.findall(sl._MARK, result), re.findall(sl._MARK, sample))

    def test_reject_other_models_and_ambiguous_ratios(self):
        sample = TITLE + INTRO + WORK + END
        for other in (sample.replace("氢原子","氦原子"), sample.replace("13.6", "13.9"),
                      sample.replace("Ae^{-E_2", "Ag_2e^{-E_2"),
                      sample.replace("Ae^{-E_1", "Ae^{-E_2"),
                      sample.replace("E_1-E_2","E_2-E_1"), sample.replace("按 MB", "不是按 MB"),
                      sample.replace("e^{-E/", "e^{+E/")):
            self.assertEqual(sl.repair(other), other)
        for caution in ("磁场", "精细结构", "忽略简并", "指定量子态", "子能级", "非平衡",
                        r"\subsection*{其他例题}", r"\paragraph{新题}"):
            other = TITLE + caution + "\n" + INTRO + WORK + END
            self.assertEqual(sl.repair(other), other)

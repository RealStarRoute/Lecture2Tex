"""Inertial light travel with delayed first transmission."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rate_calculus import repair_signal_times


EXAMPLE = r"""\subsection{光通信}
\tsmarkcopy{12:00}{双胞胎均为 \(12\) 岁。}哥哥乘飞船以 \(v=0.6c\) 离开地球，弟弟留在地球。
各自在自己 \(17\) 岁时向对方发电报，收到对方电报后立即回信。
\begin{enumerate}\item 哥哥收到弟弟回信时多大？\end{enumerate}
回信以光速传播。\(ct=v(t_0+t)\)，其中 \(t_0\) 为哥哥发报到弟弟回信期间哥哥飞行的时间。
角色互换。此时哥哥在弟弟 \(17\) 岁时为 \(12+17/1.25=25.6\) 岁。
弟弟发报后，\tsmarkcopy{15:01}{设单程地球时间为 \(t\)，\(ct=v(17+t)\)，弟弟收到回信时约 \(68\) 岁。}
"""


class SignalTimes(unittest.TestCase):
    def test_writer_verifies_before_review(self):
        import efficient_writer
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as folder:
            result = efficient_writer.verify_lesson_examples(Path(folder), EXAMPLE)
        self.assertIn("ct=v(5+t)", result)
        self.assertNotIn("25.6", result)

    def test_elapsed(self):
        out = repair_signal_times(EXAMPLE)
        for part in [r"12+5/\gamma\approx 16", "ct=v(5+t)", r"\approx 10", r"\approx 7.5", r"\approx 32"]:
            self.assertIn(part, out)
        self.assertNotIn("25.6", out)
        self.assertEqual(out, repair_signal_times(out))
        other = r"\section{其他}设单程地球时间为 \(t\)，\(ct=v(17+t)\)，弟弟收到回信时约 \(68\) 岁。"
        self.assertEqual(out + other, repair_signal_times(EXAMPLE + other))
        self.assertEqual(re.findall(r"\\tsmarkcopy\{[^}]+\}", out), re.findall(r"\\tsmarkcopy\{[^}]+\}", EXAMPLE))

    def test_radical(self):
        src = EXAMPLE.replace("0.6c", "0.866c").replace("1.25", "2").replace("角色互换", r"\(v=\dfrac{\sqrt3}{2}c\)。角色互换")
        self.assertIn(r"\approx 81.64", repair_signal_times(src))
        self.assertEqual(EXAMPLE + r"\(v=\frac{\sqrt3}{2}c\)", repair_signal_times(EXAMPLE + r"\(v=\frac{\sqrt3}{2}c\)"))

    def test_exclusions(self):
        for old, new in [("立即", "次年"), ("0.6c", "1.5c"), ("地球", "火星"), ("以光速", "以音速"),
                         ("光通信", "返航光通信"), ("均为", "一人为"), ("12", "22"), ("光通信", "反例")]:
            src = EXAMPLE.replace(old, new)
            self.assertEqual(src, repair_signal_times(src))

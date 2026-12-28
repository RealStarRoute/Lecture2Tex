"""Verify complete indexed factorial evaluations through the production entry."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from numeric_evidence import repair_scientific_chains


class IndexedBinomialTests(unittest.TestCase):
    def test_pair_in_one_display(self):
        source = "\r\n".join([
            r"\[",
            r"W_{50}=\frac{100!}{50!\,50!}\approx4\times10^{27},\qquad",
            r"W_{53}=\frac{100!}{53!\,47!}\approx3\times10^{27},",
            r"\]",
        ])
        out, events = repair_scientific_chains(source)
        expected = source.replace(r"4\times10^{27}", r"1.009\times 10^{29}")
        expected = expected.replace(r"3\times10^{27}", r"8.441\times 10^{28}")
        self.assertEqual(out, expected)
        self.assertEqual([e["line"] for e in events], [2, 3])
        self.assertEqual(repair_scientific_chains(out), (out, []))

    def test_other_counts_and_safe_boundaries(self):
        source = r"W_5 = \dfrac{20!}{5!15!}\approx 2\times 10^{6},\quad"
        out, events = repair_scientific_chains(source)
        self.assertIn(r"1.55\times 10^{4}", out)
        self.assertEqual(events[0]["reason"], "C(20,5)=15504")
        for keep in (source.replace("15!", "14!"), source + "x",
                     source.replace(r",\quad", r"\quad\times 3"),
                     source.replace(r",\quad", "\\quad\n+1"),
                     source.replace("2\\times 10^{6}", "1.6\\times 10^{4}"),
                     source.replace("W_5", "W_{i}"), source.replace("20!", "1001!")):
            with self.subTest(keep=keep):
                self.assertEqual(repair_scientific_chains(keep), (keep, []))

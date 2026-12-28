"""Energy and counting checks for labelled ticket assignments."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import occupancy_table, reconcile_occupation_examples as repair


QUESTION = r"""\section{分配}
\begin{example}
有 \(6\) 个可分辨的粒子，总能量为 \(8E\)。能量 \(0,E,2E,\dots,8E\) 中分配 \((n_0,n_1,\dots,n_8)\) 满足
\[
\sum_{i=0}^{8}n_i=6,\qquad \sum_{i=0}^{8} i\,n_i=8,
\]
且所有这样的分配向量等可能。问：共有多少种分配？
\end{example}
"""
WORK = r"""
\subsection{可分辨微观态的计数}
例如占据数 \((n_0,n_1,n_2,n_3,n_4)=(5,1,0,0,0)\) 对应 \(8E\) 全给一个粒子，微观态数为
\[
\frac{6!}{5!\,1!}=6,
\]
占据数 \((3,2,1,0,0)\) 对应 \(8E=4E+2E+2E\)，微观态数为
\[
\frac{6!}{3!\,2!\,1!}=60.
\]
而 \((3,2,1,0,0)\) 有 \(60\) 个微观态，概率为 \(60/1287\)。
"""
SAMPLE = QUESTION + occupancy_table(6, 8) + WORK


class AssignmentExamples(unittest.TestCase):
    def test_microstates_and_occupancies(self):
        result = repair(SAMPLE)
        self.assertIn("按人编号的得票向量等可能", result)
        self.assertIn("(5,0,0,0,0,0,0,0,1)", result)
        self.assertEqual(result.count("(3,0,2,0,1,0,0,0,0)"), 2)
        self.assertEqual(repair(result), result)

    def test_requires_consistent_evidence(self):
        for old, new in [(r"\(6\) 个", r"\(16\) 个"), ("可分辨的粒子", "不可分辨的粒子"),
                         ("总能量为", "若总能量为"), ("8,0,0,0,0,0", "7,0,0,0,0,0"),
                         ("=1287.", "=1286."), (r"\sum_j x_j=8", r"\sum_j x_j=9")]:
            source = SAMPLE.replace(old, new)
            self.assertNotEqual(source, SAMPLE)
            self.assertEqual(repair(source), source)

    def test_unchanged_unknown_or_inconsistent_allocation(self):
        for old, new in [("4E+2E+2E", "3E+2E+2E"), ("=60.", "=61."),
                         ("4E+2E+2E", "4E+3E+1E"), ("对应", "是否对应")]:
            self.assertTrue(repair(SAMPLE.replace(old, new)).endswith(
                WORK[WORK.index("占据数 \\((3,"):].replace(old, new)))

    def test_single_particle_requires_probability_definition(self):
        statement = "对某个粒子而言，具有某一能量值（或该能级被粒子占据）的概率为\n"
        equation = "\\[\nP_i=\\frac{\\overline{N_i}}{N},\n\\]\n"
        self.assertNotIn("被粒子占据", repair(statement + equation))
        self.assertEqual(repair(statement), statement)
        question = r"\begin{example}" + "\n" + statement + equation + r"\end{example}"
        self.assertEqual(repair(question), question)

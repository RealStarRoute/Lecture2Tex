"""Tests for exact, evidence-gated finite Bose occupation corrections."""

from collections import Counter
import json
import tempfile
from itertools import combinations_with_replacement
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from occupation_validation import _histogram, repair, repair_counting


class CountingSlides(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.lecture = Path(tmp.name)
        self.write_source()

    def write_source(self, missing=None):
        boards = [["例：9排，6个人，8张票，规则：一张票向上挪一排"] + [f"{i}E" for i in range(9)],
                  ["之前的例子：6个可分辨粒子分布在$8E$"] + [f"({i})" for i in
                      (6,30,30,60,30,120,60,15,120,60,180,30,60,90,180,120,6,15,60,15)]
                  + ["总共有 1287 个微观态"],
                  ["只组合不排列", "前面的例子：6个粒子分布在8E", "对能级上的粒子数没有限制", "每个能级上最多允许有2个粒子"]]
        blocks = [dict(src=f"ocr:B{i}L{k}",board=f"b{i}",text=x)
                  for i,page in enumerate(boards) for k,x in enumerate(page) if x!=missing]
        (self.lecture/"fuse.json").write_text(json.dumps(dict(sections=[dict(blocks=blocks)])))

    def test_sparse_solution_reconstructs_the_missing_vector_and_its_probability(self):
        from math import factorial, prod
        expected = {}
        for levels in combinations_with_replacement(range(9),6):
            if sum(levels)==8:
                vector = tuple(levels.count(i) for i in range(9))
                expected[vector] = 720//prod(factorial(x) for x in vector)
        lines = []
        for vector,w in expected.items():
            entries = r",\ ".join(f"N_{i}={k}" for i,k in enumerate(vector) if k)
            lines.append(rf"\({entries}\) & \({w}\)\\")
        src = r"""\subsection{粒子计数}
\(6\) 个可分辨粒子分布在 \(9\) 个能级上，总能量固定为 \(8E\)。
\[\sum_{i=0}^{8}N_i=6,\qquad\sum_{i=0}^{8}iN_i=8.\]
\[\frac{6!}{N_0!N_1!\cdots N_8!}.\]
\begin{center}
\begin{tabular}{c|c}
占据方案 & 微观态数\\ \hline
ROWS
\(N_1=6,\ N_0=2\) & \(1\)?
\end{tabular}
\end{center}
\tsmarkcopy{21:35}{上表最后一行需按约束核对：若 \(N_1=6\)，则总能量为 \(6E\)，不满足 \(8E\)。}
满足 \(\sum N_i=6\)、\(\sum iN_i=8\) 的方案共 \(20\) 种，其微观态数依次为
\[6,\ 30.\]
\[\Omega=6+30=1287.\]
其中 \(N_0=2\) 的方案有 \(1\) 种，对应 \(30\) 个微观态。
\[\begin{aligned}&2\cdot30=60.\end{aligned}\]
加权和与微观态总数不同。
\[6+30=1287.\]
\[\begin{aligned}\overline{n}_0=\frac{60}{1287}.\end{aligned}\]
在 \(1287\) 个微观态等概率时，
\[
P_0=\frac{\overline{n}_0}{N}=\frac{2.307}{6}\approx0.385.
\]
\subsection{不改动的下一题}
"""
        for omit in (0,8,18):
            text = src.replace("ROWS","\n".join(lines[:omit]+lines[omit+1:]))
            out = repair_counting(text,self.lecture)
            actual = re.findall(r"\(([\d,]+)\) & (\d+)",out)
            self.assertEqual(len(actual),20)
            self.assertEqual({tuple(map(int,v.split(","))):int(w) for v,w in actual},expected)
            for s in [r"\binom{13}{5}=1287",r"\frac{2970}{1287}\approx 2.3077",
                      r"\frac{5}{13}\approx 0.3846","6,105,420,525,210,21",
                      r"\tsmarkcopy{21:35}","不改动的下一题"]:
                self.assertIn(s,out)
            self.assertNotIn("需按约束核对",out)
            self.assertEqual(out,repair_counting(out,self.lecture))
        for old,new in [("iN_i=8.","iN_i=7."),("可分辨","不可分辨"),("粒子计数","反例"),
                        ("等概率","非等权"),("总能量固定","附加条件"),("6+30","n+30"),
                        (lines[0],lines[1]),("P_0=","P_1=")]:
            bad = text.replace(old,new)
            self.assertEqual(repair_counting(bad,self.lecture),bad)
        self.write_source(missing="(120)")
        self.assertEqual(repair_counting(text,self.lecture),text)

    def test_duplicate_count_table_rebuilt_from_integer_solutions(self):
        src = r"""\subsection{六粒子八能级模型的微观态计数}
\(6\) 个可分辨粒子分布在 \(8E\) 总能量上，能级为 \(0,2E,4E,6E,8E\)。
\tsmarkcopy{27:30}{按各能级上的粒子数从高到低列出占据方案，并计算对应的微观态数：}
\begin{array}{c|c}
\text{占据方案} & \text{微观态数}\\ \hline
(6) & 6\\
(5,1) & 30
\end{array}
6+30=1287.
"""
        fixed = repair_counting(src,self.lecture)
        self.assertIn(r"0,E,\ldots,8E",fixed)
        self.assertIn("九能级", fixed)
        self.assertIn(r"2\times 6+3\times 15+4\times 30",fixed)
        self.assertEqual(fixed,repair_counting(fixed,self.lecture))
        self.assertIn(r"\tsmarkcopy{27:30}",fixed)
        for missing in ("1E", "(15)", "总共有 1287 个微观态"):
            self.write_source(missing)
            self.assertEqual(src,repair_counting(src,self.lecture))

    def test_parenthesized_slide_counts_are_not_occupations(self):
        values = (6,30,30,60,30,120,60,15,120,60,180,30,60,90,180,120,6,15,60,15)
        seq = r",\ ".join(f"({v})" for v in values)
        src = r"""例：有9排座位，编号 \(0E,1E,\dots,8E\)，6个人，8张票。规则：一张票向上挪一排。
设6个可分辨粒子，总能量为 \(8E\)。
\begin{array}{c|c}
\text{占据方案（各能级粒子数）} & \text{微观态数}\\
\hline
(6) & 6\\
(5,1) & 30\\
\vdots & \vdots
\end{array}
\tsmarkcopy{03:20}{部分方案如 \((6)\) 表示6个粒子均在 \(0E\) 或某能级，具体能量分配见板书。}
板书给出的各情形计数为：
""" + seq + r""".
总共有 \(1287\) 个微观态。
"""
        out = repair_counting(src,self.lecture)
        self.assertIn("(5,0,0,0,0,0,0,0,1) & 6",out)
        self.assertNotIn("均在",out)
        self.assertIn(r"\tsmarkcopy{03:20}",out)
        self.assertIn(r"2\times 6+3\times 15",out)
        self.assertEqual(out,repair_counting(out,self.lecture))
        for altered in [src.replace("(180)","(120)"), src.replace("8张票","7张票"),"反例"+src]:
            self.assertEqual(altered,repair_counting(altered,self.lecture))
        self.write_source("1E")
        self.assertEqual(src,repair_counting(src,self.lecture))

    def test_weighted_mean_requires_matching_pair_multiset(self):
        grouped = [[6,15],[30,120,60],[60,180,90,180,15],[60,120,120,60,60],[30,30,30,15],[6]]
        eq = "\\\\\n"+r"&\quad+"
        terms = eq.join("+".join(rf"{i}\left(\frac{{{w}}}{{1287}}\right)" for w in ws)
                        for i,ws in enumerate(grouped))
        src = r"""20种占据方案。在 \(1287\) 个微观态中，按各占据方案对应的微观态数加权，得
\begin{aligned}
\overline{n}_0
&=""" + terms + r"""\\
&=2.307.
\end{aligned}
p(0)=\frac{2.307}{6}=0.385.
"""
        out = repair_counting(src,self.lecture)
        self.assertIn(r"\frac{2970}{1287}\approx 2.3077",out)
        self.assertIn(r"\frac{5}{13}\approx 0.3846",out)
        self.assertEqual(out,repair_counting(out,self.lecture))
        altered = src.replace(r"0\left",r"1\left",1)
        self.assertEqual(altered,repair_counting(altered,self.lecture))

    def test_spin_states_are_not_occupied_level_patterns(self):
        from itertools import combinations
        src = r"""\subsection{能级计数}
\sum_{i=0}^{8}n_i=6,\qquad \sum_{i=0}^{8}i\,n_i=8 .
若粒子不可分辨，则只计组合、不计排列，微观态数减少为 \(20\)。
若再要求粒子为费米子，则每个能级最多容纳两个粒子，满足条件的占据方案只有 \(3\) 个。
玻色子有二十种占据方案。\(p_{\rm FD}(0)=1/3\)。
\tsmarkcopy{37:42}{可分辨粒子有 \(1287\) 个微观态，不可分辨玻色子有 \(20\) 个，费米子只有 \(3\) 个。}
"""
        fixed = repair_counting(src,self.lecture)
        # Independent enumeration of spin orbitals without factorial weights.
        states = [tuple(i//2 for i in s) for s in combinations(range(18),6)
                  if sum(i//2 for i in s)==8]
        self.assertEqual(sorted(states.count(r) for r in set(states)),[1,4,4])
        self.assertIn(rf"合计 \({len(states)}\) 个",fixed)
        self.assertIn(r"费米子有 \(3\) 种",fixed)
        self.assertIn(r"\tsmarkcopy{37:42}",fixed)
        self.assertIn(r"\(p_{\rm FD}(0)=1/3\)",fixed)
        self.assertNotIn("微观态数减少为",fixed)
        self.assertEqual(fixed,repair_counting(fixed,self.lecture))
        for altered in (src.replace("=8 .","=7 ."),src.replace("1287","1288"),
                        src.replace("能级计数","固定自旋投影"),src.replace("能级计数","反例")):
            self.assertEqual(altered,repair_counting(altered,self.lecture))
        self.write_source("只组合不排列")
        self.assertEqual(src,repair_counting(src,self.lecture))

    def test_weighted_spin_probabilities_and_bose_table(self):
        from itertools import combinations
        from fractions import Fraction
        src = r"""能级间距 \(E\)，能级为 \(0,E,2E,\dots,8E\)。
\[
\sum_i n_i=6,\qquad \sum_i n_i\,iE=8E.
\]
玻色子满足两约束的占据方案共 \(20\) 个。
\(n_0\) & 方案数 & 该组对 \(n_0\) 的贡献 & 该组对总粒子数的贡献 \\
\midrule
\(5\) & \(1\) & \(5\) & \(5\) \\
\(4\) & \(4\) & \(16\) & \(24\) \\
\(3\) & \(5\) & \(15\) & \(15\) \\
\(2\) & \(5\) & \(10\) & \(10\) \\
\(1\) & \(3\) & \(3\) & \(3\) \\
\(0\) & \(2\) & \(0\) & \(0\) \\
\midrule
合计 & \(20\) & \(49\) & \(57\) \\
\bottomrule
费米子要求每个能级最多两个粒子。满足约束的占据方案只有 \(3\) 个。
\tsmarkcopy{18:32}{能级 \(E\) 上的平均粒子数给出 \(p(E)\approx0.278\)。}
三种情形的状态数分别为：可分辨粒子 \(1287\) 个，不可分辨玻色子 \(20\) 个，再加泡利不相容限制的费米子 \(3\) 个。
"""
        fixed = repair_counting(src,self.lecture)
        states = [tuple(i//2 for i in s) for s in combinations(range(18),6)
                  if sum(i//2 for i in s)==8]
        for sample in (states,set(states)):
            p1 = Fraction(sum(s.count(1) for s in sample),6*len(sample))
            self.assertIn(rf"p(E)={p1}",fixed)
            self.assertTrue(all(s.count(0)==2 for s in sample))
        self.assertIn(r"合计 & \(20\) & \(49\) & \(120\)",fixed)
        self.assertIn(r"\(0\) & \(2\) & \(0\) & \(12\)",fixed)
        self.assertIn(r"\tsmarkcopy{18:32}",fixed)
        self.assertEqual(fixed,repair_counting(fixed,self.lecture))
        for altered in (src.replace("=8E.","=9E."),"自旋极化"+src,"反例"+src):
            self.assertEqual(altered,repair_counting(altered,self.lecture))
        bad = repair_counting(src.replace("0.278","0.279").replace(r"\(16\)",r"\(17\)"),self.lecture)
        self.assertIn(r"合计 & \(20\) & \(49\) & \(57\)",bad)
        self.assertNotIn("7/27",bad)

    def test_coupled_step_size_and_quantum_probabilities(self):
        src = r"""\subsection{量子例题}
设六个粒子分布在能级 \(0,2E,4E,6E,8E\) 上，总能量为 \(8E\)。记各能级上的粒子数为 \(n_0,n_1,n_2,n_3,n_4\)。
\sum_{i=0}^{4}n_i=6,\qquad \sum_{i=0}^{4}2iE\,n_i=8E,
n_0+n_1+n_2+n_3+n_4=6,\qquad n_1+2n_2+3n_3+4n_4=4.
第二式右端为 \(4\)，故 \(n_4=0\)。
总微观状态数为 \(126\)。
由约束方程逐一列出占据数方案 \((n_0,n_1,n_2,n_3)\)
\begin{array}{c|c}
(n_0,n_1,n_2,n_3)&\text{方案数}\\ \hline
""" + "(5,0,0,1)&1\\\\\n"*20 + r"""\end{array}
共 \(20\) 种占据方案。每个能级最多容纳两个粒子。
(2,2,1,1),\qquad (2,1,2,1),\qquad (1,2,2,1),
共 \(3\) 种，故费米子情形共有 \(3\) 个微观状态。
\subsection{平均粒子数按能量的分布}
\subsection{玻色子与费米子}
对上述玻色子情形，每种概率为 \(1/20\)。
\begin{aligned}
\overline{n}_0=2.45.
\end{aligned}
p(E_i)&0&1&2&3&4&5&6&7&8
其中 \(E_i=iE\)。对费米子情形，每种概率为 \(1/3\)。
""" + "".join(rf"""能量为 \(0\) 的能级上的平均粒子数为
\[
\overline{{n}}_{i}=1
\]
故
\[
p(0)=1.
\]
""" for i in range(4)) + r"""四种能级的概率之和为
\[
3+1=1.
\]
可分辨粒子计排列，共 \(1287\) 个微观状态。
"""
        out = repair_counting(src,self.lecture)
        self.assertIn(r"\frac{1}{18}(6,5,3,3,1,0,0,0,0)",out)
        self.assertNotIn("126",out)
        self.assertIn(r"0,E,\ldots,8E",out)
        self.assertNotIn(r"(5,0,0,1)&1",out)
        self.assertIn(r"(2,2,1,0,1,0,0,0,0)",out)
        self.assertEqual(out,repair_counting(out,self.lecture))
        for change in ("反例", "不等权"):
            text = src.replace("量子例题",change)
            self.assertEqual(text,repair_counting(text,self.lecture))
        self.write_source("只组合不排列")
        self.assertEqual(src,repair_counting(src,self.lecture))


SAMPLE = r"""\subsection{计数}
设能级为 \(0,E,2E,\dots,4E\)，四个粒子总能量为 \(4E\)。
满足 \(\sum_i n_i=4\)、\(\sum_i n_i\varepsilon_i=4E\)。
玻色子：只计各能级上的占据数，不计粒子排列，且各 \(n_i\) 无上限。占据方案共 \(5\) 个。
费米子：另列。在这一行不要改写 1.4 与 1.6。
\subsection{玻色子的平均占据数}
\tsmarkcopy{14:03}{在 \(5\) 个等权占据方案中，统计能量为 \(0\) 的能级上的粒子数 \(n_0\)。}
\tsmarkcopy{14:04}{\(n_0=3\) 有 \(1\) 个方案，\(n_0=2\) 有 \(2\) 个，\(n_0=1\) 有 \(0\) 个，\(n_0=0\) 有 \(1\) 个。}
\tsmarkcopy{14:05}{方案数合计}
\[
1+2+0+1=4,
\]
\tsmarkcopy{14:06}{与 \(5\) 不符，故上述分组计数待核；以下按课件给出的逐项求和复算。}
\tsmarkcopy{14:07}{课件所列 \(5\) 项为}
\[
\begin{aligned}
\bar n_0&=\frac1{5}\bigl(3+2+2+0\bigr).
\end{aligned}
\]
\tsmarkcopy{14:08}{逐行求和：第一行 \(3+2+2+0=7\)，总和 \(7=7\)，故}
\[
\bar n_0=\frac{7}{5}=1.4.
\]
\tsmarkcopy{14:09}{课件给出 \(\bar n_0=1.6\)，与逐项复算的 \(1.4\) 不符，该数值待核。}
\[
p(0)=\frac{\bar n_0}{4}=\frac{1.6}{4}=0.4.
\]
\tsmarkcopy{14:10}{若用复算值 \(1.4\)，则 \(p(0)=1.4/4=0.35\)。}
\subsection{费米子}
其他模型的 \(n_0=1\) 有 \(0\) 个方案。
"""


class OccupationValidation(unittest.TestCase):
    def test_enumeration_matches_independent_exhaustive_counts(self):
        for n in range(2, 7):
            for energy in range(3, 10):
                expected = Counter(x.count(0) for x in combinations_with_replacement(range(energy+1), n)
                                   if sum(x) == energy)
                self.assertEqual(_histogram(n, energy), expected)
        self.assertEqual(_histogram(6, 8), {5: 1, 4: 4, 3: 5, 2: 5, 1: 3, 0: 2})

    def test_repairs_related_chain_only_and_preserves_independent_marks(self):
        for sep in ("\n", "\r\n"):
            src = SAMPLE.replace("\n", sep)
            out = repair(src)
            self.assertIn(r"\(n_0=1\) 有 \(1\) 个", out)
            self.assertIn("1+2+1+1=5,", out)
            self.assertIn(r"\bigl(3+2+2+1+0\bigr)", out)
            self.assertIn(r"\frac{8}{5}=1.6", out)
            self.assertIn(r"p(0)=\frac{2}{5}", out)
            self.assertNotIn("待核", out)
            self.assertEqual(out.split(r"\subsection{玻色子")[0], src.split(r"\subsection{玻色子")[0])
            self.assertEqual(out.split(r"\subsection{费米子}")[-1], src.split(r"\subsection{费米子}")[-1])
            pattern = r"\\tsmarkcopy\{[\d:]+\}"
            self.assertEqual(re.findall(pattern, out), re.findall(pattern, src))
            self.assertEqual(out.count(sep), src.count(sep))
            self.assertEqual(out, repair(out))

    def test_unclear_or_incompatible_inputs_are_untouched(self):
        for before, after in (
                ("四个粒子", "五个粒子"), ("0,E,2E", "0,E,3E"), ("等权", "不等权"),
                ("无上限", "上限为 2"), ("共 \\(5\\)", "共 \\(4\\)"),
                ("能量为 \\(0\\)", "能量为 \\(E\\)"), ("计数}", "计数}\n反例"),
                ("3+2+2+0", "3+1+2+0"), ("1+2+0+1=4", "1+2+0+1=5"),
                ("1.6", "1.5"), ("1.4/4", "1.4/5"), ("逐行求和", "别的问题"),
                ("0.35", "0.34"), ("玻色子的平均占据数", "费米子的平均占据数")):
            with self.subTest(before=before):
                src = SAMPLE.replace(before, after)
                self.assertNotEqual(src, SAMPLE)
                self.assertEqual(repair(src), src)

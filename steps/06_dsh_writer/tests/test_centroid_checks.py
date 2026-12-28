from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from centroid_checks import repair


QUESTION = r'均匀半圆形铁丝，半径 \(R\)，质量 \(m\)，求质心。'
TIP = r'\tsmarkcopy{09:02}{需统一变量，取角度为积分变量。}'
SOLUTION = r"""
\tsmarkcopy{09:03}{设半圆关于 \(y\) 轴对称，圆心为原点，则 \(x=R\cos\theta\)。}
\[
x_C=\frac{\int x\,dm}{m}
=\frac{\int_{-\pi/2}^{\pi/2}R\cos\theta\lambda R\,d\theta}{m}=\frac{2\lambda R^2}{m}.
\]
\tsmarkcopy{09:03}{代入 \(\lambda=m/(\pi R)\)，得}
\[x_C=\frac{2R}{\pi}.\]
\tsmarkcopy{09:03}{由对称性 \(y_C=0\)。}
"""
FIRST = (r'\subsection{例：均匀半圆形铁丝的质心}' + '\n' + QUESTION + '\n' + TIP + SOLUTION)
SECOND = (r"""\section{质心}
\subsection{均匀半圆形铁丝的质心}
\begin{example}""" + QUESTION + r"""\end{example}
\includegraphics{arc.png}
\tsmarkcopy{09:03}{\(x\) 轴沿半圆直径方向，\(y\) 轴垂直于直径。}
""" + SOLUTION)

BOAT = r"""\subsection{渡船}
\begin{example}
质量为 \(m_1\)、长为 \(L\) 的船浮在水上，质量为 \(m_2\) 的小孩从船尾走到船头。摩擦不计。
\end{example}
小孩位于船尾 \(C_1\)，船记为 \(C_2\)，对应横坐标分别为 \(x_1\)、\(x_2\)、\(x_C\)。
末态船左端横坐标为 \(x'_2\)，小孩横坐标为 \(x'_1\)。
初始静止，系统不受水平外力，船向左移动，\(x_2-x'_2=d\)，\(x'_1-x_1=L-d\)。
\[x_C=\frac{m_1x_1+m_2x_2}{m_1+m_2}\]
\[x_C=\frac{m_1x'_1+m_2x'_2}{m_1+m_2}\]
\[m_1x_1+m_2x_2=m_1x'_1+m_2x'_2\]
\[m_2(x_2-x'_2)=m_1(x'_1-x_1)\]
\[m_2d=m_1(L-d).\]
\[(m_1+m_2)d=m_1L,\qquad d=\frac{m_1}{m_1+m_2}L.\]
结论为 \(\dfrac{m_1}{m_1+m_2}L\)。
"""


class CentroidTests(unittest.TestCase):
    def test_axes_and_duplicate(self):
        text = FIRST + '% packets: 8-10\n' + SECOND
        fixed = repair(text)
        self.assertEqual(fixed.count(QUESTION), 1)
        self.assertEqual(fixed.count(TIP), 1)
        self.assertIn('% packets: 8-10', fixed)
        self.assertIn(r'\includegraphics{arc.png}', fixed)
        self.assertIn(r'\(y\) 轴沿半圆直径方向，\(x\) 轴垂直于直径', fixed)
        self.assertIn(r'关于 \(x\) 轴对称', fixed)
        self.assertEqual(repair(fixed), fixed)

    def test_keep_new_knowledge_and_distinct_example(self):
        for text in (FIRST + '补充：当密度随高度变化时须重新计算。\n' + SECOND,
                     FIRST.replace('09:03', '03:05') + SECOND,
                     FIRST + r'\(I=mR^2\)' + '\n' + SECOND,
                     FIRST + r'\label{old}' + '\n' + SECOND):
            self.assertEqual(repair(text).count(QUESTION), 2)
        for text in (SECOND.replace('均匀', '非均匀'),
                     SECOND.replace(r'x=R\cos', r'x=R\sin'),
                     SECOND.replace(r'y_C=0', r'x_C=0'),
                     SECOND.replace('半圆形铁丝', '半圆盘'),
                     SECOND.replace('质心', '反例')):
            self.assertEqual(repair(text), text)

    def test_mass_weights_and_distances(self):
        fixed = repair(BOAT)
        self.assertIn("m_2x_1+m_1x_2=m_2x'_1+m_1x'_2", fixed)
        self.assertIn("m_1(x_2-x'_2)=m_2(x'_1-x_1)", fixed)
        self.assertIn('m_1d=m_2(L-d)', fixed)
        self.assertIn('船的质心横坐标', fixed)
        self.assertEqual(fixed.count('frac{m_2}{m_1+m_2}L'), 2)
        self.assertEqual(repair(fixed), fixed)
        self.assertEqual(repair(BOAT.replace('frac{m_1}{m_1+m_2}L', 'frac{m_2}{m_1+m_2}L')), fixed)

    def test_protect_other_labels_and_unknown_terms(self):
        for text in (BOAT.replace('m_1', 'm_2', 1), BOAT.replace('船尾', '船头'),
                     BOAT.replace('初始静止', '初始有速度'), BOAT.replace('摩擦不计', '存在阻力'),
                     BOAT.replace('x_2-x', 'x_1-x'), BOAT.replace('L-d', 'L+d'),
                     BOAT + r'\[m_1g=F\]', BOAT + r'另解：', BOAT + BOAT.split('\n', 1)[1]):
            self.assertEqual(repair(text), text)

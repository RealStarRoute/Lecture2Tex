from pathlib import Path
import sys
import unittest

import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import statistical_language as sl
import window_chart
import occupation_validation as ov


class StatisticsTest(unittest.TestCase):
    def test_conditions(self):
        body = r"""概率满足}
\sum_i P(A_i)=1,\frac{\sum_i N_{Ai}}{N}=1
\subsection{麦克斯韦速率分布}
f(v)=4\pi C
e^{-\frac{m_0 v^2}{2kT}}v^2.
由于 \(f(v)\propto v^2\) 且 \(f(v)\propto e^{-v^2}\)
重力场中等温大气，动能一定，只需考虑重力势能。
"""
        fixed=sl.repair(body)
        self.assertEqual(fixed,sl.repair(fixed))
        self.assertIn('互斥',fixed)
        self.assertIn('动能分布相同',fixed)
        self.assertIn(r'v^2 e^{-m_0v^2/(2kT)}',fixed)
        self.assertEqual(body.splitlines()[4],sl.repair(body.splitlines()[4]))

    def test_derivative(self):
        body = r"""-\sum_i\left(n_i\ln n_i-n_i\right)
+\alpha\left(N-\sum_i n_i\right)+\beta\left(E-\sum_i E_i n_i\right)
\partial
-\ln n_i-1-\alpha-\beta E_i=0.
\ln n_i=-\alpha-\beta E_i"""
        self.assertNotIn('n_i-1',sl.repair(body))
        for change in (body.replace('-n_i',''),body.replace(r'\beta',r'\gamma')):
            self.assertEqual(sl.repair(change),change)

    def test_normalization(self):
        for n in range(3,8):
            for energy in range(3,10):
                data=ov.comparison(n, energy)
                if data:
                    for ps in data[-1]:
                        self.assertEqual(sum(ps),1)
                        self.assertEqual(sum(i*p for i,p in enumerate(ps))*n,energy)

    def test_panel_match(self):
        img=np.zeros((500,920,3),dtype=np.uint8)
        cv2.rectangle(img,(260,100),(680,400),(250,245,30),3)
        window=img[230:454,172:670].copy()
        self.assertIsNotNone(window_chart._chart(img,window))
        self.assertIsNone(window_chart._chart(img,255-window))
        img[85:117,:]=0
        self.assertIsNone(window_chart._chart(img,window))

"""Offline checks for evidence-conditioned repairs and original-slide extraction."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_writer as writer
from slide_context import verified_series


class SeriesTests(unittest.TestCase):
    def test_footers_and_adjacent_processes_are_excluded(self):
        image = np.full((900,1200,3),235,np.uint8)
        for x in (150,745):
            for y in (160,590):
                image[y:y+240,x:x+246] = 220
                cv2.line(image,(x+32,y+10),(x+32,y+201),(35,)*3,2)
                cv2.line(image,(x+32,y+201),(x+225,y+201),(35,)*3,2)
                cv2.circle(image,(x+113,y+64),4,(14,)*3)
        pic = dict(bbox_native=[90,120,691,640],caption="p-V 坐标系",
                   source="trained-diagram",board_mode="ppt")
        crop = verified_series(image,pic)
        self.assertEqual(crop.shape,(240,246,3))
        self.assertTrue(np.shares_memory(crop,image))
        self.assertIsNone(verified_series(image,dict(pic,bbox_native=[5,10,1175,874])))
        self.assertIsNone(verified_series(image,dict(pic,caption="表格")))
        image[590:]=235
        self.assertIsNone(verified_series(image,pic))

    def test_only_exact_panels_without_numbered_references_can_be_deduplicated(self):
        def block(n):
            return (r"\begin{center}"+"\n"+r"\includegraphics{pictures/fig_"+str(n)+r"_slide.png}"+"\n"
                    +r"\\[2pt]{\small\textbf{图 "+str(n)+r"}\quad PPT：折线图}"+"\n"+r"\end{center}")
        fig=np.full((144,410,3),240,np.uint8)
        cv2.line(fig,(10,120),(385,10),(34,)*3,5)
        series={"pictures/fig_1_slide.png":fig, "pictures/fig_2_slide.png":fig[:,30:260]}
        src=block(1)+"\n说明。\n"+block(2)
        self.assertEqual(writer._unique_series(src,series).count("includegraphics"),1)
        for text in ("见图 2。", r"\ref{fig:2}",r"\section{新章}"):
            other=src.replace("说明。",text)
            self.assertEqual(writer._unique_series(other,series),other)
        series["pictures/fig_2_slide.png"]=fig[:,30:260][::-1]
        self.assertEqual(writer._unique_series(src,series),src)

    def test_thermal_rows_require_matching_physics_and_respect_exceptions(self):
        src = r"""统计力学与热力学
理想气体的内能只是温度的单值函数。
\tsmarkcopy{01:10}{系统状态变化时内能发生变化。}已知始末两态。
热平衡时能量重新分配，\(E_1\) 下降，\(E_2=E-E_1\) 上升，两者趋于同一水平。
平动和转动自由度，\gamma=\frac{i+2}{i}
\text{刚性多原子气体} & 6 & 1.33
S=Nk\left\{\ln 2-\frac12\big[(1-x)\ln(1-x)+(1+x)\ln(1+x)\big]\right\}
熵函数是倒抛物线。
峰值附近熵函数近似为倒抛物线。
"""
        fixed=writer.check_thermal_statements(src)
        for piece in ("内能未必改变","各自趋于稳定","非线性刚性","严格凹","近似为倒抛物线"):
            self.assertIn(piece,fixed)
        self.assertEqual(writer.check_thermal_statements(fixed),fixed)
        other="统计力学\n熵函数是倒抛物线。\n"+r"\text{刚性多原子气体} & 6 & 1.33"
        self.assertEqual(writer.check_thermal_statements(other),other)

    def test_particle_weight_order_requires_common_potential_and_convention(self):
        src = r"""统计力学：单粒子态平均占据数
f_i=\frac{1}{z+\eta}
\(\eta=+1\) 对应 FD，\(\eta=0\) 对应 MB，\(\eta=-1\) 对应 BE。
化学势相同时，对比 FD，BE 曲线在 \(\epsilon>\mu\) 区域位于 Boltzmann 曲线下方。
"""
        self.assertIn("曲线上方",writer.check_thermal_statements(src))
        for s in (src.replace("相同","不同"),src.replace("-1","-2"),src.replace(">", "<"),
                  src.replace("对比 FD，BE", "FD 与 BE")):
            self.assertEqual(writer.check_thermal_statements(s),s)

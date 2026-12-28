import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quantum_evidence import guidance


class QuantumEvidenceTest(unittest.TestCase):
    def test_compare_curves_without_hardcoding_intercepts(self):
        text = "FD、MB、BE 分布曲线。温度 3150K，横轴是能量，E_F = 0.42 eV"
        hint = guidance(text)
        for tag in ("FD:+1", "MB:0", "BE:−1", "E=0", "E=μ", "前因子", "截距", "勿称概率"):
            self.assertIn(tag, hint)
        self.assertNotIn("0.42", hint)
        self.assertNotIn("3150", hint)
        self.assertLess(len(hint), 400)

    def test_level_counting_keeps_original_problem_open(self):
        hint = guidance("九个全同粒子，总能量 17E，泡利不相容原理，能级简并及自旋。")
        for term in ("可分辨性", "Σnᵢ", "原计数", "轨道简并", "微观态"):
            self.assertIn(term, hint)
        self.assertNotIn("FD:", hint)
        self.assertNotIn("17", hint)
        self.assertNotIn("至多两个", hint)

    def test_no_false_scope_from_neighbor_chapter(self):
        self.assertEqual("", guidance("前文公式（只读）\n玻色分布与费米分布\n"
                                      "本章完整证据（首列为秒数）\n函数极限与导数\nEND"))

    def test_one_species_and_peak_are_independent(self):
        fd = guidance("费米分布，平均占据数随温度的变化")
        self.assertIn("FD:+1", fd)
        self.assertNotIn("BE", fd)
        peak = guidance("最概然分布曲线的相对宽度随粒子数变化")
        self.assertIn("峰高", peak)
        self.assertNotIn("FD", peak)
        self.assertNotIn("简并", peak)

    def test_unrelated_material_and_incidental_names(self):
        for text in ("", "直线 BE、FD 的交点和曲线切线", "随机变量的分布函数图像",
                     "上节课谈到费米子，本节介绍热力学第一定律。自然界一切物体都占有能量。", "12 MB 的 PDF"):
            with self.subTest(text=text):
                self.assertEqual("", guidance(text))

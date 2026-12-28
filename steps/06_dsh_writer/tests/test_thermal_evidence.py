"""Thermal review is scoped to the presented physics, not generic exam questions."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_evidence import guidance


class ThermalHints(unittest.TestCase):
    def test_current_chapter_only(self):
        text = "前接（只读）\n负温度系统与正温度系统热接触\n本章完整证据\n复数的模\nEND\n熵增加原理"
        self.assertEqual(guidance(text), "")
        for other in ("", "热量与温度", "负温度系数热敏电阻的热平衡", "热平衡态的微观态数",
                      "信息熵与编码长度", "两能级系统能量求和", "激光介质中的粒子数反转"):
            with self.subTest(text=other):
                self.assertEqual(guidance(other), "")

    def test_sign_matches_energy_direction(self):
        h = guidance("系统传热，热平衡与熵。先约定热量从第二个系统流向第一个。")
        self.assertIn("q>0从1给2", h)
        self.assertIn("dE₁=−q，dE₂=+q，dS总=(g₂−g₁)q", h)
        self.assertIn("沿用题设正方向", h)
        self.assertNotIn("负温", h)
        self.assertNotIn("稳定", h)
        self.assertNotIn("⟨v²⟩", guidance("分子热运动能量的定向迁移与传热熵变"))

    def test_stability_and_slope_are_distinct(self):
        h = guidance("负热容系统能否达到稳定的热平衡？")
        self.assertIn("−(1/C₁+1/C₂)/T²", h)
        self.assertIn("负则局部稳定，正则不稳，零另判", h)
        self.assertNotIn("负温看", h)
        h = guidance("两能级布居反转与负绝对温度；斜率类比为贪婪度。")
        self.assertIn("dT/dE=−S″/g²", h)
        self.assertIn("自发放热方g较小", h)
        self.assertIn("类比", h)
        self.assertNotIn("热容", h)

    def test_preserve_questions_without_adding_answers(self):
        h = guidance("负温度系统和负热容系统热接触，熵是否单调？分子平均平动动能？")
        self.assertIn("逐步核对孤立系", h)
        self.assertIn("m⟨v²⟩/2", h)
        self.assertIn("不补答案", h)
        self.assertNotIn("贪婪", h)
        self.assertLess(len(h), 400)

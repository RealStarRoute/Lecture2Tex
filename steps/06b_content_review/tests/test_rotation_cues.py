"""转动定律的条件核查不能变成预设裁决。"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pgl_prompts as prompts


class RotationCueTests(unittest.TestCase):
    def test_moving_center_checks_nearby_conditions(self):
        for assumption in ("转动惯量不变", "转动惯量随时间变化"):
            body = "L14| 绕瞬心列式。\nL16| " + assumption
            hint = prompts._derivation_checks(body)
            self.assertIn("L14", hint)
            self.assertIn("ω≠0", hint)
            self.assertIn("ω(dJ_O/dt)/2", hint)
            self.assertIn("此时O可移动", hint)
            self.assertIn("物质点加速度非零本身不足", hint)

    def test_precession_and_axis_are_separate(self):
        body = "L3| 陀螺反向自转。\nL4| 定轴转动时角动量沿轴分量恒定。"
        hint = prompts._derivation_checks(body)
        self.assertIn("L3 比较", hint)
        self.assertIn("dL=M dt不反向", hint)
        self.assertIn("L4 在惯性系", hint)
        self.assertIn("dL轴/dt=M轴", hint)

    def test_no_injection_for_unrelated_blocks(self):
        for body in ("L4| 由速度确定瞬心的位置。", "L3| 定轴有一个自由度。",
                     "L9| 旋转方向不变。", "L5| 动量守恒。"):
            self.assertEqual(prompts._derivation_checks(body), "")

    def test_judge_retains_claim_and_only_adds_cue_on_gpu_economy_path(self):
        body = "L8| 进动方向反转。"
        for flag in ("0", "1"):
            with patch.dict(os.environ, L2T_GPU_ECONOMY=flag):
                text = prompts._fill(prompts.JUDGE_USER, body=body, steps="")
            self.assertIn(body, text)
            self.assertEqual("Ω×L" in text, flag == "1")

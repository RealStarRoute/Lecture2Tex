"""方案二（Critic 闭环板书手绘图 → 出版级 TikZ/SVG）单元测试。

    python -m unittest steps/04_pictures/test_tikz_critic.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import refine_figures as R  # noqa: E402
import tikz_critic as T  # noqa: E402


def _make_plot_paper() -> np.ndarray:
    """合成一张类似 y=1/x 的白底黑线坐标系手绘图。"""
    img = np.full((240, 300), 255, dtype=np.uint8)
    # 坐标轴
    cv2.line(img, (40, 200), (270, 200), 20, 3)
    cv2.line(img, (60, 220), (60, 25), 20, 3)
    # 1/x 样曲线
    pts = []
    for x in range(75, 250, 4):
        t = (x - 60) / 180.0
        y = int(round(200 - min(160.0, 28.0 / max(t, 0.16))))
        pts.append([x, y])
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, 20, 3)
    # 一条竖直辅助线
    cv2.line(img, (130, 200), (130, 128), 40, 2)
    return img


class FakeVLM:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.usage = {"requests": 0}

    def chat(self, messages, max_tokens=None, temperature=0.0):
        self.prompts.append(messages[0]["content"][0]["text"])
        self.usage["requests"] += 1
        return self.responses.pop(0), {"prompt_tokens": 100, "completion_tokens": 50}


GOOD_TIKZ = (
    r"\begin{tikzpicture}" "\n"
    r"\draw[->] (-0.3,0) -- (4.5,0) node[right] {$x$};" "\n"
    r"\draw[->] (0,-0.3) -- (0,3.2) node[above] {$y$};" "\n"
    r"\draw[thick,domain=0.35:3.8,samples=60] plot (\x,{1/\x});" "\n"
    r"\draw[dashed] (1.4,0) -- (1.4,{1/1.4});" "\n"
    r"\node[below left] at (0,0) {$0$};" "\n"
    r"\node[below] at (1.4,0) {$x_0$};" "\n"
    r"\node[below] at (3.8,0) {$1$};" "\n"
    r"\end{tikzpicture}"
)

BAD_SYNTAX_TIKZ = (
    r"\begin{tikzpicture}" "\n"
    r"\draw[->] (0,0) -- (4,0) \undefinedtikzcmd;" "\n"
    r"\end{tikzpicture}"
)

OVERLAP_TIKZ = (
    r"\begin{tikzpicture}" "\n"
    r"\draw[->] (0,0) -- (4,0);" "\n"
    r"\node at (2,1) {$x_0$};" "\n"
    r"\node at (2.02,1.01) {$f(x_0)$};" "\n"
    r"\end{tikzpicture}"
)


class DeterministicHelpersTest(unittest.TestCase):
    def test_sanitize_tikz_normalizes_arrows_and_blocks_forbidden(self):
        raw = "```latex\n\\begin{tikzpicture}[>=Stealth]\n\\draw[->,Latex] (0,0)--(1,1);\n\\end{tikzpicture}\n```"
        cleaned = T.sanitize_tikz(raw)
        self.assertIsNotNone(cleaned)
        self.assertIn(">=stealth", cleaned)
        self.assertIn("latex", cleaned)
        self.assertNotIn("Stealth", cleaned)
        self.assertIsNone(T.sanitize_tikz("\\begin{tikzpicture}\\input{a}\\end{tikzpicture}"))
        self.assertIsNone(T.sanitize_tikz("\\begin{tikzpicture}\\usetikzlibrary{calc}\\end{tikzpicture}"))

    def test_load_asr_context_filters_by_time_window(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "asr.json").write_text(json.dumps({
                "segments": [
                    {"start": 10.0, "end": 20.0, "text": "开场闲聊"},
                    {"start": 98.0, "end": 110.0, "text": "这里画 y 等于 1 除以 x 的图像"},
                    {"start": 112.0, "end": 124.0, "text": "标出 x0 减 delta 到 x0 加 delta"},
                    {"start": 500.0, "end": 510.0, "text": "下课了"},
                ]
            }, ensure_ascii=False), encoding="utf-8")
            ctx = T.load_asr_context(d, 100.0, 120.0, pad_s=10.0)
            self.assertIn("1 除以 x", ctx)
            self.assertIn("delta", ctx)
            self.assertNotIn("开场闲聊", ctx)
            self.assertNotIn("下课了", ctx)

    def test_count_text_overlaps_and_label_recall(self):
        boxes_ok = [("0", (10.0, 10.0, 18.0, 22.0)), ("1", (80.0, 10.0, 88.0, 22.0))]
        n_ok, _ = T.count_text_overlaps(boxes_ok)
        self.assertEqual(n_ok, 0)

        boxes_bad = [("x0", (50.0, 50.0, 70.0, 65.0)), ("f(x0)", (52.0, 52.0, 85.0, 66.0))]
        n_bad, pairs = T.count_text_overlaps(boxes_bad)
        self.assertEqual(n_bad, 1)
        self.assertEqual(pairs, [("x0", "f(x0)")])

        ir = {
            "labels": [
                {"text": "0", "latex": "$0$"},
                {"text": "x_0", "latex": "$x_0$"},
                {"text": "1/3", "latex": "$\\frac{1}{3}$"},
            ]
        }
        recall, missing = T.compute_label_recall(ir, GOOD_TIKZ, [("0", (0, 0, 1, 1)), ("x0", (0, 0, 1, 1))])
        self.assertAlmostEqual(recall, 2 / 3, places=3)
        self.assertEqual(missing, ["$\\frac{1}{3}$"])

        # 坐标 (0,0) / (1,0) 不应造成标签 "0" / "1" 的假命中
        no_label_tikz = r"\begin{tikzpicture}\draw (0,0) -- (1,0);\end{tikzpicture}"
        r_zero, m_zero = T.compute_label_recall(
            {"labels": [{"text": "0", "latex": "$0$"}, {"text": "1", "latex": "$1$"}]},
            no_label_tikz,
            [],
        )
        self.assertEqual(r_zero, 0.0)
        self.assertEqual(m_zero, ["$0$", "$1$"])

    def test_visual_similarity_ranks_matching_higher_than_unrelated(self):
        paper = _make_plot_paper()
        same_bgr = cv2.cvtColor(paper, cv2.COLOR_GRAY2BGR)
        # 另一张完全不同的图（只有右下角一个小圆）
        diff = np.full((240, 300, 3), 255, dtype=np.uint8)
        cv2.circle(diff, (240, 190), 18, (0, 0, 0), 2)
        sim_same, _, _, _, ok1 = T.compute_visual_similarity(paper, same_bgr)
        sim_diff, _, _, _, ok2 = T.compute_visual_similarity(paper, diff)
        self.assertTrue(ok1 and ok2)
        self.assertGreater(sim_same, 0.85)
        self.assertGreater(sim_same, sim_diff + 0.35)


class CriticClosedLoopTest(unittest.TestCase):
    def setUp(self):
        self.tectonic = T.find_tectonic()
        if not self.tectonic:
            self.skipTest("当前环境无 tectonic，跳过真实编译沙箱测试")
        self.paper = _make_plot_paper()
        self.raw_bgr = cv2.cvtColor(self.paper, cv2.COLOR_GRAY2BGR)
        self.ir_ok = json.dumps({
            "diagram_type": "coordinate_plot",
            "suitable_for_tikz": True,
            "aspect_ratio": 1.25,
            "axes": {"present": True, "x_label": "$x$", "y_label": "$y$", "origin": "$0$"},
            "elements": [{"kind": "curve", "style": "solid", "desc": "1/x 递减曲线"}],
            "labels": [
                {"text": "0", "latex": "$0$", "pos": "原点左下"},
                {"text": "x_0", "latex": "$x_0$", "pos": "x轴中段下方"},
                {"text": "1", "latex": "$1$", "pos": "x轴右侧下方"},
            ],
            "noise_to_ignore": [],
        }, ensure_ascii=False)

    def test_compile_and_measure_detects_overlap_and_exports_svg(self):
        ir = json.loads(self.ir_ok)
        ev_good = T.compile_and_measure(
            GOOD_TIKZ, self.paper, ir, self.tectonic, round_idx=0, cand_idx=0, style="faithful"
        )
        self.assertTrue(ev_good.compile_ok, ev_good.compile_error)
        self.assertEqual(ev_good.label_overlap_count, 0)
        self.assertAlmostEqual(ev_good.label_recall, 1.0)
        self.assertIsNotNone(ev_good.svg_text)
        self.assertIn("<svg", ev_good.svg_text)

        ev_ov = T.compile_and_measure(
            OVERLAP_TIKZ, self.paper, ir, self.tectonic, round_idx=0, cand_idx=1, style="bad"
        )
        self.assertTrue(ev_ov.compile_ok)
        self.assertGreaterEqual(ev_ov.label_overlap_count, 1)

    def test_unsuitable_diagram_is_routed_out_immediately(self):
        client = FakeVLM([json.dumps({
            "diagram_type": "unsuitable",
            "suitable_for_tikz": False,
            "skip_reason": "教材照片封面，不适合 TikZ 重绘",
        }, ensure_ascii=False)])
        res = T.synthesize_tikz(client, self.paper, self.raw_bgr, tectonic=self.tectonic)
        self.assertTrue(res.skipped)
        self.assertFalse(res.accepted)
        self.assertEqual(res.api_calls, 1)

    def test_compiler_in_the_loop_repair_recovers_from_syntax_error(self):
        # Round 0 (K=1): 语法报错 → Round 1: 按编译器报错修复并编译通过 → Critic 放行
        critic_pass = json.dumps({
            "topology_score": 5, "label_score": 5, "layout_score": 5,
            "faithful": True, "issues": [], "patch_instructions": "",
        })
        client = FakeVLM([self.ir_ok, BAD_SYNTAX_TIKZ, GOOD_TIKZ, critic_pass])
        res = T.synthesize_tikz(
            client, self.paper, self.raw_bgr,
            tectonic=self.tectonic, k_candidates=1, max_rounds=2, mode="critic",
        )
        self.assertFalse(res.compile_ok_first_try)
        self.assertTrue(res.compile_ok_final)
        self.assertTrue(res.accepted)
        self.assertEqual(res.rounds_used, 1)
        self.assertIn("compile_fix_r1", [tr["style"] for tr in res.trajectory])
        self.assertIsNotNone(res.svg_text)

    def test_critic_guided_visual_repair_and_refine_one_integration(self):
        # Round 0: OVERLAP_TIKZ 编译通过但有重叠且 Critic 拒收 → Round 1: 修补成 GOOD_TIKZ → 通过
        critic_fail = json.dumps({
            "topology_score": 2, "label_score": 2, "layout_score": 1,
            "faithful": False, "issues": ["标签严重重叠", "缺少 1/x 曲线与刻度 1"],
            "patch_instructions": "补画 1/x 曲线，把 x_0 与 1 分别放在横轴下方并错开坐标",
        }, ensure_ascii=False)
        critic_pass = json.dumps({
            "topology_score": 5, "label_score": 5, "layout_score": 5,
            "faithful": True, "issues": [], "patch_instructions": "",
        })
        with tempfile.TemporaryDirectory() as td:
            v = Path(td)
            (v / "boards").mkdir()
            (v / "pictures").mkdir()
            board = np.full((260, 320, 3), (70, 90, 60), dtype=np.uint8)
            # 在板面上画一个亮粉笔坐标系曲线
            cv2.line(board, (40, 210), (280, 210), (235, 235, 235), 2)
            cv2.line(board, (60, 225), (60, 30), (235, 235, 235), 2)
            cv2.imwrite(str(v / "boards" / "b1.png"), board)
            (v / "asr.json").write_text(json.dumps({
                "segments": [{"start": 100.0, "end": 115.0, "text": "画 f(x)=1/x 在 (0,1) 局部有界"}]
            }, ensure_ascii=False), encoding="utf-8")
            pic = {
                "id": 1, "image": "pictures/fig_0001.png",
                "source_image": "boards/b1.png", "bbox_native": [30, 20, 290, 235],
                "t_start": 100.0, "t_done": 115.0,
            }
            refine_ans = json.dumps({"is_figure": True, "caption": "f(x)=1/x 局部有界图", "anchor": "例 (0,1)"})
            client = FakeVLM([refine_ans, self.ir_ok, OVERLAP_TIKZ, critic_fail, GOOD_TIKZ, critic_pass])
            out = R.refine_one(
                client, v, pic, tikz=True, tectonic=self.tectonic,
                max_tokens=2048, tikz_k=1, tikz_rounds=2, tikz_mode="critic",
            )
            self.assertEqual(out.get("tikz"), "pictures/fig_0001.tikz")
            self.assertEqual(out.get("tikz_svg"), "pictures/fig_0001_tikz.svg")
            self.assertEqual(out.get("diagram_type"), "coordinate_plot")
            self.assertTrue((v / "pictures/fig_0001.tikz").is_file())
            self.assertTrue((v / "pictures/fig_0001_tikz.svg").is_file())
            self.assertTrue((v / "pictures/fig_0001_tikz.png").is_file())
            self.assertEqual(out["refine"]["tikz_critic"]["rounds_used"], 1)
            self.assertTrue(out["refine"]["tikz_critic"]["accepted"])

    def test_graceful_fallback_when_all_rounds_fail(self):
        critic_fail = json.dumps({
            "topology_score": 2, "label_score": 2, "layout_score": 2,
            "faithful": False, "issues": ["曲线方向画反"], "patch_instructions": "改递减",
        }, ensure_ascii=False)
        client = FakeVLM([self.ir_ok, OVERLAP_TIKZ, critic_fail, OVERLAP_TIKZ, critic_fail])
        res = T.synthesize_tikz(
            client, self.paper, self.raw_bgr,
            tectonic=self.tectonic, k_candidates=1, max_rounds=1, mode="critic",
        )
        self.assertFalse(res.accepted)
        self.assertIsNone(res.tikz_code)
        self.assertEqual(res.rounds_used, 1)
        self.assertEqual(len(res.trajectory), 2)


if __name__ == "__main__":
    unittest.main()

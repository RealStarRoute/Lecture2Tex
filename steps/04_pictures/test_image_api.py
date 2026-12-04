"""独立生图 API（image_api.py）与 ASR 混合 Critic 重绘闭环（diagram_redraw.py）单测。"""

from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
TEX_DIR = HERE.parent / "06_json_to_tex"
if str(TEX_DIR) not in sys.path:
    sys.path.insert(0, str(TEX_DIR))

import diagram_redraw
import image_api


def _make_sketch(h: int = 120, w: int = 180) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, h - 20), (w - 20, h - 20), (0, 0, 0), 2)
    cv2.arrowedLine(img, (w // 2, h - 20), (w // 2 - 25, 25), (0, 0, 0), 2)
    cv2.circle(img, (w // 2, h // 2), 18, (0, 0, 0), 2)
    return img


def _png_b64(bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class FakeVLMClient:
    """按顺序返回预设回复的假 VLM 客户端。"""

    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, messages, max_tokens: int = 2048, **kwargs):
        self.calls.append({"messages": messages, "max_tokens": max_tokens, **kwargs})
        if not self._responses:
            return "{}", {}
        return self._responses.pop(0), {"prompt_tokens": 10, "completion_tokens": 10}


class FakeImageClient(image_api.ImageAPIClient):
    """不发网络请求、返回预设 BGR 图片的假生图客户端。"""

    def __init__(self, outputs: list[np.ndarray]):
        super().__init__(
            {
                "base_url": "https://example.invalid/v1",
                "api_key": "sk-test-fake-key-1234567890",
                "model": "qwen-image-2.1-turbo",
                "protocol": "generations_json",
                "size": "1024x1024",
                "timeout": 30.0,
                "max_retries": 1,
            }
        )
        self._outputs = list(outputs)
        self.prompts: list[str] = []

    def edit_image(self, prompt, reference_image, **kwargs):
        self.prompts.append(prompt)
        self.usage["requests"] += 1
        img = self._outputs.pop(0) if self._outputs else _make_sketch()
        ok, buf = cv2.imencode(".png", img)
        assert ok
        self.usage["images"] += 1
        return image_api.ImageGenerationResult(
            image_bgr=img,
            image_bytes=buf.tobytes(),
            model=self.model,
            protocol="generations_json",
            elapsed_s=0.1,
        )


class TestImageAPIConfig(unittest.TestCase):
    def test_load_config_priority_and_masking(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "image_api_config.json"
            cfg_file.write_text(
                json.dumps(
                    {
                        "base_url": "https://gw.example/v1/",
                        "api_key": "sk-secret-value-abcdef123456",
                        "model": "qwen-image-2.1-turbo",
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"IMAGE_API_MODEL": "qwen-image-2.1-pro"}, clear=False):
                cfg = image_api.load_image_api_config(cfg_file)
            self.assertEqual(cfg["base_url"], "https://gw.example/v1")
            self.assertEqual(cfg["model"], "qwen-image-2.1-pro")
            desc = image_api.describe_image_config(cfg)
            self.assertNotIn("abcdef", desc)
            self.assertIn("sk-sec", desc)
            self.assertIn("3456", desc)

    def test_missing_key_raises(self):
        with tempfile.TemporaryDirectory() as td:
            cfg_file = Path(td) / "missing.json"
            with mock.patch.dict(os.environ, {"IMAGE_API_KEY": ""}, clear=False):
                with self.assertRaises(image_api.ImageAPIConfigError):
                    image_api.load_image_api_config(cfg_file, require_key=True)


class TestImageAPIClientHTTP(unittest.TestCase):
    def test_edit_image_generations_json_and_usage_record(self):
        out_img = _make_sketch(100, 100)
        resp_body = json.dumps(
            {
                "model": "qwen-image-2.1-turbo",
                "data": [{"b64_json": _png_b64(out_img)}],
                "usage": {"total_tokens": 100},
            }
        ).encode("utf-8")

        client = image_api.ImageAPIClient(
            {
                "base_url": "https://tokendance.space/gateway/v1",
                "api_key": "sk-live-test-key-000011112222",
                "model": "qwen-image-2.1-turbo",
                "protocol": "auto",
            }
        )
        with mock.patch.object(client, "_http_post", return_value=(200, resp_body)) as m_post, \
             mock.patch.object(image_api, "record_api_usage") as m_rec:
            res = client.edit_image("redraw cleanly", _make_sketch())
        self.assertEqual(res.protocol, "generations_json")
        self.assertEqual(res.image_bgr.shape[:2], (100, 100))
        self.assertEqual(m_post.call_count, 1)
        self.assertEqual(m_post.call_args.args[0], "/images/generations")
        self.assertEqual(m_rec.call_count, 1)
        self.assertEqual(m_rec.call_args.kwargs["status"], "ok")

    def test_auto_fallback_to_edits_multipart(self):
        out_img = _make_sketch(80, 80)
        ok_body = json.dumps({"data": [{"b64_json": _png_b64(out_img)}]}).encode("utf-8")
        err_body = b'{"error": "unsupported"}'
        client = image_api.ImageAPIClient(
            {
                "base_url": "https://example.invalid/v1",
                "api_key": "sk-live-test-key-000011112222",
                "model": "gpt-image-1",
                "protocol": "auto",
            }
        )
        with mock.patch.object(
            client, "_http_post", side_effect=[(400, err_body), (200, ok_body)]
        ) as m_post, mock.patch.object(image_api, "record_api_usage"):
            res = client.edit_image("redraw", _make_sketch())
        self.assertEqual(res.protocol, "edits_multipart")
        self.assertEqual(m_post.call_count, 2)
        self.assertEqual(m_post.call_args_list[1].args[0], "/images/edits")


class TestDiagramRedrawLoop(unittest.TestCase):
    def test_trim_white_margin_restores_aspect(self):
        canvas = np.full((400, 400, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (80, 160), (320, 240), (0, 0, 0), 3)
        trimmed = diagram_redraw.trim_white_margin(canvas, pad=10)
        self.assertLess(trimmed.shape[0], 130)
        self.assertGreater(trimmed.shape[1], 240)

    def test_critic_repair_loop_recovers_missing_label(self):
        sketch = _make_sketch()
        ir_json = json.dumps(
            {
                "diagram_type": "physics_schematic",
                "summary": "陀螺进动受力分析图",
                "elements": ["倾斜圆锥", "竖直虚线轴", "重力箭头"],
                "labels": [{"text": "L"}, {"text": "mg"}],
            },
            ensure_ascii=False,
        )
        critic_r0 = json.dumps(
            {
                "topology_score": 0.9,
                "label_score": 0.4,
                "layout_score": 0.9,
                "aesthetic_score": 0.95,
                "has_watermark_or_artifact": False,
                "missing_labels": ["mg"],
                "extra_hallucinated_labels": ["n"],
                "verdict": "repair",
                "issues": ["遗漏重力标注 mg，底部误写为 n"],
                "repair_instruction": "Draw downward gravity arrow labeled mg and remove extra n",
            },
            ensure_ascii=False,
        )
        critic_r1 = json.dumps(
            {
                "topology_score": 0.95,
                "label_score": 0.95,
                "layout_score": 0.92,
                "aesthetic_score": 0.96,
                "has_watermark_or_artifact": False,
                "missing_labels": [],
                "extra_hallucinated_labels": [],
                "verdict": "accept",
                "issues": [],
                "repair_instruction": "",
            },
            ensure_ascii=False,
        )
        vlm = FakeVLMClient([ir_json, critic_r0, critic_r1])
        img_client = FakeImageClient([_make_sketch(), _make_sketch()])

        res = diagram_redraw.redraw_diagram(
            vlm,
            sketch,
            sketch,
            mode="hybrid",
            img_client=img_client,
            asr_context="角动量 L 沿着对称轴，重力 mg 竖直向下产生进动力矩",
            auto_classify_source=False,
            image_rounds=1,
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.backend, "image")
        self.assertEqual(res.rounds_used, 1)
        self.assertEqual(len(img_client.prompts), 2)
        self.assertIn("mg", img_client.prompts[1])
        self.assertIn("SURGICAL IN-PLACE EDIT", img_client.prompts[1])
        self.assertEqual(res.best_image_candidate.repair_strategy, "surgical_patch")

    def test_geometry_prompt_forbids_vectors_and_model_switch_on_bad_topo(self):
        sketch = _make_sketch()
        p_geom = diagram_redraw.build_image_edit_prompt(
            {"diagram_type": "geometry", "labels": ["A", "B", "r"]}
        )
        self.assertIn("ARROWHEAD RULE", p_geom)
        self.assertIn("NEVER invent arrowheads on plain line segments", p_geom)

        ir_json = json.dumps({"diagram_type": "geometry", "labels": ["A", "B"]})
        critic_bad_topo = json.dumps({
            "topology_score": 0.4,
            "label_score": 0.9,
            "layout_score": 0.5,
            "aesthetic_score": 0.95,
            "has_watermark_or_artifact": False,
            "missing_labels": [],
            "extra_hallucinated_labels": [],
            "verdict": "repair",
            "issues": ["漏了连线"],
            "repair_instruction": "Draw missing segment AB",
        }, ensure_ascii=False)
        critic_good = json.dumps({
            "topology_score": 0.95,
            "label_score": 1.0,
            "layout_score": 0.95,
            "aesthetic_score": 1.0,
            "has_watermark_or_artifact": False,
            "missing_labels": [],
            "extra_hallucinated_labels": [],
            "verdict": "accept",
            "issues": [],
            "repair_instruction": "",
        }, ensure_ascii=False)
        vlm = FakeVLMClient([ir_json, critic_bad_topo, critic_good])
        primary = FakeImageClient([_make_sketch()])
        primary.model = "seedream-5.5"
        fallback = FakeImageClient([_make_sketch()])
        fallback.model = "qwen-image-2.1-turbo"

        res = diagram_redraw.redraw_with_image_api(
            vlm, primary, sketch, sketch, fallback_img_client=fallback, max_rounds=2
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.best_image_candidate.repair_strategy, "model_switch")
        self.assertEqual(res.best_image_candidate.model, "qwen-image-2.1-turbo")
        self.assertEqual(len(primary.prompts), 1)
        self.assertEqual(len(fallback.prompts), 1)

    def test_multicolor_chalk_detection_and_color_paper(self):
        board = np.full((120, 160, 3), 35, dtype=np.uint8)
        cv2.line(board, (10, 20), (150, 20), (240, 120, 30), 4)   # blue chalk
        cv2.line(board, (10, 60), (150, 60), (60, 230, 60), 4)    # green chalk
        self.assertTrue(diagram_redraw.has_multicolor_chalk(board))
        ref, is_mc = diagram_redraw.prepare_reference_image(_make_sketch(), board)
        self.assertTrue(is_mc)
        self.assertGreater(float(np.median(ref)), 200.0)

    def test_watermark_triggers_reject_fallback(self):
        sketch = _make_sketch()
        ir_json = json.dumps({"diagram_type": "geometry", "summary": "三角形", "labels": []})
        critic_wm = json.dumps(
            {
                "topology_score": 0.9,
                "label_score": 0.9,
                "layout_score": 0.9,
                "aesthetic_score": 0.9,
                "has_watermark_or_artifact": True,
                "missing_labels": [],
                "extra_hallucinated_labels": [],
                "verdict": "accept",
                "issues": ["右下角出现 AI生成 水印"],
                "repair_instruction": "",
            },
            ensure_ascii=False,
        )
        vlm = FakeVLMClient([ir_json, critic_wm])
        img_client = FakeImageClient([_make_sketch()])
        res = diagram_redraw.redraw_with_image_api(
            vlm, img_client, sketch, sketch, max_rounds=0
        )
        self.assertFalse(res.accepted)
        self.assertEqual(res.backend, "none")

    def test_json_to_tex_renders_image_redraw(self):
        import json_to_tex

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "pictures").mkdir()
            (base / "pictures" / "fig_0001_clean.png").write_bytes(b"png")
            (base / "pictures" / "fig_0001_redraw.png").write_bytes(b"png")
            g = {
                "_n": 1,
                "text": "板书：陀螺进动示意图",
                "image": "pictures/fig_0001.png",
                "image_clean": "pictures/fig_0001_clean.png",
                "image_redraw": "pictures/fig_0001_redraw.png",
            }
            with mock.patch.dict(os.environ, {"REDRAW_DISPLAY": "side_by_side"}, clear=False):
                tex_sbs = json_to_tex.figure_tex(g, base)
            self.assertIn("fig_0001_clean.png", tex_sbs)
            self.assertIn("fig_0001_redraw.png", tex_sbs)
            self.assertIn("按原图出版级重绘", tex_sbs)

            with mock.patch.dict(os.environ, {"REDRAW_DISPLAY": "replace"}, clear=False):
                tex_rep = json_to_tex.figure_tex(g, base)
            self.assertIn("fig_0001_redraw.png", tex_rep)
            self.assertNotIn("fig_0001_clean.png", tex_rep)


if __name__ == "__main__":
    unittest.main()

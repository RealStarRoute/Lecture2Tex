"""PPT 截图 vs 手绘图视觉判别与方案 C 擦字模块（ppt_cleaner.py）单测。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import beautify
import diagram_redraw
import image_api
import ppt_cleaner


class _FakeVLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.calls = 0

    def chat(self, messages, max_tokens: int = 1024, **kwargs):
        self.calls += 1
        if not self._responses:
            return "{}", {}
        return self._responses.pop(0), {"prompt_tokens": 10, "completion_tokens": 10}


class _FakeImgClient(image_api.ImageAPIClient):
    def __init__(self, out_img: np.ndarray):
        super().__init__({
            "base_url": "https://example.invalid/v1",
            "api_key": "sk-test-fake-000011112222",
            "model": "seedream-5.5",
        })
        self._out_img = out_img
        self.edit_calls = 0

    def edit_image(self, prompt, reference_image, **kwargs):
        self.edit_calls += 1
        ok, buf = cv2.imencode(".png", self._out_img)
        assert ok
        return image_api.ImageGenerationResult(
            image_bgr=self._out_img.copy(),
            image_bytes=buf.tobytes(),
            model=self.model,
            protocol="generations_json",
            elapsed_s=0.1,
        )


def _make_ppt_with_stray_text(complex_bg: bool = False) -> np.ndarray:
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    if complex_bg:
        # 左上角造高方差复杂纹理背景
        rng = np.random.default_rng(7)
        img[0:50, 0:90] = rng.integers(80, 220, size=(50, 90, 3), dtype=np.uint8)
    # 主体图形在中央（蓝色圆）
    cv2.circle(img, (160, 110), 45, (200, 80, 20), 3)
    # 左上角多余残字
    cv2.putText(img, "TITLE", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (10, 10, 10), 2)
    return img


class TestPPTCleaner(unittest.TestCase):
    def test_classify_source_and_fallback(self):
        img = _make_ppt_with_stray_text()
        vlm = _FakeVLM([json.dumps({
            "figure_source": "ppt",
            "confidence": 0.96,
            "has_stray_text": True,
            "reason": "电子矢量圆图伴左上角PPT标题",
        })])
        res = ppt_cleaner.classify_figure_source(vlm, img, board_mode="classroom")
        self.assertEqual(res.figure_source, "ppt")
        self.assertTrue(res.has_stray_text)
        self.assertFalse(res.fallback_used)

        # VLM 返回非 JSON 时按 board_mode 兜底
        vlm_bad = _FakeVLM(["not json"])
        res_fb = ppt_cleaner.classify_figure_source(vlm_bad, img, board_mode="ppt")
        self.assertEqual(res_fb.figure_source, "ppt")
        self.assertTrue(res_fb.fallback_used)

    def test_scheme_c_uniform_bg_uses_zero_cost_deterministic_inpaint(self):
        img = _make_ppt_with_stray_text(complex_bg=False)
        vlm = _FakeVLM([json.dumps({
            "stray_regions": [
                {"bbox_1000": [10, 20, 270, 190], "text": "TITLE", "reason": "左上角PPT标题"},
                # 面积 >35% 的超大误检框应被安全护栏忽略
                {"bbox_1000": [0, 0, 900, 900], "text": "BIG", "reason": "误检"},
            ]
        })])
        fake_img_cli = _FakeImgClient(img)
        res = ppt_cleaner.clean_ppt_stray_text(vlm, img, img_client=fake_img_cli)
        self.assertTrue(res.modified)
        self.assertEqual(res.method, "deterministic_inpaint")
        self.assertEqual(len(res.regions), 1)
        self.assertEqual(fake_img_cli.edit_calls, 0)  # 均匀背景不花钱调生图 API
        # 左上角文字已擦成纯白，中央圆主体像素 100% 保持原样
        self.assertGreater(float(res.image_bgr[10:30, 10:70].mean()), 245.0)
        np.testing.assert_array_equal(res.image_bgr[60:160, 110:210], img[60:160, 110:210])

    def test_scheme_c_complex_bg_calls_image_api_and_critic(self):
        img = _make_ppt_with_stray_text(complex_bg=True)
        cleaned_mock = img.copy()
        cleaned_mock[4:38, 4:82] = 200
        vlm = _FakeVLM([
            json.dumps({
                "stray_regions": [
                    {"bbox_1000": [10, 20, 260, 180], "text": "TITLE", "reason": "复杂背景水印"},
                ]
            }),
            json.dumps({"stray_removed": True, "diagram_preserved": True, "issues": []}),
        ])
        fake_img_cli = _FakeImgClient(cleaned_mock)
        res = ppt_cleaner.clean_ppt_stray_text(vlm, img, img_client=fake_img_cli)
        self.assertTrue(res.modified)
        self.assertEqual(res.method, "image_api")
        self.assertTrue(res.critic_ok)
        self.assertEqual(fake_img_cli.edit_calls, 1)

    def test_redraw_diagram_routes_ppt_to_ppt_clean_never_reconstructs(self):
        img = _make_ppt_with_stray_text(complex_bg=False)
        vlm = _FakeVLM([
            json.dumps({"figure_source": "ppt", "confidence": 0.95, "has_stray_text": False, "reason": "PPT图"}),
            json.dumps({"stray_regions": []}),
        ])
        fake_img_cli = _FakeImgClient(img)
        res = diagram_redraw.redraw_diagram(
            vlm, img, img, mode="image", img_client=fake_img_cli, auto_classify_source=True
        )
        self.assertEqual(res.figure_source, "ppt")
        self.assertEqual(res.backend, "ppt_clean")
        self.assertTrue(res.accepted)
        self.assertEqual(fake_img_cli.edit_calls, 0)

    def test_beautify_skips_visually_classified_ppt_even_in_classroom_mode(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cv2.imwrite(str(d / "board.png"), np.full((60, 80, 3), 240, np.uint8))
            (d / "pictures").mkdir()
            cv2.imwrite(str(d / "pictures" / "fig_0001.png"), np.full((30, 40, 3), 200, np.uint8))
            pic = {
                "id": 1,
                "image": "pictures/fig_0001.png",
                "source_image": "board.png",
                "bbox_native": [0, 0, 40, 30],
                "board_mode": "classroom",
                "figure_source": "ppt",
                "figure_mode": "ppt-cleaned",
                "figure": True,
            }
            (d / "pictures.json").write_text(json.dumps({"pictures": [pic]}), encoding="utf-8")
            self.assertEqual(beautify.main([str(d), "--no-textdet"]), 0)
            out_pic = json.loads((d / "pictures.json").read_text(encoding="utf-8"))["pictures"][0]
            self.assertNotIn("image_vec", out_pic)
            self.assertEqual(out_pic["figure_mode"], "ppt-cleaned")


if __name__ == "__main__":
    unittest.main()

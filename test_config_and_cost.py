"""统一配置中心（steps/config_center.py）与逐讲成本账单（eval/cost_report.py）单元测试。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "steps"))
sys.path.insert(0, str(ROOT / "eval"))

import config_center as CC  # noqa: E402
import cost_report as CR  # noqa: E402


class ConfigCenterTest(unittest.TestCase):
    def test_default_repo_config_loads_heterogeneous_athlete_and_judge(self):
        cfg = CC.load_config()
        self.assertEqual(cfg["models"]["athlete"], "DeepSeek-V4.1-Flash")
        self.assertEqual(cfg["models"]["judge"], "qwen/qwen3.5-plus")
        self.assertEqual(cfg["figures"]["redraw_display"], "auto")
        sh = CC.export_shell_defaults(cfg)
        self.assertIn('CONTENT_REVIEW_MODEL:=qwen/qwen3.5-plus', sh)
        self.assertIn('TIER2_MODEL:=DeepSeek-V4.1-Flash', sh)
        self.assertIn('REDRAW_DISPLAY:=auto', sh)

    def test_validate_rejects_secrets_and_invalid_values(self):
        bad = CC.load_config()
        bad["api_key"] = "sk-leak"
        bad["figures"]["redraw_display"] = "invalid_mode"
        errs = CC.validate_config(bad)
        self.assertTrue(any("密钥" in e for e in errs))
        self.assertTrue(any("redraw_display" in e for e in errs))

    def test_env_overrides_config_models(self):
        old = os.environ.get("CONTENT_REVIEW_MODEL")
        try:
            os.environ["CONTENT_REVIEW_MODEL"] = "Qwen3.8-Flash"
            self.assertEqual(CC.get_judge_model(), "Qwen3.8-Flash")
        finally:
            if old is None:
                os.environ.pop("CONTENT_REVIEW_MODEL", None)
            else:
                os.environ["CONTENT_REVIEW_MODEL"] = old


class CostReportTest(unittest.TestCase):
    def test_build_and_write_cost_report(self):
        with tempfile.TemporaryDirectory() as td:
            lec = Path(td)
            (lec / "board_ocr").mkdir()
            (lec / "logs").mkdir()
            (lec / "board_ocr" / "b00e00_s00.board_ocr.json").write_text(
                json.dumps({"model": "GLM-4.6V", "usage": {"prompt_tokens": 2000, "completion_tokens": 500}}),
                encoding="utf-8",
            )
            (lec / "pictures.json").write_text(
                json.dumps({"pictures": [{"refine": {"diagram_redraw": {"image_candidates": [{}, {}]}}}]}),
                encoding="utf-8",
            )
            (lec / "logs" / "pictures.log").write_text(
                "④b 精修 3 张：补全框 1、去掉非图 1、TikZ 通过 0、生图重绘通过 1（VLM 5 次 / Image API 2 次）\n",
                encoding="utf-8",
            )
            (lec / "fuse.audit.json").write_text(
                json.dumps({"llm": {"calls": 3, "prompt_tokens": 4000, "completion_tokens": 800}}),
                encoding="utf-8",
            )
            (lec / "logs" / "tex.log").write_text(
                "写稿   : 2 节，6 路并发，模型 DeepSeek-V4.1-Flash\n"
                "  ✅ 6.0s  输出 1200 字  (prompt 5000 tok / completion 1000 tok)\n"
                "  ✅ 7.0s  输出 1400 字  (prompt 6000 tok / completion 1200 tok)\n",
                encoding="utf-8",
            )
            (lec / "content_review.json").write_text(
                json.dumps({
                    "coverage": {"review": {"model": "Qwen3.8-Max", "runs": 2}},
                    "blocks": [{"n_valid": 2, "n_failed": 0}, {"n_valid": 2, "n_failed": 0}],
                }),
                encoding="utf-8",
            )
            rep = CR.write_cost_report(lec)
            self.assertTrue((lec / "cost_report.json").is_file())
            self.assertTrue((lec / "cost_report.md").is_file())
            self.assertGreater(rep["totals"]["estimated_cost_cny"], 0.0)
            by_step = {s["step"]: s for s in rep["steps"]}
            self.assertEqual(by_step["03_ocr"]["prompt_tokens"], 2000)
            self.assertEqual(by_step["04_pictures"]["image_api_calls"], 2)
            self.assertEqual(by_step["06_json_to_tex"]["prompt_tokens"], 11000)
            self.assertEqual(by_step["06b_content_review"]["model"], "Qwen3.8-Max")


if __name__ == "__main__":
    unittest.main()

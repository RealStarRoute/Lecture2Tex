#!/usr/bin/env python3
"""Phase 2 思考模式探针：测试当前 DeepSeek API 端点对 off / low / default / high
四种推理配置的实际支持能力，打印 reasoning_tokens、reasoning_chars、
completion_tokens、finish_reason 与耗时（绝不打印 API key）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
sys.path.insert(0, str(ROOT / "steps" / "03_ocr"))

import json_to_tex as J  # noqa: E402


PROBE_SYSTEM = "你是大学高等代数助教，请用严谨 LaTeX 回答，给出计算过程和最终数值。"
PROBE_USER = (
    "计算三阶行列式 $\\Delta_3 = \\begin{vmatrix}-5 & 2 & 2 \\\\ 2 & -6 & 0 \\\\ 2 & 0 & -4\\end{vmatrix}$，"
    "并判断对应实对称矩阵是否负定。"
)


def main() -> int:
    ap = argparse.ArgumentParser(description="探针验证 DeepSeek 端点思考模式实际支持情况")
    ap.add_argument("--api", default="shared")
    ap.add_argument("--model", default=None)
    ap.add_argument("--modes", default="off,low,default,high")
    ap.add_argument("--max-tokens", type=int, default=4096)
    args = ap.parse_args()

    api = args.api
    model = args.model
    api_key = os.environ.get("TIER2_API_KEY") or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if api == "shared":
        import api_base
        cfg = api_base.load_api_config()
        api = cfg.get("text_api_base") or cfg.get("api_base")
        model = model or cfg.get("text_model") or cfg.get("model")
        api_key = api_key or cfg.get("text_api_key") or cfg.get("api_key")

    results = []
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        try:
            content, usage = J.chat(
                api, model, PROBE_SYSTEM, PROBE_USER,
                max_tokens=args.max_tokens, temperature=0.2,
                api_key=api_key, reasoning_mode=mode,
            )
            meta = usage.get("_meta") or {}
            row = {
                "mode": mode,
                "ok": True,
                "model": meta.get("model"),
                "req_thinking": meta.get("thinking"),
                "req_kwargs": meta.get("chat_template_kwargs"),
                "req_effort": meta.get("reasoning_effort"),
                "prompt_tokens": meta.get("prompt_tokens"),
                "completion_tokens": meta.get("completion_tokens"),
                "reasoning_tokens": meta.get("reasoning_tokens"),
                "reasoning_chars": meta.get("reasoning_chars"),
                "finish_reason": meta.get("finish_reason"),
                "truncated": meta.get("truncated"),
                "latency_ms": meta.get("latency_ms"),
                "answer_preview": content.strip().replace("\n", " ")[:120],
            }
        except Exception as exc:
            row = {"mode": mode, "ok": False, "error": str(exc)[:200]}
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

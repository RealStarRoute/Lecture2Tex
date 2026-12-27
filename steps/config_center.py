"""Lecture2Tex 统一配置中心（无密钥、带 Schema 校验、环境变量优先）。

优先级（由高到低）：
  1. 显式环境变量（如 CONTENT_REVIEW_MODEL / TIER2_MODEL / REDRAW_DISPLAY 等）
  2. 仓库根目录 lecture2tex.json（可用 LECTURE2TEX_CONFIG 覆盖路径）
  3. 内置安全默认值

注：所有 API 密钥仍只保存在 gitignored 的 steps/03_ocr/api_config.json /
steps/04_pictures/image_api_config.json 或环境变量中，本模块绝不读取或打印密钥。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shlex
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "lecture2tex.json"

DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "models": {
        "athlete": "DeepSeek-V4.1-Flash",
        "judge": "qwen/qwen3.5-plus",
        "vision": "GLM-4.6V",
        "vision_fallback": "GLM-4V",
    },
    "pipeline": {
        "ocr_backend": "api",
        "tex_backend": "api",
        "parallel_pipeline": True,
        "filter_screen_boards": True,
        "arbitrate": True,
        "content_review": True,
        "content_patch": True,
    },
    "figures": {
        "refine": True,
        "beautify": True,
        "image_redraw": True,
        "redraw_mode": "hybrid",
        "redraw_display": "auto",
        "redraw_max_side": 1400,
    },
    "pricing_cny": {
        "DeepSeek-V4.1-Flash": {"prompt_per_1m": 2.0, "completion_per_1m": 8.0},
        "qwen/qwen3.5-plus": {"prompt_per_1m": 0.8, "completion_per_1m": 4.8},
        "Qwen3.8-Max": {"prompt_per_1m": 6.0, "completion_per_1m": 18.0},
        "GLM-4.6V": {"prompt_per_1m": 4.0, "completion_per_1m": 12.0},
        # 无收据 CLI 只能按非缓存价粗估。https://www.qiniu.com/ai/model/z-ai/glm-5.4
        "z-ai/glm-5.4": {"prompt_per_1m": 8.0, "completion_per_1m": 28.0},
        "_default_text": {"prompt_per_1m": 2.0, "completion_per_1m": 8.0},
        "_image_per_call": 0.20,
    },
}

_VALID_BACKENDS = frozenset({"api", "local"})
_VALID_REDRAW_MODES = frozenset({"hybrid", "image", "tikz"})
_VALID_REDRAW_DISPLAYS = frozenset({"auto", "side_by_side", "replace"})


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def validate_config(cfg: dict[str, Any]) -> list[str]:
    """校验统一配置 Schema，返回错误列表（空列表表示合法）。"""
    errors: list[str] = []
    if not isinstance(cfg, dict):
        return ["顶层配置必须是 JSON 对象"]
    if cfg.get("schema_version") != 1:
        errors.append(f"schema_version 必须为 1，实际为 {cfg.get('schema_version')!r}")
    for key in ("api_key", "secret", "token"):
        if key in cfg or any(isinstance(v, dict) and key in v for v in cfg.values()):
            errors.append(f"禁止在统一配置文件中存放密钥字段：{key}")

    models = cfg.get("models") or {}
    for mk in ("athlete", "judge", "vision"):
        if not isinstance(models.get(mk), str) or not models[mk].strip():
            errors.append(f"models.{mk} 必须是非空字符串")

    pipe = cfg.get("pipeline") or {}
    if pipe.get("ocr_backend") not in _VALID_BACKENDS:
        errors.append(f"pipeline.ocr_backend 非法：{pipe.get('ocr_backend')!r}")
    if pipe.get("tex_backend") not in _VALID_BACKENDS:
        errors.append(f"pipeline.tex_backend 非法：{pipe.get('tex_backend')!r}")

    figs = cfg.get("figures") or {}
    if figs.get("redraw_mode") not in _VALID_REDRAW_MODES:
        errors.append(f"figures.redraw_mode 非法：{figs.get('redraw_mode')!r}")
    if figs.get("redraw_display") not in _VALID_REDRAW_DISPLAYS:
        errors.append(f"figures.redraw_display 非法：{figs.get('redraw_display')!r}")
    max_side = figs.get("redraw_max_side")
    if not isinstance(max_side, int) or max_side < 256 or max_side > 4096:
        errors.append(f"figures.redraw_max_side 须为 256..4096 的整数，实际为 {max_side!r}")
    return errors


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    """加载并合并统一配置，校验失败抛 ValueError。"""
    p = Path(path) if path else Path(os.environ.get("LECTURE2TEX_CONFIG", "") or DEFAULT_CONFIG_PATH)
    user_cfg: dict[str, Any] = {}
    if p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{p} 必须是 JSON 对象")
        user_cfg = raw
    cfg = _deep_merge(DEFAULTS, user_cfg)
    errs = validate_config(cfg)
    if errs:
        raise ValueError("lecture2tex 配置校验失败：" + "；".join(errs))
    return cfg


def get_athlete_model(cfg: dict[str, Any] | None = None) -> str:
    env = (os.environ.get("TIER2_MODEL") or "").strip()
    if env:
        return env
    return str((cfg or load_config())["models"]["athlete"])


def get_judge_model(cfg: dict[str, Any] | None = None) -> str:
    env = (os.environ.get("CONTENT_REVIEW_MODEL") or "").strip()
    if env:
        return env
    return str((cfg or load_config())["models"]["judge"])


def get_model_pricing(model_name: str, cfg: dict[str, Any] | None = None) -> tuple[float, float]:
    """返回 (prompt_cny_per_1m, completion_cny_per_1m)。"""
    pricing = (cfg or load_config()).get("pricing_cny") or {}
    if model_name not in pricing and (model_name or "").strip().lower() in ("z-ai/glm-5.4", "glm-5.4"):
        model_name = "z-ai/glm-5.4"
    entry = pricing.get(model_name) or pricing.get("_default_text") or {"prompt_per_1m": 2.0, "completion_per_1m": 8.0}
    return float(entry.get("prompt_per_1m", 2.0)), float(entry.get("completion_per_1m", 8.0))


def get_image_unit_price(cfg: dict[str, Any] | None = None) -> float:
    pricing = (cfg or load_config()).get("pricing_cny") or {}
    return float(pricing.get("_image_per_call", 0.20))


def _bool_flag(v: bool) -> str:
    return "1" if v else "0"


def export_shell_defaults(cfg: dict[str, Any] | None = None) -> str:
    """生成可供 bash `eval` 的默认值语句（仅在未显式设置环境变量时生效）。"""
    c = cfg or load_config()
    m = c["models"]
    p = c["pipeline"]
    f = c["figures"]
    pairs = [
        ("TIER2_MODEL", str(m["athlete"])),
        ("CONTENT_REVIEW_MODEL", str(m["judge"])),
        ("PARALLEL_PIPELINE", _bool_flag(bool(p.get("parallel_pipeline", True)))),
        ("FILTER_SCREEN_BOARDS", _bool_flag(bool(p.get("filter_screen_boards", True)))),
        ("ARBITRATE", _bool_flag(bool(p.get("arbitrate", True)))),
        ("CONTENT_REVIEW", _bool_flag(bool(p.get("content_review", True)))),
        ("CONTENT_PATCH", _bool_flag(bool(p.get("content_patch", True)))),
        ("FIG_REFINE", _bool_flag(bool(f.get("refine", True)))),
        ("FIG_BEAUTIFY", _bool_flag(bool(f.get("beautify", True)))),
        ("FIG_IMAGE_REDRAW", _bool_flag(bool(f.get("image_redraw", True)))),
        ("FIG_REDRAW_MODE", str(f.get("redraw_mode", "hybrid"))),
        ("REDRAW_DISPLAY", str(f.get("redraw_display", "auto"))),
    ]
    return "\n".join(f': "${{{k}:={shlex.quote(v)}}}"' for k, v in pairs) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 统一配置中心")
    ap.add_argument("--config", default=None, help="配置文件路径（默认 lecture2tex.json）")
    ap.add_argument("--shell-defaults", action="store_true", help="输出 bash 默认值赋值语句")
    ap.add_argument("--validate", action="store_true", help="校验配置文件合法性")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.shell_defaults:
        print(export_shell_defaults(cfg), end="")
        return 0
    if args.validate:
        print(f"OK: athlete={cfg['models']['athlete']} judge={cfg['models']['judge']} vision={cfg['models']['vision']}")
        return 0
    print(json.dumps(cfg, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

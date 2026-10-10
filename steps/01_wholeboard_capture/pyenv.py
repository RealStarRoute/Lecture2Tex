"""解释器定位 —— DBNet 行检测需要一个能 `import paddleocr` 的 Python。

为什么要单独一个环境：`paddleocr` 与主环境的 torch 版本打架
（见 `experience.md` §3.7）。但本机没有 `~/venvs/paddle_det`，
所以默认退回**本机的 conda 环境**（`CONDA_ENV`，默认 `20260930`）。

解析顺序：显式参数 → `~/venvs/paddle_det/bin/python` → conda 环境。
都不存在时返回首选候选，由下游照旧报「找不到 paddle python」——
**要的是响亮失败，不是静默跳过行检测**（`board_timeline.py` 会 raise）。
"""
from __future__ import annotations

import os
from pathlib import Path


def conda_python() -> Path:
    """本机默认 conda 环境的解释器（`CONDA_ENV` / `CONDA_ROOT` 可覆盖）。"""
    name = os.environ.get("CONDA_ENV", "20260930")
    root = Path(os.environ.get("CONDA_ROOT", str(Path.home() / "miniconda3")))
    return root / "envs" / name / "bin" / "python"


def paddle_candidates() -> list[Path]:
    return [Path.home() / "venvs/paddle_det/bin/python", conda_python()]


def pick_paddle_python(explicit: str | None = None) -> str:
    if explicit:
        return str(explicit)
    for p in paddle_candidates():
        if p.exists():
            return str(p)
    return str(paddle_candidates()[0])

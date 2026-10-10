"""YOLOE 权重定位 —— 01_wholeboard_capture 里三个模块共用。

`board_lines_batch.py` / `board_timeline.py` / `detect_board.py` 都必须给
ultralytics 一个**存在的绝对路径**：

⚠️ 传给 ultralytics 一个不存在的路径，它**会自己去 GitHub 下载**。断网直接失败，
而失败在 `extract_board_person_masks()` 里被吞掉，表现成「板面/人掩码静默丢失」，
很难查。

历史原因，权重在本机实际放在 `yolo26/`（队友存档目录）而不是仓库根，而队友的
脚本用裸文件名、依赖 CWD。所以这里**按顺序找两处**，不移动文件、不改队友代码：

    1. <仓库根>/yoloe-26s-seg.pt        ← 文档里写的规范位置
    2. <仓库根>/yolo26/yoloe-26s-seg.pt ← 本机实际位置
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = (
    ROOT / "yoloe-26s-seg.pt",
    ROOT / "yolo26" / "yoloe-26s-seg.pt",
)


def find(explicit: str | None = None) -> str:
    """返回权重路径。

    给了 `explicit` 就原样返回（尊重用户显式指定的路径，不做二次猜测）；
    否则按 CANDIDATES 找**存在的**那个；都没有就警告并返回首选候选，
    让原有行为（ultralytics 自行下载）继续生效，而不是静默失败。
    """
    if explicit:
        return str(explicit)
    for p in CANDIDATES:
        if p.exists():
            return str(p)
    print("[权重] ⚠️ 本地没找到 %s（找过：%s）。\n"
          "       将交给 ultralytics 自行下载 —— 断网会失败，"
          "届时应把权重放到 %s。"
          % (CANDIDATES[0].name, "、".join(str(p) for p in CANDIDATES), CANDIDATES[0]),
          file=sys.stderr)
    return str(CANDIDATES[0])

"""跨步骤插图元数据契约（04_pictures → 05_refine → 06_json_to_tex → client/reader）。

集中维护必须跨步骤透传的插图派生字段，避免手工字典拷贝遗漏字段（如 image_redraw /
image_redraw_score 静默丢失）。
"""
from __future__ import annotations

from typing import Any

#: 从 pictures.json 透传到 fuse.json 再透传到 json_to_tex.figure_tex 的全部字段。
FIGURE_PASSTHROUGH_FIELDS: tuple[str, ...] = (
    "image_clean",
    "image_redraw",
    "image_redraw_score",
    "image_vec",
    "tikz",
    "anchor_text",
)


def copy_figure_fields(src: dict[str, Any], dst: dict[str, Any] | None = None) -> dict[str, Any]:
    """将 src 中所有契约插图字段复制到 dst（默认新建字典）并返回。"""
    out = {} if dst is None else dst
    for key in FIGURE_PASSTHROUGH_FIELDS:
        out[key] = src.get(key)
    return out


def preferred_figure_image(item: dict[str, Any]) -> str:
    """WebUI / 预览展示优先级：出版级重绘图 > 纸面清洁图 > 原始裁片。"""
    return str(
        item.get("image_redraw")
        or item.get("image_clean")
        or item.get("image")
        or ""
    )

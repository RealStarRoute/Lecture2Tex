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


def is_portal_screen(ocr_dir, source):
    """Recognize campus access forms without storing their contents in logs."""
    import json
    from pathlib import Path

    name = Path(str(source or "").replace("\\", "/")).stem
    if not name:
        return False
    try:
        data = json.loads((Path(ocr_dir) / (name+".board_ocr.json")).read_bytes())
        text = "".join("".join(str(r.get("text") or r.get("latex") or "").split())
                       for r in data["regions"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
    return "北京大学网络服务" in text and (
        ("校园网" in text and "计算中心" in text and "通知" in text)
        or ("密码" in text and "学号" in text and "连接" in text))

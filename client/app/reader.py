# -*- coding: utf-8 -*-
"""交互式讲义阅读器（视频 ↔ fuse.json 时间戳联动）数据构建与安全资源访问。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ALLOWED_ASSET_ROOTS = ("boards", "pictures")


def safe_asset_path(work: Path, rel: str) -> Path | None:
    """将相对资源路径安全解析到 work/{boards,pictures}/...，防止目录穿越。"""
    clean = (rel or "").lstrip("/").replace("\\", "/")
    if not clean or ".." in clean.split("/"):
        return None
    top = clean.split("/", 1)[0]
    if top not in _ALLOWED_ASSET_ROOTS:
        return None
    root = work.resolve()
    target = (root / clean).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target if target.is_file() else None


def _preferred_fig_img(item: dict[str, Any]) -> str:
    return str(item.get("image_redraw") or item.get("image_clean") or item.get("image") or "")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def build_reader_payload(work: Path, job_id: str) -> dict[str, Any]:
    """把 work/fuse.json + boards.json + quality_report.json 整理为前端联动视图载荷。"""
    fuse = _load_json(work / "fuse.json")
    boards_doc = _load_json(work / "boards.json")
    quality = _load_json(work / "quality_report.json")

    sections_out: list[dict[str, Any]] = []
    for idx, sec in enumerate(fuse.get("sections") or [], 1):
        items: list[dict[str, Any]] = []
        for blk in sec.get("blocks") or sec.get("items") or []:
            if blk.get("reference_only"):
                continue
            kind = str(blk.get("kind") or blk.get("type") or "text")
            t = blk.get("t")
            if t is None and isinstance(blk.get("t_span"), list) and blk["t_span"]:
                t = blk["t_span"][0]
            if t is None:
                t = blk.get("start")
            img_rel = _preferred_fig_img(blk)
            item: dict[str, Any] = {
                "kind": kind,
                "text": str(blk.get("text") or blk.get("latex") or "").strip(),
                "t": round(float(t), 2) if isinstance(t, (int, float)) else None,
            }
            review = blk.get("math_review")
            if isinstance(review, dict):
                item["math_review"] = {k: review.get(k) for k in
                    ("grade", "role", "quote", "issues", "span", "image", "slide", "spoken_at", "visible_at")}
            if img_rel and safe_asset_path(work, str(img_rel)):
                item["image_url"] = f"/api/jobs/{job_id}/asset/{str(img_rel).lstrip('/')}"
            if item["text"] or item.get("image_url"):
                items.append(item)

        for fig in sec.get("figures") or []:
            img_rel = _preferred_fig_img(fig)
            if not img_rel or not safe_asset_path(work, str(img_rel)):
                continue
            ft = fig.get("t")
            items.append({
                "kind": "figure",
                "text": str(fig.get("text") or fig.get("caption") or "").strip(),
                "t": round(float(ft), 2) if isinstance(ft, (int, float)) else None,
                "image_url": f"/api/jobs/{job_id}/asset/{str(img_rel).lstrip('/')}",
            })

        sections_out.append({
            "id": sec.get("id", idx),
            "title": str(sec.get("title") or f"第 {idx} 节"),
            "t_start": sec.get("t_start"),
            "t_end": sec.get("t_end"),
            "time_spans": sec.get("time_spans") or [],
            "items": items,
        })

    boards_out: list[dict[str, Any]] = []
    for b in boards_doc.get("boards") or []:
        rel = str(b.get("image") or "")
        if rel and safe_asset_path(work, rel):
            boards_out.append({
                "stem": b.get("stem") or Path(rel).stem,
                "image": rel,
                "mode": b.get("mode") or "",
                "t_start": b.get("t_start"),
                "t_done": b.get("t_done"),
                "time_spans": b.get("time_spans") or [],
                "image_url": f"/api/jobs/{job_id}/asset/{rel.lstrip('/')}",
            })

    return {
        "job_id": job_id,
        "available": bool(sections_out or boards_out),
        "media_url": f"/api/jobs/{job_id}/media",
        "sections": sections_out,
        "boards": boards_out,
        "quality": quality or None,
    }

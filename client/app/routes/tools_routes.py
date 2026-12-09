# -*- coding: utf-8 -*-
"""核心课程与后置工具路由：
- 课程列表 / 资料库 / 全局搜索（精简保留）
- 一页 A4 考前速查卡（Cheat Sheet PDF）
- 生态导出（Obsidian/Notion Markdown+图片 .zip & Anki .apkg）
- 历年真题反查讲义 + 考点热力图
"""
from __future__ import annotations

import os
import subprocess
import urllib.parse
from pathlib import Path

from app import cheatsheet as csmod
from app import exam_mapper as emmod
from app import exporters as expmod
from app import readonly as readonlymod


def _save_to_downloads(filename: str, data: bytes) -> Path:
    dl_dir = Path.home() / "Downloads"
    if not dl_dir.is_dir():
        dl_dir = Path.home()
    target = dl_dir / filename
    target.write_bytes(data)
    if os.name == "nt":
        try:
            subprocess.Popen(
                ["explorer.exe", f"/select,{target}"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            pass
    return target


def _send_download(handler, filename: str, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None):
    quoted = urllib.parse.quote(filename)
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quoted}")
    handler.send_header("Content-Length", str(len(data)))
    for k, v in (extra_headers or {}).items():
        handler.send_header(k, v)
    handler.end_headers()
    handler.wfile.write(data)


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    # --- 基础课程 / 资料库 / 搜索 ---
    if method == "GET" and path == "/api/courses":
        handler._json(readonlymod.courses(srv.MGR))
        return True

    if method == "GET" and path.startswith("/api/courses/"):
        cid = urllib.parse.unquote(path[len("/api/courses/"):])
        data = readonlymod.courses(srv.MGR)
        course = next((c for c in data.get("courses", []) if c.get("id") == cid), None)
        if not course:
            handler._json({"error": "课程不存在"}, 404)
            return True
        handler._json({"source": data.get("source"), "course": course})
        return True

    if method == "GET" and path == "/api/library":
        handler._json(readonlymod.library(srv.MGR))
        return True

    if method == "GET" and path == "/api/search":
        handler._json(readonlymod.search(q.get("q") or "", srv.MGR))
        return True

    # --- 1. 一页 A4 考前速查卡（Cheat Sheet PDF） ---
    if method == "POST" and path == "/api/tools/cheatsheet":
        body = handler._body()
        course_id = str(body.get("course_id") or "").strip()
        lecture_ids = body.get("lecture_ids")
        if lecture_ids is not None and not isinstance(lecture_ids, list):
            handler._json({"error": "lecture_ids 必须是列表"}, 400)
            return True
        try:
            res = csmod.generate_cheatsheet(
                course_id,
                lecture_ids=[str(x) for x in lecture_ids] if lecture_ids else None,
                columns=int(body.get("columns") or 3),
                landscape=bool(body.get("landscape", True)),
                include_formulas=bool(body.get("include_formulas", True)),
                include_pitfalls=bool(body.get("include_pitfalls", True)),
                compile_pdf=bool(body.get("compile_pdf", True)),
            )
            handler._json(res)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path.startswith("/api/tools/cheatsheet/"):
        parts = [p for p in path[len("/api/tools/cheatsheet/"):].split("/") if p]
        if len(parts) == 2:
            target = csmod.resolve_cheatsheet_file(parts[0], parts[1])
            if target is None:
                handler._json({"error": "速查卡文件不存在"}, 404)
                return True
            handler._file(target)
            return True

    # --- 2. 生态导出：Obsidian/Notion ZIP & Anki .apkg ---
    if method == "GET" and path == "/api/tools/export/markdown":
        try:
            fname, data = expmod.export_markdown_zip(
                course_id=(q.get("course") or "").strip() or None,
                lecture_id=(q.get("lecture") or "").strip() or None,
            )
            if q.get("save") == "1" and local_client:
                saved = _save_to_downloads(fname, data)
                handler._json({"ok": True, "filename": fname, "path": str(saved), "size_bytes": len(data)})
            else:
                _send_download(handler, fname, data, "application/zip")
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path == "/api/tools/export/anki":
        try:
            fname, data, count = expmod.export_anki_apkg(
                course_id=(q.get("course") or "").strip() or None,
                lecture_id=(q.get("lecture") or "").strip() or None,
            )
            if q.get("save") == "1" and local_client:
                saved = _save_to_downloads(fname, data)
                handler._json({
                    "ok": True, "filename": fname, "path": str(saved),
                    "size_bytes": len(data), "card_count": count,
                })
            else:
                _send_download(
                    handler, fname, data, "application/octet-stream",
                    extra_headers={"X-Card-Count": str(count)},
                )
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    # --- 3. 历年真题反查讲义 + 考点热力图 ---
    if method == "POST" and path == "/api/tools/exam-map":
        body = handler._body()
        course_id = str(body.get("course_id") or "").strip()
        exam_text = str(body.get("text") or "").strip()
        if not course_id:
            handler._json({"error": "请先选择课程"}, 400)
            return True
        try:
            res = emmod.map_exam_to_course(course_id, exam_text, top_k=int(body.get("top_k") or 3))
            handler._json(res)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/tools/exam-map/upload":
        course_id = (q.get("course") or "").strip()
        filename = (q.get("filename") or "").strip()
        if not course_id or not filename:
            handler._json({"error": "请选择课程和真题文件"}, 400)
            return True
        try:
            size = int(handler.headers.get("Content-Length") or "0")
        except ValueError:
            handler._json({"error": "文件大小无效"}, 400)
            return True
        if size <= 0 or size > emmod.MAX_EXAM_UPLOAD:
            handler._json({"error": "文件为空或超过 32 MB 限制"}, 400)
            return True
        raw = handler.rfile.read(size)
        try:
            text = emmod.extract_text_from_upload(filename, raw)
            res = emmod.map_exam_to_course(course_id, text)
            handler._json(res)
        except (ValueError, RuntimeError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    return False

# -*- coding: utf-8 -*-
"""云主机 (0) 课程讲义同步与发布路由（/api/cloud/*）。"""
from __future__ import annotations

import re
import urllib.parse
from pathlib import Path

from app import cloud_sync as cloudmod
from app import pku_sync as syncmod


def _serve_pdf_file(handler, pdf_path: Path, download_name: str = "course.pdf") -> None:
    if not pdf_path.is_file():
        handler._json({"error": "PDF 文件不存在"}, 404)
        return
    data = pdf_path.read_bytes()
    quoted = urllib.parse.quote(download_name)
    handler.send_response(200)
    handler.send_header("Content-Type", "application/pdf")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Content-Disposition", f"inline; filename*=UTF-8''{quoted}")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(data)


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if not path.startswith("/api/cloud/"):
        return False

    if method == "GET" and path == "/api/cloud/status":
        s = cloudmod.cloud_settings(cfg)
        handler._json({
            "enabled": s["enabled"],
            "base_url": s["base_url"],
            "has_read_token": bool(s["read_token"]),
            "has_admin_token": bool(s["admin_token"]),
            "auto_publish": s["auto_publish"],
            "include_lectures": s["include_lectures"],
        })
        return True

    if method == "POST" and path == "/api/cloud/test":
        body = handler._body()
        overrides = body if isinstance(body, dict) else {}
        # 掩码值或空值时保留已保存的 token
        cur = cloudmod.cloud_settings(cfg)
        for tk in ("read_token", "admin_token"):
            val = str(overrides.get(tk) or "").strip()
            if not val or "****" in val:
                overrides[tk] = cur[tk]
        handler._json(cloudmod.test_connection(cfg, overrides=overrides))
        return True

    if method == "GET" and path == "/api/cloud/catalog":
        force = str(q.get("force") or "").lower() in ("1", "true", "yes")
        result = cloudmod.fetch_catalog(cfg, force=force)
        if srv.cfgmod.hosted_service():
            result = {key: result[key] for key in ("online", "enabled", "courses", "updated_at") if key in result}
        handler._json(result)
        return True

    if method == "POST" and path == "/api/cloud/bind":
        if not local_client:
            handler._json({"error": "请在本地客户端操作"}, 403)
            return True
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        try:
            bindings = cloudmod.save_binding(
                str(body.get("pku_course_id") or "").strip(),
                str(body.get("remote_course_id") or "").strip(),
            )
            handler._json({"ok": True, "bindings": bindings})
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/cloud/pull":
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        rcid = str(body.get("remote_course_id") or body.get("pku_course_id") or "").strip()
        lkey = str(body.get("lecture_key") or "").strip()
        force = bool(body.get("force", False))
        include_lectures = bool(body.get("include_lectures", True))
        if not rcid:
            handler._json({"error": "缺少课程 ID"}, 400)
            return True
        try:
            if lkey:
                res = cloudmod.pull_lecture_pdf(cfg, rcid, lkey, force=force)
            else:
                res = cloudmod.pull_course_pdf(cfg, rcid, force=force, include_lectures=include_lectures)
            handler._json(res)
        except Exception as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/cloud/publish":
        if not local_client:
            handler._json({"error": "请在本地客户端操作"}, 403)
            return True
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        cid = str(body.get("pku_course_id") or "").strip()
        rec = syncmod.load_course_record(cid) if cid else {}
        clean_name = str(body.get("clean_name") or rec.get("clean_name") or "").strip()
        local_course = str(body.get("local_course") or rec.get("local_course") or clean_name).strip()
        raw_name = str(body.get("raw_name") or rec.get("raw_name") or "").strip()
        term = str(body.get("term") or rec.get("term") or "").strip()
        teacher = str(body.get("teacher") or rec.get("teacher") or syncmod.extract_course_teacher(rec) or "").strip()
        if not local_course:
            handler._json({"error": "缺少课程名称或本地课程目录"}, 400)
            return True
        try:
            res = cloudmod.publish_course(
                cfg,
                pku_course_id=cid,
                clean_name=clean_name or local_course,
                local_course=local_course,
                raw_name=raw_name,
                term=term,
                teacher=teacher,
                include_lectures=body.get("include_lectures"),
            )
            handler._json(res)
        except Exception as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method in ("GET", "HEAD"):
        m_lec = re.match(r"^/api/cloud/pdf/([^/]+)/lectures/([^/]+)$", path)
        if m_lec:
            rcid = urllib.parse.unquote(m_lec.group(1))
            lkey = urllib.parse.unquote(m_lec.group(2))
            try:
                res = cloudmod.pull_lecture_pdf(cfg, rcid, lkey)
                _serve_pdf_file(handler, Path(res["path"]), f"{lkey}.pdf")
            except Exception as exc:
                handler._json({"error": "云端讲义暂时无法读取" if srv.cfgmod.hosted_service() else str(exc)}, 400)
            return True

        m_course = re.match(r"^/api/cloud/pdf/([^/]+)$", path)
        if m_course:
            try:
                booklet = cloudmod.pull_booklet(cfg, urllib.parse.unquote(m_course.group(1)))
            except (OSError, RuntimeError, ValueError):
                handler._json({"error": "云端合订本暂时无法读取"}, 502)
                return True
            if booklet is None:
                handler._json({"error": "云端没有已归档的合订本"}, 404)
            else:
                _serve_pdf_file(handler, booklet, "booklet.pdf")
            return True

    return False

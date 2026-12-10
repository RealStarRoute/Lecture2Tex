# -*- coding: utf-8 -*-
"""北大教学网同步、课程实录视图与视频流下载入队路由（/api/pku/*）。"""
from __future__ import annotations

import urllib.parse

from app import config as cfgmod
from app import pku_downloader as dlmod
from app import pku_sync as syncmod
from app import store as storemod


def _jobs_by_id(srv, username: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if srv._queue_enabled():
        conn = srv._qconn()
        try:
            for row in storemod.list_jobs(conn, username):
                out[row["id"]] = srv._queue_view(row, full=False)
        finally:
            conn.close()
    elif srv.MGR is not None:
        for j in srv.MGR.list():
            out[j["id"]] = j
    return out


def _make_enqueue_fn(srv, cfg: dict, username: str):
    notes_backend = "api" if cfgmod.notes_api_source(cfg) else "local"

    def enqueue_fn(*, media_path: str, title: str, category: str) -> str:
        params = {
            "mode": "notes",
            "title": title,
            "category": category,
            "notes_backend": notes_backend,
            "also_summarize": False,
        }
        if srv._queue_enabled():
            conn = srv._qconn()
            try:
                job, _ = storemod.create_job(conn, username, media_path, params, title=title)
                return job["id"]
            finally:
                conn.close()
        if srv.MGR is None:
            raise RuntimeError("任务管理器未初始化")
        j = srv.MGR.create(media_path, params)
        return j.id

    return enqueue_fn


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if not path.startswith("/api/pku/"):
        return False

    if method == "GET" and path == "/api/pku/index":
        handler._json(syncmod.load_index())
        return True

    if method == "POST" and path == "/api/pku/sync/courses":
        body = handler._body()
        courses = body.get("courses") if isinstance(body, dict) else None
        if not isinstance(courses, list):
            handler._json({"error": "courses 必须是列表"}, 400)
            return True
        handler._json(syncmod.upsert_course_list(courses))
        return True

    if method == "POST" and path.startswith("/api/pku/sync/course/"):
        cid = urllib.parse.unquote(path[len("/api/pku/sync/course/"):]).strip()
        if not cid:
            handler._json({"error": "缺少课程 ID"}, 400)
            return True
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        try:
            rec = syncmod.merge_course_payload(cid, body)
            handler._json({"ok": True, "pku_course_id": cid, "clean_name": rec.get("clean_name")})
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path.startswith("/api/pku/course/"):
        cid = urllib.parse.unquote(path[len("/api/pku/course/"):]).strip()
        if not cid:
            handler._json({"error": "缺少课程 ID"}, 400)
            return True
        view = syncmod.build_course_view(
            cid,
            jobs_by_id=_jobs_by_id(srv, username),
            downloads_by_key=dlmod.get_downloads_snapshot(),
        )
        view["local_client"] = local_client
        handler._json(view)
        return True

    if method == "POST" and path == "/api/pku/generate":
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        cid = str(body.get("pku_course_id") or "").strip()
        vid = str(body.get("video_id") or "").strip()
        stream_url = str(body.get("stream_url") or "").strip()
        if not cid or not vid or not stream_url:
            handler._json({"error": "缺少课程 ID、实录 ID 或视频流地址"}, 400)
            return True
        try:
            state = dlmod.start_stream_download_and_enqueue(
                pku_course_id=cid,
                video_id=vid,
                title=str(body.get("title") or "").strip(),
                date=str(body.get("date") or "").strip(),
                teacher=str(body.get("teacher") or "").strip(),
                play_url=str(body.get("play_url") or "").strip(),
                stream_url=stream_url,
                jwt=str(body.get("jwt") or "").strip(),
                is_hls=bool(body.get("is_hls", False)),
                enqueue_fn=_make_enqueue_fn(srv, cfg, username),
            )
            handler._json({"ok": True, "download": state})
        except Exception as exc:
            handler._json({"error": f"启动下载失败：{exc}"}, 400)
        return True

    return False

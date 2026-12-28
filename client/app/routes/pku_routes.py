# -*- coding: utf-8 -*-
"""北大教学网同步、课程实录视图与视频流下载入队路由（/api/pku/*）。"""
from __future__ import annotations

import time
import urllib.parse

from app import config as cfgmod
from app import cloud_sync, pipeline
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


def _make_enqueue_fn(srv, cfg: dict, username: str, edition: str = ""):
    requested_at = time.time()  # 下载之前，包含视频下载与排队耗时
    notes_backend = "api" if cfgmod.notes_api_source(cfg) else "local"

    def enqueue_fn(*, media_path: str, title: str, category: str, work_dir: str = "") -> str:
        params = {
            "mode": "notes",
            "requested_at": requested_at,
            "backend": notes_backend,
            "summarize": False,
            "language": "auto",
            "style": "course",
            "title": title,
            "category": category,
            "course": category,
            "work_dir": work_dir,
            "extra_request": "",
        }
        if edition:
            params["edition"] = edition
        if srv._queue_enabled():
            conn = srv._qconn()
            try:
                abs_media = cfgmod.project_path(media_path)
                size_bytes = abs_media.stat().st_size if abs_media.is_file() else 0
                up = storemod.register_upload(conn, username, abs_media.name, media_path, size_bytes)
                jid, _ = storemod.create_job(conn, username, media_path, params, upload_id=up, title=title)
                return str(jid)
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

    if method == "GET" and path in ("/api/pku/home/layout", "/api/pku/home/layout/local"):
        handler._json(syncmod.get_home_layout_view(include_cloud=path == "/api/pku/home/layout"))
        return True

    if method == "POST" and path == "/api/pku/home/classify":
        body = handler._body()
        if not isinstance(body, dict) or not isinstance(body.get("courses"), list):
            handler._json({"error": "courses 必须是列表"}, 400)
            return True
        try:
            res = syncmod.classify_home_courses(
                body["courses"],
                cfg=cfg,
                force=bool(body.get("force", False)),
            )
            handler._json(res)
        except Exception as exc:
            handler._json({"error": f"课程自动分类失败：{exc}"}, 400)
        return True

    if method == "POST" and path == "/api/pku/home/category":
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        action = str(body.get("action") or "add").strip().lower()
        name = str(body.get("name") or "").strip()
        try:
            if action == "delete":
                handler._json(syncmod.delete_home_category(name))
            else:
                handler._json(syncmod.add_home_category(name))
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/pku/home/move":
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        try:
            handler._json(syncmod.move_home_course(
                str(body.get("pku_course_id") or "").strip(),
                str(body.get("category") or "").strip(),
            ))
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/pku/home/replays":
        body = handler._body()
        if not isinstance(body, dict) or not isinstance(body.get("replays"), dict):
            handler._json({"error": "replays 必须是对象"}, 400)
            return True
        handler._json(syncmod.update_replay_status(body["replays"]))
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
            if local_client and rec.get("videos") and body.get("videos"):
                cloud_sync.schedule_course_archive(cfg, rec)
                from app import cloud_study
                cloud_study.schedule_downloads(cfg, cid)
            handler._json({"ok": True, "pku_course_id": cid, "clean_name": rec.get("clean_name")})
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path == "/api/pku/infer-course":
        raw_name = str(q.get("name") or q.get("path") or "").strip()
        hit = syncmod.infer_course_from_text(raw_name) if raw_name else None
        handler._json(hit or {"matched": False, "course": "", "pku_course_id": "", "reason": ""})
        return True

    if method == "GET" and path == "/api/pku/download-status":
        task = dlmod.get_downloads_snapshot().get(f"{q.get('cid')}:{q.get('vid')}", {})
        handler._json({k: task.get(k) for k in ("status", "progress", "phase")})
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

    if method == "POST" and path == "/api/pku/prepare-study":
        from app import cloud_study
        body = handler._body()
        try:
            if not isinstance(body, dict) or not all(isinstance(body.get(k), str) and body[k].strip()
                                                    for k in ("pku_course_id", "video_id")):
                raise ValueError("缺少课程或视频 ID")
            handler._json(cloud_study.prepare(cfg, body["pku_course_id"], body["video_id"]))
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/pku/generate":
        body = handler._body()
        if not isinstance(body, dict):
            handler._json({"error": "请求体无效"}, 400)
            return True
        cid = str(body.get("pku_course_id") or "").strip()
        vid = str(body.get("video_id") or "").strip()
        stream_url = str(body.get("stream_url") or "").strip()
        from app.editions import LECTURE_EDITIONS, normalize_edition
        edition = normalize_edition(str(body.get("edition") or ""))
        if edition and (not local_client or edition not in LECTURE_EDITIONS):
            handler._json({"error": "请从本地客户端选择讲义配色"}, 400)
            return True
        reuse = body.get("reuse_video") is True
        if not cid or not vid or (not stream_url and not reuse):
            handler._json({"error": "缺少课程 ID、实录 ID 或视频流地址"}, 400)
            return True
        if vid.startswith(("row_", "slot_", "confirm_")):
            videos = syncmod.load_course_record(cid).get("videos") or []
            vid = syncmod.canonical_video_id(videos, vid)
            if not any(v.get("video_id") == vid for v in videos):
                handler._json({"error": "实录列表已变化，请刷新后重新确认"}, 409)
                return True
        download_only = body.get("download_only") is True
        if download_only:
            rec = syncmod.load_course_record(cid)
            recording = next((v for v in rec.get("videos", []) if v.get("video_id") == vid), None)
            if not recording or not stream_url or reuse:
                handler._json({"error": "请重新打开对应课堂实录"}, 400)
                return True
            body.update({k: recording.get(k) for k in ("title", "date", "teacher", "play_url")})
        elif syncmod.has_cloud_lecture(cfg, cid, vid, body):
            handler._json({"error": "本讲已有云端讲义，请在课堂实录中打开云端讲义，无需本地生成。"}, 409)
            return True
        # 硬件选择由生成任务的 ondemand.ensure 统一处理，无 CUDA 时使用 Filetrans。
        ok_pipe, why_pipe = (True, "") if download_only else pipeline.available()
        if not ok_pipe:
            handler._json({"error": why_pipe}, 400)
            return True
        try:
            # 若此前已入队的任务已终止（失败/取消），允许重新发起生成
            jobs_map = _jobs_by_id(srv, username)
            active_jids = {
                jid for jid, j in jobs_map.items()
                if j.get("status") in ("queued", "running")
            }
            dlmod.clear_stale_enqueued(f"{cid}:{vid}", active_job_ids=active_jids)
            if reuse:
                state = dlmod.enqueue_bound_video(cid, vid, _make_enqueue_fn(srv, cfg, username, edition))
                handler._json({"ok": True, "download": state})
                return True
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
                aes_keys=body.get("aes_keys") if isinstance(body.get("aes_keys"), dict) else None,
                playlist_text=str(body.get("playlist_text") or ""),
                playlist_base_url=str(body.get("playlist_base_url") or ""),
                key_prefetch_error=str(body.get("key_prefetch_error") or ""),
                player_identity=body.get("player_identity") or {},
                enqueue_fn=None if download_only else _make_enqueue_fn(srv, cfg, username, edition),
            )
            handler._json({"ok": True, "download": state})
        except Exception as exc:
            handler._json({"error": f"启动下载失败：{exc}"}, 400)
        return True

    return False

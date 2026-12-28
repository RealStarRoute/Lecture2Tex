# -*- coding: utf-8 -*-
"""讲义任务管理路由（队列 + 内存兼容）与 SSE 实时事件流（/api/jobs/{id}/stream）。"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path

from app import pipeline
from app import store as storemod
from app.utils import is_media_file

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled", "interrupted", "done", "error"})
MAX_SSE_CONNS = max(1, int(os.environ.get("LECTURE_SSE_MAX_CONNS", "16")))
_SSE_LOCK = threading.Lock()
_SSE_ACTIVE = 0


def _try_acquire_sse() -> bool:
    global _SSE_ACTIVE
    with _SSE_LOCK:
        if _SSE_ACTIVE >= MAX_SSE_CONNS:
            return False
        _SSE_ACTIVE += 1
        return True


def _release_sse() -> None:
    global _SSE_ACTIVE
    with _SSE_LOCK:
        _SSE_ACTIVE = max(0, _SSE_ACTIVE - 1)


def _reject_sse_busy(handler) -> None:
    body = json.dumps({"error": "SSE 实时连接数已达上限，请回退轮询"}, ensure_ascii=False).encode("utf-8")
    handler.send_response(503)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Retry-After", "2")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _write_sse(handler, event: str, data: dict, event_id: int | None = None) -> bool:
    """写一条标准 SSE 消息；对端断开返回 False。"""
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {event}")
    lines.append("data: " + json.dumps(data, ensure_ascii=False))
    payload = ("\n".join(lines) + "\n\n").encode("utf-8")
    try:
        handler.wfile.write(payload)
        handler.wfile.flush()
        return True
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        return False


def _write_sse_comment(handler, text: str = "keepalive") -> bool:
    try:
        handler.wfile.write(f": {text}\n\n".encode("utf-8"))
        handler.wfile.flush()
        return True
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        return False


def _start_sse(handler) -> None:
    handler.close_connection = True
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Accel-Buffering", "no")
    handler.send_header("Connection", "close")
    handler.end_headers()


def _parse_after(handler, q: dict) -> int:
    raw = q.get("after") or handler.headers.get("Last-Event-ID") or "0"
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _parse_timeout(q: dict) -> float:
    raw = q.get("timeout") or "25"
    try:
        val = float(raw)
    except ValueError:
        val = 25.0
    return max(0.2, min(val, 60.0))


def _mark_review_reused(view: dict, events) -> None:
    """只有当前稿通过且本次流水线明确复用时，才让旧报告成为本次结论。"""
    review = view.get("review") or {}
    if (review.get("state") != "pass" or review.get("review_status") != "ok"
            or review.get("stale") or review.get("blocking") or review.get("errors")
            or review.get("scope") == "changed_regions"
            or view.get("status") == "queued"):
        return
    # 同一 attempt 可能自动重试多次，只看最后一次明确的校验结论。
    for event in events:
        if event.get("type", "log") != "log":
            continue
        match = pipeline._REVIEW_STATE_RE.match(str(event.get("msg") or "").lstrip())
        if match:
            if match.group(1) == "reused":
                review.update(state="reused", label=pipeline.REVIEW_STATE_LABEL["reused"])
            break


def add_queue_details(conn, view: dict) -> None:
    jid, attempt = view["id"], view["attempt"]
    view["stages"] = storemod.stages_of(conn, jid, attempt)
    _mark_review_reused(view, storemod.review_status_events(conn, jid, attempt))


def _memory_job_detail(job) -> dict:
    d = job.to_dict()
    if job.params.get("mode") == "notes":
        try:
            d["review"] = pipeline.read_review(
                job.lecture_work_dir() if hasattr(job, "lecture_work_dir")
                else job.out_dir / "work"
            )
        except Exception:
            d["review"] = {
                "state": "unreadable", "label": "校验报告不可读",
                "has_json": False, "has_markdown": False,
                "blocking": False, "errors": 0, "attempts": 0,
            }
        started = d.get("started")
        if started and d["review"].get("state") == "pass":
            history, _ = job.events_after(0)
            _mark_review_reused(d, (e for e in reversed(history) if e.get("t", 0) >= started))
    return d


def _stream_queue_job(srv, handler, username: str, jid: str, q: dict) -> None:
    """通过 SSE 推送持久化队列任务的状态与增量事件。"""
    if not _try_acquire_sse():
        _reject_sse_busy(handler)
        return
    try:
        _stream_queue_job_inner(srv, handler, username, jid, q)
    finally:
        _release_sse()


def _stream_queue_job_inner(srv, handler, username: str, jid: str, q: dict) -> None:
    after = _parse_after(handler, q)
    max_wait = _parse_timeout(q)
    _start_sse(handler)

    deadline = time.monotonic() + max_wait
    last_sig = None
    last_beat = time.monotonic()

    while True:
        conn = srv._qconn()
        try:
            row = storemod.get_job(conn, username, jid)
            if row is None:
                _write_sse(handler, "error", {"error": "任务不存在"})
                return
            evs, nxt = storemod.events_after(conn, username, jid, after)
            snap = srv._queue_view(row, full=True)
            add_queue_details(conn, snap)
        finally:
            conn.close()

        snap["events"] = evs
        snap["next"] = nxt
        sig = (snap.get("status"), snap.get("progress"), snap.get("stage"), nxt)

        if sig != last_sig or evs:
            if not _write_sse(handler, "state", snap, event_id=nxt):
                return
            last_sig = sig
            after = nxt
            last_beat = time.monotonic()

        if snap.get("status") in TERMINAL_STATUSES:
            _write_sse(handler, "done", {"status": snap.get("status"), "next": nxt}, event_id=nxt)
            return

        now = time.monotonic()
        if now >= deadline:
            _write_sse(handler, "timeout", {"next": after}, event_id=after)
            return
        if now - last_beat >= 10.0:
            if not _write_sse_comment(handler):
                return
            last_beat = now
        time.sleep(0.35)


def _stream_memory_job(srv, handler, job, q: dict) -> None:
    """通过 SSE 推送旧版内存 JobManager 任务的状态与增量事件。"""
    if not _try_acquire_sse():
        _reject_sse_busy(handler)
        return
    try:
        _stream_memory_job_inner(srv, handler, job, q)
    finally:
        _release_sse()


def _stream_memory_job_inner(srv, handler, job, q: dict) -> None:
    after = _parse_after(handler, q)
    max_wait = _parse_timeout(q)
    _start_sse(handler)

    deadline = time.monotonic() + max_wait
    last_sig = None
    last_beat = time.monotonic()

    while True:
        evs, nxt = job.events_after(after)
        snap = _memory_job_detail(job)
        snap["events"] = evs
        snap["next"] = nxt
        sig = (snap.get("status"), snap.get("progress"), snap.get("stage"), nxt)

        if sig != last_sig or evs:
            if not _write_sse(handler, "state", snap, event_id=nxt):
                return
            last_sig = sig
            after = nxt
            last_beat = time.monotonic()

        if snap.get("status") in TERMINAL_STATUSES:
            _write_sse(handler, "done", {"status": snap.get("status"), "next": nxt}, event_id=nxt)
            return

        now = time.monotonic()
        if now >= deadline:
            _write_sse(handler, "timeout", {"next": after}, event_id=after)
            return
        if now - last_beat >= 10.0:
            if not _write_sse_comment(handler):
                return
            last_beat = now
        time.sleep(0.35)


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if path == "/api/jobs":
        if method == "GET":
            jobs = srv.MGR.list()
            if srv._queue_enabled():
                conn = srv._qconn()
                try:
                    rows = storemod.list_jobs(conn, username)
                finally:
                    conn.close()
                jobs += [srv._queue_view(r, full=False) for r in rows]
                jobs.sort(key=lambda j: j.get("created") or 0, reverse=True)
            handler._json({"jobs": jobs})
            return True

        if method == "POST":
            body = handler._body()
            media = (body.get("path") or "").strip()
            if not media:
                handler._json({"error": "缺少视频路径"}, 400)
                return True
            media = str(srv.cfgmod.project_path(media))
            if not Path(media).is_file():
                handler._json({"error": f"文件不存在: {media}"}, 400)
                return True
            if not is_media_file(media):
                handler._json({"error": "不是支持的音视频格式"}, 400)
                return True
            mode = body.get("mode") or "summary"
            if mode not in ("summary", "notes"):
                handler._json({"error": f"未知任务类型: {mode}"}, 400)
                return True
            audio_only = mode == "summary" or body.get("input_source") == "audio"
            backend = body.get("backend") or srv.cfgmod.default_backend(cfg)
            ok, why = pipeline.available(backend)
            if not ok:
                handler._json({"error": why}, 400)
                return True
            if backend not in ("local", "api"):
                handler._json({"error": f"未知后端: {backend}"}, 400)
                return True

            from app import pku_sync as syncmod
            from app import vault as vaultmod
            req_course = (body.get("course") or "").strip()
            work_dir = ""
            detected = vaultmod.detect_vault_lecture_dir(Path(media))
            folder = detected[0] if detected and detected[2] is not None else None
            if detected and vaultmod.is_date_lecture_name(detected[0].name):
                folder = detected[0]
            if detected:
                req_course = detected[1]
            elif not req_course or req_course == "__auto__":
                inferred = syncmod.infer_course_from_text(media)
                if inferred and inferred.get("course"):
                    req_course = inferred["course"]
            match = None
            if mode == "notes":
                try:
                    choices = syncmod.import_matches(req_course, Path(media).name, folder)
                except (ValueError, OSError):
                    handler._json({"error": "无法读取讲次绑定信息，请检查本地讲次目录"}, 400)
                    return True
                selected = body.get("pku_selection")
                if selected is not None:
                    match = next((v for v in choices if selected == [v["pku_course_id"], v["video_id"]]), None)
                    if not match:
                        handler._json({"error": "实录列表已变化，请重新选择"}, 409)
                        return True
                elif len(choices) > 1 or (choices and choices[0].get("needs_confirmation")):
                    handler._json({"error": "请确认文件对应的教学网实录",
                                   "pku_choices": choices}, 409)
                    return True
                elif choices:
                    match = choices[0]
                if match and syncmod.has_cloud_lecture(cfg, match["pku_course_id"], match["video_id"], match):
                    handler._json({"error": "本讲已有云端讲义，请打开云端讲义"}, 409)
                    return True
            if detected is not None:
                work_dir = str(detected[0])
            else:
                if req_course and req_course != "__auto__":
                    try:
                        ldir, cname, tag = vaultmod.allocate_lecture_dir(
                            req_course, source_name=Path(media).name
                        )
                        ext = Path(media).suffix.lower() or ".mp4"
                        dest_media = ldir / f"{tag}{ext}"
                        shutil.copy2(media, dest_media)
                        syncmod.remember_source(ldir, Path(media).name)
                        media = str(dest_media)
                        work_dir = str(ldir)
                        folder = ldir
                        req_course = cname
                    except (OSError, ValueError) as e:
                        handler._json({"error": f"分配课程目录失败: {e}"}, 400)
                        return True

            if match and folder:
                syncmod.persist_import(folder, match)
            dir_tag = Path(work_dir).name if work_dir else ""
            if body.get("title"):
                title = body.get("title")
            elif work_dir and req_course and vaultmod.is_date_lecture_name(dir_tag):
                title = f"{req_course} · {dir_tag}"
            elif work_dir and req_course and dir_tag.isdigit():
                title = f"{req_course} · 第 {dir_tag} 讲"
            else:
                title = Path(media).stem
            params = {
                "mode": mode,
                "offpeak_batch": body.get("offpeak_batch") is True,
                "backend": backend,
                "summarize": bool(body.get("summarize")),
                "language": body.get("language") or "auto",
                "style": body.get("style") or "course",
                "title": title,
                "category": (body.get("category") or req_course).strip(),
                "course": req_course,
                "work_dir": srv.cfgmod.project_reference(work_dir),
                "extra_request": (body.get("extra_request") or "").strip(),
            }
            if audio_only:
                params = storemod.audio_notes_params(params)
            elif mode == "notes" and local_client and body.get("edition") and not srv._queue_enabled():
                from app.editions import LECTURE_EDITIONS, normalize_edition
                edition = normalize_edition(str(body["edition"]))
                if edition in LECTURE_EDITIONS:
                    params["edition"] = edition

            if srv._queue_enabled():
                conn = srv._qconn()
                try:
                    media_ref = srv.cfgmod.project_reference(media)
                    up = storemod.register_upload(
                        conn, username, Path(media).name, media_ref,
                        Path(media).stat().st_size,
                    )
                    jid, how = storemod.create_job(
                        conn, username, media_ref, params, upload_id=up,
                        idem_key=handler.headers.get("Idempotency-Key"),
                        title=params["title"],
                    )
                    row = storemod.get_job(conn, username, jid)
                finally:
                    conn.close()
                if how == "exists":
                    handler._json({"job": srv._queue_view(row), "idempotent": True})
                    return True
                handler._json({"job": srv._queue_view(row)}, 202)
                return True

            job = srv.MGR.create(media, params)
            handler._json({"job": job.to_dict()})
            return True

    m = srv._match_job(path)
    if not m:
        return False

    jid, action = m
    if srv._queue_enabled():
        conn = srv._qconn()
        try:
            qrow = storemod.get_job(conn, username, jid)
        finally:
            conn.close()
        if qrow is not None:
            if action == "stream" and method == "GET":
                _stream_queue_job(srv, handler, username, jid, q)
                return True
            if srv._queue_route(handler, qrow, action, method, q):
                return True
            return False
        if srv.MGR is None:
            handler._json({"error": "任务不存在"}, 404)
            return True

    job = srv.MGR.get(jid) if srv.MGR is not None else None
    if not job:
        handler._json({"error": "任务不存在"}, 404)
        return True

    if action == "stream" and method == "GET":
        _stream_memory_job(srv, handler, job, q)
        return True

    if action == "" and method == "GET":
        after = int(q.get("after", "0") or 0)
        evs, nxt = job.events_after(after)
        d = _memory_job_detail(job)
        d["events"] = evs
        d["next"] = nxt
        handler._json(d)
        return True

    if action == "resume" and method == "POST":
        body = handler._body()
        patch = {k: body[k] for k in ("language", "style", "extra_request") if k in body}
        ok = srv.MGR.resume(jid, patch or None)
        handler._json({"ok": ok})
        return True

    if method == "POST" and action in ("cancel", "resume", "delete"):
        ok = getattr(srv.MGR, action)(jid)
        handler._json({"ok": ok})
        return True

    if action == "meta" and method == "POST":
        body = handler._body()
        j2 = srv.MGR.set_meta(jid, body.get("title"), body.get("category"))
        if not j2:
            handler._json({"error": "任务不存在"}, 404)
            return True
        handler._json({"job": j2.to_dict(brief=True)})
        return True

    if action == "result" and method == "GET":
        name = q.get("name", "summary.md")
        if name not in srv.SAFE_RESULT_FILES:
            handler._json({"error": "非法文件名"}, 400)
            return True
        f = job.result_path(name)
        if f is None or not f.is_file():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        handler._json({"name": name, "content": f.read_text(encoding="utf-8", errors="replace")})
        return True

    if action == "result-html" and method == "GET":
        name = q.get("name", "summary.md")
        if name not in srv.SAFE_RESULT_FILES:
            handler._json({"error": "非法文件名"}, 400)
            return True
        f = job.result_path(name) or (job.out_dir / name)
        if not f.exists():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        if name in srv.REVIEW_TEXT_ONLY:
            handler._json({"name": name, "content": f.read_text(encoding="utf-8", errors="replace")})
            return True
        from app.mdrender import render_md_to_html
        html = render_md_to_html(f.read_text(encoding="utf-8", errors="replace"))
        handler._json({"name": name, "html": html})
        return True

    if action == "file" and method == "GET":
        name = q.get("name", "")
        f = job.result_path(name)
        if f is None:
            handler._json({"error": "非法文件名"}, 400)
            return True
        if not f.exists():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        if name == "notes.pdf":
            from app import vault as vaultmod
            dl_name = vaultmod.pdf_download_name(
                job.params.get("course") or job.params.get("category"),
                job.lecture_work_dir(), f, job.title,
            )
        else:
            dl_name = f"{job.title}_{name}"
        handler._file(f, download_name=dl_name)
        return True

    return False

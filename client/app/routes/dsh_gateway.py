"""托管网关 DSH 远端计算节点代理：鉴权、归属校验、每日配额与转发。"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request

from app import config
from gateway_access import NoRedirect

_JOB_ID_RE = re.compile(r"^[0-9a-f]{24,32}$")
_MAX_UPLOAD_BYTES = 95 * 1024 * 1024


def _worker_cfg() -> tuple[str, str, int]:
    url = os.environ.get("L2T_DSH_WORKER_URL", "").strip().rstrip("/")
    token = os.environ.get("L2T_DSH_WORKER_TOKEN", "").strip()
    try:
        limit = int(os.environ.get("L2T_DSH_DAILY_JOBS", "200").strip())
    except ValueError:
        limit = 200
    return url, token, limit


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def _reserve_daily_job(limit: int) -> bool:
    if limit <= 0:
        return False
    day = int(time.time() // 86400)
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "dsh_budget.sqlite3", timeout=15)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (day INTEGER PRIMARY KEY, count INTEGER)")
            changed = db.execute(
                "INSERT INTO usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE "
                "SET count=count+1 WHERE count < ?",
                (day, limit),
            )
            return changed.rowcount == 1
    finally:
        db.close()


def _jobs_db():
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "dsh_jobs.sqlite3", timeout=15)
    db.execute(
        "CREATE TABLE IF NOT EXISTS dsh_jobs ("
        "job_id TEXT PRIMARY KEY, owner_sid TEXT NOT NULL, created_at INTEGER NOT NULL)"
    )
    return db


def _record_owner(job_id: str, owner_sid: str) -> None:
    now = int(time.time())
    db = _jobs_db()
    try:
        with db:
            db.execute("INSERT OR REPLACE INTO dsh_jobs VALUES (?, ?, ?)", (job_id, owner_sid, now))
            db.execute("DELETE FROM dsh_jobs WHERE created_at < ?", (now - 86400 * 3,))
    finally:
        db.close()


def _check_owner(job_id: str, owner_sid: str) -> bool:
    db = _jobs_db()
    try:
        row = db.execute("SELECT owner_sid FROM dsh_jobs WHERE job_id=?", (job_id,)).fetchone()
        return bool(row and row[0] == owner_sid)
    finally:
        db.close()


def _forward_error(handler, exc: urllib.error.HTTPError) -> None:
    raw = exc.read()
    try:
        doc = json.loads(raw.decode("utf-8", errors="replace"))
        if isinstance(doc, dict):
            return handler._json(doc, exc.code)
    except Exception:
        pass
    handler._json({"error": f"DSH 远端节点返回 HTTP {exc.code}"}, exc.code)


def _send_raw(handler, data: bytes, content_type: str, status: int = 200) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def submit(handler) -> None:
    handler.close_connection = True
    worker_url, token, limit = _worker_cfg()
    if not worker_url or not token:
        return handler._json({"error": "云端 DSH 服务尚未启用"}, 503)

    cl_raw = (handler.headers.get("Content-Length") or "").strip()
    if not cl_raw.isascii() or not cl_raw.isdigit():
        return handler._json({"error": "缺少 Content-Length"}, 411)
    size = int(cl_raw)
    if size <= 0 or size > _MAX_UPLOAD_BYTES:
        return handler._json({"error": f"上传包体积超出限制（最大 {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB）"}, 413)

    if not _reserve_daily_job(limit):
        return handler._json({"error": "今日团队 DSH 配额已用尽"}, 429)

    body = handler.rfile.read(size)
    parsed = urllib.parse.urlsplit(handler.path)
    qs = urllib.parse.parse_qs(parsed.query)
    fwd_params = {}
    for k in ("title", "mark_mode", "timeout", "max_resumes", "dry_run"):
        if k in qs and qs[k]:
            fwd_params[k] = qs[k][0]
    target = f"{worker_url}/jobs"
    if fwd_params:
        target += "?" + urllib.parse.urlencode(fwd_params)

    req = urllib.request.Request(
        target,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/zip",
            "Content-Length": str(len(body)),
            "X-DSH-Worker-Token": token,
        },
    )
    try:
        with _opener().open(req, timeout=90) as resp:
            raw = resp.read()
            code = resp.status
    except urllib.error.HTTPError as exc:
        return _forward_error(handler, exc)
    except Exception as exc:
        return handler._json({"error": f"连接 DSH 计算节点失败：{exc}"}, 502)

    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception:
        return handler._json({"error": "DSH 节点响应格式异常"}, 502)

    jid = doc.get("job_id", "")
    owner_sid = getattr(handler, "gateway_subject", "")
    if _JOB_ID_RE.fullmatch(str(jid)) and owner_sid:
        _record_owner(str(jid), owner_sid)
    handler._json(doc, code)


def status(handler, job_id: str) -> None:
    handler.close_connection = True
    worker_url, token, _ = _worker_cfg()
    if not worker_url or not token:
        return handler._json({"error": "云端 DSH 服务尚未启用"}, 503)
    owner_sid = getattr(handler, "gateway_subject", "")
    if not _JOB_ID_RE.fullmatch(job_id) or not _check_owner(job_id, owner_sid):
        return handler._json({"error": "任务不存在或无权访问"}, 404)

    req = urllib.request.Request(
        f"{worker_url}/jobs/{job_id}",
        method="GET",
        headers={"X-DSH-Worker-Token": token},
    )
    try:
        with _opener().open(req, timeout=30) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            return handler._json(doc, resp.status)
    except urllib.error.HTTPError as exc:
        return _forward_error(handler, exc)
    except Exception as exc:
        return handler._json({"error": f"查询 DSH 节点失败：{exc}"}, 502)


def result(handler, job_id: str) -> None:
    handler.close_connection = True
    worker_url, token, _ = _worker_cfg()
    if not worker_url or not token:
        return handler._json({"error": "云端 DSH 服务尚未启用"}, 503)
    owner_sid = getattr(handler, "gateway_subject", "")
    if not _JOB_ID_RE.fullmatch(job_id) or not _check_owner(job_id, owner_sid):
        return handler._json({"error": "任务不存在或无权访问"}, 404)

    req = urllib.request.Request(
        f"{worker_url}/jobs/{job_id}/result",
        method="GET",
        headers={"X-DSH-Worker-Token": token},
    )
    try:
        with _opener().open(req, timeout=90) as resp:
            data = resp.read()
            return _send_raw(handler, data, "application/zip", resp.status)
    except urllib.error.HTTPError as exc:
        return _forward_error(handler, exc)
    except Exception as exc:
        return handler._json({"error": f"下载 DSH 结果失败：{exc}"}, 502)


def delete(handler, job_id: str) -> None:
    handler.close_connection = True
    worker_url, token, _ = _worker_cfg()
    if not worker_url or not token:
        return handler._json({"error": "云端 DSH 服务尚未启用"}, 503)
    owner_sid = getattr(handler, "gateway_subject", "")
    if not _JOB_ID_RE.fullmatch(job_id) or not _check_owner(job_id, owner_sid):
        return handler._json({"error": "任务不存在或无权访问"}, 404)

    req = urllib.request.Request(
        f"{worker_url}/jobs/{job_id}",
        method="DELETE",
        headers={"X-DSH-Worker-Token": token},
    )
    try:
        with _opener().open(req, timeout=30) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
            return handler._json(doc, resp.status)
    except urllib.error.HTTPError as exc:
        return _forward_error(handler, exc)
    except Exception as exc:
        return handler._json({"error": f"清理 DSH 任务失败：{exc}"}, 502)

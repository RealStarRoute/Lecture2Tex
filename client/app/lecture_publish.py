"""Persistent outbox for single-lecture PDF publication by course publishers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import cloud_sync, store


class _RejectRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_RejectRedirects())
_LEASE_SECONDS = 180


def _require_https(endpoint: str) -> None:
    url = urllib.parse.urlsplit(endpoint)
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("同学的自动发布需要有效的 HTTPS 云端地址")


def test_connection(endpoint: str, token: str) -> dict:
    _require_https(endpoint)
    req = urllib.request.Request(endpoint + "/api/v1/health",
                                 headers={"Authorization": f"Bearer {token}"})
    with _OPENER.open(req, timeout=15) as response:
        status = json.loads(response.read(64 * 1024))
    if status.get("role") != "publisher":
        return {"ok": False, "error": "令牌没有单讲发布权限或已撤销"}
    return status


def enqueue(conn, *, job_id: str, attempt: int, settings: dict, pdf: Path, metadata: dict) -> bool:
    endpoint = settings["base_url"]
    _require_https(endpoint)
    snapshot_dir = Path(conn.execute("PRAGMA database_list").fetchone()["file"]).parent / "lecture-publications"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(dir=snapshot_dir, suffix=".pdf", delete=False) as out:
            snapshot = Path(out.name)
            with pdf.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(chunk)
                    out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        with conn:
            inserted = conn.execute(
                """INSERT INTO lecture_publications
                   (job_id, attempt, endpoint, course_id, video_id, sha256, pdf_path, metadata, next_try)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(endpoint, course_id, video_id, sha256) DO NOTHING""",
                (job_id, attempt, endpoint, metadata["course_id"], metadata["video_id"],
                 h.hexdigest(), str(snapshot), json.dumps(metadata, ensure_ascii=False), time.time()),
            ).rowcount == 1
    except Exception:
        if "snapshot" in locals():
            snapshot.unlink(missing_ok=True)
        raise
    if not inserted:
        snapshot.unlink(missing_ok=True)
    return inserted


def _send(settings: dict, record) -> None:
    m = json.loads(record["metadata"])
    _require_https(record["endpoint"])
    course = urllib.parse.quote(record["course_id"], safe="")
    url = f"{record['endpoint']}/api/v1/courses/{course}/lectures/video"
    headers = {
        "Authorization": f"Bearer {settings['publisher_token']}",
        "Content-Type": "application/pdf",
        "X-Content-SHA256": record["sha256"],
    }
    for name, key in (("X-Lecture-Title", "title"), ("X-Lecture-Date", "date"),
                      ("X-Video-Id", "video_id"), ("X-Course-Name", "clean_name"),
                      ("X-Course-Term", "term"), ("X-Course-Teacher", "teacher")):
        headers[name] = urllib.parse.quote(m[key])
    with Path(record["pdf_path"]).open("rb") as pdf:
        headers["Content-Length"] = str(os.fstat(pdf.fileno()).st_size)
        request = urllib.request.Request(url, data=pdf, headers=headers, method="PUT")
        with _OPENER.open(request, timeout=min(60, settings["timeout"])) as response:
            result = json.loads(response.read(64 * 1024))
    if not result.get("ok") or (result.get("lecture") or {}).get("sha256") != record["sha256"]:
        raise ValueError("云端未确认该讲义的校验值")


def dispatch_one(conn, settings: dict, *, send=_send) -> bool:
    """Lease one due item and keep its snapshot until the hub confirms receipt."""
    if not (settings["enabled"] and settings["auto_publish"] and settings["publisher_token"]):
        return False
    now = time.time()
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        item = conn.execute(
            """SELECT p.* FROM lecture_publications p
               WHERE p.state='pending' AND p.endpoint=? AND p.next_try<=?
                 AND NOT EXISTS (
                     SELECT 1 FROM lecture_publications q
                     WHERE q.id<p.id AND q.state='pending' AND q.endpoint=p.endpoint
                       AND q.course_id=p.course_id AND q.video_id=p.video_id
                 )
               ORDER BY p.id LIMIT 1""", (settings["base_url"], now),
        ).fetchone()
        if item is None:
            return False
        tries = item["tries"] + 1
        conn.execute("UPDATE lecture_publications SET tries=?, next_try=? WHERE id=?",
                     (tries, now + _LEASE_SECONDS, item["id"]))

    state, error = "sent", ""
    try:
        send(settings, item)
    except urllib.error.HTTPError as exc:
        state = "pending" if exc.code in (401, 403, 408, 429) or exc.code >= 500 else "blocked"
        error = f"云端返回 HTTP {exc.code}"
    except FileNotFoundError:
        state, error = "blocked", "发布队列里的 PDF 副本已不存在"
    except (OSError, ValueError) as exc:
        state, error = "pending", type(exc).__name__
    delay = min(900, 5 * 2 ** min(tries, 8))
    with conn:
        updated = conn.execute(
            "UPDATE lecture_publications SET state=?, next_try=? WHERE id=? AND tries=?",
            (state, time.time() + delay, item["id"], tries),
        ).rowcount
    if not updated:
        return True
    if state == "sent":
        Path(item["pdf_path"]).unlink(missing_ok=True)
        with cloud_sync._CATALOG_MEM_LOCK:
            cloud_sync._CATALOG_MEM["ts"] = 0.0
        msg = "已自动发布本讲 PDF 到云端"
    else:
        msg = f"讲义发布失败（{error}）"
        if state == "pending":
            msg += f"，约 {delay} 秒后重试"
    if state != "pending" or tries == 1:
        store.append_event(conn, item["job_id"], item["attempt"], "log",
                           {"type": "log" if state == "sent" else "warn", "msg": msg})
    return True

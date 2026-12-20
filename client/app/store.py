# -*- coding: utf-8 -*-
"""任务队列的 SQLite 存储层：uploads / jobs / job_stages / job_events 四表。

设计要点（与 AGENTS.md §安全 与服务化方案一致）：

- 数据库文件默认放 WSL 的 **Linux 文件系统**（`~/lecture2tex-webui/queue.sqlite3`）。
  仓库在 /mnt/d（Windows 盘 drvfs）上，SQLite 的 WAL 锁在 drvfs 不可靠——
  可用环境变量 `WEBUI_QUEUE_DB` 覆盖路径。
- Server 与 Worker 是两个进程，靠这张表通信：Server 只写（提交/取消/重试）和读
  （列表/详情/事件）；Worker 领任务（短事务 + 租约）、写进度与事件。
- 事件用自增主键做游标：前端 `after=<event_id>` 增量拉取，旧日志裁剪不影响语义
  （替代旧 Job.events 内存列表 + 列表下标游标）。
- 幂等：同一 owner + Idempotency-Key 命中已存在任务时返回原任务（请求体不同则冲突）。
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path

from .config import AUDIO_NOTES_DIR

#: 领任务后多久必须续租一次（秒）；超过 lease 秒视为 Worker 已死
LEASE_SECONDS = 30.0
LEASE_HEARTBEAT = 5.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
  id          TEXT PRIMARY KEY,
  owner_id    TEXT NOT NULL,
  name        TEXT NOT NULL,
  path        TEXT NOT NULL,
  size_bytes  INTEGER,
  sha256      TEXT,
  status      TEXT NOT NULL DEFAULT 'ready',
  created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
  id              TEXT PRIMARY KEY,
  owner_id        TEXT NOT NULL,
  upload_id       TEXT,
  media_path      TEXT NOT NULL,
  title           TEXT NOT NULL DEFAULT '',
  status          TEXT NOT NULL DEFAULT 'queued',
  stage           TEXT NOT NULL DEFAULT 'queued',
  progress        REAL NOT NULL DEFAULT 0,
  eta             REAL NOT NULL DEFAULT 0,
  pipeline_step   TEXT NOT NULL DEFAULT '',
  params_json     TEXT NOT NULL DEFAULT '{}',
  attempt         INTEGER NOT NULL DEFAULT 1,
  worker_id       TEXT,
  lease_until     REAL,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  idem_key        TEXT,
  error_code      TEXT NOT NULL DEFAULT '',
  error           TEXT NOT NULL DEFAULT '',
  created_at      REAL NOT NULL,
  started_at      REAL,
  finished_at     REAL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_idem
  ON jobs(owner_id, idem_key) WHERE idem_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_jobs_owner ON jobs(owner_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE TABLE IF NOT EXISTS job_stages (
  job_id    TEXT NOT NULL,
  attempt   INTEGER NOT NULL,
  stage_key TEXT NOT NULL,
  status    TEXT NOT NULL DEFAULT 'running',
  started_at REAL,
  finished_at REAL,
  duration_ms INTEGER,
  input_fingerprint TEXT NOT NULL DEFAULT '',
  manifest_path TEXT NOT NULL DEFAULT '',
  PRIMARY KEY (job_id, attempt, stage_key)
);
CREATE TABLE IF NOT EXISTS job_events (
  id           INTEGER PRIMARY KEY AUTOINCREMENT,
  job_id       TEXT NOT NULL,
  attempt      INTEGER NOT NULL,
  kind         TEXT NOT NULL,
  payload_json TEXT NOT NULL,
  created_at   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_job ON job_events(job_id, id);
"""


def db_path() -> Path:
    """队列数据库路径：本地盘放 data/.lecture2tex/queue.sqlite3（UNC 路径自动退回本地盘），`WEBUI_QUEUE_DB` 可覆盖。"""
    env = os.environ.get("WEBUI_QUEUE_DB", "").strip()
    if env:
        return Path(env)
    from . import config as cfgmod
    return cfgmod.db_dir() / "queue.sqlite3"


def _sync_data_epoch(conn: sqlite3.Connection) -> None:
    """绑定 data/.lecture2tex/.epoch：清空 data/ 后自动清掉过期的任务队列记录。"""
    if os.environ.get("WEBUI_QUEUE_DB", "").strip():
        return
    try:
        from . import config as cfgmod
        epoch_file = cfgmod.runtime_dir() / ".epoch"
        if epoch_file.is_file():
            disk_epoch = epoch_file.read_text(encoding="utf-8").strip()
        else:
            disk_epoch = ""
        row = conn.execute("SELECT v FROM meta WHERE k='data_epoch'").fetchone()
        db_epoch = row[0] if row else ""
        if not disk_epoch:
            disk_epoch = uuid.uuid4().hex
            epoch_file.parent.mkdir(parents=True, exist_ok=True)
            epoch_file.write_text(disk_epoch, encoding="utf-8")
            if db_epoch != disk_epoch:
                conn.executescript(
                    "DELETE FROM job_events; DELETE FROM job_stages; DELETE FROM jobs; DELETE FROM uploads;"
                )
                conn.execute(
                    "INSERT OR REPLACE INTO meta(k, v) VALUES('data_epoch', ?)",
                    (disk_epoch,),
                )
                conn.commit()
        elif db_epoch != disk_epoch:
            conn.executescript(
                "DELETE FROM job_events; DELETE FROM job_stages; DELETE FROM jobs; DELETE FROM uploads;"
            )
            conn.execute(
                "INSERT OR REPLACE INTO meta(k, v) VALUES('data_epoch', ?)",
                (disk_epoch,),
            )
            conn.commit()
    except OSError:
        pass


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    p = Path(path) if path else db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.OperationalError:
        conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA)
    if path is None:
        _sync_data_epoch(conn)
    return conn


def now() -> float:
    return time.time()


def _row_to_dict(r: sqlite3.Row) -> dict:
    return dict(r)


# --------------------------------------------------------------------- uploads --
def register_upload(conn, owner_id: str, name: str, path: str,
                    size_bytes: int = 0) -> str:
    uid = uuid.uuid4().hex[:12]
    conn.execute(
        "INSERT INTO uploads (id, owner_id, name, path, size_bytes, status, created_at) "
        "VALUES (?, ?, ?, ?, ?, 'ready', ?)",
        (uid, owner_id, name, path, size_bytes, now()))
    conn.commit()
    return uid


def get_upload(conn, owner_id: str, upload_id: str) -> dict | None:
    r = conn.execute("SELECT * FROM uploads WHERE id=? AND owner_id=?",
                     (upload_id, owner_id)).fetchone()
    return _row_to_dict(r) if r else None


# ----------------------------------------------------------------------- jobs --
def create_job(conn, owner_id: str, media_path: str, params: dict,
               upload_id: str | None = None, idem_key: str | None = None,
               title: str = "") -> tuple[str | None, str]:
    """创建任务。幂等键命中时返回 (已有 job_id, "exists")；新任务返回 (job_id, "created")。

    请求体与已有任务参数不同时抛 ValueError（避免网络重试悄悄启动两次长任务）。
    """
    if idem_key:
        row = conn.execute(
            "SELECT id, params_json FROM jobs WHERE owner_id=? AND idem_key=?",
            (owner_id, idem_key)).fetchone()
        if row:
            old = json.loads(row["params_json"])
            if old == params:
                return row["id"], "exists"
            raise ValueError("Idempotency-Key 已用于参数不同的任务")
    jid = time.strftime("%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
    conn.execute(
        "INSERT INTO jobs (id, owner_id, upload_id, media_path, title, status, stage,"
        " params_json, attempt, idem_key, created_at)"
        " VALUES (?, ?, ?, ?, ?, 'queued', 'queued', ?, 1, ?, ?)",
        (jid, owner_id, upload_id, media_path, title,
         json.dumps(params, ensure_ascii=False), idem_key, now()))
    append_event(conn, jid, 1, "status", {"status": "queued"})
    conn.commit()
    return jid, "created"


def get_job(conn, owner_id: str | None, jid: str) -> dict | None:
    if owner_id is None:            # None = 系统/Worker 视角，不做归属过滤
        r = conn.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    else:
        r = conn.execute("SELECT * FROM jobs WHERE id=? AND owner_id=?",
                         (jid, owner_id)).fetchone()
    return _row_to_dict(r) if r else None


def list_jobs(conn, owner_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT * FROM jobs WHERE owner_id=? ORDER BY created_at DESC, id DESC",
        (owner_id,)).fetchall()
    return [_row_to_dict(r) for r in rows]


def params_of(row: dict) -> dict:
    try:
        return json.loads(row.get("params_json") or "{}")
    except ValueError:
        return {}


def audio_notes_params(params: dict) -> dict:
    """仅语音讲义落在讲次的独立子目录。"""
    lecture = params.get("work_dir")
    work = (Path(lecture) / AUDIO_NOTES_DIR).as_posix() if lecture else ""
    return dict(params, mode="notes", input_source="audio", summarize=False, work_dir=work)


def claim_next(conn, worker_id: str, lease: float = LEASE_SECONDS) -> dict | None:
    """领取一个排队任务：queued → running，写 worker_id 和租约。短事务完成。

    多个 Worker 并发领取时，SQLite 写锁保证只有一个领到。
    """
    from .usage import is_peak
    cur = conn.execute(
        "UPDATE jobs SET status='running', stage='running', worker_id=?, lease_until=?,"
        " started_at=COALESCE(started_at, ?), attempt=attempt"
        " WHERE id = (SELECT id FROM jobs WHERE status='queued'"
        " AND (?=0 OR COALESCE(json_extract(params_json,'$.offpeak_batch'),0)=0)"
        "            ORDER BY created_at, id LIMIT 1)"
        " RETURNING *", (worker_id, now() + lease, now(), int(is_peak(now()))))
    row = cur.fetchone()
    if row is None:
        conn.commit()
        return None
    job = _row_to_dict(row)
    params = params_of(job)
    if params.get("mode") == "summary":
        job["params_json"] = json.dumps(audio_notes_params(params), ensure_ascii=False)
        conn.execute("UPDATE jobs SET params_json=? WHERE id=?", (job["params_json"], job["id"]))
    conn.commit()
    append_event(conn, job["id"], job["attempt"], "status",
                 {"status": "running", "worker_id": worker_id})
    conn.commit()
    return job


def same_execution(job: dict, attempt: int, worker_id: str) -> bool:
    """这次执行还是不是我的：attempt 与 worker_id 都对上（防止旧执行覆盖新结果）。"""
    return job.get("attempt") == attempt and job.get("worker_id") == worker_id


def heartbeat(conn, jid: str, attempt: int, worker_id: str,
              lease: float = LEASE_SECONDS,
              stage: str | None = None, progress: float | None = None,
              eta: float | None = None, pipeline_step: str | None = None) -> bool:
    """续租 + 刷新进度。返回 False 表示执行已不属于本次 attempt（应立刻停止）。"""
    sets = ["lease_until=?"]
    vals: list = [now() + lease]
    if stage is not None:
        sets.append("stage=?")
        vals.append(stage)
    if pipeline_step is not None:
        sets.append("pipeline_step=?")
        vals.append(pipeline_step)
    if progress is not None:
        sets.append("progress=?")
        vals.append(max(0.0, min(1.0, float(progress))))
    if eta is not None:
        sets.append("eta=?")
        vals.append(max(0.0, float(eta)))
    vals += [jid, attempt, worker_id]
    cur = conn.execute(
        f"UPDATE jobs SET {', '.join(sets)} WHERE id=? AND attempt=? AND worker_id=?",
        vals)
    conn.commit()
    return cur.rowcount > 0


def cancel_requested(conn, jid: str, attempt: int, worker_id: str) -> bool:
    r = conn.execute(
        "SELECT cancel_requested FROM jobs WHERE id=? AND attempt=? AND worker_id=?",
        (jid, attempt, worker_id)).fetchone()
    return bool(r and r["cancel_requested"])


def request_cancel(conn, owner_id: str, jid: str) -> bool:
    """登记取消请求；只对未终结的任务有效。返回是否登记成功。

    queued 任务直接终结为 cancelled（不再让 Worker 领起来启动一次进程）；
    running 任务只置 cancel_requested，由 Worker 心跳发现后终止进程组。
    """
    row = get_job(conn, owner_id, jid)
    if not row or row["status"] not in ("queued", "running"):
        return False
    if row["status"] == "queued":
        conn.execute(
            "UPDATE jobs SET status='cancelled', stage='cancelled',"
            " cancel_requested=1, finished_at=?, lease_until=NULL"
            " WHERE id=? AND owner_id=?", (now(), jid, owner_id))
        append_event(conn, jid, int(row["attempt"]), "status",
                     {"status": "cancelled", "reason": "queued"})
        conn.commit()
        return True
    conn.execute(
        "UPDATE jobs SET cancel_requested=1 WHERE id=? AND owner_id=?",
        (jid, owner_id))
    conn.commit()
    return True


def retry(conn, owner_id: str, jid: str, *, allow_succeeded: bool = False,
          params_patch: dict | None = None) -> int | None:
    """为失败/取消/中断（或显式重总结的已完成）任务开新一轮 attempt。返回新 attempt。"""
    row = conn.execute(
        "SELECT attempt, status, params_json FROM jobs WHERE id=? AND owner_id=?",
        (jid, owner_id)).fetchone()
    allowed = ("failed", "cancelled", "interrupted") + (("succeeded",) if allow_succeeded else ())
    if not row or row["status"] not in allowed:
        return None
    new_attempt = int(row["attempt"]) + 1
    params_json = row["params_json"]
    if params_patch or "ignore_review_block" in params_json or "review_edited" in params_json:
        try:
            cur_params = json.loads(params_json or "{}")
        except Exception:
            cur_params = {}
        cur_params.pop("ignore_review_block", None)
        cur_params.pop("review_edited", None)
        cur_params.update(params_patch or {})
        params_json = json.dumps(cur_params, ensure_ascii=False)
    changed = conn.execute(
        "UPDATE jobs SET status='queued', stage='queued', progress=0, eta=0,"
        " pipeline_step='', attempt=?, worker_id=NULL, lease_until=NULL,"
        " cancel_requested=0, error_code='', error='', started_at=NULL, finished_at=NULL,"
        " params_json=? WHERE id=? AND owner_id=? AND status=? AND attempt=?",
        (new_attempt, params_json, jid, owner_id, row["status"], row["attempt"]))
    if changed.rowcount != 1:
        conn.rollback()
        return None
    append_event(conn, jid, new_attempt, "status",
                 {"status": "queued", "retry_of": row["attempt"]})
    conn.commit()
    return new_attempt


def finish(conn, jid: str, attempt: int, worker_id: str, status: str,
           error: str = "", error_code: str = "") -> bool:
    if status not in ("succeeded", "failed", "cancelled", "interrupted"):
        raise ValueError(f"非法终态: {status}")
    cur = conn.execute(
        "UPDATE jobs SET status=?, stage=?, error=?, error_code=?, finished_at=?,"
        " lease_until=NULL WHERE id=? AND attempt=? AND worker_id=?",
        (status, status, error, error_code, now(), jid, attempt, worker_id))
    conn.commit()
    ok = cur.rowcount > 0
    if ok:
        append_event(conn, jid, attempt, "status", {"status": status,
                                                    "error": error})
        conn.commit()
    return ok


def append_event(conn, jid: str, attempt: int, kind: str,
                 payload: dict | str) -> int:
    payload_json = payload if isinstance(payload, str) else json.dumps(
        payload, ensure_ascii=False)
    cur = conn.execute(
        "INSERT INTO job_events (job_id, attempt, kind, payload_json, created_at)"
        " VALUES (?, ?, ?, ?, ?)", (jid, attempt, kind, payload_json, now()))
    conn.commit()
    return int(cur.lastrowid)


def review_status_events(conn, jid: str, attempt: int):
    """本次执行的校验状态日志（新到旧），不受详情页增量事件游标影响。"""
    rows = conn.execute(
        "SELECT payload_json FROM job_events WHERE job_id=? AND attempt=?"
        " AND kind='log' AND instr(payload_json, '内容校验状态')>0 ORDER BY id DESC",
        (jid, attempt))
    for row in rows:
        try:
            payload = json.loads(row["payload_json"])
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict):
            yield payload


def events_after(conn, owner_id: str, jid: str, after: int = 0,
                 limit: int = 200) -> tuple[list[dict], int]:
    job = get_job(conn, owner_id, jid)
    if not job:
        return [], after
    rows = conn.execute(
        "SELECT id, kind, payload_json, created_at FROM job_events"
        " WHERE job_id=? AND id>? ORDER BY id LIMIT ?",
        (jid, after, limit)).fetchall()
    evs = [{"id": r["id"], "kind": r["kind"], "t": r["created_at"],
            **json.loads(r["payload_json"])} for r in rows]
    nxt = rows[-1]["id"] if rows else after
    return evs, nxt


def recover_orphans(conn, worker_id: str, *, startup: bool = True) -> list[str]:
    """Worker 启动和轮询时的恢复检查：

    - 自己名下 running 的任务（上次异常退出）：标记 interrupted，等待人工/自动 retry；
    - 其他 Worker 租约已过期的 running 任务：同样标记 interrupted。
    返回受影响 job_id 列表。
    """
    now_t = now()
    touched: list[str] = []
    rows = conn.execute(
        "SELECT id, attempt, worker_id, lease_until FROM jobs WHERE status='running'").fetchall()
    for r in rows:
        lease = r["lease_until"] or 0
        mine = r["worker_id"] == worker_id
        expired = lease < now_t
        if (mine and startup) or (not mine and expired):
            cur = conn.execute(
                "UPDATE jobs SET status='interrupted', stage='interrupted',"
                " error='执行中断（Worker 重启或异常退出），可重试', finished_at=?,"
                " lease_until=NULL, worker_id=NULL WHERE id=? AND status='running'"
                " AND attempt=? AND worker_id IS ? AND lease_until IS ?",
                (now_t, r["id"], r["attempt"], r["worker_id"], r["lease_until"]))
            if not cur.rowcount:  # 查询后已续租、完成或移交
                continue
            append_event(conn, r["id"], r["attempt"], "status",
                         {"status": "interrupted", "by": worker_id})
            touched.append(r["id"])
    conn.commit()
    return touched


# ------------------------------------------------------------------ stages --
def begin_stage(conn, jid: str, attempt: int, stage_key: str) -> None:
    """记录阶段开始；同一个 job/attempt/stage 重入时重置为 running。"""
    conn.execute(
        "INSERT INTO job_stages (job_id, attempt, stage_key, status, started_at)"
        " VALUES (?, ?, ?, 'running', ?)"
        " ON CONFLICT(job_id, attempt, stage_key) DO UPDATE SET"
        " status='running', started_at=excluded.started_at, finished_at=NULL,"
        " duration_ms=NULL",
        (jid, attempt, stage_key, now()))
    conn.commit()


def end_stage(conn, jid: str, attempt: int, stage_key: str,
              status: str = "ok") -> None:
    t = now()
    conn.execute(
        "UPDATE job_stages SET status=?, finished_at=?,"
        " duration_ms=CAST((?-COALESCE(started_at, ?))*1000 AS INTEGER)"
        " WHERE job_id=? AND attempt=? AND stage_key=?",
        (status, t, t, t, jid, attempt, stage_key))
    conn.commit()


def stages_of(conn, jid: str, attempt: int) -> list[dict]:
    rows = conn.execute(
        "SELECT stage_key, status, started_at, finished_at, duration_ms"
        " FROM job_stages WHERE job_id=? AND attempt=? ORDER BY started_at",
        (jid, attempt)).fetchall()
    return [_row_to_dict(r) for r in rows]


# ------------------------------------------------------------------ delete --
def delete_job(conn, owner_id: str, jid: str) -> bool:
    row = get_job(conn, owner_id, jid)
    if not row:
        return False
    if row["status"] in ("queued", "running"):
        request_cancel(conn, owner_id, jid)
    conn.execute("DELETE FROM job_events WHERE job_id=?", (jid,))
    conn.execute("DELETE FROM job_stages WHERE job_id=?", (jid,))
    conn.execute("DELETE FROM jobs WHERE id=? AND owner_id=?", (jid, owner_id))
    conn.commit()
    return True


def set_meta(conn, owner_id: str, jid: str, title: str | None = None,
             category: str | None = None) -> bool:
    row = get_job(conn, owner_id, jid)
    if not row:
        return False
    params = json.loads(row.get("params_json") or "{}")
    if title is not None and str(title).strip():
        title = str(title).strip()[:200]
        params["title"] = title
    else:
        title = row.get("title") or params.get("title") or jid
    if category is not None:
        params["category"] = str(category).strip()[:20]
    conn.execute("UPDATE jobs SET title=?, params_json=? WHERE id=? AND owner_id=?",
                 (title, json.dumps(params, ensure_ascii=False), jid, owner_id))
    conn.commit()
    return True


def set_title(conn, owner_id: str, jid: str, title: str) -> bool:
    return set_meta(conn, owner_id, jid, title=title)

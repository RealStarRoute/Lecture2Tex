#!/usr/bin/env python3
"""dsh_worker_server.py —— 部署在独立计算节点的异步 DSH 讲义生成 Worker。

职责：
1. 仅接受带合法 `X-DSH-Worker-Token`（及可选 IP 白名单）的内部网关请求。
2. 异步任务队列：
   - `GET  /health`              健康检查（dsh / tectonic / 队列状态）
   - `POST /jobs`                上传最小讲次 zip → 安全解压 → 异步入队 → 202 `{job_id}`
   - `GET  /jobs/<job_id>`       查询进度（queued / running / done / failed + 已完成章节数）
   - `GET  /jobs/<job_id>/result` 下载结果 zip（notes.tex + dsh_telemetry.json + 可选 notes.pdf）
   - `DELETE /jobs/<job_id>`     清理已完成任务
3. 后台定时清理超时/已下载目录，防止磁盘占满。
4. 仅使用 Python 标准库，无第三方 Web 框架依赖。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

_JOB_ID_RE = re.compile(r"^[0-9a-f]{24,32}$")
_SAFE_TITLE_RE = re.compile(r"[^0-9A-Za-z\u4e00-\u9fff._-]+")


def _env_int(name: str, default: int, *, lo: int, hi: int) -> int:
    try:
        v = int(os.environ.get(name, str(default)).strip())
    except (ValueError, AttributeError):
        v = default
    return max(lo, min(hi, v))


def _sanitize_title(raw: str) -> str:
    cleaned = _SAFE_TITLE_RE.sub("_", (raw or "").strip()).strip("._-")
    return (cleaned[:80] or "lecture")


def safe_extract_zip(data: bytes, dest: Path, *, max_files: int = 2000, max_uncompressed: int = 350 * 1024 * 1024) -> int:
    """安全解压 zip 到目标目录，防御 Zip-Slip、软链接与解压炸弹。"""
    dest_resolved = dest.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    total_size = 0
    file_count = 0
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            file_count += 1
            if file_count > max_files:
                raise ValueError(f"压缩包文件数超过上限（{max_files}）")
            # 拒绝 Unix 软链接
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                raise ValueError("压缩包不允许包含符号链接")
            rel = PurePosixPath(info.filename.replace("\\", "/"))
            if rel.is_absolute() or ".." in rel.parts or not rel.parts:
                raise ValueError(f"非法压缩包路径：{info.filename}")
            target = (dest_resolved / Path(*rel.parts)).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"路径越界：{info.filename}") from exc
            total_size += max(0, int(info.file_size))
            if total_size > max_uncompressed:
                raise ValueError("压缩包解压体积超过上限")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    total_size_check = dst.tell() + len(chunk)
                    if total_size_check > max_uncompressed:
                        raise ValueError("单文件解压体积超过上限")
                    dst.write(chunk)
    return file_count


class JobManager:
    def __init__(
        self,
        jobs_root: Path,
        *,
        max_workers: int = 2,
        max_queued: int = 16,
        job_ttl_s: int = 7200,
        downloaded_ttl_s: int = 600,
        python_exe: str = "",
        dsh_writer_script: Path | None = None,
    ) -> None:
        self.jobs_root = jobs_root.resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.max_workers = max(1, int(max_workers))
        self.max_queued = max(1, int(max_queued))
        self.job_ttl_s = max(60, int(job_ttl_s))
        self.downloaded_ttl_s = max(30, int(downloaded_ttl_s))
        self.python_exe = python_exe or sys.executable
        self.dsh_writer_script = dsh_writer_script or (HERE / "dsh_writer.py")
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._pool = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="dsh-worker")
        self._stop = threading.Event()
        self._load_existing()
        self._reaper = threading.Thread(target=self._reap_loop, daemon=True, name="dsh-reaper")
        self._reaper.start()

    def _meta_path(self, job_id: str) -> Path:
        return self.jobs_root / job_id / "job_meta.json"

    def _save_meta_locked(self, job: dict[str, Any]) -> None:
        p = self._meta_path(job["job_id"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(p)

    def _load_existing(self) -> None:
        now = time.time()
        for child in self.jobs_root.iterdir():
            if not child.is_dir() or not _JOB_ID_RE.fullmatch(child.name):
                continue
            mp = child / "job_meta.json"
            if not mp.is_file():
                continue
            try:
                job = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if job.get("status") in ("queued", "running"):
                job["status"] = "failed"
                job["error"] = "Worker 重启中断了未完成任务，请重试"
                job["finished_at"] = now
                self._save_meta_locked(job)
            self._jobs[child.name] = job

    def counts(self) -> dict[str, int]:
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j["status"] == "queued")
            running = sum(1 for j in self._jobs.values() if j["status"] == "running")
            done = sum(1 for j in self._jobs.values() if j["status"] == "done")
            failed = sum(1 for j in self._jobs.values() if j["status"] == "failed")
        return {"queued": queued, "running": running, "done": done, "failed": failed}

    def submit(
        self,
        zip_bytes: bytes,
        *,
        title: str = "lecture",
        mark_mode: str = "copy",
        timeout_s: int = 1800,
        max_resumes: int = 3,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            pending = sum(1 for j in self._jobs.values() if j["status"] in ("queued", "running"))
            if pending >= self.max_queued + self.max_workers:
                raise RuntimeError("DSH 队列已满，请稍后重试")

        job_id = secrets.token_hex(16)
        job_dir = self.jobs_root / job_id
        safe_title = _sanitize_title(title)
        lecture_dir = job_dir / safe_title
        try:
            file_count = safe_extract_zip(zip_bytes, lecture_dir)
            if not (lecture_dir / "fuse.json").is_file():
                raise ValueError("上传包缺少必需的 fuse.json")
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        now = time.time()
        job: dict[str, Any] = {
            "job_id": job_id,
            "title": safe_title,
            "lecture_dir": str(lecture_dir),
            "mark_mode": mark_mode if mark_mode in ("copy", "link") else "copy",
            "timeout_s": max(60, min(1800, int(timeout_s))),
            "max_resumes": max(0, min(3, int(max_resumes))),
            "dry_run": bool(dry_run),
            "file_count": file_count,
            "upload_bytes": len(zip_bytes),
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "finished_at": None,
            "downloaded_at": None,
            "exit_code": None,
            "error": "",
        }
        with self._lock:
            self._jobs[job_id] = job
            self._save_meta_locked(job)
        self._pool.submit(self._run_job, job_id)
        return self.get_status(job_id) or job

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] != "queued":
                return
            job["status"] = "running"
            job["started_at"] = time.time()
            self._save_meta_locked(job)
            lecture_dir = Path(job["lecture_dir"])
            mark_mode = job["mark_mode"]
            timeout_s = int(job["timeout_s"])
            max_resumes = int(job["max_resumes"])
            dry_run = bool(job["dry_run"])

        job_dir = self.jobs_root / job_id
        log_path = job_dir / "dsh_writer.log"
        out_tex = lecture_dir / "notes.tex"
        pdf_dir = lecture_dir / "build"

        cmd = [
            self.python_exe, "-u", str(self.dsh_writer_script),
            str(lecture_dir),
            "--out", str(out_tex),
            "--pdf-dir", str(pdf_dir),
            "--mark-mode", mark_mode,
            "--timeout", str(timeout_s),
            "--max-resumes", str(max_resumes),
        ]
        if dry_run:
            cmd.append("--dry-run")

        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        # 移除 worker 内部鉴权 token，防止子进程读取
        env.pop("DSH_WORKER_TOKEN", None)

        rc = -1
        err_msg = ""
        try:
            with open(log_path, "wb") as lf:
                proc = subprocess.run(
                    cmd,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    cwd=str(ROOT),
                    env=env,
                    timeout=timeout_s + 120,
                )
            rc = proc.returncode
            if rc != 0:
                err_msg = self._tail_log(log_path, 6) or f"dsh_writer exited with code {rc}"
            elif not dry_run and (not out_tex.is_file() or out_tex.stat().st_size <= 200):
                rc = 1
                err_msg = "DSH 进程退出为 0 但未生成有效的 notes.tex"
        except subprocess.TimeoutExpired:
            rc = 124
            err_msg = f"DSH 服务端任务超时（>{timeout_s}s）"
        except Exception as exc:
            rc = 1
            err_msg = f"DSH 服务端执行异常：{exc}"

        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
            job["exit_code"] = rc
            job["finished_at"] = time.time()
            if rc == 0:
                job["status"] = "done"
                job["error"] = ""
            else:
                job["status"] = "failed"
                job["error"] = err_msg[:800]
            self._save_meta_locked(job)

    @staticmethod
    def _tail_log(log_path: Path, lines: int = 8) -> str:
        if not log_path.is_file():
            return ""
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
            return "\n".join(text.splitlines()[-lines:])
        except OSError:
            return ""

    def get_status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            snap = dict(job)
        lecture_dir = Path(snap["lecture_dir"])
        sections_dir = lecture_dir / "dsh_work" / "workspace" / "sections"
        sections_done = len(list(sections_dir.glob("*.tex"))) if sections_dir.is_dir() else 0
        now = time.time()
        ref_start = snap.get("started_at") or snap.get("created_at") or now
        ref_end = snap.get("finished_at") or now
        elapsed_s = round(max(0.0, ref_end - ref_start), 1)

        telemetry: dict[str, Any] | None = None
        tele_path = lecture_dir / "dsh_work" / "dsh_telemetry.json"
        if tele_path.is_file():
            try:
                telemetry = json.loads(tele_path.read_text(encoding="utf-8"))
            except Exception:
                telemetry = None

        return {
            "job_id": snap["job_id"],
            "status": snap["status"],
            "title": snap["title"],
            "dry_run": snap["dry_run"],
            "elapsed_s": elapsed_s,
            "sections_done": sections_done,
            "exit_code": snap["exit_code"],
            "error": snap["error"],
            "telemetry": telemetry,
            "log_tail": self._tail_log(self.jobs_root / job_id / "dsh_writer.log", 8),
        }

    def build_result_zip(self, job_id: str) -> bytes | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job or job["status"] != "done":
                return None
            lecture_dir = Path(job["lecture_dir"])
            dry_run = bool(job["dry_run"])
            job["downloaded_at"] = time.time()
            self._save_meta_locked(job)

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            notes_tex = lecture_dir / "notes.tex"
            if notes_tex.is_file():
                zf.write(notes_tex, "notes.tex")
            elif not dry_run:
                return None
            tele = lecture_dir / "dsh_work" / "dsh_telemetry.json"
            if tele.is_file():
                zf.write(tele, "dsh_telemetry.json")
            dsh_pdf = lecture_dir / "dsh_work" / "output" / "notes.pdf"
            if dsh_pdf.is_file():
                zf.write(dsh_pdf, "notes.pdf")
            state = lecture_dir / "dsh_work" / "session_state.json"
            if state.is_file():
                zf.write(state, "session_state.json")
        return buf.getvalue()

    def delete_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False
            if job["status"] == "running":
                return False
            self._jobs.pop(job_id, None)
        shutil.rmtree(self.jobs_root / job_id, ignore_errors=True)
        return True

    def _reap_loop(self) -> None:
        while not self._stop.wait(300):
            now = time.time()
            to_remove: list[str] = []
            with self._lock:
                for jid, job in list(self._jobs.items()):
                    if job["status"] not in ("done", "failed"):
                        continue
                    finished = job.get("finished_at") or job.get("created_at") or now
                    downloaded = job.get("downloaded_at")
                    expired = (now - finished) >= self.job_ttl_s
                    if downloaded and (now - downloaded) >= self.downloaded_ttl_s:
                        expired = True
                    if expired:
                        to_remove.append(jid)
                        self._jobs.pop(jid, None)
            for jid in to_remove:
                shutil.rmtree(self.jobs_root / jid, ignore_errors=True)

    def shutdown(self) -> None:
        self._stop.set()
        self._pool.shutdown(wait=False)


def make_handler(
    manager: JobManager,
    *,
    token: str,
    allowed_clients: set[str],
    max_upload_bytes: int,
):
    class DshWorkerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[dsh-worker] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _check_access(self, *, require_token: bool = True) -> bool:
            client_ip = self.client_address[0] if self.client_address else ""
            if allowed_clients and client_ip not in allowed_clients:
                self._send_json({"error": "forbidden client"}, HTTPStatus.FORBIDDEN)
                return False
            if require_token:
                got = self.headers.get("X-DSH-Worker-Token", "")
                if not token or not hmac.compare_digest(got, token):
                    self._send_json({"error": "unauthorized"}, HTTPStatus.UNAUTHORIZED)
                    return False
            return True

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path == "/health":
                if not self._check_access(require_token=False):
                    return
                counts = manager.counts()
                self._send_json({
                    "ok": True,
                    "dsh": bool(shutil.which("dsh")),
                    "tectonic": bool(shutil.which("tectonic")),
                    "zstd": bool(shutil.which("zstd")),
                    "max_workers": manager.max_workers,
                    **counts,
                })
                return

            if not self._check_access(require_token=True):
                return

            m_res = re.fullmatch(r"/jobs/([0-9a-f]{24,32})/result", path)
            if m_res:
                jid = m_res.group(1)
                st = manager.get_status(jid)
                if not st:
                    self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                    return
                if st["status"] != "done":
                    self._send_json({"error": f"job not ready (status={st['status']})"}, HTTPStatus.CONFLICT)
                    return
                data = manager.build_result_zip(jid)
                if data is None:
                    self._send_json({"error": "result archive unavailable"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                self._send_bytes(data, "application/zip", HTTPStatus.OK)
                return

            m_job = re.fullmatch(r"/jobs/([0-9a-f]{24,32})", path)
            if m_job:
                st = manager.get_status(m_job.group(1))
                if not st:
                    self._send_json({"error": "job not found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(st, HTTPStatus.OK)
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if not self._check_access(require_token=True):
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            if path != "/jobs":
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return

            cl_raw = self.headers.get("Content-Length", "").strip()
            if not cl_raw.isdigit():
                self._send_json({"error": "missing Content-Length"}, HTTPStatus.LENGTH_REQUIRED)
                return
            size = int(cl_raw)
            if size <= 0 or size > max_upload_bytes:
                self._send_json(
                    {"error": f"upload size {size} out of range (max {max_upload_bytes})"},
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                )
                return

            body = self.rfile.read(size)
            qs = urllib.parse.parse_qs(parsed.query)
            title = (qs.get("title") or ["lecture"])[0]
            mark_mode = (qs.get("mark_mode") or ["copy"])[0]
            try:
                timeout_s = int((qs.get("timeout") or ["1800"])[0])
            except ValueError:
                timeout_s = 1800
            try:
                max_resumes = int((qs.get("max_resumes") or ["3"])[0])
            except ValueError:
                max_resumes = 3
            dry_run = (qs.get("dry_run") or ["0"])[0] == "1"

            try:
                st = manager.submit(
                    body,
                    title=title,
                    mark_mode=mark_mode,
                    timeout_s=timeout_s,
                    max_resumes=max_resumes,
                    dry_run=dry_run,
                )
            except (ValueError, zipfile.BadZipFile) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.TOO_MANY_REQUESTS)
                return
            self._send_json(st, HTTPStatus.ACCEPTED)

        def do_DELETE(self) -> None:
            if not self._check_access(require_token=True):
                return
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path.rstrip("/") or "/"
            m_job = re.fullmatch(r"/jobs/([0-9a-f]{24,32})", path)
            if not m_job:
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            ok = manager.delete_job(m_job.group(1))
            if not ok:
                self._send_json({"error": "job not found or currently running"}, HTTPStatus.CONFLICT)
                return
            self._send_json({"deleted": True}, HTTPStatus.OK)

    return DshWorkerHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex DSH 异步计算 Worker")
    ap.add_argument("--host", default=os.environ.get("DSH_WORKER_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("DSH_WORKER_PORT", "18420")))
    ap.add_argument("--jobs-dir", default=os.environ.get("DSH_JOBS_DIR", "/var/lib/dsh-worker/jobs"))
    ap.add_argument("--max-workers", type=int, default=_env_int("DSH_MAX_WORKERS", 2, lo=1, hi=8))
    ap.add_argument("--max-queued", type=int, default=_env_int("DSH_MAX_QUEUED", 16, lo=1, hi=100))
    ap.add_argument("--max-upload-mb", type=int, default=_env_int("DSH_MAX_UPLOAD_MB", 95, lo=5, hi=500))
    args = ap.parse_args()

    token = os.environ.get("DSH_WORKER_TOKEN", "").strip()
    if not token:
        print("❌ 必须设置环境变量 DSH_WORKER_TOKEN", file=sys.stderr)
        return 2

    allowed_raw = os.environ.get("DSH_ALLOWED_CLIENTS", "127.0.0.1,10.129.244.233").strip()
    allowed_clients = {ip.strip() for ip in allowed_raw.split(",") if ip.strip()}

    manager = JobManager(
        Path(args.jobs_dir),
        max_workers=args.max_workers,
        max_queued=args.max_queued,
        job_ttl_s=_env_int("DSH_JOB_TTL_S", 7200, lo=60, hi=86400),
        downloaded_ttl_s=_env_int("DSH_DOWNLOADED_TTL_S", 600, lo=30, hi=7200),
    )
    handler_cls = make_handler(
        manager,
        token=token,
        allowed_clients=allowed_clients,
        max_upload_bytes=args.max_upload_mb * 1024 * 1024,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    server.daemon_threads = True
    print(
        f"[dsh-worker] listening on {args.host}:{args.port} "
        f"(workers={args.max_workers}, jobs_dir={args.jobs_dir}, allowed={sorted(allowed_clients)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        manager.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

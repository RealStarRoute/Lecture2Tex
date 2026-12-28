#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2Tex 云主机 (0) 轻量讲义分发中心（零第三方依赖，Python 3.10+ 标准库）。

核心设计：
- 双 Token 鉴权：READ_TOKEN（只读拉取目录与 PDF）与 ADMIN_TOKEN（上传/删除）；
- 原子发布：新 PDF 先落盘到版本化文件 `{lecture_key}.v{N}.pdf` 并校验 `%PDF-` 与 SHA-256，
  最后通过原子替换 `catalog.json` 统一切换版本号、SHA-256 与下载文件（保留前 1 版防断流）；
- 增量同步与断点续传：全面支持 `ETag` / `If-None-Match`（304）与 `Range` / `If-Range`（206）；
- 仅接收带实录 ID 的单讲 PDF，旧版合订本接口返回 HTTP 410；
- 资源防护：并发线程上限（满载直接关闭新连接）+ 每连接空闲超时，防止慢连接拖垮进程。

环境变量：
    HUB_HOST         监听地址（默认 0.0.0.0）
    HUB_PORT         监听端口（默认 8780）
    HUB_DATA_DIR     数据目录（默认 /srv/lecture2tex_hub）
    HUB_READ_TOKEN   只读访问令牌（分发给各客户端；留空则开启公开读）
    HUB_ADMIN_TOKEN  管理员发布令牌（仅留在生产机；留空则无法上传/删除）
    HUB_MAX_MB       单文件上传上限 MB（默认 500）
    HUB_MAX_WORKERS  并发连接/线程上限（默认 64）
    HUB_IDLE_TIMEOUT 连接空闲超时秒数（默认 30）
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import stat
import threading
import time
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HUB_VERSION = "1.0.0"
CHUNK_SIZE = 256 * 1024
DEFAULT_MAX_WORKERS = 64
DEFAULT_IDLE_TIMEOUT = 30.0


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip()).strip(".")
    if not s or ".." in s:
        return hashlib.sha1((raw or "x").encode("utf-8")).hexdigest()[:16]
    return s[:120]


def _safe_filename(raw: str) -> str:
    name = Path(raw or "").name.strip()
    name = re.sub(r"[^A-Za-z0-9_\u4e00-\u9fff .-]+", "_", name).strip(" .")
    if not name or ".." in name:
        return "lecture.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return name[:160]


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
    with tmp.open("wb") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _decode_header_val(raw: str | None) -> str:
    if not raw:
        return ""
    try:
        return urllib.parse.unquote(raw.strip())
    except Exception:
        return raw.strip()


def _parse_int_header(raw: str | None, default: int = 0) -> int:
    try:
        return max(0, int(str(raw or "").strip()))
    except (ValueError, TypeError):
        return default


def _pdf_available(folder: Path, row: dict) -> bool:
    """目录轮询只读取文件属性。旧索引未记录字节数时仍允许非空文件。"""
    if not row.get("file"):
        return False
    try:
        info = (folder / row["file"]).stat()
    except OSError:
        return False
    size = _parse_int_header(row.get("size_bytes"))
    return stat.S_ISREG(info.st_mode) and info.st_size > 0 and (not size or info.st_size == size)


def _preferred_lectures(lectures: dict, folder: Path) -> dict:
    """每个实录优先选在盘且未隔离的最新版。无实录 ID 的历史记录相互独立。"""
    chosen = {}
    for key, row in lectures.items():
        present = _pdf_available(folder, row)
        # 缺失的普通讲次允许重新补传，隔离记录即使丢失仍要核对修复摘要。
        if not present and not row.get("needs_replacement"):
            continue
        if not row.get("lecture_key"):
            row = {**row, "lecture_key": key}
        video = str(row.get("video_id") or "").strip()
        identity = ("video", video) if video else ("legacy", key)
        rank = (not row.get("needs_replacement"), present, row.get("updated_at") or 0, row.get("version") or 0)
        if identity not in chosen or rank > chosen[identity][0]:
            chosen[identity] = (rank, key, row)
    return {key: row for _, key, row in chosen.values()}


def _booklet_rows(lectures: dict) -> list:
    return sorted((row for row in lectures.values() if not row.get("needs_replacement")),
                  key=lambda row: (row.get("date") or "", row["lecture_key"]))


def _booklet_signature(rows: list, *, legacy: bool = False) -> str:
    inputs = [(row["lecture_key"], row["sha256"]) if legacy else
              (row["lecture_key"], row["sha256"], row.get("title") or row["lecture_key"])
              for row in rows]
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _restore_timestamp_layers(booklet):
    """insert_pdf copies optional content objects but drops the catalog's OFF list."""
    hidden = []
    for i in range(1, booklet.xref_length()):
        if (booklet.xref_get_key(i, "Type") == ("name", "/OCG")
                and re.fullmatch(r"ts-\d+", booklet.xref_get_key(i, "Name")[1])):
            hidden.append(f"{i} 0 R")
    if hidden:
        refs = "[" + " ".join(hidden) + "]"
        booklet.xref_set_key(booklet.pdf_catalog(), "OCProperties",
                             f"<</OCGs {refs}/D<</BaseState/ON/OFF {refs}>>>>")


class HubStore:
    """磁盘存储与原子索引管理（线程安全，以 catalog.json 为唯一提交点）。"""

    def __init__(self, data_dir: Path, *, max_bytes: int = 500 * 1024 * 1024) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.courses_dir = self.data_dir / "courses"
        self.updates_dir = self.data_dir / "updates"
        self.catalog_path = self.data_dir / "catalog.json"
        self.latest_update_path = self.updates_dir / "latest.json"
        self.max_bytes = max(1024 * 1024, int(max_bytes))
        self._lock = threading.RLock()
        self.courses_dir.mkdir(parents=True, exist_ok=True)
        self.updates_dir.mkdir(parents=True, exist_ok=True)
        if not self.catalog_path.is_file():
            _atomic_write_json(self.catalog_path, {
                "schema_version": 1,
                "hub_version": HUB_VERSION,
                "updated_at": round(time.time(), 1),
                "courses": {},
            })

    def load_catalog(self) -> tuple[dict[str, Any], str]:
        with self._lock:
            raw = self.catalog_path.read_bytes()
            repair = os.environ.get("HUB_REPAIR_SHA256", "")
            etag = hashlib.sha256(raw + repair.encode()).hexdigest()[:24]
            try:
                doc = json.loads(raw.decode("utf-8"))
            except Exception:
                doc = {"schema_version": 1, "hub_version": HUB_VERSION, "updated_at": 0, "courses": {}}
            if not isinstance(doc.get("courses"), dict):
                doc["courses"] = {}
            flagged = set(repair.split(",")) - {""}
            for course in doc["courses"].values():
                for row in (course.get("lectures") or {}).values():
                    row.pop("needs_replacement", None)
                    if row.get("sha256") in flagged:
                        row["needs_replacement"] = True
            return doc, etag

    def _public_course(self, entry: dict) -> dict:
        """历史地址留在原始目录。公开目录只展示当前讲次，并保留待修复项的摘要。"""
        if not entry.get("lectures"):
            return entry
        folder = self.courses_dir / entry["safe_id"] / "lectures"
        lectures = _preferred_lectures(entry["lectures"], folder)
        view = {**entry, "lectures": lectures, "lecture_count": len(lectures)}
        rows = _booklet_rows(lectures)
        signature = entry.get("booklet_signature")
        # 隔离名单可在不改目录的情况下变化。不能继续提供含旧稿的合订本。
        unavailable = entry.get("file") and not _pdf_available(folder.parent, entry)
        if not rows or unavailable or (signature and signature != _booklet_signature(rows)
                                       and signature != _booklet_signature(rows, legacy=True)):
            view.update(file="", sha256="", size_bytes=0, page_count=0,
                        booklet_signature="", booklet_pending=bool(rows))
        return view

    def public_catalog(self) -> tuple[dict, str]:
        with self._lock:
            doc, _ = self.load_catalog()
            doc["courses"] = {cid: self._public_course(entry) for cid, entry in doc["courses"].items()}
            # 在盘文件变化也会改变可见记录，不能沿用原始目录的 ETag。
            return doc, hashlib.sha256(json.dumps(doc).encode()).hexdigest()[:24]

    def _save_catalog(self, doc: dict[str, Any]) -> None:
        doc["schema_version"] = 1
        doc["hub_version"] = HUB_VERSION
        doc["updated_at"] = round(time.time(), 1)
        _atomic_write_json(self.catalog_path, doc)

    def _prune_old_versions(self, directory: Path, prefix: str, keep: set[str]) -> None:
        # 讲次名允许带点，day.v2.v1.pdf 属于 day.v2，不能按 day 的旧版删除。
        version_name = re.compile(re.escape(prefix) + r"\.v[0-9]+\.pdf")
        for p in directory.glob(f"{prefix}.v*.pdf"):
            if p.name not in keep and version_name.fullmatch(p.name):
                try:
                    p.unlink()
                except OSError:
                    pass

    def _stream_to_tmp(self, rfile, content_length: int, tmp_path: Path) -> tuple[str, int]:
        if content_length <= 0:
            raise ValueError("请求体为空（缺少有效的 Content-Length）")
        if content_length > self.max_bytes:
            raise OverflowError(f"文件超过上限 {self.max_bytes // (1024 * 1024)} MB")
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        remaining = content_length
        total = 0
        header_checked = False
        try:
            with tmp_path.open("wb") as fh:
                while remaining > 0:
                    chunk = rfile.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError("上传连接中断，数据不完整")
                    if not header_checked:
                        if not chunk.startswith(b"%PDF-"):
                            raise ValueError("上传内容不是有效的 PDF 文件（缺少 %PDF- 文件头）")
                        header_checked = True
                    fh.write(chunk)
                    h.update(chunk)
                    total += len(chunk)
                    remaining -= len(chunk)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        if total != content_length:
            tmp_path.unlink(missing_ok=True)
            raise ValueError("实际接收字节数与 Content-Length 不符")
        return h.hexdigest(), total

    def publish_lecture_pdf(
        self,
        course_id: str,
        lecture_key: str,
        rfile,
        content_length: int,
        *,
        title: str = "",
        date: str = "",
        video_id: str = "",
        teacher: str = "",
        raw_name: str = "",
        aliases: list[str] | None = None,
        clean_name: str = "",
        term: str = "",
        expected_sha256: str = "",
        skip_existing_video: bool = False,
        replace_sha256: str = "",
        contributor: str = "",
    ) -> dict[str, Any]:
        cid = (course_id or "").strip()
        if not cid:
            raise ValueError("缺少 course_id")
        safe_cid = _safe_id(cid)
        video_id = video_id.strip()
        if not video_id:
            raise ValueError("单讲发布需要教学网实录 ID，请先绑定视频")
        safe_lkey = _safe_id(lecture_key or date or title or "lecture")
        ldir = self.courses_dir / safe_cid / "lectures"
        tmp_path = ldir / f".upload_{safe_lkey}_{os.getpid()}_{threading.get_ident()}.tmp"

        sha256, size_bytes = self._stream_to_tmp(rfile, content_length, tmp_path)
        if expected_sha256 and expected_sha256.lower() != sha256.lower():
            tmp_path.unlink(missing_ok=True)
            raise ValueError("单讲 PDF SHA-256 校验失败")

        with self._lock:
            doc, _ = self.load_catalog()
            entry = doc["courses"].get(cid)
            if entry is None:
                entry = {
                    "pku_course_id": cid,
                    "safe_id": safe_cid,
                    "clean_name": clean_name or cid,
                    "raw_name": "",
                    "term": term or "",
                    "aliases": [],
                    "version": 0,
                    "file": "",
                    "sha256": "",
                    "size_bytes": 0,
                    "lecture_count": 0,
                    "page_count": 0,
                    "updated_at": round(time.time(), 1),
                    "lectures": {},
                }
            lectures = dict(entry.get("lectures") or {})
            # 各台设备的本地目录名可能不同，始终按实录 ID 复用已发布的地址。
            # 即使单讲文件丢失，补传也要修复原记录，避免合订继续读取缺失的旧文件。
            matching = {key: row for key, row in lectures.items()
                        if str(row.get("video_id") or "").strip() == video_id}
            current = _preferred_lectures(matching, ldir)
            if matching:
                safe_lkey, existing = next(iter((current or matching).items()))
            elif safe_lkey in lectures and (skip_existing_video or lectures[safe_lkey].get("video_id")):
                # 同日多段实录、不同机器的同名目录不能互相覆盖。
                base_key = "video-" + hashlib.sha256(video_id.encode()).hexdigest()[:32]
                safe_lkey = base_key
                suffix = 1
                while safe_lkey in lectures:
                    suffix += 1
                    safe_lkey = f"{base_key}-{suffix}"
            if current and skip_existing_video:
                # 在锁内核对实录及旧版本，避免并发重试覆盖已修好的版本。
                repair = (existing.get("needs_replacement") and replace_sha256 == existing.get("sha256")
                          and sha256 not in os.environ.get("HUB_REPAIR_SHA256", "").split(","))
                if not repair and existing.get("sha256") != sha256 and contributor:
                    # 冲突版本保留供恢复，不覆盖同学已经在看的成品。
                    candidates = ldir / "candidates" / hashlib.sha256(video_id.encode()).hexdigest()[:32]
                    candidates.mkdir(parents=True, exist_ok=True)
                    candidate = candidates / (sha256 + ".pdf")
                    if not candidate.exists() and len(list(candidates.glob("*.pdf"))) < 8:
                        os.replace(tmp_path, candidate)
                        _atomic_write_json(candidate.with_suffix(".json"), {
                            "sha256": sha256, "contributor": contributor,
                            "video_id": video_id, "title": title, "date": date,
                            "created_at": time.time()})
                    tmp_path.unlink(missing_ok=True)
                    return {**existing, "skipped_existing": True, "candidate_saved": candidate.exists()}
                if not repair:
                    tmp_path.unlink(missing_ok=True)
                    return {**existing, "skipped_existing": True}
            prev_lec = lectures.get(safe_lkey) or {}
            new_lver = int(prev_lec.get("version") or 0) + 1
            prev_lfile = str(prev_lec.get("file") or "")
            new_lfile = f"{safe_lkey}.v{new_lver}.pdf"
            os.replace(tmp_path, ldir / new_lfile)

            lec_meta = {
                "lecture_key": safe_lkey,
                "title": title or prev_lec.get("title") or safe_lkey,
                "date": date or prev_lec.get("date") or "",
                "video_id": video_id or prev_lec.get("video_id") or "",
                "contributor": contributor or prev_lec.get("contributor") or "",
                "version": new_lver,
                "file": new_lfile,
                "sha256": sha256,
                "size_bytes": size_bytes,
                "updated_at": round(time.time(), 1),
            }
            if prev_lec.get("needs_replacement"):
                lec_meta["replaces_sha256"] = prev_lec["sha256"]
            lectures[safe_lkey] = lec_meta
            entry["lectures"] = lectures
            entry["lecture_count"] = len(lectures)
            entry["booklet_pending"] = True
            entry["version"] = int(entry.get("version") or 0) + 1
            entry["teacher"] = teacher or entry.get("teacher") or ""
            entry["clean_name"] = clean_name or entry.get("clean_name") or cid
            entry["term"] = term or entry.get("term") or ""
            entry["raw_name"] = raw_name or entry.get("raw_name") or ""
            entry["aliases"] = list(dict.fromkeys([*(entry.get("aliases") or []), *(aliases or [])]))
            entry["updated_at"] = round(time.time(), 1)
            doc["courses"][cid] = entry
            _atomic_write_json(self.courses_dir / safe_cid / "meta.json", entry)
            self._save_catalog(doc)
            # 历史地址有时共用同一 PDF，清理旧版本不能删掉其他记录仍引用的文件。
            keep = {row.get("file") for row in lectures.values() if row.get("file")}
            self._prune_old_versions(ldir, safe_lkey, keep | {prev_lfile})
            return lec_meta

    def resolve_lecture_pdf(self, course_id: str, lecture_key: str) -> tuple[Path | None, dict[str, Any] | None]:
        doc, _ = self.load_catalog()
        entry = doc["courses"].get(course_id)
        if not entry:
            return None, None
        lmeta = (entry.get("lectures") or {}).get(_safe_id(lecture_key))
        if not lmeta or not lmeta.get("file"):
            return None, None
        folder = self.courses_dir / str(entry["safe_id"]) / "lectures"
        return (folder / lmeta["file"] if _pdf_available(folder, lmeta) else None), lmeta

    def build_booklet(self, course_id: str) -> dict[str, Any]:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz

        with self._lock:
            doc, _ = self.load_catalog()
            entry = doc["courses"].get(course_id)
            if not entry or not entry.get("lectures"):
                raise ValueError("课程没有已发布的单讲讲义")
            directory = self.courses_dir / entry["safe_id"]
            rows = _booklet_rows(_preferred_lectures(entry["lectures"], directory / "lectures"))
            if not rows:
                raise ValueError("课程没有可合订的有效单讲讲义")
            # 书签标题也是合订本内容。重传相同单讲时可直接确认完成，无须再次合订。
            signature = _booklet_signature(rows)
            prior = entry.get("file") or ""
            if (prior and entry.get("booklet_layers") == 1 and entry.get("booklet_signature") == signature and (directory / prior).is_file()
                    and (directory / prior).stat().st_size == entry.get("size_bytes")):
                if entry.get("booklet_pending"):
                    entry.update(booklet_pending=False, updated_at=round(time.time(), 1))
                    _atomic_write_json(directory / "meta.json", entry)
                    self._save_catalog(doc)
                return entry

            version = int(entry.get("booklet_version") or 0) + 1
            filename = f"course.v{version}.pdf"
            temp = directory / f".{filename}.tmp"
            toc = []
            try:
                with fitz.open() as booklet:
                    for row in rows:
                        toc.append([1, row.get("title") or row["lecture_key"], len(booklet) + 1])
                        with fitz.open(directory / "lectures" / row["file"]) as source:
                            booklet.insert_pdf(source)
                    _restore_timestamp_layers(booklet)
                    booklet.set_toc(toc)
                    booklet.save(temp, garbage=3, deflate=True)
                    pages = len(booklet)
                digest = hashlib.sha256()
                with temp.open("rb") as pdf:
                    for block in iter(lambda: pdf.read(1024 * 1024), b""):
                        digest.update(block)
                size = temp.stat().st_size
                os.replace(temp, directory / filename)
                entry.update(file=filename, page_count=pages, size_bytes=size, sha256=digest.hexdigest(),
                             booklet_layers=1, booklet_signature=signature, booklet_pending=False, booklet_version=version, updated_at=round(time.time(), 1))
                _atomic_write_json(directory / "meta.json", entry)
                self._save_catalog(doc)
                self._prune_old_versions(directory, "course", {filename, prior})
                return entry
            finally:
                temp.unlink(missing_ok=True)

    def delete_course(self, course_id: str) -> bool:
        with self._lock:
            doc, _ = self.load_catalog()
            entry = doc["courses"].pop(course_id, None)
            if entry is None:
                return False
            self._save_catalog(doc)
            cdir = self.courses_dir / str(entry["safe_id"])
            if cdir.is_dir():
                for p in sorted(cdir.rglob("*"), reverse=True):
                    try:
                        p.unlink() if p.is_file() else p.rmdir()
                    except OSError:
                        pass
                try:
                    cdir.rmdir()
                except OSError:
                    pass
            return True

    # ── 客户端程序热更新包分发（仅分发 ~1-2 MB client.zip，原子切换 latest.json）──

    _VER_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]{0,47}$")
    _MAX_UPDATE_BYTES = 80 * 1024 * 1024

    def _validate_version(self, version: str) -> str:
        v = str(version or "").strip()
        if not self._VER_RE.fullmatch(v) or ".." in v:
            raise ValueError("版本号格式非法（仅允许字母、数字、点、横线与下划线）")
        return v

    def load_client_latest(self) -> tuple[dict[str, Any] | None, str]:
        with self._lock:
            if not self.latest_update_path.is_file():
                return None, ""
            raw = self.latest_update_path.read_bytes()
            etag = hashlib.sha256(raw).hexdigest()[:24]
            try:
                doc = json.loads(raw.decode("utf-8"))
                return (doc if isinstance(doc, dict) else None), etag
            except Exception:
                return None, ""

    def resolve_client_package(self, version: str) -> tuple[Path | None, dict[str, Any] | None]:
        try:
            v = self._validate_version(version)
        except ValueError:
            return None, None
        with self._lock:
            pkg = self.updates_dir / f"client-{v}.zip"
            if not pkg.is_file():
                return None, None
            latest, _ = self.load_client_latest()
            if latest and latest.get("version") == v and latest.get("sha256"):
                sha = str(latest["sha256"])
            else:
                h = hashlib.sha256()
                with pkg.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
                        h.update(chunk)
                sha = h.hexdigest()
            return pkg, {"version": v, "sha256": sha, "size": pkg.stat().st_size}

    def publish_client_package(
        self,
        version: str,
        stream,
        content_length: int,
        *,
        min_launcher: int = 1,
        notes: str = "",
        expected_sha256: str = "",
    ) -> dict[str, Any]:
        v = self._validate_version(version)
        if content_length <= 0:
            raise ValueError("请求体为空，需要提供有效的 Content-Length")
        if content_length > self._MAX_UPDATE_BYTES:
            raise OverflowError(f"更新包大小超过上限（最大 {self._MAX_UPDATE_BYTES // (1024 * 1024)} MB）")

        self.updates_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.updates_dir / f".upload-{v}.{os.getpid()}.{threading.get_ident()}.zip"
        try:
            written = 0
            h = hashlib.sha256()
            head = b""
            with tmp.open("wb") as out:
                remaining = content_length
                while remaining > 0:
                    chunk = stream.read(min(CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    if len(head) < 4:
                        head += chunk[: 4 - len(head)]
                    out.write(chunk)
                    h.update(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
                out.flush()
                os.fsync(out.fileno())
            if written != content_length:
                raise ValueError(f"更新包传输不完整（预期 {content_length} 字节，实收 {written} 字节）")
            if not head.startswith(b"PK"):
                raise ValueError("上传文件不是有效的 ZIP 压缩包")
            digest = h.hexdigest()
            if expected_sha256 and digest.lower() != expected_sha256.strip().lower():
                raise ValueError("SHA-256 校验失败，上传已拒绝")

            # 校验 ZIP 完整性、防 Zip Slip 路径穿越，并确认包含客户端入口
            with zipfile.ZipFile(tmp, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    raise ValueError(f"ZIP 文件损坏：{bad}")
                names = zf.namelist()
                if "client/launch_client.py" not in names:
                    raise ValueError("更新包缺少 client/launch_client.py")
                for n in names:
                    if n.startswith(("/", "\\")) or ".." in Path(n).parts or ":" in n:
                        raise ValueError(f"更新包包含非法路径：{n}")

            final_pkg = self.updates_dir / f"client-{v}.zip"
            with self._lock:
                os.replace(tmp, final_pkg)
                meta = {
                    "schema_version": 1,
                    "version": v,
                    "min_launcher": max(1, int(min_launcher or 1)),
                    "size": written,
                    "sha256": digest,
                    "url": f"/api/v1/client/packages/{urllib.parse.quote(v)}.zip",
                    "notes": str(notes or "").strip()[:1000],
                    "updated_at": round(time.time(), 1),
                }
                _atomic_write_json(self.latest_update_path, meta)
                # 保留最近 4 个版本的更新包，清理更早的旧包
                zips = sorted(
                    self.updates_dir.glob("client-*.zip"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for old in zips[4:]:
                    if old != final_pkg:
                        try:
                            old.unlink()
                        except OSError:
                            pass
                return meta
        finally:
            tmp.unlink(missing_ok=True)


def _parse_range(header: str, total_size: int) -> tuple[int, int] | None:
    """解析单段 HTTP Range: bytes=start-end；非法返回 None。"""
    m = re.match(r"^\s*bytes=(\d*)-(\d*)\s*$", header or "")
    if not m:
        return None
    s_raw, e_raw = m.group(1), m.group(2)
    if not s_raw and not e_raw:
        return None
    if not s_raw:
        suffix = int(e_raw)
        if suffix <= 0:
            return None
        start = max(0, total_size - suffix)
        end = total_size - 1
    else:
        start = int(s_raw)
        end = int(e_raw) if e_raw else total_size - 1
    if start >= total_size or start > end:
        return None
    return start, min(end, total_size - 1)


def make_handler(store: HubStore, *, read_token: str, admin_token: str, generated_token: str = ""):
    class HubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            if os.environ.get("HUB_QUIET", "0") != "1":
                super().log_message(fmt, *args)

        def _bearer(self) -> str:
            auth = self.headers.get("Authorization") or ""
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return ""

        def _role(self) -> str:
            tok = self._bearer()
            if admin_token and tok and hmac.compare_digest(tok, admin_token):
                return "admin"
            if generated_token and tok and hmac.compare_digest(tok, generated_token):
                return "generated"
            if read_token and tok and hmac.compare_digest(tok, read_token):
                return "read"
            if not read_token:
                # 未配置只读令牌：开放公开读（涵盖「仅管理员」与「双空」两种配置）；
                # 「双空」只给匿名读权限，绝不授予匿名管理（上传/删除）权限。
                return "read"
            return "none"

        def _send_json(self, obj: Any, status: int = 200, *, etag: str = "") -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            if self.close_connection:
                self.send_header("Connection", "close")
            if etag:
                self.send_header("ETag", f'"{etag}"')
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_pdf(self, pdf_path: Path, sha256: str, download_name: str) -> None:
            self._send_file(pdf_path, sha256, _safe_filename(download_name),
                            content_type="application/pdf", disposition="inline")

        def _send_file(self, file_path: Path, sha256: str, download_name: str,
                       *, content_type: str = "application/octet-stream",
                       disposition: str = "attachment") -> None:
            etag = f'"{sha256}"'
            inm = (self.headers.get("If-None-Match") or "").strip()
            if inm and (inm == etag or inm == sha256 or inm == f"W/{etag}"):
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            total = file_path.stat().st_size
            range_hdr = self.headers.get("Range")
            if_range = (self.headers.get("If-Range") or "").strip()
            use_range = bool(range_hdr)
            if use_range and if_range and if_range not in (etag, sha256):
                # 文件已更新，忽略旧 Range 直接返回完整新版
                use_range = False

            start, end = 0, total - 1
            status = HTTPStatus.OK
            if use_range:
                parsed = _parse_range(range_hdr or "", total)
                if parsed is None:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                start, end = parsed
                status = HTTPStatus.PARTIAL_CONTENT

            length = end - start + 1
            quoted_name = urllib.parse.quote(Path(download_name).name)
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", etag)
            self.send_header("X-Content-SHA256", sha256)
            self.send_header("Content-Disposition", f"{disposition}; filename*=UTF-8''{quoted_name}")
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
            self.send_header("Content-Length", str(length))
            self.end_headers()
            if self.command == "HEAD":
                return
            with file_path.open("rb") as fh:
                fh.seek(start)
                rem = length
                while rem > 0:
                    chunk = fh.read(min(CHUNK_SIZE, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)

        def do_HEAD(self) -> None:
            self.do_GET()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/api/v1/health":
                role = self._role()
                doc, _ = store.load_catalog()
                self._send_json({
                    "ok": True,
                    "hub_version": HUB_VERSION,
                    "role": role,
                    "courses_count": len(doc.get("courses") or {}),
                    "updated_at": doc.get("updated_at", 0),
                })
                return

            # 客户端强制更新检查与下载（免令牌公开只读，确保所有学生端始终可拉取更新）
            if path == "/api/v1/client/latest":
                latest, etag = store.load_client_latest()
                if not latest:
                    self._send_json({"error": "尚未发布客户端更新"}, 404)
                    return
                inm = (self.headers.get("If-None-Match") or "").strip()
                if inm and (inm == f'"{etag}"' or inm == etag):
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", f'"{etag}"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(latest, 200, etag=etag)
                return

            m_pkg = re.match(r"^/api/v1/client/packages/([^/]+)\.zip$", path)
            if m_pkg:
                ver = urllib.parse.unquote(m_pkg.group(1))
                pkg_path, meta = store.resolve_client_package(ver)
                if not pkg_path or not meta:
                    self._send_json({"error": "未找到该版本的客户端更新包"}, 404)
                    return
                self._send_file(pkg_path, str(meta["sha256"]), f"client-{meta['version']}.zip",
                                content_type="application/zip", disposition="attachment")
                return

            role = self._role()
            if role == "none":
                self._send_json({"error": "未授权：请配置有效的访问令牌"}, 401)
                return

            if path == "/api/v1/catalog":
                doc, etag = store.public_catalog()
                inm = (self.headers.get("If-None-Match") or "").strip()
                if inm and (inm == f'"{etag}"' or inm == etag):
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", f'"{etag}"')
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_json(doc, 200, etag=etag)
                return

            m_course = re.match(r"^/api/v1/courses/([^/]+)/pdf$", path)
            if m_course:
                if generated_token:
                    cid = urllib.parse.unquote(m_course.group(1))
                    doc, _ = store.load_catalog()
                    entry = store._public_course(doc["courses"].get(cid) or {})
                    if entry.get("file"):
                        pdf = store.courses_dir / entry["safe_id"] / entry["file"]
                        if pdf.is_file():
                            self._send_pdf(pdf, entry["sha256"], f"{entry.get('clean_name') or cid}.pdf")
                            return
                    self._send_json({"error": "课程合订本尚未生成"}, 404)
                    return
                self.close_connection = True
                self._send_json({"error": "已停用云端合订本，请按单讲访问"}, 410)
                return

            m_lec = re.match(r"^/api/v1/courses/([^/]+)/lectures/([^/]+)$", path)
            if m_lec:
                cid = urllib.parse.unquote(m_lec.group(1))
                lkey = urllib.parse.unquote(m_lec.group(2))
                pdf_path, lmeta = store.resolve_lecture_pdf(cid, lkey)
                if not pdf_path or not lmeta:
                    self._send_json({"error": "未找到该讲次的云端 PDF"}, 404)
                    return
                dl_name = f"{lmeta.get('date') or lkey}.pdf"
                self._send_pdf(pdf_path, str(lmeta["sha256"]), dl_name)
                return

            self._send_json({"error": "Not Found"}, 404)

        def _reject_upload(self, message: str, status: int) -> None:
            # Windows 若在请求正文尚未读完时关闭套接字，客户端可能只收到 RST。
            # 先发拒绝响应。只丢弃有明确长度的小包，不缓存、更不解析或落盘。
            self.close_connection = True
            self._send_json({"error": message}, status)
            length = _parse_int_header(self.headers.get("Content-Length"), 0)
            if 0 < length <= 65536 and not self.headers.get("Transfer-Encoding"):
                deadline = time.monotonic() + .2
                try:
                    while length and (left := deadline-time.monotonic()) > 0:
                        self.connection.settimeout(left)
                        part = self.rfile.read1(min(length, 8192))
                        if not part:
                            break
                        length -= len(part)
                except OSError:
                    pass

        def do_PUT(self) -> None:
            role = self._role()
            if role == "none":
                self._reject_upload("未授权", 401)
                return
            if role not in ("admin", "generated"):
                self._reject_upload("权限不足：当前令牌为只读权限，禁止上传", 403)
                return

            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            clen = _parse_int_header(self.headers.get("Content-Length"), 0)

            m_pkg = re.match(r"^/api/v1/client/packages/([^/]+)\.zip$", path)
            if m_pkg:
                if role != "admin":
                    self._reject_upload("权限不足：仅管理员可发布客户端更新", 403)
                    return
                ver = urllib.parse.unquote(m_pkg.group(1))
                try:
                    meta = store.publish_client_package(
                        ver,
                        self.rfile,
                        clen,
                        min_launcher=_parse_int_header(self.headers.get("X-Min-Launcher"), 1),
                        notes=_decode_header_val(self.headers.get("X-Release-Notes")),
                        expected_sha256=(self.headers.get("X-Content-SHA256") or "").strip(),
                    )
                except OverflowError as exc:
                    self._send_json({"error": str(exc)}, 413)
                    return
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                self._send_json({"ok": True, "release": meta}, 200)
                return

            m_course = re.match(r"^/api/v1/courses/([^/]+)/pdf$", path)
            if m_course:
                self.close_connection = True
                self._send_json({"error": "已停用云端合订本，请按单讲访问"}, 410)
                return

            m_lec = re.match(r"^/api/v1/courses/([^/]+)/lectures/([^/]+)$", path)
            if m_lec:
                cid = urllib.parse.unquote(m_lec.group(1))
                lkey = urllib.parse.unquote(m_lec.group(2))
                try:
                    lmeta = store.publish_lecture_pdf(
                        cid,
                        lkey,
                        self.rfile,
                        clen,
                        title=_decode_header_val(self.headers.get("X-Lecture-Title")),
                        date=_decode_header_val(self.headers.get("X-Lecture-Date")),
                        video_id=_decode_header_val(self.headers.get("X-Video-Id")),
                        teacher=_decode_header_val(self.headers.get("X-Course-Teacher")),
                        raw_name=_decode_header_val(self.headers.get("X-Course-Raw-Name")),
                        aliases=[v for v in _decode_header_val(self.headers.get("X-Course-Aliases")).split("|") if v],
                        clean_name=_decode_header_val(self.headers.get("X-Course-Name")),
                        term=_decode_header_val(self.headers.get("X-Course-Term")),
                        expected_sha256=(self.headers.get("X-Content-SHA256") or "").strip(),
                        contributor=_decode_header_val(self.headers.get("X-Contributor")) if role == "generated" else "",
                        replace_sha256=self.headers.get("X-Replace-SHA256", ""),
                        skip_existing_video=role == "generated" or self.headers.get("X-Skip-Existing-Video") == "1",
                    )
                except OverflowError as exc:
                    self._send_json({"error": str(exc)}, 413)
                    return
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, 400)
                    return
                self._send_json({"ok": True, "lecture": lmeta}, 200)
                return

            self._send_json({"error": "Not Found"}, 404)

        def do_POST(self) -> None:
            self.close_connection = True
            route = re.fullmatch(r"/api/v1/courses/([^/]+)/booklet", urllib.parse.urlsplit(self.path).path)
            if not route or not generated_token:
                self._send_json({"error": "Not Found"}, 404)
                return
            if self._role() not in ("admin", "generated"):
                self._send_json({"error": "权限不足：仅生成服务可归档合订本"}, 403)
                return
            try:
                course = store.build_booklet(urllib.parse.unquote(route.group(1)))
            except (ValueError, OSError, RuntimeError) as exc:
                self._send_json({"error": str(exc)}, 400)
                return
            except ImportError:
                self._send_json({"error": "讲义服务未安装 PyMuPDF"}, 503)
                return
            self._send_json({"ok": True, "course": store._public_course(course)})

        def do_DELETE(self) -> None:
            role = self._role()
            if role == "none":
                self._send_json({"error": "未授权"}, 401)
                return
            if role != "admin":
                self._send_json({"error": "权限不足：仅管理员可删除"}, 403)
                return
            parsed = urllib.parse.urlsplit(self.path)
            m_course = re.match(r"^/api/v1/courses/([^/]+)$", parsed.path)
            if not m_course:
                self._send_json({"error": "Not Found"}, 404)
                return
            cid = urllib.parse.unquote(m_course.group(1))
            deleted = store.delete_course(cid)
            if not deleted:
                self._send_json({"error": "课程不存在"}, 404)
                return
            self._send_json({"ok": True, "deleted": cid}, 200)

    return HubHandler


class LimitedThreadingHTTPServer(ThreadingHTTPServer):
    """带并发上限与连接空闲超时的 ThreadingHTTPServer。

    - 并发上限：每个连接都要先非阻塞获取一个许可才创建线程；满载时直接关闭新连接
      （不排队、不建线程，避免连接洪泛把内存/线程数打爆）。
    - 可靠释放：线程入口 `process_request_thread` 用 try/finally 归还许可，覆盖正常结束、
      处理异常与线程启动失败，杜绝许可泄漏。
    - 空闲超时：每连接 `settimeout(idle_timeout)`，HTTP keep-alive 空闲间隔超时后
      `BaseHTTPRequestHandler` 会关闭该连接并释放许可。
    """

    daemon_threads = True

    def __init__(self, server_address, handler_cls, *, max_workers: int = 64, idle_timeout: float = 30.0):
        if int(max_workers) <= 0:
            raise ValueError("max_workers 必须为正整数")
        try:
            idle_timeout = float(idle_timeout)
        except (TypeError, ValueError):
            raise ValueError("idle_timeout 必须为正的有限秒数") from None
        # math.isfinite 同时拒绝 nan / inf（nan 的比较恒为 False，会静默绕过 <= 0 校验）
        if not math.isfinite(idle_timeout) or idle_timeout <= 0:
            raise ValueError("idle_timeout 必须为正的有限秒数")
        self.max_workers = int(max_workers)
        self.idle_timeout = idle_timeout
        self._slots = threading.BoundedSemaphore(self.max_workers)
        self.active_workers = 0
        self.rejected_connections = 0
        self._worker_lock = threading.Lock()
        super().__init__(server_address, handler_cls)

    def process_request(self, request, client_address) -> None:
        # 非阻塞抢许可：抢不到说明已满载，立刻关闭新连接（不在 acceptor 里排队）
        if not self._slots.acquire(blocking=False):
            with self._worker_lock:
                self.rejected_connections += 1
            try:
                self.shutdown_request(request)
            except OSError:
                pass
            return
        # 许可已到手：先记账再碰 request，确保此后任何异常都能对称归还本连接的许可
        with self._worker_lock:
            self.active_workers += 1
        try:
            request.settimeout(self.idle_timeout)
            super().process_request(request, client_address)
        except BaseException:
            # settimeout 失败或建线程失败（如线程资源耗尽）也必须归还许可，否则永久泄漏
            self._release_slot()
            try:
                self.shutdown_request(request)
            except OSError:
                pass
            raise

    def _release_slot(self) -> None:
        with self._worker_lock:
            if self.active_workers > 0:
                self.active_workers -= 1
        try:
            self._slots.release()
        except ValueError:
            # BoundedSemaphore 超量释放：说明记账已错乱，不重复归还
            pass

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._release_slot()


def create_server(
    host: str,
    port: int,
    data_dir: Path,
    *,
    read_token: str = "",
    admin_token: str = "",
    max_mb: int = 500,
    max_workers: int = DEFAULT_MAX_WORKERS,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    generated_token: str = "",
) -> LimitedThreadingHTTPServer:
    read_token = (read_token or "").strip()
    admin_token = (admin_token or "").strip()
    # 读写令牌相同会让只读客户端也能上传/删除，直接拒绝启动（fail fast）
    if read_token and admin_token and hmac.compare_digest(read_token, admin_token):
        raise ValueError("HUB_READ_TOKEN 与 HUB_ADMIN_TOKEN 不得相同：只读令牌将获得管理员权限")
    if generated_token and generated_token in (read_token, admin_token):
        raise ValueError("生成服务令牌必须独立于读权限和管理员令牌")
    store = HubStore(data_dir, max_bytes=max_mb * 1024 * 1024)
    handler = make_handler(store, read_token=read_token, admin_token=admin_token, generated_token=generated_token)
    return LimitedThreadingHTTPServer(
        (host, port), handler, max_workers=max_workers, idle_timeout=idle_timeout,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 云主机 (0) 讲义分发服务")
    ap.add_argument("--host", default=os.environ.get("HUB_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("HUB_PORT", "8780")))
    ap.add_argument("--data-dir", default=os.environ.get("HUB_DATA_DIR", "/srv/lecture2tex_hub"))
    ap.add_argument("--read-token", default=os.environ.get("HUB_READ_TOKEN", ""))
    ap.add_argument("--admin-token", default=os.environ.get("HUB_ADMIN_TOKEN", ""))
    ap.add_argument("--max-mb", type=int, default=int(os.environ.get("HUB_MAX_MB", "500")))
    ap.add_argument("--max-workers", type=int,
                    default=int(os.environ.get("HUB_MAX_WORKERS", str(DEFAULT_MAX_WORKERS))))
    ap.add_argument("--idle-timeout", type=float,
                    default=float(os.environ.get("HUB_IDLE_TIMEOUT", str(DEFAULT_IDLE_TIMEOUT))))
    args = ap.parse_args(argv)
    if args.max_workers <= 0:
        ap.error("--max-workers 必须为正整数")
    if args.idle_timeout <= 0 or not math.isfinite(args.idle_timeout):
        ap.error("--idle-timeout 必须为正的有限秒数")

    try:
        srv = create_server(
            args.host,
            args.port,
            Path(args.data_dir),
            read_token=args.read_token.strip(),
            admin_token=args.admin_token.strip(),
            max_mb=args.max_mb,
            max_workers=args.max_workers,
            idle_timeout=args.idle_timeout,
            generated_token=os.environ.get("HUB_GENERATED_TOKEN", "").strip(),
        )
    except ValueError as exc:
        ap.error(str(exc))

    print(f"[cloud_hub] Lecture2Tex Hub v{HUB_VERSION} listening on http://{args.host}:{args.port} "
          f"(data={Path(args.data_dir).resolve()}, max_workers={args.max_workers}, "
          f"idle_timeout={args.idle_timeout:g}s)", flush=True)
    if not args.read_token.strip() and not args.admin_token.strip():
        print("[cloud_hub] 警告：未配置任何令牌，仅开放公开读，上传/删除已禁用。", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[cloud_hub] 正在退出...", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

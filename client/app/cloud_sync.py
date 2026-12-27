# -*- coding: utf-8 -*-
"""云主机 (0) 课程讲义 PDF 同步引擎（匹配、增量下载、断点续传、按课程串行发布）。

本地缓存与人工绑定统一存放在 `data/.lecture2tex/cloud_cache/`（不入 git）。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from . import config as cfgmod
from . import vault

_LOG = logging.getLogger(__name__)
_PREFETCH_LOCK = threading.Lock()
_PREFETCH_ACTIVE: set[str] = set()

_CATALOG_TTL = 20.0
_CATALOG_MEM_LOCK = threading.Lock()
_CATALOG_MEM: dict[str, Any] = {"url": "", "ts": 0.0, "etag": "", "data": None}

_PUBLISH_LOCKS_GUARD = threading.Lock()
_COURSE_PUBLISH_LOCKS: dict[str, threading.Lock] = {}
_DOWNLOAD_LOCKS = tuple(threading.Lock() for _ in range(64))

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

_ALIAS_MAP = {
    "信物": "信息科学中的物理学",
    "高代": "高等代数",
    "数分": "数学分析",
    "高数": "高等数学",
}


def _get_publish_lock(course_key: str) -> threading.Lock:
    with _PUBLISH_LOCKS_GUARD:
        lk = _COURSE_PUBLISH_LOCKS.get(course_key)
        if lk is None:
            lk = threading.Lock()
            _COURSE_PUBLISH_LOCKS[course_key] = lk
        return lk


@contextmanager
def _publish_lock(course_key: str):
    with _get_publish_lock(course_key):
        if os.name != "posix":
            yield
            return
        # WSL 下，CLI 和客户端 Worker 也可能同时发布同一门课。
        import fcntl

        lock_path = cache_root() / f"publish-{_safe_id(course_key)}.lock"
        with lock_path.open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip()).strip(".")
    if not s or ".." in s:
        return hashlib.sha1((raw or "x").encode("utf-8")).hexdigest()[:16]
    return s[:120]


def cache_root() -> Path:
    root = cfgmod.runtime_dir() / "cloud_cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _catalog_cache_path() -> Path:
    return cache_root() / "catalog.json"


def _bindings_path() -> Path:
    return cache_root() / "bindings.json"


def _atomic_write_json(path: Path, data: Any, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        if durable:
            stream.flush()
            os.fsync(stream.fileno())
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cloud_settings(cfg: dict[str, Any] | None = None, *, use_public_gateway: bool = True) -> dict[str, Any]:
    raw = (cfg if cfg is not None else cfgmod.load()).get("cloud_hub") or {}
    base_url = str(raw.get("base_url") or "").strip().rstrip("/")
    read_token = str(raw.get("read_token") or "").strip()
    admin_token = str(raw.get("admin_token") or "").strip()
    gateway_url = cfgmod.gateway_url() if use_public_gateway else ""
    if gateway_url:
        base_url = gateway_url
        read_token = admin_token = ""
        if cfgmod.hosted_service():
            private_read = os.environ.get("L2T_HUB_READ_URL", "").strip().rstrip("/")
            if not private_read or private_read == gateway_url:
                raise ValueError("阅读服务需要独立的内部 Hub 地址")
            base_url = private_read
            read_token = os.environ.get("L2T_HUB_READ_TOKEN", "").strip()
    enabled = bool(base_url) and bool(gateway_url or raw.get("enabled", False))
    return {
        "enabled": enabled,
        "base_url": base_url,
        "read_token": read_token,
        "admin_token": admin_token,
        "managed": bool(gateway_url),
        "student": bool(gateway_url) and not cfgmod.hosted_service(),
        "auto_publish": not cfgmod.hosted_service() and bool(gateway_url or raw.get("auto_publish")),
        "include_lectures": True,
        "timeout": max(5, int(raw.get("timeout") or 30)),
    }


def _auth_token(settings: dict[str, Any], *, require_admin: bool = False) -> str:
    """挑选请求令牌。

    - 普通读（目录/健康检查/下载）优先只读令牌，避免把管理员令牌发到只读请求上；
      仅在未配置只读令牌时兼容仅管理员配置（用管理员令牌读）。
    - 发布/删除（require_admin=True）只使用管理员令牌，绝不降级为只读令牌。
    """
    if require_admin:
        return settings["admin_token"]
    return settings["read_token"] or settings["admin_token"]


def _admin_auth_token(settings: dict[str, Any]) -> str:
    """发布前取管理员令牌；未配置时给出明确错误，不静默降级。"""
    token = settings["admin_token"]
    if not token:
        raise RuntimeError("未填写管理员发布密钥（admin_token），当前为只读客户端")
    return token


def _http_open(req: urllib.request.Request, timeout: int):
    from gateway_access import gateway_for, open_request
    if gateway_for(req.full_url):
        return open_request(req, timeout)
    auth = req.headers.pop("Authorization", "")
    if auth:
        req.add_unredirected_header("Authorization", auth)
    # 对内网地址和 loopback 绕过系统代理。
    host = urllib.parse.urlsplit(req.full_url).hostname or ""
    if req.full_url.startswith(cfgmod.STUDENT_GATEWAY + "/"):
        context = ssl.create_default_context(cafile=str(cfgmod.GATEWAY_CERT))
        return urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                           urllib.request.HTTPSHandler(context=context)).open(req, timeout=timeout)
    if host in ("127.0.0.1", "localhost") or host.startswith(("10.", "192.168.", "172.")):
        return _NO_PROXY_OPENER.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _norm_course_name(name: str) -> str:
    s = (name or "").strip()
    s = re.sub(r"^\s*[A-Za-z0-9*._]+(?:-[A-Za-z0-9*._]+)+\s*[:：]\s*", "", s)
    s = re.sub(r"[（(]\s*\d{2,4}\s*[-–—]\s*\d{2,4}[^)）]*[)）]", "", s)
    # 罗马数字/全角括号归一化
    s = s.replace("Ⅰ", "1").replace("Ⅱ", "2").replace("Ⅲ", "3").replace("I", "1")
    s = re.sub(r"[\s()（）【】\[\]_\-·•]+", "", s).lower()
    return s


def _norm_term(term: str) -> str:
    text = re.sub(r"\s+", "", (term or "").strip()).lower()
    parsed = re.fullmatch(r"(\d{2}|\d{4})[-–—/](\d{2}|\d{4})(?:学年)?(?:[-–—/]|第)?([12一二])(?:学期)?", text)
    if parsed:
        start, end, semester = parsed.groups()
        return f"{start[-2:]}-{end[-2:]}-" + {"一": "1", "二": "2"}.get(semester, semester)
    return text


def load_bindings() -> dict[str, str]:
    p = _bindings_path()
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in doc.items() if k and v} if isinstance(doc, dict) else {}
    except Exception:
        return {}


def save_binding(local_pku_course_id: str, remote_course_id: str) -> dict[str, str]:
    bindings = load_bindings()
    key = (local_pku_course_id or "").strip()
    val = (remote_course_id or "").strip()
    if not key:
        raise ValueError("缺少本地课程 ID")
    if not val:
        bindings.pop(key, None)
    else:
        bindings[key] = val
    _atomic_write_json(_bindings_path(), bindings)
    return bindings


def test_connection(cfg: dict[str, Any] | None = None, *, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    s = cloud_settings(cfg)
    if overrides and not s["managed"]:
        for k in ("base_url", "read_token", "admin_token", "timeout"):
            if k in overrides and overrides[k] is not None:
                val = overrides[k]
                s[k] = str(val).strip().rstrip("/") if k == "base_url" else (str(val).strip() if "token" in k else int(val))
    if not s["base_url"]:
        return {"ok": False, "error": "请先配置讲义服务入口"}

    token = _auth_token(s, require_admin=False)
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    route = "/healthz" if s["student"] else "/api/v1/health"
    req = urllib.request.Request(s["base_url"] + route, headers=headers, method="GET")
    try:
        with _http_open(req, timeout=min(15, s["timeout"])) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return {
                "ok": bool(body.get("ok", True)),
                "hub_version": body.get("hub_version", ""),
                "role": body.get("role", "none"),
                "courses_count": int(body.get("courses_count") or 0),
                "updated_at": body.get("updated_at", 0),
            }
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"云主机返回 HTTP {exc.code}"}
    except Exception as exc:
        return {"ok": False, "error": f"无法连接云主机：{exc}"}


def fetch_catalog(cfg: dict[str, Any] | None = None, *, force: bool = False, cache_only: bool = False,
                  use_public_gateway: bool = True) -> dict[str, Any]:
    """拉取云端目录（带 ETag 304 与本地磁盘快照降级）。"""
    s = cloud_settings(cfg, use_public_gateway=use_public_gateway)
    if not s["enabled"]:
        return {"online": False, "enabled": False, "courses": {}, "updated_at": 0}

    now = time.time()
    with _CATALOG_MEM_LOCK:
        if (not force and _CATALOG_MEM["url"] == s["base_url"]
                and _CATALOG_MEM["data"] is not None
                and (now - _CATALOG_MEM["ts"]) < _CATALOG_TTL):
            return dict(_CATALOG_MEM["data"])
        known_etag = _CATALOG_MEM["etag"] if _CATALOG_MEM["url"] == s["base_url"] else ""

    cached_doc: dict[str, Any] | None = None
    cpath = _catalog_cache_path()
    if cpath.is_file():
        try:
            cached_doc = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            cached_doc = None

    if cache_only:
        return cached_doc or {}

    token = _auth_token(s, require_admin=False)
    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if known_etag and cached_doc is not None:
        headers["If-None-Match"] = f'"{known_etag}"'

    route = "/api/cloud/catalog" if s["student"] else "/api/v1/catalog"
    if s["student"] and force:
        route += "?force=1"
    req = urllib.request.Request(s["base_url"] + route, headers=headers, method="GET")
    try:
        with _http_open(req, timeout=min(4, s["timeout"])) as resp:
            raw = resp.read()
            etag = (resp.headers.get("ETag") or "").strip().strip('"')
            doc = json.loads(raw.decode("utf-8"))
            if s["student"] and not doc.get("online"):
                raise OSError("讲义服务暂时离线")
            if not isinstance(doc.get("courses"), dict):
                doc["courses"] = {}
            _atomic_write_json(cpath, doc)
            result = {"online": True, "enabled": True, "courses": doc["courses"],
                      "updated_at": doc.get("updated_at", 0), "etag": etag}
            with _CATALOG_MEM_LOCK:
                _CATALOG_MEM.update({"url": s["base_url"], "ts": now, "etag": etag, "data": result})
            return dict(result)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 304 and cached_doc is not None:
            result = {"online": True, "enabled": True, "courses": cached_doc.get("courses") or {},
                      "updated_at": cached_doc.get("updated_at", 0), "etag": known_etag}
            with _CATALOG_MEM_LOCK:
                _CATALOG_MEM.update({"url": s["base_url"], "ts": now, "etag": known_etag, "data": result})
            return dict(result)
        err = f"HTTP {exc.code}"
    except Exception as exc:
        err = str(exc)

    # 断网或服务端异常时回退本地磁盘快照，并短暂记住离线态避免页面每次卡顿等待超时
    fallback = (
        {"online": False, "enabled": True, "courses": cached_doc.get("courses") or {},
         "updated_at": cached_doc.get("updated_at", 0), "error": err, "from_cache": True}
        if cached_doc is not None
        else {"online": False, "enabled": True, "courses": {}, "updated_at": 0, "error": err}
    )
    with _CATALOG_MEM_LOCK:
        _CATALOG_MEM.update({"url": s["base_url"], "ts": now, "etag": known_etag, "data": fallback})
    return dict(fallback)


def _local_course_cache_dir(remote_course_id: str) -> Path:
    return cache_root() / "courses" / _safe_id(remote_course_id)


def _cached_lecture_state(remote_course_id: str, lecture_key: str, remote_sha256: str) -> dict[str, Any]:
    safe_lkey = _safe_id(lecture_key)
    ldir = _local_course_cache_dir(remote_course_id) / "lectures"
    pdf_p = ldir / f"{safe_lkey}.pdf"
    meta_p = ldir / f"{safe_lkey}.meta.json"
    cached_sha = ""
    if meta_p.is_file():
        try:
            cached_sha = str(json.loads(meta_p.read_text(encoding="utf-8")).get("sha256") or "")
        except Exception:
            cached_sha = ""
    has_pdf = pdf_p.is_file() and pdf_p.stat().st_size > 0
    return {
        "cached": has_pdf,
        "up_to_date": bool(has_pdf and remote_sha256 and cached_sha == remote_sha256),
        "local_path": str(pdf_p) if has_pdf else "",
    }


def _pack_lecture_list(remote_course_id: str, lectures_map: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_k, lm in (lectures_map or {}).items():
        if not isinstance(lm, dict):
            continue
        lkey = str(lm.get("lecture_key") or raw_k or "").strip()
        if not lkey:
            continue
        sha = str(lm.get("sha256") or "")
        size_b = int(lm.get("size_bytes") or 0)
        lstate = _cached_lecture_state(remote_course_id, lkey, sha)
        out.append({
            **lm,
            "remote_course_id": remote_course_id,
            "lecture_key": lkey,
            "size_kb": max(1, round(size_b / 1024)) if size_b else 0,
            "pdf_url": f"/api/cloud/pdf/{urllib.parse.quote(remote_course_id, safe='')}/lectures/{urllib.parse.quote(_safe_id(lkey), safe='')}",
            **lstate,
        })
    return out


def _norm_teacher(t: str) -> str:
    s = (t or "").strip()
    return s.rstrip("等").strip()


def match_course(
    pku_course_id: str,
    clean_name: str,
    catalog_courses: dict[str, dict[str, Any]],
    *,
    term: str = "",
    teacher: str = "",
) -> dict[str, Any]:
    """按严格规则匹配云端课程：
    1. 人工绑定优先；
    2. 精确匹配 pku_course_id（同班精确命中）；
    3. 归一化课程名/别名 + term + 任课老师严格匹配；
       - 不同老师/平行班绝不自动跨班匹配，返回 ambiguous（reason=different_teacher）由用户主动选择；
       - 无老师信息时，仅候选唯一且无老师冲突才自动匹配，否则返回 ambiguous。
    """
    cid = (pku_course_id or "").strip()
    bindings = load_bindings()

    def _pack(entry: dict[str, Any], match_type: str) -> dict[str, Any]:
        rcid = str(entry.get("pku_course_id") or "")
        sha = str(entry.get("sha256") or "")
        lectures = _pack_lecture_list(rcid, entry.get("lectures") or {})
        return {
            "available": bool(lectures),
            "match_status": "matched",
            "match_type": match_type,
            "remote_course_id": rcid,
            "clean_name": entry.get("clean_name") or rcid,
            "term": entry.get("term") or "",
            "teacher": entry.get("teacher") or "",
            "version": int(entry.get("version") or 0),
            "sha256": sha,
            "size_bytes": int(entry.get("size_bytes") or 0),
            "page_count": int(entry.get("page_count") or 0),
            "lecture_count": int(entry.get("lecture_count") or 0),
            "updated_at": entry.get("updated_at") or 0,
            "lectures": lectures,
            "booklet_url": f"/api/cloud/pdf/{urllib.parse.quote(rcid, safe='')}" if entry.get("booklet_signature") else "",
            "update_available": any(x["cached"] and not x["up_to_date"] for x in lectures),
        }

    def _ambiguous(entries: list[dict[str, Any]], reason: str = "multiple") -> dict[str, Any]:
        return {
            "available": False,
            "match_status": "ambiguous",
            "reason": reason,
            "candidates": [
                {
                    "remote_course_id": str(e.get("pku_course_id") or ""),
                    "clean_name": str(e.get("clean_name") or ""),
                    "term": str(e.get("term") or ""),
                    "teacher": str(e.get("teacher") or ""),
                    "version": int(e.get("version") or 0),
                    "lecture_count": int(e.get("lecture_count") or 0),
                    "updated_at": e.get("updated_at") or 0,
                }
                for e in entries
            ],
        }

    # 1. 人工绑定
    if cid and cid in bindings:
        bound_id = bindings[cid]
        if bound_id in catalog_courses:
            return _pack(catalog_courses[bound_id], "manual_binding")

    # 2. 精确匹配 pku_course_id（同班）
    if cid and cid in catalog_courses:
        return _pack(catalog_courses[cid], "exact_id")

    # 3. 归一化课程名/别名候选收集
    norm_target = _norm_course_name(clean_name)
    alias_expanded = _norm_course_name(_ALIAS_MAP.get(clean_name.strip(), ""))
    target_keys = {k for k in (norm_target, alias_expanded) if k}
    if not target_keys:
        return {"available": False, "match_status": "none"}

    name_matches: list[dict[str, Any]] = []
    for entry in catalog_courses.values():
        names = [str(entry.get("clean_name") or ""), str(entry.get("raw_name") or "")]
        names.extend(str(a) for a in (entry.get("aliases") or []))
        entry_keys = set()
        for nm in names:
            nk = _norm_course_name(nm)
            if nk:
                entry_keys.add(nk)
            ak = _norm_course_name(_ALIAS_MAP.get(nm.strip(), ""))
            if ak:
                entry_keys.add(ak)
        if target_keys & entry_keys:
            name_matches.append(entry)

    if not name_matches:
        return {"available": False, "match_status": "none"}

    norm_t = _norm_term(term)
    if norm_t:
        term_hits = [e for e in name_matches if _norm_term(str(e.get("term") or "")) == norm_t]
        if term_hits:
            name_matches = term_hits
        else:
            # 老目录可能没有学期，只允许缺失值兜底。明确的历史课程不能靠同名同教师自动绑定。
            unknown = [e for e in name_matches if not _norm_term(str(e.get("term") or ""))]
            if not unknown:
                return _ambiguous(name_matches, reason="different_term")
            name_matches = unknown

    # 4. 严格按任课老师过滤：绝不自动跨班匹配不同老师的平行班
    local_teacher = _norm_teacher(teacher)
    if local_teacher:
        teacher_hits = [
            e for e in name_matches
            if _norm_teacher(str(e.get("teacher") or "")) == local_teacher
        ]
        if len(teacher_hits) == 1:
            return _pack(teacher_hits[0], "name_and_teacher")
        if len(teacher_hits) > 1:
            return _ambiguous(teacher_hits, reason="multiple")
        # 云端仅有其他老师的平行班：不自动匹配，返回候选供用户主动选择
        return _ambiguous(name_matches, reason="different_teacher")

    # 本地课程无老师信息时：仅当唯一候选且云端也无冲突老师标识才自动匹配
    if len(name_matches) == 1:
        only = name_matches[0]
        if _norm_teacher(str(only.get("teacher") or "")):
            return _ambiguous(name_matches, reason="different_teacher")
        return _pack(only, "name_and_term" if norm_t else "unique_name")

    return _ambiguous(name_matches, reason="multiple")


def _download_with_resume(
    url: str, target_path: Path, meta_path: Path, *, token: str,
    expected_sha256: str, timeout: int, force: bool = False,
) -> dict[str, Any]:
    # 后台预取和用户点开同一讲时，共用的临时文件只能由一个下载者写入。
    with _DOWNLOAD_LOCKS[hash(target_path) % len(_DOWNLOAD_LOCKS)]:
        return _download_locked(url, target_path, meta_path, token=token,
                                expected_sha256=expected_sha256, timeout=timeout, force=force)


def _download_locked(
    url: str,
    target_path: Path,
    meta_path: Path,
    *,
    token: str,
    expected_sha256: str,
    timeout: int,
    force: bool = False,
) -> dict[str, Any]:
    """支持 ETag 增量检查 + Range 断点续传 + SHA-256 校验后原子替换旧缓存。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    cached_sha = ""
    if meta_path.is_file():
        try:
            cached_sha = str(json.loads(meta_path.read_text(encoding="utf-8")).get("sha256") or "")
        except Exception:
            cached_sha = ""

    try:
        valid_cache = bool(cached_sha and target_path.is_file() and _sha256_file(target_path) == cached_sha)
    except OSError:
        valid_cache = False
    expected_sha256 = expected_sha256.lower()
    if not force and valid_cache and expected_sha256 and cached_sha == expected_sha256:
        return {"path": target_path, "sha256": cached_sha, "from_cache": True}

    part_path = target_path.with_suffix(".pdf.part")
    part_etag_path = target_path.with_suffix(".pdf.part.etag")
    resume_offset = 0
    part_etag = ""
    if part_path.is_file() and part_etag_path.is_file():
        try:
            part_etag = part_etag_path.read_text(encoding="utf-8").strip().strip('"')
        except OSError:
            part_etag = ""
        if part_etag and (not expected_sha256 or part_etag == expected_sha256):
            resume_offset = part_path.stat().st_size
        else:
            part_path.unlink(missing_ok=True)
            part_etag_path.unlink(missing_ok=True)

    headers: dict[str, str] = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if valid_cache and not resume_offset and (not expected_sha256 or cached_sha == expected_sha256):
        headers["If-None-Match"] = f'"{cached_sha}"'
    if resume_offset > 0:
        headers["Range"] = f"bytes={resume_offset}-"
        if part_etag:
            headers["If-Range"] = f'"{part_etag}"'

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _http_open(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            remote_etag = (resp.headers.get("ETag") or "").strip().strip('"')
            remote_sha = (resp.headers.get("X-Content-SHA256") or remote_etag or expected_sha256).strip().strip('"')
            if status == 206 and resume_offset > 0:
                mode = "ab"
            else:
                mode = "wb"
                resume_offset = 0
            if remote_sha:
                part_etag_path.write_text(remote_sha, encoding="utf-8")
            with part_path.open(mode) as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                fh.flush()
                os.fsync(fh.fileno())
                length = resp.headers.get("Content-Length")
                if length is not None and fh.tell() - resume_offset != int(length):
                    raise IOError("下载中断，已保留临时文件供续传")
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 304 and valid_cache and (not expected_sha256 or cached_sha == expected_sha256):
            return {"path": target_path, "sha256": cached_sha, "from_cache": True}
        if exc.code == 416 and resume_offset:
            # Range 越界，清理 .part 退回整文件重下一次
            part_path.unlink(missing_ok=True)
            part_etag_path.unlink(missing_ok=True)
            return _download_locked(
                url, target_path, meta_path,
                token=token, expected_sha256=expected_sha256, timeout=timeout, force=force,
            )
        if valid_cache:
            return {"path": target_path, "sha256": cached_sha, "from_cache": True, "stale_fallback": True, "error": f"HTTP {exc.code}"}
        raise RuntimeError(f"下载云端 PDF 失败（HTTP {exc.code}）") from exc
    except Exception as exc:
        # 下载中断：保留 .part 供下次 Range 续传；若有旧版缓存则直接降级返回旧版
        if valid_cache:
            return {"path": target_path, "sha256": cached_sha, "from_cache": True, "stale_fallback": True, "error": str(exc)}
        raise RuntimeError(f"下载云端 PDF 失败：{exc}") from exc

    # 校验魔数 + SHA-256，全部通过后才原子替换旧缓存
    with part_path.open("rb") as fh:
        magic = fh.read(5)
    if magic != b"%PDF-":
        part_path.unlink(missing_ok=True)
        part_etag_path.unlink(missing_ok=True)
        if valid_cache:
            return {"path": target_path, "sha256": cached_sha, "from_cache": True, "stale_fallback": True, "error": "云端文件不是有效 PDF"}
        raise RuntimeError("下载的云端文件不是有效的 PDF")

    actual_sha = _sha256_file(part_path)
    # 请求的版本由目录确定。网关返回的其他版本即使自带有效摘要，也不能替换本版。
    want_sha = (expected_sha256 or remote_sha).lower()
    if want_sha and actual_sha.lower() != want_sha:
        part_path.unlink(missing_ok=True)
        part_etag_path.unlink(missing_ok=True)
        if valid_cache:
            return {"path": target_path, "sha256": cached_sha, "from_cache": True, "stale_fallback": True, "error": "SHA-256 校验不匹配"}
        raise RuntimeError(f"云端 PDF SHA-256 校验失败（期望 {want_sha[:12]}，实际 {actual_sha[:12]}）")

    os.replace(part_path, target_path)
    part_etag_path.unlink(missing_ok=True)
    _atomic_write_json(meta_path, {"sha256": actual_sha, "updated_at": round(time.time(), 1)})
    return {"path": target_path, "sha256": actual_sha, "from_cache": False}


def pull_course_pdf(
    cfg: dict[str, Any] | None,
    remote_course_id: str,
    *,
    force: bool = False,
    include_lectures: bool = True,
) -> dict[str, Any]:
    """按课程批量同步单讲，不再请求合订本。"""
    if not include_lectures:
        raise ValueError("云端仅提供单讲讲义")
    cat = fetch_catalog(cfg, force=force)
    entry = (cat.get("courses") or {}).get(remote_course_id) or {}
    if not entry.get("lectures"):
        raise RuntimeError("未找到云端单讲讲义")
    synced_lectures = 0
    cached_lectures = 0
    lecture_errors: list[str] = []
    lectures_map = entry.get("lectures") or {}
    for raw_k, lm in lectures_map.items():
        lkey = str((lm or {}).get("lecture_key") or raw_k or "").strip()
        if not lkey:
            continue
        try:
            lr = pull_lecture_pdf(cfg, remote_course_id, lkey, force=force, catalog=cat)
            if lr.get("stale_fallback"):
                lecture_errors.append(f"{lkey}: 云端刷新失败，保留已有缓存")
            elif lr.get("from_cache"):
                cached_lectures += 1
            else:
                synced_lectures += 1
        except Exception as exc:
            lecture_errors.append(f"{lkey}: {exc}")
    return {
        "ok": not lecture_errors, "remote_course_id": remote_course_id,
        "synced_lectures": synced_lectures, "cached_lectures": cached_lectures,
        "total_lectures": len(lectures_map), "lecture_errors": lecture_errors,
    }


def pull_booklet(cfg: dict[str, Any], course_id: str) -> Path | None:
    settings = cloud_settings(cfg)
    entry = (fetch_catalog(cfg).get("courses") or {}).get(course_id) or {}
    if not entry.get("booklet_signature"):
        return None
    cache = _local_course_cache_dir(course_id)
    url = f"{settings['base_url']}/api/v1/courses/{urllib.parse.quote(course_id, safe='')}/pdf"
    if settings["student"]:
        url = f"{settings['base_url']}/api/cloud/pdf/{urllib.parse.quote(course_id, safe='')}"
    result = _download_with_resume(url, cache / "booklet.pdf", cache / "booklet.meta.json",
                                   token=_auth_token(settings), expected_sha256=entry["sha256"],
                                   timeout=max(60, settings["timeout"]))
    return result["path"]


def pull_lecture_pdf(
    cfg: dict[str, Any] | None,
    remote_course_id: str,
    lecture_key: str,
    *,
    force: bool = False,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    s = cloud_settings(cfg)
    if not s["enabled"]:
        raise RuntimeError("未启用云主机同步")
    cat = catalog if catalog is not None else fetch_catalog(cfg, force=force)
    entry = (cat.get("courses") or {}).get(remote_course_id) or {}
    lmeta = (entry.get("lectures") or {}).get(_safe_id(lecture_key)) or {}
    expected_sha = str(lmeta.get("sha256") or "")
    ldir = _local_course_cache_dir(remote_course_id) / "lectures"
    safe_lkey = _safe_id(lecture_key)
    url = (f"{s['base_url']}/api/v1/courses/{urllib.parse.quote(remote_course_id, safe='')}"
           f"/lectures/{urllib.parse.quote(safe_lkey, safe='')}")
    if s["student"]:
        url = f"{s['base_url']}/api/cloud/pdf/{urllib.parse.quote(remote_course_id, safe='')}/lectures/{safe_lkey}"
    res = _download_with_resume(
        url,
        ldir / f"{safe_lkey}.pdf",
        ldir / f"{safe_lkey}.meta.json",
        token=_auth_token(s, require_admin=False),
        expected_sha256=expected_sha,
        force=force,
        timeout=max(60, s["timeout"]),
    )
    return {
        "ok": not res.get("stale_fallback"),
        "stale_fallback": bool(res.get("stale_fallback")),
        **({"error": "云端刷新失败，保留已有缓存"} if res.get("stale_fallback") else {}),
        "remote_course_id": remote_course_id,
        "lecture_key": safe_lkey,
        "path": str(res["path"]),
        "sha256": res["sha256"],
        "from_cache": bool(res.get("from_cache")),
        "pdf_url": f"/api/cloud/pdf/{urllib.parse.quote(remote_course_id, safe='')}/lectures/{urllib.parse.quote(safe_lkey, safe='')}",
    }


class _PublicationBlocked(RuntimeError):
    """版本、归属或质量不合格，重发同一文件也无法修复。"""


def _put_pdf_file(url: str, pdf_path: Path, *, admin_token: str, extra_headers: dict[str, str],
                  timeout: int, expected_sha: str = "") -> dict[str, Any]:
    data = pdf_path.read_bytes()
    if expected_sha and hashlib.sha256(data).hexdigest() != expected_sha:
        raise _PublicationBlocked("本地 PDF 已变化，停止补传")
    return _put_pdf(url, data, admin_token=admin_token, extra_headers=extra_headers, timeout=timeout)


def _put_pdf(url: str, data: bytes, *, admin_token: str, extra_headers: dict[str, str], timeout: int) -> dict[str, Any]:
    sha = hashlib.sha256(data).hexdigest()
    headers = {
        **({"Authorization": f"Bearer {admin_token}"} if admin_token else {}),
        "Content-Type": "application/pdf",
        "Content-Length": str(len(data)),
        "X-Content-SHA256": sha,
        **extra_headers,
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="PUT")
    try:
        with _http_open(req, timeout=max(120, timeout)) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")[:300]
            try:
                parsed = json.loads(raw)
                detail = str(parsed.get("error") or raw)
            except Exception:
                detail = raw
        except Exception:
            pass
        raise RuntimeError(f"上传失败（HTTP {exc.code}）：{detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"无法连接云主机上传 PDF：{exc}") from exc


def _rebuild_booklet(base_url: str, course_id: str, token: str, timeout: int) -> dict[str, Any]:
    url = f"{base_url}/api/v1/courses/{urllib.parse.quote(course_id, safe='')}/booklet"
    request = urllib.request.Request(url, data=b"", method="POST", headers={"Authorization": f"Bearer {token}"})
    with _http_open(request, timeout=max(120, timeout)) as reply:
        return json.load(reply)["course"]


_ARCHIVING: set[str] = set()


TEX_LIMIT = 1024 * 1024


def clean_tex(text):
    """仅分享讲义正文，丢弃导言、注释、图片路径和外部引用。"""
    body = text.split(r"\begin{document}", 1)[-1].split(r"\end{document}", 1)[0]
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)
    body = re.sub(r"\\(?:includegraphics|input|include|url|href|hypertarget)\*?(?:\[[^\]]*\])?\{[^{}]*\}", "", body)
    body = re.sub(r"\\(?:tsmarkcopy|tsmark)\{[^{}]*\}", "", body)
    return "\n".join(line.strip() for line in body.splitlines() if line.strip()
                     and not re.search(r"(?i)(?:[a-z]:[\\/]|/(?:home|mnt|Users|tmp)/|https?://|sk-[\w-]{12,}|l2t_[a-z]_[\w-]{12,}|api[_-]?key\s*=)", line))


def fetch_tex(pdf):
    s = cloud_settings()
    if not s["student"]:
        return ""
    digest = _sha256_file(pdf)
    path = cache_root() / "sources" / (digest + ".tex")
    if path.is_file():
        return path.read_text(encoding="utf8")
    try:
        req = urllib.request.Request(s["base_url"] + "/api/cloud/tex/" + digest)
        with _http_open(req, timeout=10) as resp:
            data = resp.read(TEX_LIMIT + 1)
            if len(data) > TEX_LIMIT or hashlib.sha256(data).hexdigest() != resp.headers.get("X-Content-SHA256"):
                return ""
        text = data.decode("utf8")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return text
    except (OSError, ValueError, RuntimeError):
        return ""


def _publish_sources(lecs, bindings, course, url, timeout, *, retry=None):
    rows = {r.get("video_id"): r for r in (course.get("lectures") or {}).values()}
    uploaded = failed = 0
    for lec in lecs:
        vid = bindings[lec["id"]]
        row = rows.get(vid)
        if not row or row.get("has_tex") or row.get("needs_replacement"):
            continue
        folder = vault.resolve_lecture_dir(lec["id"])
        if not folder or not (folder / "notes.tex").is_file():
            continue
        try:
            pdf = vault.find_built_pdf(folder)
            if not pdf or _sha256_file(pdf) != row.get("sha256"):
                continue
            raw = (folder / "notes.tex").read_bytes()
            if retry and (hashlib.sha256(raw).hexdigest() != retry["tex"]
                          or row.get("sha256") != retry["pdf"] or vid != retry["video"]):
                raise _PublicationBlocked("本地源码或版本已变化，停止补传")
            data = clean_tex(raw.decode("utf8")).encode()
            if not 0 < len(data) <= TEX_LIMIT:
                raise ValueError
            result = _put_pdf(url + "/tex", data, admin_token="", timeout=timeout, extra_headers={
                "Content-Type": "application/x-tex", "X-Video-Id": urllib.parse.quote(vid),
                "X-PDF-SHA256": row["sha256"]})
            if not result.get("ok"):
                raise RuntimeError("讲义源码未确认接收")
            uploaded += int(not result.get("skipped_existing"))
        except _PublicationBlocked:
            raise
        except (RuntimeError, OSError, ValueError):
            failed += 1
            print("[cloud] 讲义源码未上传，下次同步重试", flush=True)
    return uploaded, failed


def _retry_identity(folder: Path, cid: str, gateway: str) -> dict | None:
    """仅为库内已绑定的本地成稿创建凭据。记录讲次 ID 和摘要，不保存正文或认证信息。"""
    from . import pku_sync

    if not gateway or not re.fullmatch(r"_[0-9]{1,28}_[0-9]{1,12}", cid):
        return None
    folder = folder.resolve()
    if folder.parent.parent != vault.vault_root().resolve():
        return None
    lid = f"{folder.parent.name}__{folder.name}"
    if vault.resolve_lecture_dir(lid) != folder:
        return None
    rec = pku_sync.load_course_record(cid)
    if rec.get("local_course") != folder.parent.name:
        return None
    vid = pku_sync.publishable_lectures(cid, rec, [{"id": lid, "has_pdf": True}]).get(lid)
    if not vid or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", vid):
        return None
    meta_path = folder / "pku_meta.json"
    if not meta_path.is_file() or meta_path.resolve().parent != folder:
        return None
    meta = json.loads(meta_path.read_text("utf8"))
    if not isinstance(meta, dict) or meta.get("video_id") != vid or meta.get("pku_course_id") != cid:
        return None
    pdf = vault.find_built_pdf(folder)
    tex = folder / "notes.tex"
    if (not pdf or vault._find_pdf(folder) != pdf or not pdf.resolve().is_relative_to(folder)
            or not 5 <= pdf.stat().st_size <= 32 * 1024 * 1024
            or tex.resolve().parent != folder or vault.writing_failed(folder)
            or (folder / ".publication-pending").exists()):
        return None
    return {"gateway": hashlib.sha256(gateway.encode()).hexdigest(), "course": cid,
            "lecture": lid, "video": vid, "pdf": _sha256_file(pdf),
            "tex": _sha256_file(tex) if tex.is_file() else ""}


def _retry_path(identity: dict) -> Path:
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return cache_root() / "failed_publications" / (key + ".json")


def _retry_failed_publications(cfg: dict) -> None:
    """每次启动只重试一次有失败记录的单讲。正常退出或断网不会丢失待补传记录。"""
    settings = cloud_settings(cfg)
    if not settings["student"] or not settings["auto_publish"]:
        return
    try:
        markers = list((cache_root() / "failed_publications").glob("*.json"))
    except OSError:
        _LOG.warning("无法读取本机补传记录")
        return
    for marker in markers:
        try:
            saved = json.loads(marker.read_text("utf8"))
            if not isinstance(saved, dict) or _retry_path(saved) != marker:
                continue
            folder = vault.resolve_lecture_dir(saved["lecture"])
            if not folder or _retry_identity(folder, saved["course"], settings["base_url"]) != saved:
                marker.unlink(missing_ok=True)
                continue
            try:
                result = publish_course(cfg, pku_course_id=saved["course"], clean_name=folder.parent.name,
                                        local_course=folder.parent.name, generated_lecture_dir=folder,
                                        include_tex=True, _retry=saved)
            except _PublicationBlocked as exc:
                _LOG.warning("停止补传：%s", exc)
                marker.unlink(missing_ok=True)
            else:
                if not result.get("failed_tex"):
                    marker.unlink(missing_ok=True)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            _LOG.warning("讲义补传未完成（%s）", type(exc).__name__)


def schedule_failed_publications(cfg: dict) -> None:
    threading.Thread(target=_retry_failed_publications, args=(cfg,), daemon=True,
                     name="retry-failed-publications").start()


def schedule_course_archive(cfg: dict, record: dict) -> None:
    """教学网同步完成后检查整课，断网或退出后在下次同步补传。"""
    cid = record.get("pku_course_id")
    if not cid or not cloud_settings(cfg)["student"]:
        return
    with _PUBLISH_LOCKS_GUARD:
        if cid in _ARCHIVING:
            return
        _ARCHIVING.add(cid)

    def archive():
        try:
            publish_course(cfg, pku_course_id=cid, clean_name=record.get("clean_name") or cid,
                           local_course=record.get("local_course") or "",
                           term=record.get("term") or "", include_tex=True)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"[cloud_sync] {cid} 归档未完成：{exc}", flush=True)
        finally:
            with _PUBLISH_LOCKS_GUARD:
                _ARCHIVING.discard(cid)

    threading.Thread(target=archive, daemon=True).start()


def publish_course(
    cfg: dict[str, Any] | None,
    *,
    pku_course_id: str,
    clean_name: str,
    local_course: str = "",
    raw_name: str = "",
    term: str = "",
    teacher: str = "",
    aliases: list[str] | None = None,
    include_lectures: bool | None = None,
    generated_lecture_dir: Path | None = None,
    service_publish: bool = False,
    include_tex: bool = False,
    _retry: dict | None = None,
) -> dict[str, Any]:
    """按课程串行发布已绑定实录的单讲 PDF。"""
    s = cloud_settings(cfg, use_public_gateway=not service_publish)
    if not s["enabled"]:
        raise RuntimeError("请先在设置中启用并填写云主机地址")
    if _retry is not None and (not _retry or not s["student"] or generated_lecture_dir is None):
        raise _PublicationBlocked("无法核对待补传讲次，请确认实录绑定")
    publish_token = "" if s["student"] else _admin_auth_token(s)
    skip_existing = s["student"] or generated_lecture_dir is not None
    from . import pku_sync

    cid = (pku_course_id or "").strip()
    if not cid:
        raise RuntimeError("请选择已同步的教学网课程")
    rec = pku_sync.load_course_record(cid)
    if rec.get("pku_course_id") != cid or not rec.get("videos"):
        raise RuntimeError("请先同步该课程的教学网课堂实录")
    if _retry:
        raw_name = rec.get("raw_name") or ""
        term = rec.get("term") or ""

    # 快速预检云主机连通性（5s 超时，避免云端未启动时长时间卡死）
    try:
        health_path = "/healthz" if s["student"] else "/api/v1/health"
        health_req = urllib.request.Request(s["base_url"] + health_path, method="GET")
        with _http_open(health_req, timeout=5) as _hresp:
            _hresp.read(256)
    except Exception as exc:
        raise RuntimeError(
            f"无法连接云主机 {s['base_url']}（请确认云主机服务已部署并启动，且 8780 端口可达）：{exc}"
        ) from exc

    cname = (clean_name or local_course or cid).strip()
    lcourse = (local_course or cname).strip()
    if lcourse.startswith("vault-"):
        lcourse = lcourse[6:]
    if cname.startswith("vault-"):
        cname = cname[6:]

    if include_lectures is False:
        raise ValueError("云端仅支持单讲发布，不能单独发布合订本")
    with _publish_lock(cid):
        all_pdfs = [x for x in vault.list_lectures(course_name=lcourse) if x.get("has_pdf") and not x.get("writing_failed")]
        bindings = pku_sync.publishable_lectures(cid, rec, all_pdfs)
        if generated_lecture_dir is not None:
            generated = generated_lecture_dir.resolve()
            all_pdfs = [x for x in all_pdfs if vault.resolve_lecture_dir(x["id"]) == generated]
        lecs = [x for x in all_pdfs if x["id"] in bindings]
        if not lecs and s["student"]:
            return {"ok": True, "course": {}, "uploaded_lectures": 0, "existing_lectures": 0,
                    "skipped_lectures": len(all_pdfs), "total_lectures": 0}
        if not lecs:
            raise RuntimeError(f"课程「{lcourse}」没有已绑定教学网实录的讲义 PDF，无法发布")

        alias_list = list(aliases or [])
        if lcourse != cname and lcourse not in alias_list:
            alias_list.append(lcourse)
        uploaded_lectures = 0
        existing_lectures = 0
        candidates = conflicts = 0
        rejected = quarantined = 0
        expected = {}
        concurrent_match = False
        catalog = fetch_catalog(cfg, force=True, use_public_gateway=False) if service_publish else fetch_catalog(cfg, force=True)
        if s["student"] and not catalog.get("online"):
            raise RuntimeError("云端目录暂不可用，下次同步将重试")
        cur_cat = (catalog.get("courses") or {}) if catalog.get("online") else {}
        remote_lecs = (cur_cat.get(cid) or {}).get("lectures") or {}
        quarantined_hashes = {r["sha256"] for r in remote_lecs.values()
                              if r.get("needs_replacement") and r.get("sha256")}
        repairs = {row["video_id"]: row["sha256"] for row in remote_lecs.values()
                   if row.get("video_id") and row.get("needs_replacement") and row.get("sha256")}
        remote_by_video = {row["video_id"]: row for row in remote_lecs.values()
                           if row.get("file") and row.get("video_id")}
        legacy_hashes = {row["sha256"] for row in remote_lecs.values()
                         if row.get("file") and not row.get("video_id") and row.get("sha256")}
        contribution_url = f"{s['base_url']}/api/cloud/contributions/{urllib.parse.quote(cid, safe='')}"
        recordings = {v["video_id"]: v for v in rec["videos"] if v.get("video_id")}
        for lec in lecs:
            vid_id = bindings[lec["id"]]
            ldir = vault.resolve_lecture_dir(lec["id"])
            lpdf = (vault._find_pdf(ldir) or vault.find_built_pdf(ldir)) if ldir else None
            if not lpdf or not lpdf.is_file():
                raise RuntimeError("待发布的单讲 PDF 已不存在，请刷新课程")
            lkey = _safe_id(ldir.name if ldir else lec["id"])
            lsha = _sha256_file(lpdf)
            remote = remote_by_video.get(vid_id) or {}
            previous_sha = remote.get("sha256")
            if lsha in quarantined_hashes:
                if generated_lecture_dir is not None:
                    raise _PublicationBlocked("本讲已被隔离，无法共享，请重新生成。")
                quarantined += 1
                continue
            if _retry:
                if (vid_id != _retry["video"] or lsha != _retry["pdf"]
                        or _retry_identity(ldir, cid, s["base_url"]) != _retry):
                    raise _PublicationBlocked("讲次归属或本地版本已变化，停止补传")
                if vid_id in repairs or (remote and previous_sha != lsha):
                    raise _PublicationBlocked("云端已有其他版本，停止补传")
            # 旧目录可能还没有实录 ID，完全相同的 PDF 不重复建讲。
            if skip_existing and (previous_sha == lsha or (not remote and lsha in legacy_hashes)):
                if previous_sha == lsha:
                    expected[vid_id] = lsha
                existing_lectures += 1
                continue
            # 不把冲突稿当成已发布。仅对云端确认保存的同一版本组合去重。
            key = hashlib.sha256(json.dumps([s["base_url"], cid, vid_id, previous_sha, lsha]).encode()).hexdigest()
            receipt = _local_course_cache_dir(cid) / "candidates" / (key + ".json")
            if skip_existing and remote and vid_id not in repairs and receipt.is_file():
                candidates += 1
                continue
            previous = remote_lecs.get(lkey) or {}
            if previous.get("sha256") == lsha and previous.get("video_id") == vid_id:
                existing_lectures += 1
                continue
            ldate = vault.extract_date_from_name(ldir.name if ldir else lec.get("title") or "") or ""
            lurl = f"{s['base_url']}/api/v1/courses/{urllib.parse.quote(cid, safe='')}/lectures/{urllib.parse.quote(lkey, safe='')}"
            recording = recordings.get(vid_id, {})
            if s["student"]:
                lurl = contribution_url
                ldate = str(recording.get("date") or ldate)
            try:
                reply = _put_pdf_file(
                    lurl, lpdf, admin_token=publish_token,
                    extra_headers={
                        **({"X-Replace-SHA256": repairs[vid_id]} if vid_id in repairs else {}),
                        "X-Lecture-Title": urllib.parse.quote(str(recording.get("title") or lec.get("title") or lkey)),
                        "X-Lecture-Date": urllib.parse.quote(ldate),
                        "X-Video-Id": urllib.parse.quote(vid_id),
                        "X-Course-Name": urllib.parse.quote(cname),
                        "X-Course-Term": urllib.parse.quote(term),
                        "X-Course-Raw-Name": urllib.parse.quote(raw_name),
                        "X-Course-Teacher": urllib.parse.quote(teacher),
                        "X-Course-Aliases": urllib.parse.quote("|".join(alias_list)),
                        **({"X-Defer-Booklet": "1"} if s["student"] else {}),
                        **({"X-Skip-Existing-Video": "1"} if skip_existing else {}),
                    },
                    timeout=s["timeout"],
                    expected_sha=lsha,
                )
            except RuntimeError as exc:
                if not isinstance(exc.__cause__, urllib.error.HTTPError) or exc.__cause__.code != 422:
                    raise
                rejected += 1
                continue
            if s["student"] and not reply.get("ok"):
                raise RuntimeError("讲义归档尚未完成")
            result = reply.get("lecture") or reply
            if result.get("skipped_existing"):
                if result.get("candidate_saved"):
                    candidates += 1
                    if previous_sha:
                        _atomic_write_json(receipt, {"candidate": lsha, "published": previous_sha})
                elif result.get("sha256") == lsha or result.get("identical"):
                    existing_lectures += 1
                    # 在读取目录和 PUT 之间，另一位同学可能已提交同版 PDF。
                    concurrent_match = True
                    expected[vid_id] = lsha
                else:
                    conflicts += 1
            else:
                uploaded_lectures += 1
                expected[vid_id] = lsha

        pending = (cur_cat.get(cid) or {}).get("booklet_pending")
        if s["student"] and (uploaded_lectures or pending or concurrent_match):
            finish = urllib.request.Request(contribution_url + "/finish", data=b"", method="POST")
            with _http_open(finish, timeout=180) as response:
                if not json.load(response).get("ok"):
                    raise RuntimeError("云端合订未完成")
            refreshed = fetch_catalog(cfg, force=True)
            entry = (refreshed.get("courses") or {}).get(cid) or {}
            if not refreshed.get("online") or not entry or entry.get("booklet_pending"):
                raise RuntimeError("合订后未取得最新目录，稍后重试")
            visible = {row.get("video_id"): row.get("sha256")
                       for row in (entry.get("lectures") or {}).values()
                       if row.get("file") and not row.get("needs_replacement")}
            if any(visible.get(vid) != sha for vid, sha in expected.items()):
                raise RuntimeError("目录尚未确认讲次的版本，稍后重试")
        elif s["student"]:
            entry = cur_cat.get(cid) or {}
        elif service_publish:
            entry = _rebuild_booklet(s["base_url"], cid, publish_token, s["timeout"])
        else:
            entry = (fetch_catalog(cfg, force=True).get("courses") or {}).get(cid) or {}
        if _retry and _retry_identity(generated_lecture_dir, cid, s["base_url"]) != _retry:
            raise _PublicationBlocked("讲次归属或本地版本已变化，停止补传")
        sources = (_publish_sources(lecs, bindings, entry, contribution_url, s["timeout"], retry=_retry)
                   if s["student"] and include_tex else (0, 0))
        if quarantined:
            raise _PublicationBlocked(f"{quarantined} 份讲义已被隔离，无法共享，请重新生成。")
        if rejected:
            raise _PublicationBlocked(f"{rejected} 份讲义未通过云端质量检查，请重新生成。其他讲义已处理。")
        return {
            "ok": True,
            "course": entry,
            "uploaded_tex": sources[0],
            "failed_tex": sources[1],
            "uploaded_lectures": uploaded_lectures,
            "existing_lectures": existing_lectures,
            "candidate_lectures": candidates,
            "conflicting_lectures": conflicts,
            "skipped_lectures": len(all_pdfs) - len(lecs),
            "total_lectures": len(lecs),
        }


def prefetch_course(cfg: dict[str, Any] | None, catalog: dict[str, Any], course_id: str) -> None:
    """后台更新已匹配课程的合订本和单讲缓存。"""
    entry = (catalog.get("courses") or {}).get(course_id) or {}
    if not catalog.get("online") or not entry:
        return
    course_stale = bool(entry.get('booklet_signature'))
    lectures = [lec for lec in _pack_lecture_list(course_id, entry.get("lectures") or {})
                if not lec["up_to_date"] and not lec.get("needs_replacement")]
    if not course_stale and not lectures:
        return

    with _PREFETCH_LOCK:
        if course_id in _PREFETCH_ACTIVE or len(_PREFETCH_ACTIVE) >= 2:
            return
        _PREFETCH_ACTIVE.add(course_id)

    def download() -> None:
        try:
            if course_stale:
                try:
                    pull_booklet(cfg, course_id)
                except Exception as exc:
                    _LOG.warning("合订本自动下载失败（%s）：%s", course_id, exc)
            for lecture in lectures:
                try:
                    pull_lecture_pdf(cfg, course_id, lecture["lecture_key"], catalog=catalog)
                except Exception as exc:
                    _LOG.warning("单讲自动下载失败（%s/%s）：%s", course_id, lecture["lecture_key"], exc)
        finally:
            with _PREFETCH_LOCK:
                _PREFETCH_ACTIVE.discard(course_id)

    threading.Thread(target=download, daemon=True).start()


def publish_generated_notes(work: Path, params: dict, on_log=print, *, wait: bool = False) -> None:
    """学生端补齐本课已绑定的讲义，受信发布机沿用单讲发布。"""
    from . import pku_sync

    try:
        endpoint = os.environ.get("L2T_GENERATED_HUB_URL", "").strip()
        token = os.environ.get("L2T_GENERATED_HUB_TOKEN", "").strip()
        service_publish = bool(endpoint and token)
        cfg = ({"cloud_hub": {"enabled": True, "base_url": endpoint, "admin_token": token}}
               if service_publish else cfgmod.load())
        cs = cloud_settings(cfg, use_public_gateway=not service_publish)
        if not service_publish and not (cs["enabled"] and cs["auto_publish"] and (cs["student"] or cs["admin_token"])):
            return
    except Exception:
        return

    if work.name == cfgmod.AUDIO_NOTES_DIR:
        work = work.parent
    local_course = str(params.get("course") or params.get("category") or "").strip()
    if not local_course and work.parent.name and work.parent.name != "data":
        local_course = work.parent.name
    if not local_course:
        return

    pku_course_id = ""
    raw_name = ""
    term = ""
    meta_p = work / "pku_meta.json"
    if meta_p.is_file():
        try:
            m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
            pku_course_id = str(m.get("pku_course_id") or "").strip()
        except Exception:
            pass
    if not pku_course_id:
        idx = pku_sync.load_index()
        for cid, meta in (idx.get("courses") or {}).items():
            if (meta or {}).get("local_course") == local_course or (meta or {}).get("clean_name") == local_course:
                pku_course_id = cid
                raw_name = str((meta or {}).get("raw_name") or "")
                term = str((meta or {}).get("term") or "")
                break
    elif pku_course_id:
        rec = pku_sync.load_course_record(pku_course_id)
        raw_name = str(rec.get("raw_name") or "")
        term = str(rec.get("term") or "")

    identity = None
    if cs["student"] and pku_course_id and local_course.removeprefix("vault-") == work.parent.name:
        try:
            identity = _retry_identity(work, pku_course_id, cs.get("base_url", ""))
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError, KeyError):
            _LOG.warning("无法核实补传凭据，仍尝试本次发布")

    def remember_failure(pending):
        if not identity:
            return
        try:
            marker = _retry_path(identity)
            if pending:
                _atomic_write_json(marker, identity, durable=True)
            else:
                marker.unlink(missing_ok=True)
        except OSError:
            on_log("无法更新本机补传记录，本地 PDF 已保留")

    def _run(retry=True):
        try:
            res = publish_course(
                cfg,
                pku_course_id=pku_course_id or local_course,
                clean_name=local_course,
                local_course=local_course,
                raw_name=raw_name,
                term=term,
                generated_lecture_dir=work,
                include_tex=cs["student"],
                service_publish=service_publish,
                _retry=None if retry else (identity or {}),
            )
            if cs["student"]:
                if not res.get("total_lectures"):
                    raise _PublicationBlocked("本讲未绑定实录或找不到可发布的 PDF")
                if res.get("failed_tex"):
                    raise RuntimeError("讲义源码上传失败")
                remember_failure(False)
                if res.get("candidate_lectures") or res.get("conflicting_lectures"):
                    on_log("本讲存在其他云端版本，未覆盖")
                    return
                on_log(f"课程归档完成，新增 {res['uploaded_lectures']} 讲，已有 {res['existing_lectures']} 讲，"
                       f"补传 TeX {res.get('uploaded_tex', 0)} 份，待重试 {res.get('failed_tex', 0)} 份，"
                       f"候选版本 {res.get('candidate_lectures', 0)} 讲，版本冲突未发布 {res.get('conflicting_lectures', 0)} 讲")
            elif res.get("conflicting_lectures") or res.get("candidate_lectures"):
                on_log("本讲与云端 PDF 版本不同，未覆盖已发布版本")
            elif res.get("existing_lectures"):
                on_log("云端已有本讲讲义，已跳过自动发布")
            else:
                on_log("本讲讲义已自动发布")
        except _PublicationBlocked as exc:
            remember_failure(False)
            on_log(f"本地 PDF 已保留，未共享：{exc}")
        except Exception as exc:
            if cs["student"] and retry:
                remember_failure(True)
                on_log("云端同步未完成，自动重试一次")
                time.sleep(2)
                return _run(False)
            on_log(f"本地 PDF 已保留，自动发布未完成（{type(exc).__name__}），下次同步重试")
            print(f"[cloud_sync] 自动发布失败（{local_course}）：{exc}", flush=True)

    # 首次网络请求前落盘。若进程在上传或合订中退出，启动补传仍会核实绑定和摘要。
    remember_failure(True)
    on_log(f"正在检查本讲是否需要自动发布：{local_course}")
    # CLI 返回后进程立即结束，必须等待上传；常驻 Worker 仍可后台执行。
    if wait or cs["student"]:
        _run()
    else:
        threading.Thread(target=_run, daemon=True).start()


def auto_publish_notes(work: Path, pdf: Path, *, on_log=print, wait: bool = False) -> None:
    """CLI 和旧任务入口复用网关发布策略，仅处理库内的已绑定讲次。"""
    work, pdf = Path(work).resolve(), Path(pdf).resolve()
    lecture = work.parent if work.name == cfgmod.AUDIO_NOTES_DIR else work
    root = vault.vault_root().resolve()
    if not lecture.is_relative_to(root) or len(lecture.relative_to(root).parts) != 2:
        return
    if not pdf.is_file() or not pdf.is_relative_to(lecture):
        return
    publish_generated_notes(work, {"course": lecture.parent.name}, on_log=on_log, wait=wait)


if __name__ == "__main__":
    import sys
    auto_publish_notes(Path(sys.argv[1]), Path(sys.argv[2]), wait=True)

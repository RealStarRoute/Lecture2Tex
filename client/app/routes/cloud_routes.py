# -*- coding: utf-8 -*-
"""云主机 (0) 课程讲义同步与发布路由（/api/cloud/*）。"""
from __future__ import annotations

import hashlib
import os
import re
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

from app import cloud_sync as cloudmod
from app import pku_sync as syncmod
from app import cloud_study


def client_download(handler, path, cfg):
    """只代理 Hub 的公开更新清单和包，不向学生端转发内部地址或凭证。"""
    manifest = path == "/api/v1/client/latest"
    if not manifest and not re.fullmatch(
            r"/api/v1/client/packages/[0-9A-Za-z][0-9A-Za-z._-]{0,47}\.zip", path):
        return handler._json({"error": "未知版本"}, 404)
    if ".." in path:
        return handler._json({"error": "版本无效"}, 400)
    limit = 65536 if manifest else 80 * 1024 * 1024
    try:
        base = (os.environ.get("L2T_HUB_READ_URL") or os.environ.get("L2T_CLOUD_URL") or "").strip().rstrip("/")
        if not base:
            base = cloudmod.cloud_settings(cfg, use_public_gateway=False)["base_url"]
        if not base:
            return handler._json({"error": "尚未发布更新"}, 404)
        # 使用固定 Hub 路径。Range 不转发，客户端收到 200 会重新下载完整文件。
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        with opener.open(base + path, timeout=20) as resp:
            raw = resp.read(limit + 1)
            if len(raw) > limit:
                raise ValueError
        if manifest:
            doc = json.loads(raw)
            if not isinstance(doc, dict):
                raise ValueError
            version = doc["version"]
            if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,47}", version) or ".." in version:
                raise ValueError
            public = {k: doc[k] for k in ("version", "size", "sha256", "min_launcher")}
            public["url"] = f"/api/v1/client/packages/{version}.zip"
            return handler._json(public)
        if not raw.startswith(b"PK"):
            raise ValueError
    except urllib.error.HTTPError as exc:
        return handler._json({"error": "未找到更新包"}, 404 if exc.code == 404 else 502)
    except (OSError, KeyError, ValueError, TypeError):
        return handler._json({"error": "更新服务暂时不可用"}, 502)
    handler.send_response(200)
    handler.send_header("Content-Type", "application/zip")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _receive_contribution(handler, course_id: str) -> None:
    endpoint = os.environ.get("L2T_GENERATED_HUB_URL", "").strip().rstrip("/")
    token = os.environ.get("L2T_GENERATED_HUB_TOKEN", "").strip()
    if not (endpoint and token):
        return handler._json({"error": "讲义发布服务尚未配置"}, 503)

    length = handler.headers.get("Content-Length", "")
    if not re.fullmatch(r"[0-9]{1,10}", length) or int(length) < 5:
        return handler._json({"error": "缺少有效的 PDF 文件长度"}, 400)
    if int(length) > 32 * 1024 * 1024:
        return handler._json({"error": "单讲 PDF 最大 32 MiB"}, 413)
    if handler.headers.get_content_type() != "application/pdf":
        return handler._json({"error": "请提交成品 PDF"}, 415)

    video_id = urllib.parse.unquote(handler.headers.get("X-Video-Id", ""))
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", video_id):
        return handler._json({"error": "缺少有效的教学网实录 ID"}, 400)
    data = handler.rfile.read(int(length))
    if len(data) != int(length) or not data.startswith(b"%PDF-"):
        return handler._json({"error": "PDF 文件不完整"}, 400)
    from app import gateway_security
    subject = getattr(handler, "gateway_subject", "")
    if not gateway_security.consume("all", "upload-bytes", len(data), 1024*1024*1024, 86400):
        return handler._json({"error": "今日归档流量较多，请稍后重试"}, 429)
    if shutil.disk_usage(tempfile.gettempdir()).free < 1024*1024*1024:
        return handler._json({"error": "归档空间不足，请稍后重试"}, 503)
    # 解析在受限子进程中进行，崩溃、超时不会拖垮 HTTP 工作线程。
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "lecture.pdf"
        source.write_bytes(data)
        try:
            result = subprocess.run([sys.executable, str(Path(__file__).parents[1] / "pdf_inspect.py"), str(source)],
                                    capture_output=True, timeout=22,
                                    env={k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "WINDIR", "LD_LIBRARY_PATH") if k in os.environ})
            if result.returncode or len(result.stdout) > 65536:
                raise ValueError
            index = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return handler._json({"error": "PDF 无法读取、过大或包含不支持的主动内容"}, 400)

    # 课程/实录 ID 由客户端使用已同步的教学网记录填写。Hub 提供原子去重。
    lecture_key = "video-" + hashlib.sha256(video_id.encode()).hexdigest()[:32]
    url = f"{endpoint}/api/v1/courses/{course_id}/lectures/{lecture_key}"
    headers = {key: urllib.parse.quote(urllib.parse.unquote(handler.headers.get(key, ""))[:240], safe="")
               for key in ("X-Lecture-Title", "X-Lecture-Date", "X-Course-Name", "X-Course-Term")}
    headers["X-Video-Id"] = video_id
    headers["X-Contributor"] = subject
    if index.get("quality_issue"):
        return handler._json({"error": "检测到大量原始转写或空章节，请重新生成讲义"}, 422)
    replace = handler.headers.get("X-Replace-SHA256", "")
    if replace:
        if (not re.fullmatch("[0-9a-f]{64}", replace) or index.get("text_length", 0) < 1500
                or not index.get("pages")):
            return handler._json({"error": "修订版缺少正文、时间定位或有效版本信息"}, 422)
        headers["X-Replace-SHA256"] = replace
    headers["X-Skip-Existing-Video"] = "1"
    try:
        result = cloudmod._put_pdf(url, data, admin_token=token, extra_headers=headers, timeout=120)
        skipped = bool(result["lecture"].get("skipped_existing"))
        if not skipped or result["lecture"].get("sha256") == hashlib.sha256(data).hexdigest():
            cloudmod._atomic_write_json(cloud_study._file(hashlib.sha256(data).hexdigest(), "pages"),
                                         {"pages": index["pages"]})
        # 重试已落盘的单讲时也检查合订，修复上次发布后合订失败的情况。
        if handler.headers.get("X-Defer-Booklet") != "1":
            cloudmod._rebuild_booklet(endpoint, course_id, token, 120)
    except (OSError, RuntimeError, ValueError, KeyError):
        return handler._json({"error": "云端归档暂未完成，请重试"}, 502)
    with cloudmod._CATALOG_MEM_LOCK:
        cloudmod._CATALOG_MEM["ts"] = 0
    response = {"ok": True, "skipped_existing": skipped}
    if skipped:
        response["identical"] = result["lecture"].get("sha256") == hashlib.sha256(data).hexdigest()
        response["candidate_saved"] = bool(result["lecture"].get("candidate_saved"))
    return handler._json(response)


def _receive_tex(handler, cfg, cid):
    from app import gateway_security
    length = handler.headers.get("Content-Length", "")
    digest = handler.headers.get("X-PDF-SHA256", "")
    vid = urllib.parse.unquote(handler.headers.get("X-Video-Id", ""))
    if handler.headers.get_content_type() != "application/x-tex":
        return handler._json({"error": "请提交 TeX 正文"}, 415)
    if not re.fullmatch(r"\d{1,8}", length) or not 0 < int(length) <= cloudmod.TEX_LIMIT:
        return handler._json({"error": "源码大小无效"}, 413)
    if not re.fullmatch("[0-9a-f]{64}", digest) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", vid):
        return handler._json({"error": "无效讲次"}, 400)
    data = handler.rfile.read(int(length))
    if len(data) != int(length) or hashlib.sha256(data).hexdigest() != handler.headers.get("X-Content-SHA256"):
        return handler._json({"error": "源码传输不完整"}, 400)
    if not gateway_security.consume("all", "upload-bytes", len(data), 1024*1024*1024, 86400):
        return handler._json({"error": "今日归档流量较多"}, 429)
    course = cloudmod.fetch_catalog(cfg).get("courses", {}).get(cid, {})
    if not any(row.get("video_id") == vid and row.get("sha256") == digest
               for row in (course.get("lectures") or {}).values()):
        return handler._json({"error": "未匹配同版本讲义"}, 409)
    try:
        text = cloudmod.clean_tex(data.decode("utf8"))
        if not text or "\x00" in text:
            raise ValueError
    except ValueError:
        return handler._json({"error": "源码格式无效"}, 400)
    target = cloud_study._file(digest, "source").with_suffix(".tex")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / "source.tex"
        tmp.write_text(text, encoding="utf8")
        try:
            os.link(tmp, target)
        except FileExistsError:
            return handler._json({"ok": True, "skipped_existing": True})
    return handler._json({"ok": True, "skipped_existing": False})


def _pdf_range(value: str, size: int) -> tuple[int, int] | None:
    """和 Hub 一样只支持单段字节范围，返回首尾下标（含）。"""
    match = re.fullmatch(r"bytes=([0-9]{0,20})-([0-9]{0,20})", value.strip(), re.I)
    if not match or not size:
        return None
    first, last = match.groups()
    if not first:
        suffix = int(last or "0")
        return (max(0, size - suffix), size - 1) if suffix else None
    start = int(first)
    end = min(int(last), size - 1) if last else size - 1
    return (start, end) if start <= end else None


def _serve_pdf_file(handler, pdf_path: Path, download_name: str = "course.pdf") -> None:
    if not pdf_path.is_file():
        handler._json({"error": "PDF 文件不存在"}, 404)
        return
    data = pdf_path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    etag = f'"{digest}"'
    if handler.headers.get("If-None-Match") == etag:
        handler.send_response(304)
        handler.send_header("ETag", etag)
        handler.end_headers()
        return
    size = len(data)
    start, end = 0, size - 1
    requested = handler.headers.get("Range")
    validator = (handler.headers.get("If-Range") or "").strip()
    # 续传必须来自同一版本。版本变化时返回整份，客户端会丢弃旧的部分文件。
    partial = bool(requested) and validator in ("", etag, digest)
    if partial:
        bounds = _pdf_range(requested, size)
        if bounds is None:
            handler.send_response(416)
            handler.send_header("Content-Range", f"bytes */{size}")
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        start, end = bounds
    quoted = urllib.parse.quote(download_name)
    handler.send_response(206 if partial else 200)
    handler.send_header("Content-Type", "application/pdf")
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("ETag", etag)
    handler.send_header("X-Content-SHA256", digest)
    if partial:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.send_header("Content-Length", str(end - start + 1))
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Content-Disposition", f"inline; filename*=UTF-8''{quoted}")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(memoryview(data)[start:end + 1])


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if not path.startswith("/api/cloud/"):
        return False

    if method == "POST" and srv.cfgmod.hosted_service():
        finish = re.fullmatch(r"/api/cloud/contributions/(_[0-9]{1,28}_[0-9]{1,12})/finish", path)
        if finish:
            endpoint = os.environ.get("L2T_GENERATED_HUB_URL", "").strip().rstrip("/")
            token = os.environ.get("L2T_GENERATED_HUB_TOKEN", "").strip()
            if not (endpoint and token):
                handler._json({"error": "讲义发布服务尚未配置"}, 503)
                return True
            try:
                cloudmod._rebuild_booklet(endpoint, finish[1], token, 120)
            except (OSError, ValueError, KeyError, RuntimeError):
                handler._json({"error": "归档未完成，下次同步重试"}, 502)
                return True
            with cloudmod._CATALOG_MEM_LOCK:
                cloudmod._CATALOG_MEM["ts"] = 0
            handler._json({"ok": True})
            return True

    source = re.fullmatch(r"/api/cloud/tex/([0-9a-f]{64})", path)
    if method == "GET" and source and srv.cfgmod.hosted_service():
        target = cloud_study._file(source[1], "source").with_suffix(".tex")
        if not target.is_file():
            handler._json({"error": "暂无源码"}, 404)
            return True
        data = target.read_bytes()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/plain; charset=utf-8")
        handler.send_header("Content-Disposition", 'attachment; filename="notes.tex"')
        handler.send_header("Content-Length", str(len(data)))
        handler.send_header("X-Content-SHA256", hashlib.sha256(data).hexdigest())
        handler.end_headers()
        handler.wfile.write(data)
        return True

    if method == "PUT" and srv.cfgmod.hosted_service():
        source = re.fullmatch(r"/api/cloud/contributions/(_[0-9]{1,28}_[0-9]{1,12})/tex", path)
        if source:
            _receive_tex(handler, cfg, source[1])
            return True
        route = re.fullmatch(r"/api/cloud/contributions/(_[0-9]{1,28}_[0-9]{1,12})", path)
        if route:
            _receive_contribution(handler, route[1])
            return True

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
            if result.get("courses"):
                result["courses"] = cloud_study.enrich_catalog(result["courses"])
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
            cloud_study.schedule_downloads(cfg, str(body["pku_course_id"]).strip())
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
                include_tex=body.get("include_tex") is True,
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

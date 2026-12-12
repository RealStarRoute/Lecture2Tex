# -*- coding: utf-8 -*-
"""系统信息、配置、连通性检测、目录浏览与文件上传路由。"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
from pathlib import Path

from app import store as storemod, upload as uploadmod


def _course_allocator(srv, raw_course: str):
    if not raw_course:
        return None
    from app import pku_sync as syncmod
    from app import vault as vaultmod
    if raw_course != "__auto__":
        vaultmod.sanitize_course_name(raw_course)

    def _alloc(orig_name: str):
        target_course = raw_course
        if target_course == "__auto__":
            inferred = syncmod.infer_course_from_text(orig_name)
            if inferred and inferred.get("course"):
                target_course = inferred["course"]
            else:
                raise ValueError(f"无法从文件名「{orig_name}」自动识别课程，请先选择或输入课程名")
        ldir, cname, tag = vaultmod.allocate_lecture_dir(target_course, source_name=orig_name)
        # 原文件名保留到上传完成，不能把系统分配的目录日期误当作上课日期。
        ext = Path(orig_name).suffix.lower() or ".mp4"
        return ldir / f"{tag}{ext}", {
            "course": cname,
            "lecture_tag": tag,
            "lecture_no": int(tag) if str(tag).isdigit() else None,
            "work_dir": srv.cfgmod.project_reference(ldir),
        }

    return _alloc


def _finish_upload(srv, info: dict, username: str = "") -> None:
    """只有完整文件保存成功后才把唯一匹配的实录写入索引。"""
    if not info.get("path"):
        return
    path = Path(info["path"])
    if srv.cfgmod.hosted_service():
        conn = srv._qconn()
        try:
            upload_id = storemod.register_upload(conn, username, info.get("orig_name") or path.name,
                                                 str(path), int(info["size"]))
        finally:
            conn.close()
        info["path"] = f"upload:{upload_id}"
        return
    if info.get("course") and info.get("lecture_tag"):
        from app import pku_sync
        original = info.get("orig_name") or path.name
        pku_sync.remember_source(path.parent, original)
        matches = pku_sync.import_matches(info["course"], original, path.parent)
        if len(matches) == 1 and not matches[0].get("needs_confirmation"):
            pku_sync.persist_import(path.parent, matches[0])
    info["path"] = srv.cfgmod.project_reference(path)


def _upload_target(srv, cfg: dict, username: str, raw_course: str):
    uploads = srv.cfgmod.uploads_dir(cfg)
    if srv.cfgmod.hosted_service():
        return uploads / hashlib.sha256(username.encode()).hexdigest(), None
    return uploads, _course_allocator(srv, raw_course)


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if method == "GET" and path == "/api/system":
        status = srv.api_system(cfg)
        if srv.cfgmod.hosted_service() or os.environ.get("L2T_GATEWAY_URL", "").strip():
            status.pop("llm_base_url", None)
            status.pop("key_masked", None)
            status.pop("notes_pipeline_info", None)
            status["hosted_service"] = srv.cfgmod.hosted_service()
        handler._json(status)
        return True

    if method == "GET" and path == "/api/config":
        safe = json.loads(json.dumps(cfg, ensure_ascii=False))
        gateway = os.environ.get("L2T_GATEWAY_URL", "").strip()
        if gateway or srv.cfgmod.hosted_service():
            safe["llm"] = {"api_key": "", "base_url": "", "model": "", "provider": ""}
            safe["image_api"] = {"api_key": "", "base_url": "", "model": ""}
            safe["cloud_hub"] = {"base_url": gateway, "enabled": True, "managed": True,
                                 "auto_publish": False}
        safe["llm"]["api_key"] = srv.cfgmod.mask_key(safe["llm"].get("api_key", ""))
        if isinstance(safe.get("image_api"), dict):
            safe["image_api"]["api_key"] = srv.cfgmod.mask_key(safe["image_api"].get("api_key", ""))
        if isinstance(safe.get("cloud_hub"), dict):
            safe["cloud_hub"]["read_token"] = srv.cfgmod.mask_key(safe["cloud_hub"].get("read_token", ""))
            safe["cloud_hub"]["admin_token"] = srv.cfgmod.mask_key(safe["cloud_hub"].get("admin_token", ""))
        handler._json(safe)
        return True

    if method == "POST" and path == "/api/config":
        body = handler._body()
        cur = srv.cfgmod.load_file()
        managed = bool(os.environ.get("L2T_GATEWAY_URL", "").strip())
        sections = ("asr",) if managed else ("server", "asr", "llm", "image_api", "cloud_hub")
        for section in sections:
            if section in body and isinstance(body[section], dict):
                cur.setdefault(section, {})
                for k, v in body[section].items():
                    if (section in ("llm", "image_api") and k == "api_key") or (
                        section == "cloud_hub" and k in ("read_token", "admin_token")
                    ):
                        # 空串/掩码值表示不修改
                        if v and "****" not in str(v):
                            cur[section][k] = str(v).strip()
                        continue
                    if section == "llm" and k in ("price_prompt", "price_completion", "price_cached_prompt"):
                        if v is None or v == "":
                            cur[section][k] = None
                        else:
                            try:
                                fv = float(v)
                                cur[section][k] = fv if fv >= 0 else None
                            except (TypeError, ValueError):
                                cur[section][k] = None
                        continue
                    cur[section][k] = v
        srv.cfgmod.save(cur)
        if managed:
            handler._json({"ok": True})
            return True
        handler._json({
            "ok": True,
            "key_masked": srv.cfgmod.mask_key(cur["llm"].get("api_key", "")),
            "image_key_masked": srv.cfgmod.mask_key((cur.get("image_api") or {}).get("api_key", "")),
            "cloud_read_masked": srv.cfgmod.mask_key((cur.get("cloud_hub") or {}).get("read_token", "")),
            "cloud_admin_masked": srv.cfgmod.mask_key((cur.get("cloud_hub") or {}).get("admin_token", "")),
        })
        return True

    if method == "POST" and path == "/api/test-llm":
        if os.environ.get("L2T_GATEWAY_URL", "").strip():
            handler._json({"ok": False, "error": "模型连接由生成服务维护"}, 403)
            return True
        handler._json(srv.api_test_llm(cfg))
        return True

    if method == "GET" and path == "/api/browse":
        try:
            handler._json(srv.api_browse(cfg, q.get("path", "")))
        except Exception as e:
            handler._json({"error": str(e)}, 400)
        return True

    if path == "/api/upload/chunk" and method == "POST":
        try:
            raw_course = urllib.parse.unquote(
                handler.headers.get("X-Upload-Course") or q.get("course") or ""
            ).strip()
            target, allocator = _upload_target(srv, cfg, username, raw_course)
            info = uploadmod.save_chunk(
                handler, target,
                srv.cfgmod.upload_max_bytes(cfg), username,
                final_allocator=allocator,
            )
            _finish_upload(srv, info, username)
            handler._json(info)
        except ValueError as e:
            handler.close_connection = True
            handler._json({"error": str(e)}, 400)
        except uploadmod.UploadError as e:
            handler.close_connection = True
            body = {"error": str(e)}
            if e.offset is not None:
                body["offset"] = e.offset
            handler._json(body, e.http_status)
        return True

    if path == "/api/upload" and method == "POST":
        try:
            raw_course = urllib.parse.unquote(
                handler.headers.get("X-Upload-Course") or q.get("course") or ""
            ).strip()
            target, allocator = _upload_target(srv, cfg, username, raw_course)
            info = uploadmod.save_stream(
                handler, target,
                srv.cfgmod.upload_max_bytes(cfg),
                final_allocator=allocator,
            )
            _finish_upload(srv, info, username)
            handler._json(info)
        except ValueError as e:
            handler.close_connection = True
            handler._json({"error": str(e)}, 400)
        except uploadmod.UploadError as e:
            # 请求体可能没读完（413/415 提前拒绝），这条连接不能留着复用
            handler.close_connection = True
            handler._json({"error": str(e)}, e.http_status)
        return True

    return False

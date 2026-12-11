# -*- coding: utf-8 -*-
"""系统信息、配置、连通性检测、目录浏览与文件上传路由。"""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

from app import upload as uploadmod


def _course_allocator(srv, raw_course: str):
    if not raw_course:
        return None
    from app import vault as vaultmod
    vaultmod.sanitize_course_name(raw_course)

    def _alloc(orig_name: str):
        ldir, cname, tag = vaultmod.allocate_lecture_dir(raw_course, source_name=orig_name)
        ext = Path(orig_name).suffix.lower() or ".mp4"
        return ldir / f"{tag}{ext}", {
            "course": cname,
            "lecture_tag": tag,
            "lecture_no": int(tag) if str(tag).isdigit() else None,
            "work_dir": srv.cfgmod.project_reference(ldir),
        }

    return _alloc


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if method == "GET" and path == "/api/system":
        handler._json(srv.api_system(cfg))
        return True

    if method == "GET" and path == "/api/config":
        safe = json.loads(json.dumps(cfg, ensure_ascii=False))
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
        cur = srv.cfgmod.load()
        for section in ("server", "asr", "llm", "image_api", "cloud_hub"):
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
        handler._json({
            "ok": True,
            "key_masked": srv.cfgmod.mask_key(cur["llm"].get("api_key", "")),
            "image_key_masked": srv.cfgmod.mask_key((cur.get("image_api") or {}).get("api_key", "")),
            "cloud_read_masked": srv.cfgmod.mask_key((cur.get("cloud_hub") or {}).get("read_token", "")),
            "cloud_admin_masked": srv.cfgmod.mask_key((cur.get("cloud_hub") or {}).get("admin_token", "")),
        })
        return True

    if method == "POST" and path == "/api/test-llm":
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
            allocator = _course_allocator(srv, raw_course)
            info = uploadmod.save_chunk(
                handler, srv.cfgmod.uploads_dir(cfg),
                srv.cfgmod.upload_max_bytes(cfg), username,
                final_allocator=allocator,
            )
            if info.get("path"):
                info["path"] = srv.cfgmod.project_reference(info["path"])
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
            allocator = _course_allocator(srv, raw_course)
            info = uploadmod.save_stream(
                handler, srv.cfgmod.uploads_dir(cfg),
                srv.cfgmod.upload_max_bytes(cfg),
                final_allocator=allocator,
            )
            if info.get("path"):
                info["path"] = srv.cfgmod.project_reference(info["path"])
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

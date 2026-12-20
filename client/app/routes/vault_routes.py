# -*- coding: utf-8 -*-
"""本地 Vault 讲义库、阅读进度、媒体缓存、课程目录与讲义考点提取路由。"""
from __future__ import annotations

import os
import urllib.parse

from app import readonly as readonlymod


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    if not path.startswith("/api/vault/"):
        return False

    if path == "/api/vault/reading-state":
        if not local_client:
            handler.close_connection = True
            handler._json({"error": "请在本地客户端操作"}, 403)
            return True
        from app import vault as vaultmod
        try:
            if method == "GET":
                handler._json(vaultmod.reading_state(q.get("key", "")))
                return True
            if not 0 < int(handler.headers.get("Content-Length") or "0") <= 512 * 1024:
                handler.close_connection = True
                handler._json({"error": "阅读状态请求大小无效"}, 400)
                return True
            body = handler._body()
            if not isinstance(body, dict) or not isinstance(body.get("state"), dict):
                raise ValueError("阅读状态格式无效")
            handler._json(vaultmod.reading_state(body.get("key"), body["state"]))
        except (OSError, ValueError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if path in ("/api/vault/import", "/api/vault/unlink") and method == "POST":
        if not local_client:
            handler.close_connection = True
            handler._json({"error": "请在本地客户端操作"}, 403)
            return True
        from app import vault as vaultmod
        try:
            body = handler._body()
            if not isinstance(body, dict):
                raise ValueError("请求数据格式无效")
            if path.endswith("/unlink"):
                vaultmod.unlink_lecture(body.get("id"))
                handler._json({"ok": True})
                return True
            lid = vaultmod.link_lecture(body.get("title"), body.get("pdf"), body.get("video"))
            handler._json({"id": lid}, 201)
        except (OSError, ValueError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if path == "/api/vault/cache" and method == "GET":
        from app import vault as vaultmod
        handler._json(vaultmod.media_cache_stats())
        return True

    if path == "/api/vault/cache/clear" and method == "POST":
        from app import vault as vaultmod
        handler._json(vaultmod.clear_media_cache())
        return True

    if path == "/api/vault/course-dirs" and method == "GET":
        from app import vault as vaultmod
        from app import pku_sync as syncmod
        local_courses = vaultmod.list_course_dirs()
        by_name = {c["name"]: c for c in local_courses}
        # 合并教学网已同步课程标准名，方便工作台下拉框直接点选，避免手打产生不一致目录名
        try:
            idx_courses = (syncmod.load_index().get("courses") or {})
            for cid, meta in idx_courses.items():
                cn = syncmod.clean_course_name(str(meta.get("clean_name") or meta.get("raw_name") or ""))
                teacher = syncmod.clean_teacher_name(str(meta.get("teacher") or ""))
                lc = str(meta.get("local_course") or "").strip() or syncmod.format_local_course_name(cn, teacher)
                if not lc:
                    continue
                if lc in by_name:
                    by_name[lc]["from_pku"] = True
                    by_name[lc]["pku_course_id"] = cid
                else:
                    entry = {
                        "name": lc,
                        "label": lc,
                        "lecture_count": 0,
                        "next_no": 1,
                        "from_pku": True,
                        "pku_course_id": cid,
                    }
                    by_name[lc] = entry
                    local_courses.append(entry)
        except Exception:
            pass
        handler._json({
            "vault_dir": str(vaultmod.vault_root()),
            "courses": local_courses,
        })
        return True

    if path == "/api/vault/course-dirs" and method == "POST":
        from app import vault as vaultmod
        body = handler._body()
        try:
            info = vaultmod.create_course_dir(body.get("name") or "")
            handler._json({"course": info}, 201)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if path == "/api/vault/course-dirs/merge" and method == "POST":
        from app import vault as vaultmod
        body = handler._body()
        try:
            res = vaultmod.merge_course_dirs(
                body.get("source") or "", body.get("target") or "",
            )
            handler._json(res)
        except (OSError, ValueError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if path in ("/api/vault/status", "/api/vault/lectures") and method == "GET":
        from app import vault as vaultmod
        handler._json({
            "vault_dir": str(vaultmod.vault_root()),
            "local_client": os.environ.get("LECTURE_LOCAL_CLIENT", "").strip() == "1",
            "api_rev": vaultmod.VAULT_API_REV,
            # 桌面启动检查只验证服务身份，避免跨 WSL 扫描整个讲义库。
            **({"lectures": vaultmod.list_lectures()} if path == "/api/vault/lectures" else {}),
        })
        return True

    if path.startswith("/api/vault/lectures/") and method == "GET":
        from app import reader as readermod, vault as vaultmod
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 5:
            lid = urllib.parse.unquote(parts[3])
            vact = "/".join(parts[4:])
            ldir = vaultmod.resolve_lecture_dir(lid)
            if ldir is None:
                handler._json({"error": "讲次不存在"}, 404)
                return True
            audio_only = q.get("variant") == "audio"
            if vact == "reader":
                payload = vaultmod.build_vault_reader_payload(lid, audio_only=audio_only)
                if payload is None:
                    handler._json({"error": "该版本讲义尚未生成"}, 404)
                    return True
                handler._json(payload)
                return True
            if vact == "prepare-media":
                vid = vaultmod._find_video(ldir)
                if vid is None:
                    handler._json({"ready": False, "error": "该讲次无本地视频"}, 404)
                    return True
                playable, err = vaultmod.prepare_media(vid)
                if playable is None:
                    handler._json({"ready": False, "error": err or "本地视频不可读"}, 502)
                    return True
                handler._json({
                    "ready": True,
                    "media_url": f"/api/vault/lectures/{urllib.parse.quote(lid)}/media",
                })
                return True
            if vact == "media":
                vid = vaultmod._find_video(ldir)
                if vid is None:
                    handler._json({"error": "该讲次未附带本地视频"}, 404)
                    return True
                playable = vaultmod.playable_media_path(vid)
                if playable is None:
                    handler._json({"error": "本地视频无法读取（可能是跨系统软链）"}, 404)
                    return True
                srv._serve_media_range(handler, playable)
                return True
            if vact == "pdf":
                pdf = vaultmod._find_pdf(ldir, audio_only=audio_only)
                if pdf is None:
                    handler._json({"error": "PDF 尚未生成"}, 404)
                    return True
                vroot = vaultmod.vault_root().resolve()
                cname = ldir.parent.name if ldir.parent.resolve() != vroot else ""
                dl_name = vaultmod.pdf_download_name(cname, ldir, pdf)
                if q.get("download") == "1":
                    handler._file(pdf, download_name=dl_name)
                else:
                    handler._file(pdf, inline_name=dl_name)
                return True
            if vact.startswith("asset/"):
                rel = vact[len("asset/"):]
                if audio_only and vaultmod._find_pdf(ldir, audio_only=True) is None:
                    handler._json({"error": "该版本讲义尚未生成"}, 404)
                    return True
                work = vaultmod.lecture_content_dir(ldir, audio_only=audio_only)
                target = readermod.safe_asset_path(work, rel)
                if target is None:
                    handler._json({"error": "资源不存在或路径非法"}, 404)
                    return True
                handler._file(target)
                return True

    return False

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
        handler._json({
            "vault_dir": str(vaultmod.vault_root()),
            "courses": vaultmod.list_course_dirs(),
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

    if path == "/api/vault/lectures" and method == "GET":
        from app import vault as vaultmod
        handler._json({
            "vault_dir": str(vaultmod.vault_root()),
            "local_client": os.environ.get("LECTURE_LOCAL_CLIENT", "").strip() == "1",
            "api_rev": vaultmod.VAULT_API_REV,
            "lectures": vaultmod.list_lectures(),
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
                handler._file(pdf)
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

    if path.startswith("/api/vault/lectures/") and path.endswith("/extract-exam") and method == "POST":
        from app import exam_extract as exammod, vault as vaultmod
        parts = [p for p in path.split("/") if p]
        if len(parts) == 5:
            lid = urllib.parse.unquote(parts[3])
            ldir = vaultmod.resolve_lecture_dir(lid)
            if ldir is None:
                handler._json({"error": "讲次不存在"}, 404)
                return True
            pdf = vaultmod._find_pdf(ldir)
            if pdf is None:
                handler._json({"error": "该讲次没有可提取考点的 PDF"}, 400)
                return True
            lecs = [x for x in vaultmod.list_lectures() if x["id"] == lid]
            meta = lecs[0] if lecs else {"course_id": "vault-single", "course": "单讲目录", "title": lid}
            cid = meta["course_id"]
            cname = meta["course"]
            fname = f"{meta.get('no') or lid}.pdf"
            try:
                res = exammod.import_file(
                    readonlymod.DATA,
                    filename=fname,
                    body=pdf.read_bytes(),
                    course_id=cid,
                    course=cname,
                    vault_id=lid,
                )
                handler._json({**res, "vault_id": lid, "course_name": cname})
            except ValueError as exc:
                handler._json({"error": str(exc)}, 400)
            return True

    if path.startswith("/api/vault/courses/") and path.endswith("/extract-exam") and method == "POST":
        from app import exam_extract as exammod, vault as vaultmod
        parts = [p for p in path.split("/") if p]
        if len(parts) == 5:
            cid = urllib.parse.unquote(parts[3])
            lecs = [x for x in vaultmod.list_lectures()
                    if (x["course_id"] == cid or x["course"] == cid) and x["has_pdf"]]
            if not lecs:
                handler._json({"error": "该课程下没有可提取的本地 PDF 讲义"}, 404)
                return True
            cname = lecs[0]["course"]
            target_cid = lecs[0]["course_id"]
            total_imp = total_upd = total_dup = total_sel = 0
            skipped = []
            for lec in lecs:
                ldir = vaultmod.resolve_lecture_dir(lec["id"])
                pdf = vaultmod._find_pdf(ldir) if ldir else None
                if pdf is None:
                    continue
                fname = f"{lec.get('no') or lec['id']}.pdf"
                try:
                    r = exammod.import_file(
                        readonlymod.DATA,
                        filename=fname,
                        body=pdf.read_bytes(),
                        course_id=target_cid,
                        course=cname,
                        vault_id=lec["id"],
                    )
                    total_imp += r.get("imported", 0)
                    total_upd += r.get("updated", 0)
                    total_dup += r.get("duplicates", 0)
                    total_sel += r.get("selected", 0)
                    skipped.extend(r.get("skipped") or [])
                except ValueError as exc:
                    skipped.append({"file": fname, "reason": str(exc)})
            handler._json({
                "course_id": target_cid,
                "course_name": cname,
                "lectures_scanned": len(lecs),
                "imported": total_imp,
                "updated": total_upd,
                "duplicates": total_dup,
                "selected": total_sel,
                "skipped": skipped,
            })
            return True

    return False

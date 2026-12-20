# -*- coding: utf-8 -*-
"""核心课程与实用后置工具路由：
- 课程列表 / 资料库 / 全局搜索
- 整门课合订本 PDF（封面 + 可点击总目录 + 书签 + 连续页码）
- iPad 右侧留白批注版 PDF & 打印省纸紧凑版 PDF
- ASR 课堂作业/考试/事务提醒提取
- 一页 A4 考前速查卡（Cheat Sheet PDF）
- 历年真题反查讲义 + 考点热力图
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import urllib.parse
from pathlib import Path

from app import cheatsheet as csmod
from app import exam_mapper as emmod
from app import lecture_alerts as alertmod
from app import pdf_tools as pdfmod
from app import readonly as readonlymod


def _downloads_dir() -> Path:
    if os.environ.get("JIXUE_EXPORT_DIR"):
        return Path(os.environ["JIXUE_EXPORT_DIR"])
    if os.name == "nt":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                    r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
                folder, _ = winreg.QueryValueEx(key, "{374DE290-123F-4565-9164-39C4925E467B}")
                path = Path(os.path.expandvars(folder))
                if path.is_absolute():
                    return path
        except OSError:
            pass
    return Path.home() / "Downloads"


def _save_file_to_downloads(src: Path, filename: str) -> Path:
    folder = _downloads_dir()
    name = Path(filename)
    if name.name != filename or name.suffix.lower() != ".pdf":
        raise ValueError("无效的 PDF 文件名")
    folder.mkdir(parents=True, exist_ok=True)
    expected = src.stat().st_size
    if not expected:
        raise ValueError("讲义文件为空")
    # 独占创建，保留已有导出；使用本次导出时间，方便按修改时间查找。
    for i in range(1000):
        target = folder / (filename if not i else f"{name.stem} ({i}).pdf")
        try:
            output = target.open("xb")
        except FileExistsError:
            continue
        try:
            with output, src.open("rb") as source:
                shutil.copyfileobj(source, output)
            if target.stat().st_size != expected:
                raise OSError("保存的文件大小不符")
        except OSError:
            target.unlink(missing_ok=True)
            raise
        break
    else:
        raise ValueError("下载目录同名文件过多，请先整理")
    if os.name == "nt":
        try:
            subprocess.Popen(["explorer.exe", "/select,", str(target)],
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            pass
    return target


_sheet_progress = {}
_sheet_guard = threading.Lock()


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
    # --- 基础课程 / 资料库 / 搜索 ---
    if method == "GET" and path == "/api/courses":
        handler._json(readonlymod.courses(srv.MGR))
        return True

    if method == "GET" and path.startswith("/api/courses/"):
        cid = urllib.parse.unquote(path[len("/api/courses/"):])
        data = readonlymod.courses(srv.MGR)
        course = next((c for c in data.get("courses", []) if c.get("id") == cid), None)
        if not course:
            handler._json({"error": "课程不存在"}, 404)
            return True
        handler._json({"source": data.get("source"), "course": course})
        return True

    if method == "GET" and path == "/api/library":
        handler._json(readonlymod.library(srv.MGR))
        return True

    if method == "GET" and path == "/api/search":
        handler._json(readonlymod.search(q.get("q") or "", srv.MGR))
        return True

    # --- 1. 整门课合订本 PDF ---
    if method == "POST" and path == "/api/tools/booklet":
        body = handler._body()
        course_id = str(body.get("course_id") or "").strip()
        lecture_ids = body.get("lecture_ids")
        if lecture_ids is not None and not isinstance(lecture_ids, list):
            handler._json({"error": "lecture_ids 必须是列表"}, 400)
            return True
        try:
            res = pdfmod.build_course_booklet(
                course_id,
                lecture_ids=[str(x) for x in lecture_ids] if lecture_ids else None,
            )
            if body.get("save") and local_client:
                saved = _save_file_to_downloads(Path(res["pdf_path"]), res["filename"])
                res.update(saved_path=str(saved), filename=saved.name)
            handler._json(res)
        except (ValueError, RuntimeError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path.startswith("/api/tools/booklet/"):
        parts = [urllib.parse.unquote(p) for p in path[len("/api/tools/booklet/"):].split("/") if p]
        if len(parts) == 2:
            target = pdfmod.resolve_booklet_file(parts[0], parts[1])
            if target is None:
                handler._json({"error": "合订本文件不存在"}, 404)
                return True
            handler._file(target)
            return True

    # --- 2. iPad 留白批注版 / 打印省纸紧凑版 PDF ---
    if method == "POST" and path == "/api/tools/styled-pdf":
        body = handler._body()
        lecture_id = str(body.get("lecture_id") or "").strip()
        style = str(body.get("style") or "").strip().lower()
        try:
            if body.get("save") and not local_client:
                raise ValueError("请从本地客户端导出 PDF")
            edition = str(body.get("edition") or "").strip()
            if edition and not local_client:
                raise ValueError("请从本地客户端选择讲义样式")
            if local_client and not edition and style in ("ipad", "print"):
                from app.editions import last_edition
                edition = last_edition(lecture_id)
            res = pdfmod.build_styled_pdf(lecture_id, style, compile_pdf=True, edition=edition)
            if body.get("save"):
                if not res.get("pdf_path"):
                    raise ValueError("未生成可保存的 PDF 文件")
                saved = _save_file_to_downloads(Path(res["pdf_path"]), res["filename"])
                res.update(saved_path=str(saved), filename=saved.name)
            handler._json(res)
        except OSError as exc:
            handler._json({"error": f"保存 PDF 失败，请检查下载目录和磁盘空间。{exc}"}, 400)
        except (ValueError, RuntimeError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "GET" and path.startswith("/api/tools/styled/"):
        parts = [urllib.parse.unquote(p) for p in path[len("/api/tools/styled/"):].split("/") if p]
        if len(parts) == 2:
            target = pdfmod.resolve_styled_file(parts[0], parts[1])
            if target is None:
                handler._json({"error": "重排 PDF 文件不存在"}, 404)
                return True
            handler._file(target)
            return True

    # --- 2b. 内容校验标红疑点查询 & 修订/消除红标重编干净版 PDF ---
    if method == "GET" and path == "/api/tools/review-items":
        lid = (q.get("lecture_id") or q.get("lecture") or "").strip()
        if not lid:
            handler._json({"error": "请指定 lecture_id"}, 400)
            return True
        try:
            handler._json(pdfmod.get_review_annotations(lid))
        except ValueError as exc:
            handler._json({"error": str(exc)}, 404)
        return True

    if method == "POST" and path == "/api/tools/recompile-clean":
        body = handler._body()
        lid = str(body.get("lecture_id") or "").strip()
        edits = body.get("edits")
        if not lid:
            handler._json({"error": "请指定 lecture_id"}, 400)
            return True
        try:
            res = pdfmod.recompile_clean_pdf(lid, edits=edits, compile_pdf=True)
            handler._json(res)
        except (ValueError, RuntimeError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    # --- 3. ASR 课堂作业/考试/事务提醒（已精炼缓存读取 + 按需 LLM 纠错提炼） ---
    if method == "GET" and path == "/api/tools/alerts":
        lid = (q.get("lecture") or "").strip()
        cid = (q.get("course") or "").strip()
        if lid:
            from app import vault as vaultmod
            ldir = vaultmod.resolve_lecture_dir(lid)
            alerts = alertmod.get_cached_alerts(ldir) if ldir else None
            handler._json({"lecture_id": lid, "distilled": alerts is not None, "alerts": alerts or []})
        else:
            handler._json({"alerts": alertmod.get_all_cached_alerts(cid or None)})
        return True

    if method == "POST" and path == "/api/tools/alerts/distill":
        from app import vault as vaultmod
        body = handler._body()
        lid = str(body.get("lecture_id") or "").strip()
        cid = str(body.get("course_id") or "").strip()
        force = bool(body.get("force", False))
        try:
            if lid:
                ldir = vaultmod.resolve_lecture_dir(lid)
                if ldir is None:
                    handler._json({"error": "讲次不存在"}, 404)
                    return True
                meta = next((x for x in vaultmod.list_lectures() if x["id"] == lid), None)
                from app import cloud_study
                alerts = cloud_study.distill(ldir, (meta or {}).get("title") or lid, cfg, force)
                handler._json({"lecture_id": lid, "alerts": alerts})
                return True
            if cid:
                lecs = [x for x in vaultmod.list_lectures() if x["course_id"] == cid or x["course"] == cid]
                result_map = {}
                for lec in lecs:
                    ldir = vaultmod.resolve_lecture_dir(lec["id"])
                    if ldir is None:
                        continue
                    alerts = alertmod.distill_lecture_alerts(
                        ldir, lecture_title=lec["title"], cfg=cfg, force=force
                    )
                    if alerts:
                        result_map[lec["id"]] = alerts
                handler._json({"course_id": cid, "lectures": len(lecs), "alerts": result_map})
                return True
            handler._json({"error": "请指定 lecture_id 或 course_id"}, 400)
        except Exception as exc:
            handler._json({"error": f"提炼课堂提醒失败：{exc}"}, 400)
        return True

    # --- 4. 一页 A4 考前速查卡（Cheat Sheet PDF） ---
    if method == "GET" and path == "/api/tools/cheatsheet-progress":
        with _sheet_guard:
            state = _sheet_progress.get((username, q.get("request_id")), {})
        handler._json(state)
        return True

    if method == "POST" and path == "/api/tools/cheatsheet":
        body = handler._body()
        course_id = str(body.get("course_id") or "").strip()
        lecture_ids = body.get("lecture_ids")
        if lecture_ids is not None and not isinstance(lecture_ids, list):
            handler._json({"error": "lecture_ids 必须是列表"}, 400)
            return True
        request_id = str(body.get("request_id") or "")[:64]
        key = (username, request_id)

        def update(stage, done, total):
            if request_id:
                with _sheet_guard:
                    _sheet_progress[key] = dict(stage=stage, done=done, total=total)

        try:
            res = csmod.generate_cheatsheet(
                course_id, progress=update,
                lecture_ids=[str(x) for x in lecture_ids] if lecture_ids else None,
                pages=body.get("pages", 1),
                columns=int(body.get("columns") or 3),
                landscape=bool(body.get("landscape", True)),
                include_formulas=bool(body.get("include_formulas", True)),
                include_pitfalls=bool(body.get("include_pitfalls", True)),
                compile_pdf=bool(body.get("compile_pdf", True)),
            )
            handler._json(res)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        finally:
            with _sheet_guard:
                _sheet_progress.pop(key, None)
        return True

    if method == "GET" and path.startswith("/api/tools/cheatsheet/"):
        parts = [p for p in path[len("/api/tools/cheatsheet/"):].split("/") if p]
        if len(parts) == 2:
            target = csmod.resolve_cheatsheet_file(parts[0], parts[1])
            if target is None:
                handler._json({"error": "速查卡文件不存在"}, 404)
                return True
            handler._file(target)
            return True

    # --- 5. 历年真题反查讲义 + 考点热力图 ---
    if method == "POST" and path == "/api/tools/exam-map":
        body = handler._body()
        course_id = str(body.get("course_id") or "").strip()
        exam_text = str(body.get("text") or "").strip()
        if not course_id:
            handler._json({"error": "请先选择课程"}, 400)
            return True
        try:
            res = emmod.map_exam_to_course(course_id, exam_text, top_k=int(body.get("top_k") or 3))
            handler._json(res)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if method == "POST" and path == "/api/tools/exam-map/upload":
        course_id = (q.get("course") or "").strip()
        filename = (q.get("filename") or "").strip()
        if not course_id or not filename:
            handler._json({"error": "请选择课程和真题文件"}, 400)
            return True
        try:
            size = int(handler.headers.get("Content-Length") or "0")
        except ValueError:
            handler._json({"error": "文件大小无效"}, 400)
            return True
        if size <= 0 or size > emmod.MAX_EXAM_UPLOAD:
            handler._json({"error": "文件为空或超过 32 MB 限制"}, 400)
            return True
        raw = handler.rfile.read(size)
        try:
            text = emmod.extract_text_from_upload(filename, raw)
            res = emmod.map_exam_to_course(course_id, text)
            handler._json(res)
        except (ValueError, RuntimeError) as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    return False

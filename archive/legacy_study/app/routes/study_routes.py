# -*- coding: utf-8 -*-
"""课程/考点、知识库、资料生成、练习测验与本地 RAG 问答路由。"""
from __future__ import annotations

import urllib.parse

from app import exam_extract
from app import generate as generatemod
from app import knowledge as knowledgemod
from app import practice as practicemod
from app import readonly as readonlymod
from app import store as storemod
from app.summarize import LLMAuthError

_KNOWLEDGE_GET_ROUTES = {
    "/api/knowledge": knowledgemod.knowledge,
    "/api/glossary": knowledgemod.glossary,
    "/api/formulas": knowledgemod.formulas,
    "/api/past-exams": knowledgemod.past_exams,
    "/api/graph": knowledgemod.graph,
    "/api/mindmap": knowledgemod.mindmap,
    "/api/compare": knowledgemod.compare,
    "/api/timeline": knowledgemod.timeline,
    "/api/syllabus": knowledgemod.syllabus,
}


def dispatch(srv, handler, method: str, path: str, q: dict, cfg: dict,
             username: str, local_client: bool) -> bool:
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

    if method == "POST" and path == "/api/exam-points/import":
        if not handler._is_upload():
            handler._json({"error": "请上传 PDF 或 ZIP 文件"}, 415)
            return True
        try:
            size = int(handler.headers.get("Content-Length", "0"))
        except ValueError:
            handler._json({"error": "文件大小无效"}, 400)
            return True
        if size <= 0:
            handler._json({"error": "文件为空"}, 400)
            return True
        if size > exam_extract.MAX_UPLOAD:
            handler.close_connection = True
            handler._json({"error": "文件不得超过 64 MB"}, 413)
            return True
        course = (q.get("course") or "").strip()
        filename = (q.get("filename") or "").strip()
        if not course or len(course) > 120 or not filename or len(filename) > 255:
            handler._json({"error": "请填写课程名称并选择文件"}, 400)
            return True
        course_id = next(
            (c["id"] for c in readonlymod.courses(srv.MGR)["courses"]
             if c["name"] == course and not c["id"].startswith("cat-")),
            exam_extract.new_course_id(course),
        )
        try:
            body = handler.rfile.read(size)
            if len(body) != size:
                raise ValueError("文件上传不完整")
            ai_config = exam_extract.deepseek_settings(cfg) if q.get("ai") == "1" else None
            result = exam_extract.import_file(
                readonlymod.DATA, filename=filename, body=body,
                course_id=course_id, course=course, ai_config=ai_config,
            )
        except (LLMAuthError, ValueError) as exc:
            handler._json({"error": str(exc)}, 400)
            return True
        except RuntimeError as exc:
            handler._json({"error": str(exc)}, 503)
            return True
        handler._json(result)
        return True

    if method == "GET" and path == "/api/exam-points/page":
        try:
            page = int(q.get("page", ""))
        except ValueError:
            handler._json({"error": "页码无效"}, 400)
            return True
        image = exam_extract.page_image(readonlymod.DATA, q.get("course", ""), q.get("doc", ""), page)
        if image is None:
            handler._json({"error": "原页预览不可用"}, 404)
            return True
        handler.send_response(200)
        handler.send_header("Content-Type", "image/jpeg")
        handler.send_header("Content-Length", str(len(image)))
        handler.send_header("Cache-Control", "private, no-cache")
        handler.end_headers()
        handler.wfile.write(image)
        return True

    if method == "GET" and path == "/api/exam-points":
        handler._json(readonlymod.exam_points(
            q.get("course") or None,
            q.get("importance") or None,
            q.get("mastery") or None,
            q.get("q") or None,
        ))
        return True

    if method == "GET" and path == "/api/library":
        result = readonlymod.library(srv.MGR)
        if srv._queue_enabled():
            conn = srv._qconn()
            try:
                rows = storemod.list_jobs(conn, username)
            finally:
                conn.close()
            for row in rows:
                params = srv._queue_params(row)
                if row["status"] != "succeeded" or params.get("mode") != "notes" or params.get("work_dir"):
                    continue
                job = srv._queue_view(row, full=True)
                if not job["files"].get("notes.pdf"):
                    continue
                result["items"].append(readonlymod.library_item(job))
        handler._json(result)
        return True

    if method == "GET" and path == "/api/search":
        handler._json(readonlymod.search(q.get("q", ""), srv.MGR))
        return True

    if method == "GET" and path == "/api/health":
        handler._json(readonlymod.health(srv.MGR))
        return True

    if method == "GET" and path in _KNOWLEDGE_GET_ROUTES:
        handler._json(_KNOWLEDGE_GET_ROUTES[path](q.get("course") or None))
        return True

    if path == "/api/generated":
        if method == "GET":
            handler._json(generatemod.list_generated(q.get("course") or None))
            return True
        if method == "POST":
            try:
                handler._json({"item": generatemod.create(handler._body(), srv.MGR)})
            except ValueError as e:
                handler._json({"error": str(e)}, 400)
            return True

    if method == "GET" and path == "/api/generated/diff":
        try:
            handler._json(generatemod.diff(q.get("left") or "", q.get("right") or ""))
        except ValueError as e:
            handler._json({"error": str(e)}, 400)
        return True

    if path.startswith("/api/generated/"):
        rest = [x for x in path[len("/api/generated/"):].split("/") if x]
        if not rest:
            handler._json({"error": "未知接口"}, 404)
            return True
        gid = urllib.parse.unquote(rest[0])
        if method == "GET" and len(rest) == 1:
            item = generatemod.get_generated(gid)
            handler._json(item) if item else handler._json({"error": "资料不存在"}, 404)
            return True
        if method == "GET" and len(rest) == 2 and rest[1] == "file":
            name = q.get("name", "")
            f = generatemod.artifact_path(gid, name)
            if not f:
                handler._json({"error": "非法文件名"}, 400)
                return True
            handler._file(f, download_name=f"{gid}-{name}")
            return True
        if method == "POST" and len(rest) == 2 and rest[1] == "delete":
            handler._json({"ok": generatemod.delete(gid)})
            return True
        handler._json({"error": "未知接口"}, 404)
        return True

    if path == "/api/questions":
        if method == "GET":
            handler._json(practicemod.list_questions(q.get("course") or None, q.get("point") or None))
            return True
        if method == "POST":
            try:
                handler._json(practicemod.generate_questions(handler._body()))
            except ValueError as e:
                handler._json({"error": str(e)}, 400)
            return True

    if method == "POST" and path == "/api/questions/check":
        handler._json(practicemod.check_questions(handler._body()))
        return True

    if path.startswith("/api/questions/"):
        rest = [x for x in path[len("/api/questions/"):].split("/") if x]
        if method == "POST" and len(rest) == 2 and rest[1] == "delete":
            handler._json({"ok": practicemod.delete_question(urllib.parse.unquote(rest[0]))})
            return True
        handler._json({"error": "未知接口"}, 404)
        return True

    if path == "/api/quizzes":
        if method == "GET":
            handler._json(practicemod.list_quizzes(q.get("course") or None))
            return True
        if method == "POST":
            try:
                handler._json({"quiz": practicemod.build_quiz(handler._body())})
            except ValueError as e:
                handler._json({"error": str(e)}, 400)
            return True

    if path.startswith("/api/quizzes/"):
        rest = [x for x in path[len("/api/quizzes/"):].split("/") if x]
        if not rest:
            handler._json({"error": "未知接口"}, 404)
            return True
        qid = urllib.parse.unquote(rest[0])
        if method == "GET" and len(rest) == 1:
            quiz = practicemod.get_quiz(qid, with_answers=q.get("answers") == "1")
            handler._json(quiz) if quiz else handler._json({"error": "试卷不存在"}, 404)
            return True
        if method == "POST" and len(rest) == 2 and rest[1] == "submit":
            try:
                handler._json(practicemod.submit_quiz(qid, handler._body().get("answers") or {}))
            except ValueError as e:
                handler._json({"error": str(e)}, 400)
            return True
        handler._json({"error": "未知接口"}, 404)
        return True

    if method == "GET" and path == "/api/flashcards":
        handler._json(practicemod.flashcards(q.get("course") or None, vault_id=q.get("vault") or None))
        return True

    if path.startswith("/api/flashcards/"):
        rest = [x for x in path[len("/api/flashcards/"):].split("/") if x]
        if method == "POST" and len(rest) == 2 and rest[1] == "review":
            handler._json(practicemod.review_card(
                urllib.parse.unquote(rest[0]), handler._body().get("grade") or "good"
            ))
            return True
        handler._json({"error": "未知接口"}, 404)
        return True

    if method == "GET" and path == "/api/wrongbook":
        handler._json(practicemod.list_wrong(
            q.get("course") or None, include_resolved=q.get("all") == "1"
        ))
        return True

    if path.startswith("/api/wrongbook/"):
        rest = [x for x in path[len("/api/wrongbook/"):].split("/") if x]
        wid = urllib.parse.unquote(rest[0]) if rest else ""
        if method == "POST" and len(rest) == 2 and rest[1] == "resolve":
            handler._json({"ok": practicemod.update_wrong(wid, True)})
            return True
        if method == "POST" and len(rest) == 2 and rest[1] == "delete":
            handler._json({"ok": practicemod.delete_wrong(wid)})
            return True
        handler._json({"error": "未知接口"}, 404)
        return True

    if method == "GET" and path == "/api/knowledge-hub":
        handler._json(readonlymod.knowledge_hub(q.get("course") or None, srv.MGR))
        return True

    if method == "POST" and path == "/api/knowledge-hub/export":
        body = handler._body()
        handler._json(readonlymod.export_course_brief(
            body.get("course_id") or None, srv.MGR, use_llm=bool(body.get("use_llm")),
        ))
        return True

    if path == "/api/qa/status" and method == "GET":
        from app import qa as qamod
        handler._json(qamod.status())
        return True

    if path == "/api/qa/history" and method == "GET":
        from app import qa as qamod
        handler._json(qamod.get_history())
        return True

    if path == "/api/qa/clear" and method == "POST":
        from app import qa as qamod
        handler._json(qamod.clear_history())
        return True

    if path == "/api/qa/ask" and method == "POST":
        from app import qa as qamod
        body = handler._body()
        try:
            res = qamod.ask(
                body.get("question") or "",
                course_id=str(body.get("course_id") or "").strip(),
                vault_id=str(body.get("vault_id") or "").strip(),
                point_id=str(body.get("point_id") or "").strip(),
                history=body.get("history") if isinstance(body.get("history"), list) else None,
            )
            handler._json(res)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    if path == "/api/qa/to-flashcard" and method == "POST":
        body = handler._body()
        try:
            card = practicemod.add_custom_flashcard(
                body.get("front") or "",
                body.get("back") or "",
                course_id=str(body.get("course_id") or ""),
                vault_id=str(body.get("vault_id") or ""),
                point_id=str(body.get("point_id") or ""),
                reader_url=str(body.get("reader_url") or ""),
            )
            handler._json({"card": card}, 201)
        except ValueError as exc:
            handler._json({"error": str(exc)}, 400)
        return True

    return False

# -*- coding: utf-8 -*-
"""只读汇总：课程、考点、资料库、搜索。

第一批不触发任何 ASR/OCR/LLM；只读 data/*.json 和现有 outputs/。
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from . import exam_extract, vault

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA_EXAMPLE = ROOT / "data.example"


def _read(name: str, default):
    for base in (DATA, DATA_EXAMPLE):
        p = base / name
        if not p.exists():
            continue
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


def _job_map(mgr):
    try:
        return {j["id"]: j for j in (mgr.list() if mgr else [])}
    except Exception:
        return {}


def courses(mgr) -> dict:
    out = _courses(mgr)
    by_id = {course["id"]: course for course in out["courses"]}
    by_name = {course.get("name"): course for course in out["courses"] if course.get("name")}

    # 先合入本地 Vault 课程（保持已有 courses[0] 与末尾新导入 PDF 课程的顺序兼容）
    vault_courses = vault.list_courses()
    for vc in vault_courses:
        current = by_id.get(vc["id"]) or by_name.get(vc["name"])
        if current is None:
            out["courses"].append(vc)
            by_id[vc["id"]] = vc
            by_name[vc["name"]] = vc
        else:
            existing_vids = {l.get("vault_id") or l.get("id") for l in current.get("lectures", [])}
            for vl in vc["lectures"]:
                if vl["id"] not in existing_vids:
                    current.setdefault("lectures", []).append(vl)
    if vault_courses and out["source"] == "empty":
        out["source"] = "vault"

    try:
        imported_courses, _ = exam_extract.imported(DATA, timeout=0.25)
    except sqlite3.OperationalError as exc:
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            # 讲义目录和任务分类可以独立展示，考点库的锁不应阻断课程列表。
            return out
        raise
    if imported_courses and out["source"] in ("empty", "demo", "vault"):
        out["source"] = "mixed" if out["courses"] else "pdf"
    for imported_course in imported_courses:
        current = by_id.get(imported_course["id"]) or by_name.get(imported_course.get("name"))
        if current is None:
            out["courses"].append(imported_course)
            by_id[imported_course["id"]] = imported_course
            if imported_course.get("name"):
                by_name[imported_course["name"]] = imported_course
        else:
            existing_ids = {l.get("id") for l in current.get("lectures", [])}
            for imp_lec in imported_course["lectures"]:
                vid = imp_lec.get("vault_id")
                if vid and vid in existing_ids:
                    continue
                current.setdefault("lectures", []).append(imp_lec)
    return out


def _courses(mgr) -> dict:
    data = _read("courses.json", None)
    jobs = _job_map(mgr)
    if data and isinstance(data.get("courses"), list):
        out = json.loads(json.dumps(data, ensure_ascii=False))
        for c in out["courses"]:
            for lec in c.get("lectures", []):
                jid = lec.get("job_id")
                if jid and jid in jobs:
                    lec["status"] = jobs[jid].get("status", lec.get("status"))
                    lec["progress"] = jobs[jid].get("progress", 0)
        out.setdefault("source", "file")
        return out
    groups = {}
    for j in jobs.values():
        cat = (j.get("category") or "未分类").strip() or "未分类"
        groups.setdefault(cat, []).append(j)
    result = []
    for i, (name, items) in enumerate(sorted(groups.items())):
        result.append({
            "id": f"cat-{i}", "name": name, "term": "",
            "description": "由现有任务分类自动汇总",
            "lectures": [{
                "id": j["id"], "no": None, "title": j.get("title") or j["id"],
                "job_id": j["id"], "status": j.get("status"),
                "progress": j.get("progress", 0), "exam_point_count": 0,
            } for j in items],
        })
    return {"source": "jobs" if result else "empty", "courses": result}


def exam_points(course=None, importance=None, mastery=None, q=None) -> dict:
    data = _read("exam_points.json", {"source": "empty", "points": []})
    _, extracted = exam_extract.imported(DATA)
    pts = data.get("points", [])
    source = data.get("source", "file")
    if extracted:
        pts = ([] if source == "demo" else pts) + extracted
        source = "pdf" if len(pts) == len(extracted) else "mixed"
    q = (q or "").strip().lower()

    def keep(p: dict) -> bool:
        if course and p.get("course_id") != course:
            return False
        imp = float(p.get("importance") or 0)
        if importance == "high" and imp < 0.8:
            return False
        if importance == "mid" and not (0.5 <= imp < 0.8):
            return False
        if importance == "low" and imp >= 0.5:
            return False
        mas = float(p.get("mastery") or 0)
        if mastery == "low" and mas >= 0.4:
            return False
        if mastery == "mid" and not (0.4 <= mas < 0.75):
            return False
        if mastery == "high" and mas < 0.75:
            return False
        if q:
            hay = " ".join(str(p.get(k, "")) for k in
                           ("title", "summary", "lecture_title", "course", "tags", "document")).lower()
            if q not in hay:
                return False
        return True

    out = [p for p in pts if keep(p)]
    out.sort(key=lambda p: (-float(p.get("importance") or 0), -int(p.get("frequency") or 0)))
    from urllib.parse import quote as _quote
    for p in out:
        vid = p.get("vault_id") or ""
        if not vid:
            for s in p.get("sources") or []:
                if s.get("vault_id"):
                    vid = s["vault_id"]
                    break
        if vid:
            p["vault_id"] = vid
            t0 = p.get("start")
            p["reader_url"] = f"/reader.html?vault={_quote(vid)}&tab=pdf" + (f"&t={int(t0)}" if t0 is not None else "")
            for s in p.get("sources") or []:
                svid = s.get("vault_id") or vid
                st0 = s.get("start")
                s["vault_id"] = svid
                s["reader_url"] = f"/reader.html?vault={_quote(svid)}&tab=pdf" + (f"&t={int(st0)}" if st0 is not None else "")
    return {"source": source, "total": len(pts), "points": out}


def library_item(job: dict) -> dict:
    jid = job["id"]
    artifacts = []
    for name, available in (job.get("files") or {}).items():
        if available:
            kind = "notes" if name.endswith((".pdf", ".tex")) else (
                "summary" if name == "summary.md" else "transcript")
            artifacts.append({"name": name, "kind": kind,
                              "url": f"/api/jobs/{jid}/file?name={name}"})
    return {"job_id": jid, "title": job.get("title") or jid,
            "category": job.get("category") or "未分类",
            "status": job.get("status"), "artifacts": artifacts}


def library(mgr) -> dict:
    items = []
    try:
        for j in (mgr.list() if mgr else []):
            full = mgr.get(j["id"])
            if not full:
                continue
            job = full.to_dict()
            params = job.get("params") or {}
            if params.get("input_source") == "audio" and params.get("work_dir") and params.get("mode") == "notes":
                continue
            item = library_item(job)
            if item["artifacts"]:
                items.append(item)
    except Exception:
        pass
    return {"items": items}


def search(q: str, mgr) -> dict:
    q = (q or "").strip()
    if not q:
        return {"q": "", "courses": [], "points": [], "lectures": [], "content": []}
    low = q.lower()
    c = courses(mgr)
    matched_courses = [x for x in c.get("courses", [])
                       if low in (str(x.get("name", "")) + " " + str(x.get("description", ""))).lower()]
    points = exam_points(q=q).get("points", [])
    lectures = []
    for course in c.get("courses", []):
        for lec in course.get("lectures", []):
            hay = (str(lec.get("title", "")) + " " + str(lec.get("id", ""))).lower()
            if low in hay:
                lectures.append({**lec, "course_id": course.get("id"), "course_name": course.get("name")})
    content = []
    try:
        for brief in (mgr.list() if mgr else []):
            job = mgr.get(brief["id"])
            if not job:
                continue
            tj = job.out_dir / "transcript.json"
            if tj.is_file():
                try:
                    segments = json.loads(tj.read_text(encoding="utf-8")).get("segments", [])
                except Exception:
                    segments = []
                for seg in segments:
                    text = str(seg.get("text") or "")
                    if low in text.lower():
                        content.append({
                            "job_id": job.id, "title": job.title,
                            "category": job.category, "kind": "transcript",
                            "start": seg.get("start"), "end": seg.get("end"),
                            "snippet": text[:180],
                        })
                        if len(content) >= 40:
                            break
            if len(content) >= 40:
                break
            for name in ("summary.md",):
                f = job.out_dir / name
                if not f.is_file():
                    continue
                try:
                    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
                except Exception:
                    continue
                for line in lines:
                    if low in line.lower():
                        content.append({"job_id": job.id, "title": job.title,
                                        "category": job.category, "kind": "summary",
                                        "snippet": line.strip()[:180]})
                        break
    except Exception:
        pass
    # 合入本地 Vault 讲义全文命中（带直接视频/PDF 跳转）
    try:
        for vh in vault.search_vault(q, limit=25):
            content.append({
                "vault_id": vh["vault_id"],
                "title": vh["title"],
                "section": vh["section"],
                "kind": f"vault-{vh['kind']}",
                "start": vh.get("t"),
                "snippet": vh["snippet"],
                "reader_url": vh["reader_url"],
            })
    except Exception:
        pass
    return {"q": q, "courses": matched_courses[:10], "points": points[:20],
            "lectures": lectures[:20], "content": content[:40]}


def knowledge_hub(course_id: str | None = None, mgr=None) -> dict:
    """知识中心单页聚合：把同一门课的本地讲义、考点、公式与章节脉络自然归拢在一起。"""
    all_courses = courses(mgr).get("courses", [])
    selected_course = None
    if course_id:
        selected_course = next((c for c in all_courses if c.get("id") == course_id or c.get("name") == course_id), None)
    elif all_courses:
        # 默认优先选中讲次最多的课程（例如课程 3）
        selected_course = max(all_courses, key=lambda c: len(c.get("lectures") or []))
    cid = selected_course["id"] if selected_course else (course_id or "")
    cname = selected_course["name"] if selected_course else (course_id or "全部课程")

    # 考点筛选：既匹配 course_id 也按课程名兼容 pdf-course-* 与 vault-* 的关联
    all_pts = exam_points().get("points", [])
    pts = [p for p in all_pts if not cid or p.get("course_id") == cid or p.get("course") == cname]

    vk = vault.extract_course_knowledge(course_id=cid or None)
    if cid and not vk["lectures"] and cname:
        vk = vault.extract_course_knowledge(course_id=cname)

    stats = {
        **vk["stats"],
        "point_count": len(pts),
    }
    return {
        "course_id": cid,
        "course_name": cname,
        "courses": [{"id": c["id"], "name": c["name"], "lecture_count": len(c.get("lectures") or [])} for c in all_courses],
        "stats": stats,
        "points": pts,
        "lectures": vk["lectures"],
        "formulas": vk["formulas"],
    }


def export_course_brief(course_id: str | None = None, mgr=None, use_llm: bool = False) -> dict:
    """把同一门课的考点、核心公式与章节脉络导出为一份结构化 Markdown 复习速览。"""
    hub = knowledge_hub(course_id=course_id, mgr=mgr)
    cname = hub["course_name"]
    lines = [
        f"# {cname} · 课程知识汇总与考前速览",
        "",
        f"> 覆盖 {hub['stats']['lecture_count']} 讲 · {hub['stats']['point_count']} 条考点 · "
        f"{hub['stats']['formula_count']} 条公式 · {hub['stats']['section_count']} 个章节",
        "",
    ]
    if hub["points"]:
        lines.append("## 一、核心考点汇总")
        for i, p in enumerate(hub["points"][:40], 1):
            imp = int(round(float(p.get("importance") or 0) * 100))
            summary = p.get("summary") or p.get("source_text") or ""
            lines.append(f"{i}. **{p.get('title')}**（重要度 {imp}% · {p.get('lecture_title') or p.get('document') or ''}）")
            if summary:
                lines.append(f"   - {summary}")
        lines.append("")
    if hub["formulas"]:
        lines.append("## 二、核心公式速查")
        for f in hub["formulas"][:50]:
            lines.append(f"- **{f['lecture_title']} · {f['section']}**：{f['text']}")
        lines.append("")
    if hub["lectures"]:
        lines.append("## 三、各讲章节脉络")
        for lec in hub["lectures"]:
            secs = " / ".join(s["title"] for s in lec.get("sections", [])[:12])
            lines.append(f"- **{lec['title']}**：{secs or '（待生成结构化节目录）'}")
    md = "\n".join(lines)
    mode = "offline"
    if use_llm:
        from . import qa as qamod
        cfg = qamod.resolve_llm_config()
        if cfg["ready"]:
            try:
                md = qamod.chat_completion([
                    {"role": "system", "content": "请把以下课程讲义与考点汇总整理为逻辑清晰、重点突出的考前复习速览（Markdown + LaTeX 公式），保留出处信息，不编造公式。"},
                    {"role": "user", "content": md[:12000]},
                ], cfg=cfg, usage_job=f"考前速览 · {cname}" if cname else "考前速览", usage_stage="考前速览")
                mode = "llm"
            except Exception:
                pass
    return {"course_id": hub["course_id"], "course_name": cname, "mode": mode, "markdown": md}


def health(mgr) -> dict:
    """课程健康度：任务状态、缺产物、空讲与高频考点覆盖。"""
    from . import knowledge
    jobs = _job_map(mgr)
    data = courses(mgr)
    out = []
    for course in data.get("courses", []):
        issues, lectures = [], []
        for lec in course.get("lectures", []):
            jid = lec.get("job_id")
            job = jobs.get(jid) if jid else None
            status = (job or {}).get("status") or lec.get("status") or "unknown"
            files = (job or {}).get("files") or {}
            missing = [n for n, ok in files.items() if not ok]
            if status == "error":
                issues.append(f"{lec.get('title') or lec.get('id')}：任务失败")
            elif status == "running":
                issues.append(f"{lec.get('title') or lec.get('id')}：仍在运行")
            elif jid and status == "done" and missing:
                issues.append(f"{lec.get('title') or lec.get('id')}：缺少 {', '.join(missing)}")
            lectures.append({**lec, "status": status, "missing": missing})
        syllabus = knowledge.syllabus(course.get("id")).get("courses", [])
        covered = syllabus[0].get("covered_count", 0) if syllabus else 0
        total = syllabus[0].get("lecture_count", len(lectures)) if syllabus else len(lectures)
        if total and covered < total:
            issues.append(f"有 {total - covered} 讲还没有考点覆盖")
        score = max(0, 100 - 18 * len(issues))
        out.append({
            "id": course.get("id"), "name": course.get("name"),
            "term": course.get("term"), "score": score,
            "level": "good" if score >= 85 else ("warn" if score >= 60 else "bad"),
            "lecture_count": len(lectures), "covered_count": covered,
            "issues": issues, "lectures": lectures,
        })
    return {"source": data.get("source"), "courses": out}
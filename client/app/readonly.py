# -*- coding: utf-8 -*-
"""只读汇总：课程、考点、资料库、搜索。

第一批不触发任何 ASR/OCR/LLM；只读 data/*.json 和现有 outputs/。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import exam_extract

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
    imported_courses, _ = exam_extract.imported(DATA)
    if imported_courses and out["source"] in ("empty", "demo"):
        out["source"] = "mixed" if out["courses"] else "pdf"
    by_id = {course["id"]: course for course in out["courses"]}
    for imported_course in imported_courses:
        current = by_id.get(imported_course["id"])
        if current is None:
            out["courses"].append(imported_course)
        else:
            current.setdefault("lectures", []).extend(imported_course["lectures"])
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
    return {"source": source, "total": len(pts), "points": out}


def library(mgr) -> dict:
    items = []
    try:
        for j in (mgr.list() if mgr else []):
            full = mgr.get(j["id"])
            if not full:
                continue
            d = full.to_dict()
            files = d.get("files") or {}
            arts = []
            for name, ok in files.items():
                if not ok:
                    continue
                if name.endswith((".pdf", ".tex")):
                    kind = "notes"
                elif name == "summary.md":
                    kind = "summary"
                else:
                    kind = "transcript"
                arts.append({"name": name, "kind": kind,
                             "url": f"/api/jobs/{j['id']}/file?name={name}"})
            if arts:
                items.append({"job_id": j["id"], "title": j.get("title") or j["id"],
                              "category": j.get("category") or "未分类",
                              "status": j.get("status"), "artifacts": arts})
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
    return {"q": q, "courses": matched_courses[:10], "points": points[:20],
            "lectures": lectures[:20], "content": content[:40]}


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